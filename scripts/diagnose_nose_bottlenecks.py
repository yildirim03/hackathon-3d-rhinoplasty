"""Separate representation, Stage-1 domain bias, camera error, and validation gating on val_gate."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import pipeline
from backend.fit import Camera, get_flame, profile_match, silhouette_targets
from backend.flame import load_masks
from backend.landmarks import analyze, segment
from backend.learned_nose import load_checkpoint, nose_fields, predict_nose
from backend.nose_validation import select_nose_correction
from scripts.benchmark_nose_gate import compute_metrics, prepare_dataset, summarize
from scripts.nose_bench import rigid_align


def basis_oracle_fit(base, gt, nose, fields):
    matrix = fields[:, nose].reshape(len(fields), -1).T
    disp = (gt[nose] - base[nose]).reshape(-1) * 1000.0
    coeff, *_ = np.linalg.lstsq(matrix, disp, rcond=1e-4)
    delta = np.einsum("k,kvd->vd", coeff, fields)
    return base + (0.001 * delta).astype(base.dtype), coeff


def _build_v3_basis_preview(verts, masks):
    """14-field local anatomical basis candidate for oracle comparison before v3 integration."""
    from scipy.spatial import cKDTree
    from backend.config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE

    coords = verts * 1000.0
    root, tip, sub = coords[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]]
    axis = tip - root
    L = max(float(np.linalg.norm(axis)), 1e-6)
    a = axis / L
    along = ((coords - root) @ axis) / (L * L)
    mid = coords[:, 0] - (root[0] + np.clip(along, 0.0, 1.0) * axis[0])
    nd = np.array([0.0, -a[2], a[1]])
    nd *= np.sign(nd[2]) / max(float(np.linalg.norm(nd)), 1e-6)

    d_nose = cKDTree(coords[masks["nose"]]).query(coords)[0]
    protected = np.r_[masks["lips"], masks["eye_region"]]
    d_prot = cKDTree(coords[protected]).query(coords)[0]
    d_eyeball = cKDTree(coords[np.r_[masks["left_eyeball"], masks["right_eyeball"]]]).query(coords)[0]
    ss = lambda e0, e1, x: (t := np.clip((x - e0) / (e1 - e0), 0.0, 1.0)) * t * (3.0 - 2.0 * t)
    gauss = lambda x, s: np.exp(-0.5 * (x / s) ** 2)
    fade = np.minimum(ss(7.0, 0.0, d_nose), ss(0.0, 6.0, d_prot)) * ss(3.0, 10.0, d_eyeball)

    fields = []
    # 0..3: 4 dorsal stations along sagittal curve (covering upper radix to supratip)
    for pos in (0.16, 0.36, 0.56, 0.74):
        fields.append((gauss(along - pos, 0.12) * gauss(mid, 7.5))[:, None] * nd)
    # 4: coherent axial nasal length (root->tip direction carrying bridge-tip-columella)
    fields.append((ss(0.12, 0.88, along) * gauss(mid, 13.0))[:, None] * a)
    # 5: tip projection (+z)
    d_tip = np.linalg.norm(coords - tip, axis=1)
    fields.append(gauss(d_tip, 8.5)[:, None] * np.array([0.0, 0.0, 1.0]))
    # 6: tip vertical rotation/height (+y)
    fields.append(gauss(d_tip, 7.5)[:, None] * np.array([0.0, 1.0, 0.0]))
    # 7: columella / subnasale vertical-anterior support
    d_sub = np.linalg.norm(coords - sub, axis=1)
    fields.append(gauss(d_sub, 6.5)[:, None] * np.array([0.0, 0.5, 0.866]))
    # 8..9: left/right alar lateral flare
    for side in (-1.0, 1.0):
        alar = gauss(along - 0.88, 0.20) * gauss(mid - side * 13.5, 5.0)
        fields.append(alar[:, None] * np.array([side, 0.0, 0.0]))
    # 10..11: left/right alar crease / groove depth
    for side in (-1.0, 1.0):
        groove = gauss(along - 0.80, 0.16) * gauss(mid - side * 11.0, 3.5)
        fields.append(groove[:, None] * np.array([-0.55 * side, 0.0, -0.835]))
    # 12..13: left/right visible lower nostril rim arch (margin only)
    for side in (-1.0, 1.0):
        rim = gauss(along - 0.95, 0.12) * gauss(mid - side * 7.5, 3.5) * ss(tip[1] + 2.0, tip[1] - 3.0, coords[:, 1])
        fields.append(rim[:, None] * np.array([0.35 * side, 0.937, 0.0]))
    return np.asarray(fields) * fade[None, :, None]


def main():
    root, entries = prepare_dataset("val")
    flame, masks = get_flame(), load_masks()
    nose = masks["nose"]
    v2_ckpt = Path(__file__).resolve().parents[1] / "runs" / "benchmarks" / "nose-v2-locked.pt"
    v2_model = load_checkpoint(v2_ckpt)

    base_fit = pipeline.fit
    work = root.parent.parent / "_diag_runs"
    work.mkdir(parents=True, exist_ok=True)
    pipeline.RUNS = work

    report = []
    for entry in entries:
        cdir = root / entry["dir"]
        gt = np.load(cdir / "gt.npy")
        anchor = np.load(cdir / "anchor.npy")
        rim_vis = np.load(cdir / "rim_vis.npy")
        files3 = {name: (cdir / f"{name}.jpg").read_bytes() for name in ("front", "right45", "left45")}

        captured = {}

        def capture(*args, **kwargs):
            res = base_fit(*args, **kwargs)
            captured["verts"] = res[0].copy()
            captured["cams"] = res[1]
            return res

        with patch.object(pipeline, "fit", capture):
            meta = pipeline.run(files3, run_id=f"{entry['id']}_3", use_sam=False,
                                use_learned_nose=False, log=lambda _: None)

        base_v = captured["verts"]
        base_aligned = rigid_align(base_v, gt, anchor)

        # 1) Representation oracle: v2 7-field vs v3 14-field LS capacity from Stage-1 aligned base
        f_v2 = nose_fields(base_aligned, masks)
        f_v3 = _build_v3_basis_preview(base_aligned, masks)
        oracle_v2, _ = basis_oracle_fit(base_aligned, gt, nose, f_v2)
        oracle_v3, _ = basis_oracle_fit(base_aligned, gt, nose, f_v3)

        # 2) Raw v2 CNN proposal vs validated v2 output
        images, views, outlines, cams_d = {}, [], {}, {}
        for i, name in enumerate(("front", "right45", "left45")):
            im, lmk, _, _ = analyze(files3[name], name)
            images[name] = im
            cams_d[name] = captured["cams"][i]
            outlines[name] = silhouette_targets(segment(im))
            views.append({"name": name, "lmk": lmk})
        raw_v2 = predict_nose(v2_model, base_v, flame.faces, masks, images, cams_d)
        val_v2, sel_meta = select_nose_correction(base_v, raw_v2, flame, masks, views, cams_d, outlines, lambda _: {})

        report.append({
            "id": entry["id"],
            "subgroup": entry["subgroup"],
            "stage1_base": compute_metrics(base_v, gt, anchor, rim_vis, masks, entry["subgroup"]),
            "oracle_7f_v2": compute_metrics(oracle_v2, gt, anchor, rim_vis, masks, entry["subgroup"]),
            "oracle_14f_v3": compute_metrics(oracle_v3, gt, anchor, rim_vis, masks, entry["subgroup"]),
            "v2_raw": compute_metrics(raw_v2, gt, anchor, rim_vis, masks, entry["subgroup"]),
            "v2_validated": compute_metrics(val_v2, gt, anchor, rim_vis, masks, entry["subgroup"]),
            "v2_sel": sel_meta,
        })

    def mean_field(stage, k):
        vals = [r[stage][k] for r in report if r[stage][k] is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    keys = ("nose_surface_mm", "tip_proj_err_mm", "length_err_mm", "tip_vert_err_mm",
            "ridge_curve_err_mm", "false_hump_mm", "hump_peak_u_err",
            "alar_width_err_mm", "alar_asym_err_mm", "nostril_rim_err_mm")
    summary = {
        stage: {k: mean_field(stage, k) for k in keys}
        for stage in ("stage1_base", "oracle_7f_v2", "oracle_14f_v3", "v2_raw", "v2_validated")
    }
    out_path = root.parent.parent / "bottleneck_isolation.json"
    out_path.write_text(json.dumps({"summary": summary, "records": report}, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
