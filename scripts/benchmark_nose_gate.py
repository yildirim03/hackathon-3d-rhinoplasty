"""Locked 6-metric A/B quality gate benchmark across separated synthetic nose subgroups."""
import argparse
import io
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import pipeline
from backend.config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from backend.fit import Camera, get_flame
from backend.flame import load_masks, rodrigues, vertex_normals
from backend.raster import rasterize
from scripts.mesh_capacity import load_run
from scripts.nose_bench import rigid_align
from scripts.synth_test import face_colors

SUBGROUPS = (
    "duz_sirt",
    "kemerli_sirt_ust",
    "kemerli_sirt_alt",
    "uzun_burun",
    "kisa_burun",
    "sarkik_uc",
    "kalkik_uc",
    "asimetrik_kanat",
)

SPLITS = {
    "val": (31000, 12),
    "holdout": (41000, 16),
}


def _ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(x, s):
    return np.exp(-0.5 * (x / s) ** 2)


def _ridge_frame(verts, masks):
    nose = masks["nose"]
    root, tip = verts[[V_NOSE_ROOT, V_NOSE_TIP]] * 1000.0
    axis = tip - root
    L = max(float(np.linalg.norm(axis)), 1e-6)
    a = axis / L
    u_all = ((verts * 1000.0 - root) @ axis) / (L * L)
    nd = np.array([0.0, -a[2], a[1]])
    nd *= np.sign(nd[2]) / max(float(np.linalg.norm(nd)), 1e-6)
    mid_x = root[0] + np.clip(u_all, 0.0, 1.0) * axis[0]
    lat = verts[:, 0] * 1000.0 - mid_x
    h = (verts * 1000.0 - root) @ nd
    return nose, root, tip, a, u_all, nd, lat, h


def _build_target(base, masks, subgroup, seed):
    rng = np.random.default_rng(seed + 700)
    coords = base * 1000.0
    nose, root, tip, axis_u, along, nd, lat, h = _ridge_frame(base, masks)
    sub = coords[V_SUBNASALE]
    d_nose = cKDTree(coords[nose]).query(coords)[0]
    protected = np.r_[masks["lips"], masks["eye_region"]]
    d_prot = cKDTree(coords[protected]).query(coords)[0]
    guard = _ss(0.0, 6.0, d_prot)
    border = _ss(7.0, 0.0, d_nose) * guard

    delta = np.zeros_like(coords)
    d_tip = np.linalg.norm(coords - tip, axis=1)
    d_sub = np.linalg.norm(coords - sub, axis=1)

    if subgroup == "duz_sirt":
        # Explicitly flatten any positive dorsal hump on the base FLAME shape.
        w = border * _ss(0.06, 0.20, along) * _ss(0.95, 0.78, along) * _ss(12.0, 4.5, np.abs(lat))
        delta -= (np.maximum(h, 0.0) * w)[:, None] * nd
    elif subgroup == "kemerli_sirt_ust":
        w = border * _gauss(along - 0.34, 0.14) * _gauss(lat, 8.5)
        delta += float(rng.uniform(2.6, 3.5)) * w[:, None] * nd
    elif subgroup == "kemerli_sirt_alt":
        w = border * _gauss(along - 0.56, 0.14) * _gauss(lat, 8.5)
        delta += float(rng.uniform(2.4, 3.3)) * w[:, None] * nd
    elif subgroup == "uzun_burun":
        len_w = border * _ss(0.12, 0.88, along) * _gauss(lat, 13.0)
        delta += float(rng.uniform(3.2, 4.2)) * len_w[:, None] * axis_u
        delta += 1.4 * (border * _gauss(d_tip, 9.5))[:, None] * np.array([0.0, 0.0, 1.0])
    elif subgroup == "kisa_burun":
        len_w = border * _ss(0.12, 0.88, along) * _gauss(lat, 13.0)
        delta -= float(rng.uniform(3.0, 4.0)) * len_w[:, None] * axis_u
        delta -= float(rng.uniform(2.2, 3.2)) * (border * _gauss(d_tip, 9.5))[:, None] * np.array([0.0, 0.0, 1.0])
    elif subgroup == "sarkik_uc":
        tip_w = border * _gauss(d_tip, 8.5)
        delta += tip_w[:, None] * np.array([0.0, -float(rng.uniform(2.6, 3.4)), float(rng.uniform(2.0, 3.0))])
        delta += (border * _gauss(d_sub, 7.0))[:, None] * np.array([0.0, -1.6, 0.8])
    elif subgroup == "kalkik_uc":
        tip_w = border * _gauss(d_tip, 8.5)
        delta += tip_w[:, None] * np.array([0.0, float(rng.uniform(2.8, 3.6)), 0.6])
        delta += (border * _gauss(d_sub, 7.0))[:, None] * np.array([0.0, 1.2, 0.4])
    elif subgroup == "asimetrik_kanat":
        sign = 1.0 if (seed % 2 == 0) else -1.0
        left_w = border * _gauss(along - 0.88, 0.19) * _gauss(lat - 13.5, 5.0)
        right_w = border * _gauss(along - 0.88, 0.19) * _gauss(lat + 13.5, 5.0)
        # Asymmetric flare: +2.6 mm flare on one wing, -1.4 mm on the opposite wing (+[side, 0, 0])
        delta += sign * 2.6 * left_w[:, None] * np.array([1.0, 0.0, 0.0])
        delta += sign * (-1.4) * right_w[:, None] * np.array([-1.0, 0.0, 0.0])
        # Asymmetric alar groove + visible rim offset
        rim_l = border * _gauss(along - 0.94, 0.13) * _gauss(lat - 8.5, 3.5)
        delta += sign * 1.4 * rim_l[:, None] * np.array([0.2, 0.9, 0.0])
    else:
        raise ValueError(f"Unknown subgroup: {subgroup}")

    target = base + (0.001 * delta).astype(base.dtype)
    return target


def _realistic_face_colors(gt, masks):
    col = face_colors(gt, masks).copy()
    # Darken visible nostril floor / under-tip vestibule subtly so alar rim contrast matches real photos.
    coords = gt * 1000.0
    tip = coords[V_NOSE_TIP]
    sub = coords[V_SUBNASALE]
    root = coords[V_NOSE_ROOT]
    axis = tip - root
    along = ((coords - root) @ axis) / max(float(axis @ axis), 1e-6)
    lat = np.abs(coords[:, 0] - tip[0])
    vestibule = (along > 0.86) & (coords[:, 1] < tip[1] - 1.0) & (coords[:, 1] >= sub[1] - 2.0) & (lat > 2.5) & (lat < 10.0) & (coords[:, 2] < tip[2] - 4.0)
    col[vestibule] *= np.array([0.52, 0.44, 0.42])
    return col


def _render_views(verts, faces, colors, W=900, H=1200):
    files = {}
    f = 0.9 * max(W, H)
    cams = {}
    for name, yaw in (("front", 0), ("right45", 45), ("left45", -45), ("right90", 90), ("left90", -90)):
        Ry = rodrigues(torch.tensor([0.0, np.radians(yaw), 0.0])).numpy().astype(np.float64)
        R = np.diag([1.0, -1.0, -1.0]) @ Ry
        t = np.array([0.0, 0.02, 0.55])
        cam = Camera(R, t, f, W / 2, H / 2, W, H)
        cams[name] = cam
        xy, z = cam.project(verts)
        fid, bary, _ = rasterize(xy, z, faces, H, W)
        n = vertex_normals(verts, faces)
        light = np.array([0.28, 0.35, 1.0])
        light /= np.linalg.norm(light)
        shade = np.clip(n @ (Ry.T @ light), 0.0, 1.0) * 0.72 + 0.28
        vc = colors * shade[:, None]
        img = np.full((H, W, 3), 92.0)
        m = fid >= 0
        F = faces[fid[m]]
        img[m] = (vc[F] * bary[m][..., None]).sum(1)
        buf = io.BytesIO()
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=93)
        files[name] = buf.getvalue()
    return files, cams


def _visible_rim_indices(gt, faces, masks, cams):
    nose_set = set(masks["nose"].tolist())
    coords = gt * 1000.0
    root, tip = coords[V_NOSE_ROOT], coords[V_NOSE_TIP]
    axis = tip - root
    along = ((coords - root) @ axis) / max(float(axis @ axis), 1e-6)
    lat = np.abs(coords[:, 0] - tip[0])
    cand = (along >= 0.80) & (along <= 1.08) & (coords[:, 1] < tip[1] + 2.0) & (lat >= 3.5) & (lat <= 16.0)
    cand &= np.isin(np.arange(len(gt)), masks["nose"])
    visible = np.zeros(len(gt), dtype=bool)
    for cam in cams.values():
        xy, z = cam.project(gt)
        fid, _, _ = rasterize(xy, z, faces, cam.H, cam.W)
        vis_faces = np.unique(fid[fid >= 0])
        if len(vis_faces):
            vis_verts = np.unique(faces[vis_faces].ravel())
            visible[vis_verts] = True
    rim = np.flatnonzero(cand & visible)
    if len(rim) < 8:
        rim = np.flatnonzero(cand)
    return np.array([i for i in rim if i in nose_set], dtype=int)


def prepare_dataset(split, force=False):
    root = Path(__file__).resolve().parents[1] / "runs" / "benchmarks" / "datasets" / split
    manifest_path = root / "manifest.json"
    if manifest_path.is_file() and not force:
        return root, json.loads(manifest_path.read_text(encoding="utf-8"))
    root.mkdir(parents=True, exist_ok=True)
    flame, masks = get_flame(), load_masks()
    nose = masks["nose"]
    start_seed, count = SPLITS[split]
    entries = []
    for idx in range(count):
        seed = start_seed + idx
        subgroup = SUBGROUPS[idx % len(SUBGROUPS)]
        params = np.random.default_rng(seed).normal(0.0, 0.85, 60)
        with torch.no_grad():
            base = flame(torch.tensor(params, device=flame.device, dtype=torch.float32)).cpu().numpy()
        target = _build_target(base, masks, subgroup, seed)
        anchor = masks["face"][np.linalg.norm(target[masks["face"]] - base[masks["face"]], axis=1) < 1e-6]
        colors = _realistic_face_colors(target, masks)
        files, cams = _render_views(target, flame.faces, colors)
        rim_vis = _visible_rim_indices(target, flame.faces, masks, {k: cams[k] for k in ("front", "right45", "left45")})
        case_dir = root / f"{seed}_{subgroup}"
        case_dir.mkdir(parents=True, exist_ok=True)
        np.save(case_dir / "gt.npy", target.astype(np.float32))
        np.save(case_dir / "base_face.npy", base.astype(np.float32))
        np.save(case_dir / "anchor.npy", anchor.astype(np.int32))
        np.save(case_dir / "rim_vis.npy", rim_vis.astype(np.int32))
        for name, data in files.items():
            (case_dir / f"{name}.jpg").write_bytes(data)
        entries.append({
            "id": f"{seed}_{subgroup}",
            "seed": seed,
            "subgroup": subgroup,
            "dir": str(case_dir.relative_to(root)),
        })
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return root, entries


def compute_metrics(pred, gt, anchor, rim_vis, masks, subgroup):
    aligned = rigid_align(pred, gt, anchor)
    nose = masks["nose"]
    surf_mm = float(np.linalg.norm(aligned[nose] - gt[nose], axis=1).mean() * 1000.0)
    tip_proj_pred = aligned[V_NOSE_TIP, 2] - aligned[V_SUBNASALE, 2]
    tip_proj_gt = gt[V_NOSE_TIP, 2] - gt[V_SUBNASALE, 2]
    tip_proj_err = float(abs(tip_proj_pred - tip_proj_gt) * 1000.0)
    tip_3d_err = float(np.linalg.norm(aligned[V_NOSE_TIP] - gt[V_NOSE_TIP]) * 1000.0)
    tip_vert_pred = aligned[V_NOSE_TIP, 1] - aligned[V_SUBNASALE, 1]
    tip_vert_gt = gt[V_NOSE_TIP, 1] - gt[V_SUBNASALE, 1]
    tip_vert_err = float(abs(tip_vert_pred - tip_vert_gt) * 1000.0)
    len_pred = np.linalg.norm(aligned[V_NOSE_TIP] - aligned[V_NOSE_ROOT])
    len_gt = np.linalg.norm(gt[V_NOSE_TIP] - gt[V_NOSE_ROOT])
    len_err = float(abs(len_pred - len_gt) * 1000.0)

    # Dorsal ridge curve in canonical GT frame
    root_g = gt[V_NOSE_ROOT] * 1000.0
    tip_g = gt[V_NOSE_TIP] * 1000.0
    ax = tip_g - root_g
    L = max(float(np.linalg.norm(ax)), 1e-6)
    nd = np.array([0.0, -ax[2], ax[1]])
    nd *= np.sign(nd[2]) / max(float(np.linalg.norm(nd)), 1e-6)

    gt_mm = gt[nose] * 1000.0
    pr_mm = aligned[nose] * 1000.0
    u_g = ((gt_mm - root_g) @ ax) / (L * L)
    lat_g = gt_mm[:, 0] - (root_g[0] + np.clip(u_g, 0.0, 1.0) * ax[0])
    mid = (np.abs(lat_g) < 4.5) & (u_g >= 0.18) & (u_g <= 0.78)
    h_g = (gt_mm[mid] - root_g) @ nd
    h_p = (pr_mm[mid] - root_g) @ nd
    u_m = u_g[mid]
    edges = np.linspace(0.18, 0.78, 11)
    bin_diffs, g_curve, p_curve, bin_centers = [], [], [], []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        m = (u_m >= a0) & (u_m < a1)
        if m.any():
            g_curve.append(float(h_g[m].mean()))
            p_curve.append(float(h_p[m].mean()))
            bin_centers.append(0.5 * (a0 + a1))
            bin_diffs.append(abs(p_curve[-1] - g_curve[-1]))
    ridge_curve_err = float(np.mean(bin_diffs)) if bin_diffs else 0.0
    false_hump = float(max(0.0, max(p_curve) - max(g_curve))) if (subgroup == "duz_sirt" and p_curve) else None
    if subgroup.startswith("kemerli") and p_curve:
        u_pk_g = bin_centers[int(np.argmax(g_curve))]
        u_pk_p = bin_centers[int(np.argmax(p_curve))]
        hump_peak_u_err = float(abs(u_pk_p - u_pk_g))
    else:
        hump_peak_u_err = None

    # Bilateral alar width & asymmetry
    alar_mask = (u_g >= 0.72) & (u_g <= 1.04) & (np.abs(lat_g) >= 8.0)
    alar_l = alar_mask & (lat_g > 0)
    alar_r = alar_mask & (lat_g < 0)
    mid_x_g = float(gt[V_NOSE_TIP, 0] * 1000.0)
    mid_x_p = float(aligned[V_NOSE_TIP, 0] * 1000.0)
    w_l_g = float(np.quantile(gt_mm[alar_l, 0], 0.90) - mid_x_g)
    w_r_g = float(mid_x_g - np.quantile(gt_mm[alar_r, 0], 0.10))
    w_l_p = float(np.quantile(pr_mm[alar_l, 0], 0.90) - mid_x_p)
    w_r_p = float(mid_x_p - np.quantile(pr_mm[alar_r, 0], 0.10))
    alar_width_err = float(abs((w_l_p + w_r_p) - (w_l_g + w_r_g)))
    alar_asym_err = float(abs((w_l_p - w_r_p) - (w_l_g - w_r_g)))

    # Visible lower nostril rim error (no internal nasal cavity vertices)
    rim_err = float(np.linalg.norm(aligned[rim_vis] - gt[rim_vis], axis=1).mean() * 1000.0)

    return {
        "nose_surface_mm": round(surf_mm, 3),
        "tip_proj_err_mm": round(tip_proj_err, 3),
        "tip_3d_err_mm": round(tip_3d_err, 3),
        "length_err_mm": round(len_err, 3),
        "tip_vert_err_mm": round(tip_vert_err, 3),
        "ridge_curve_err_mm": round(ridge_curve_err, 3),
        "false_hump_mm": round(false_hump, 3) if false_hump is not None else None,
        "hump_peak_u_err": round(hump_peak_u_err, 3) if hump_peak_u_err is not None else None,
        "alar_width_err_mm": round(alar_width_err, 3),
        "alar_asym_err_mm": round(alar_asym_err, 3),
        "nostril_rim_err_mm": round(rim_err, 3),
    }


def _agg(rows, key):
    vals = [r["metrics"][key] for r in rows if r["metrics"][key] is not None]
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "mean": round(float(arr.mean()), 3),
        "sd": round(float(arr.std(ddof=1)) if len(vals) > 1 else 0.0, 3),
        "se": round(float(arr.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0, 3),
        "median": round(float(np.median(arr)), 3),
    }


def summarize(records):
    metric_keys = (
        "nose_surface_mm", "tip_proj_err_mm", "tip_3d_err_mm",
        "length_err_mm", "tip_vert_err_mm", "ridge_curve_err_mm",
        "false_hump_mm", "hump_peak_u_err",
        "alar_width_err_mm", "alar_asym_err_mm", "nostril_rim_err_mm",
    )
    groups = {
        "3_views": [r for r in records if r["views"] == 3],
        "5_views_all": [r for r in records if r["views"] == 5],
        "5_views_profiles_used": [r for r in records if r["views"] == 5 and len(r["profiles_used"]) > 0],
        "5_views_profiles_skipped": [r for r in records if r["views"] == 5 and len(r["profiles_used"]) == 0],
        "3_views_asimetrik": [r for r in records if r["views"] == 3 and r["subgroup"] == "asimetrik_kanat"],
        "5_views_asimetrik": [r for r in records if r["views"] == 5 and r["subgroup"] == "asimetrik_kanat"],
        "3_views_duz": [r for r in records if r["views"] == 3 and r["subgroup"] == "duz_sirt"],
        "3_views_kemerli": [r for r in records if r["views"] == 3 and r["subgroup"].startswith("kemerli")],
        "3_views_uzun_kisa": [r for r in records if r["views"] == 3 and r["subgroup"] in ("uzun_burun", "kisa_burun")],
    }
    summary = {}
    for gname, rows in groups.items():
        if not rows:
            summary[gname] = {"count": 0}
            continue
        applied = sum(1 for r in rows if (r.get("learned") or {}).get("applied"))
        summary[gname] = {
            "count": len(rows),
            "applied": applied,
            "metrics": {k: _agg(rows, k) for k in metric_keys},
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "holdout"), required=True)
    parser.add_argument("--checkpoint", type=Path, help="Nose checkpoint path; omit with --no-learned-nose")
    parser.add_argument("--no-learned-nose", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("both", "3", "5"), default="both")
    parser.add_argument("--force-dataset", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not args.no_learned_nose and not args.checkpoint:
        parser.error("Provide --checkpoint or --no-learned-nose")

    root, entries = prepare_dataset(args.split, force=args.force_dataset)
    if args.limit > 0:
        entries = entries[:args.limit]
    masks = load_masks()
    work_runs = args.out.parent / f"_runs_{args.out.stem}"
    work_runs.mkdir(parents=True, exist_ok=True)
    pipeline.RUNS = work_runs

    counts = (3, 5) if args.mode == "both" else (int(args.mode),)
    records = []
    for entry in entries:
        cdir = root / entry["dir"]
        gt = np.load(cdir / "gt.npy")
        anchor = np.load(cdir / "anchor.npy")
        rim_vis = np.load(cdir / "rim_vis.npy")
        all_files = {name: (cdir / f"{name}.jpg").read_bytes()
                     for name in ("front", "right45", "left45", "right90", "left90")}
        for count in counts:
            inputs = {k: v for k, v in all_files.items() if count == 5 or k in pipeline.REQUIRED}
            rid = f"{entry['id']}_{count}"
            meta = pipeline.run(
                inputs,
                run_id=rid,
                use_sam=False,
                use_learned_nose=not args.no_learned_nose,
                nose_checkpoint=None if args.no_learned_nose else args.checkpoint,
                log=lambda _: None,
            )
            pred = load_run(work_runs / meta["id"])
            m = compute_metrics(pred, gt, anchor, rim_vis, masks, entry["subgroup"])
            rec = {
                "id": entry["id"],
                "seed": entry["seed"],
                "subgroup": entry["subgroup"],
                "views": count,
                "profiles_used": [v["name"] for v in meta["views"] if v.get("used")],
                "learned": meta.get("nose_refinement"),
                "metrics": m,
            }
            records.append(rec)
            print(json.dumps({"id": rec["id"], "views": count, "profiles": rec["profiles_used"],
                              "applied": (rec["learned"] or {}).get("applied"),
                              "surf": m["nose_surface_mm"], "tip_p": m["tip_proj_err_mm"],
                              "len": m["length_err_mm"], "ridge": m["ridge_curve_err_mm"],
                              "alar_w": m["alar_width_err_mm"], "alar_a": m["alar_asym_err_mm"],
                              "rim": m["nostril_rim_err_mm"]}, ensure_ascii=False), flush=True)

    payload = {
        "split": args.split,
        "checkpoint": "baseline_no_learned_nose" if args.no_learned_nose else str(args.checkpoint),
        "summary": summarize(records),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(payload["summary"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
