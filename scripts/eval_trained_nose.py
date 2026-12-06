"""A/B the current photo-to-GLB pipeline on separate synthetic identities."""
import argparse
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import pipeline
from backend.config import V_NOSE_TIP, V_SUBNASALE
from backend.flame import load_masks
from backend.learned_nose import nose_fields
from scripts.mesh_capacity import load_run
from scripts.nose_bench import rigid_align
from scripts.synth_test import face_colors, render


def score(verts, target, anchor, nose):
    aligned = rigid_align(verts, target, anchor)
    error = np.linalg.norm(aligned[nose] - target[nose], axis=1).mean()
    estimated = aligned[V_NOSE_TIP, 2] - aligned[V_SUBNASALE, 2]
    actual = target[V_NOSE_TIP, 2] - target[V_SUBNASALE, 2]
    return {"nose_mm": round(float(1000 * error), 3),
            "tip_projection_error_mm": round(float(1000 * abs(estimated - actual)), 3)}


def photos(verts, faces, colors):
    files = {}
    for name, yaw in (("front", 0), ("right45", 45), ("left45", -45),
                      ("right90", 90), ("left90", -90)):
        compressed = io.BytesIO()
        Image.fromarray(render(verts, faces, colors, yaw)).save(compressed, format="JPEG", quality=93)
        files[name] = compressed.getvalue()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-sam", action="store_true")
    parser.add_argument("--mode", choices=("both", "3", "5"), default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    pipeline.RUNS = args.out
    flame, masks = pipeline.get_flame(), load_masks()
    nose = masks["nose"]
    results = []
    counts = (3, 5) if args.mode == "both" else (int(args.mode),)
    fit_base = pipeline.fit
    cases = ((12001, "uzun-kemerli", [1, 2.8, 1.2, 3.5, -.8, 0, .6]),
             (12002, "kisa-duz", [-1, -2.6, -.7, -3.6, 1.4, 0, 0]),
             (12003, "genis-asimetrik", [0, 0, .3, -.6, 0, 2.2, .7]),
             (12004, "kalkik", [-.5, -1.3, -.8, -1.3, 3.4, 0, 0]))
    for seed, name, coeff in cases:
        params = np.random.default_rng(seed).normal(0, .85, 60)
        with torch.no_grad():
            base = flame(torch.tensor(params, device=flame.device, dtype=torch.float32)).cpu().numpy()
        fields = nose_fields(base, masks)
        target = base + .001 * np.einsum("k,kvd->vd", coeff, fields)
        anchor = masks["face"][~np.any(fields[:, masks["face"]], axis=(0, 2))]
        files = photos(target, flame.faces, face_colors(base, masks))
        for count in counts:
            vertices = []

            def capture(*params, **options):
                result = fit_base(*params, **options)
                vertices.append(result[0].copy())
                return result

            inputs = {k: v for k, v in files.items() if count == 5 or k in pipeline.REQUIRED}
            with patch.object(pipeline, "fit", capture):
                meta = pipeline.run(inputs, run_id=f"{name}-{count}", use_sam=not args.no_sam,
                                    nose_checkpoint=args.checkpoint, log=lambda _: None)
            predicted = load_run(args.out / meta["id"])
            record = {"seed": seed, "name": name, "views": count,
                      "profiles_used": [v["name"] for v in meta["views"] if v.get("used")],
                      "learned": meta["nose_refinement"],
                      "baseline": score(vertices[0], target, anchor, nose),
                      "candidate": score(predicted, target, anchor, nose)}
            results.append(record)
            (args.out / "comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")
            print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
