"""Compare trained corrections and their photo validation on prepared fit pairs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import V_NOSE_TIP, V_SUBNASALE
from backend.fit import Camera, get_flame, profile_match, silhouette_targets
from backend.flame import load_masks
from backend.landmarks import analyze, segment
from backend.learned_nose import load_checkpoint, predict_nose
from backend.nose_validation import select_nose_correction


def errors(mesh, target, nose):
    distance = 1000 * np.linalg.norm(mesh[nose] - target[nose], axis=1)
    direction = mesh[[V_NOSE_TIP, V_SUBNASALE], 2] - target[[V_NOSE_TIP, V_SUBNASALE], 2]
    return float(distance.mean()), float(1000 * abs(direction[0] - direction[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    flame, masks = get_flame(), load_masks()
    models = {path.stem: load_checkpoint(path) for path in args.checkpoints}
    folder = args.manifest.parent
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    results = []
    for row in manifest:
        if row["split"] != args.split:
            continue
        base = np.load(folder / row["base"], allow_pickle=False)
        target = np.load(folder / row["target"], allow_pickle=False)
        images, cams, outlines, views = {}, {}, {}, []
        for name, view in row["views"].items():
            image, landmarks, _, _ = analyze((folder / view["image"]).read_bytes(), name)
            images[name] = image
            info = view["camera"]
            cams[name] = Camera(np.asarray(info["R"]), np.asarray(info["t"]), info["f"],
                                info["cx"], info["cy"], info["W"], info["H"])
            outlines[name] = silhouette_targets(segment(image))
            if landmarks is not None:
                views.append({"name": name, "lmk": landmarks})

        def profile_errors(mesh):
            scores = {}
            for name in ("right90", "left90"):
                if name in cams:
                    match = profile_match(mesh, cams[name], outlines[name])
                    if match is not None:
                        scores[name] = match[1]
            return scores

        result = {"subject": row["subject"], "views": len(images), "base": errors(base, target, masks["nose"])}
        for name, model in models.items():
            candidate = predict_nose(model, base, flame.faces, masks, images, cams)
            selected, meta = select_nose_correction(base, candidate, flame, masks, views, cams, outlines,
                                                    profile_errors, allow_coronal_prior=getattr(model, "version", 1) >= 2)
            result[name] = {"raw": errors(candidate, target, masks["nose"]),
                            "validated": errors(selected, target, masks["nose"]), **meta}
        results.append(result)
    if not results:
        raise ValueError("No samples in requested split")
    for name in models:
        base = np.mean([r["base"] for r in results], axis=0)
        final = np.mean([r[name]["validated"] for r in results], axis=0)
        print(f"{name}: burun/çıkıklık mm {base.round(3)} -> {final.round(3)}, "
              f"kabul {sum(r[name]['applied'] for r in results)}/{len(results)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
