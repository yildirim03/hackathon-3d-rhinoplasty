"""Create synthetic photo/mesh pairs using the production fitter as the starting mesh."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import pipeline
from backend.flame import load_masks
from backend.learned_nose import nose_fields
from scripts.eval_trained_nose import photos
from scripts.nose_bench import rigid_align
from scripts.synth_test import face_colors


class FitCaptured(Exception):
    pass


def prepare(job):
    folder, seed, split, count = job
    identity = f"{seed}-{count}"
    try:
        torch.set_num_threads(2)
        flame, masks = pipeline.get_flame(), load_masks()
        rng = np.random.default_rng(seed)
        shape = torch.from_numpy(rng.normal(0, .85, 60).astype(np.float32)).to(flame.device)
        with torch.no_grad():
            original = flame(shape).cpu().numpy()
        fields = nose_fields(original, masks)
        coeff = rng.uniform(-1, 1, len(fields)) * [3, 4.5, 2.8, 5, 5, 2.5, 2.5]
        # Every fourth example is an unmodified face. That also teaches small corrections.
        if seed % 4 == 0:
            coeff[:] = 0
        target = original + (.001 * np.einsum("k,kvd->vd", coeff, fields)).astype(original.dtype)
        photo_files = photos(target, flame.faces, face_colors(original, masks))
        if count == 3:
            photo_files = {name: photo_files[name] for name in pipeline.REQUIRED}
        base_fit = pipeline.fit

        def capture(*args, **kwargs):
            nonlocal reconstruction, cams, accepted
            reconstruction, cams, _, accepted = base_fit(*args, **kwargs)
            raise FitCaptured

        reconstruction, cams, accepted = None, None, None
        pipeline.RUNS = folder / "_cache"
        with patch.object(pipeline, "fit", capture):
            try:
                pipeline.run(photo_files, run_id=identity, use_sam=False, use_learned_nose=False,
                             log=lambda _: None)
            except FitCaptured:
                pass
        face = masks["face"]
        anchors = face[~np.any(fields[:, face], axis=(0, 2))]
        # Keep the camera/image coordinate frame of the baseline. Only align the 3D target to it.
        aligned = rigid_align(target, reconstruction, anchors)
        sample = folder / identity
        sample.mkdir(parents=True, exist_ok=True)
        np.save(sample / "base.npy", reconstruction)
        np.save(sample / "target.npy", aligned)
        slots = pipeline.REQUIRED + accepted
        views = {}
        for name, cam in zip(slots, cams):
            path = sample / f"{name}.jpg"
            path.write_bytes(photo_files[name])
            views[name] = {"image": str(path.relative_to(folder)), "camera": cam.to_dict()}
        return {"subject": str(seed), "split": split, "base": f"{identity}/base.npy",
                "target": f"{identity}/target.npy", "views": views}, None
    except (ValueError, RuntimeError) as exc:
        return None, f"{identity}: {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--test-only-start", type=int, help="Build eight additional test identities from this seed")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    splits = (("train", 16000, 28), ("val", 17000, 8), ("test", 18000, 8))
    if args.test_only_start is not None:
        splits = (("test", args.test_only_start, 8),)
    jobs = []
    for split, start, count in splits:
        jobs.extend((root, seed, split, (3, 5)[seed % 2]) for seed in range(start, start + count))
    manifest = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record, error in pool.map(prepare, jobs):
            if error:
                print(error, flush=True)
                continue
            manifest.append(record)
            print(f"{record['split']} {record['subject']}: {len(record['views'])} açı", flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if {item["split"] for item in manifest} != {split for split, _, _ in splits}:
        raise RuntimeError("At least one split has no valid subjects")


if __name__ == "__main__":
    main()
