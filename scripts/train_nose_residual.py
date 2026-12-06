"""Train the optional nose refinement model on paired photos and registered meshes."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.fit import Camera, get_flame
from backend.flame import load_masks, vertex_normals
from backend.learned_nose import (
    VIEWS, SIZE, WEIGHT_VERSION, NoseRegressor, crop_surface, encode_view, input_views,
    nose_crop, nose_fields,
)


def target_coefficients(base, target, fields, nose):
    matrix = fields[:, nose].reshape(len(fields), -1).T
    displacement = (target[nose] - base[nose]).flatten() * 1000
    return np.linalg.lstsq(matrix, displacement, rcond=1e-4)[0]


def sample_camera(yaw, rng):
    pitch, roll = rng.normal(0, [3., 2.])
    R = np.diag([1., -1., -1.]) @ Rotation.from_euler("yxz", [yaw, pitch, roll], degrees=True).as_matrix()
    t = rng.normal([0, .02, .55], [.007, .012, .05])
    return Camera(R, t, rng.uniform(920, 1250), 450, 600, 900, 1200)


def synthetic_crops(base, target, faces, rng):
    crops = np.zeros((5, 5, SIZE, SIZE), dtype=np.float16)
    poses = np.zeros((5, 4), dtype=np.float32)
    before_normals = vertex_normals(base, faces)
    target_normals = vertex_normals(target, faces)
    for view, yaw in enumerate((0, 45, -45, 90, -90)):
        if view >= 3 and rng.random() < .35:
            continue
        cam = sample_camera(yaw + rng.normal(0, 4), rng)
        corner, scale = nose_crop(base, cam)
        corner += rng.normal(0, .8, 2) / scale
        base_n, base_mask = crop_surface(base, faces, before_normals, cam, corner, scale)
        actual_cam = Camera(cam.R, cam.t + rng.normal(0, .00055, 3), cam.f, cam.cx, cam.cy, cam.W, cam.H)
        normal, visible = crop_surface(target, faces, target_normals, actual_cam, corner, scale)
        light = np.r_[rng.uniform(-.65, .65), rng.uniform(-.75, -.05), -1.]
        light /= np.linalg.norm(light)
        shadow = np.maximum(normal @ light, 0)
        ambient = rng.uniform(45, 115)
        gray = np.where(visible, ambient + rng.uniform(42, 133) * shadow, rng.uniform(35, 220))
        gray += rng.normal(0, 2.3, gray.shape)
        crops[view] = encode_view(np.clip(gray, 0, 255), base_n, base_mask)
        poses[view] = [*cam.R[2], 1]
    return crops, poses


def make_synthetic(flame, masks, n, first_identity, variants):
    rng = np.random.default_rng(first_identity)
    records = []
    for identity in range(first_identity, first_identity + n):
        shape = np.random.default_rng(identity).normal(0, .85, 60)
        with torch.no_grad():
            base = flame(torch.tensor(shape, dtype=torch.float32, device=flame.device)).cpu().numpy()
        fields = nose_fields(base, masks)
        for _ in range(variants):
            coeff = rng.uniform(-1, 1, len(fields)) * [3.5, 4., 3.5, 4.5, 4., 2.5, 2.5]
            displacement = np.einsum("k,kvd->vd", coeff, fields)
            shrink = 4.8 / max(4.8, np.linalg.norm(displacement, axis=1).max())
            target = base + (.001 * shrink * displacement).astype(base.dtype)
            crops, poses = synthetic_crops(base, target, flame.faces, rng)
            nose = masks["nose"]
            records.append((crops, poses, coeff * shrink, fields[:, nose],
                            (target[nose] - base[nose]) * 1000))
    return records


def read_dataset(manifest, faces, masks, vertex_count):
    """Read human or synthetic pairs already registered to the same FLAME vertices."""
    root = manifest.parent
    splits, subjects = {"train": [], "val": [], "test": []}, {}
    for row in json.loads(manifest.read_text(encoding="utf-8")):
        split, subject = row["split"], str(row["subject"])
        if split != subjects.setdefault(subject, split):
            raise ValueError(f"Subject {subject} appears in more than one split")
        base = np.load(root / row["base"], allow_pickle=False).astype(np.float32)
        target = np.load(root / row["target"], allow_pickle=False).astype(np.float32)
        if any(mesh.shape != (vertex_count, 3) or not np.isfinite(mesh).all() for mesh in (base, target)):
            raise ValueError(f"{subject}: meshes must share the FLAME vertex order and use metres")
        images, cams = {}, {}
        for slot, view in row["views"].items():
            image = Image.open(root / view["image"]).convert("RGB")
            c = view["camera"]
            cams[slot] = Camera(np.asarray(c["R"]), np.asarray(c["t"]), c["f"], c["cx"], c["cy"], c["W"], c["H"])
            if image.size != (c["W"], c["H"]):
                raise ValueError(f"{subject}/{slot}: photo resolution differs from the calibration")
            images[slot] = np.asarray(image)
        if any(slot not in images for slot in VIEWS[:3]):
            raise ValueError(f"{subject}: front and both oblique views are required")
        crops, poses = input_views(base, faces, images, cams)
        fields = nose_fields(base, masks)
        coeff = target_coefficients(base, target, fields, masks["nose"])
        nose = masks["nose"]
        splits[split].append((crops.astype(np.float16), poses, coeff, fields[:, nose],
                             (target[nose] - base[nose]) * 1000))
    if any(not rows for rows in splits.values()):
        raise ValueError("Train, validation and test splits must each have examples")
    return splits


def loader(records, batch_size, shuffle=False):
    crops, poses, coeff, fields, delta = zip(*records)
    return DataLoader(TensorDataset(torch.from_numpy(np.stack(crops)), torch.tensor(np.stack(poses)),
                                    torch.tensor(np.stack(coeff), dtype=torch.float32),
                                    torch.tensor(np.stack(fields), dtype=torch.float32),
                                    torch.tensor(np.stack(delta), dtype=torch.float32)),
                      batch_size=batch_size, shuffle=shuffle)


@torch.inference_mode()
def evaluate(model, batches, device, three_views=False):
    model.eval()
    metrics = []
    for crops, poses, _, fields, baseline in batches:
        if three_views:
            poses[:, 3:] = 0
        pred = model(crops.to(device, dtype=torch.float32), poses.to(device)).cpu()
        displacement = torch.einsum("bk,bkvd->bvd", pred, fields)
        peak = displacement.norm(dim=-1).amax(dim=1).clamp(min=5)
        displacement = displacement * (5 / peak)[:, None, None]
        metrics.append(torch.stack((baseline.norm(dim=-1).mean(1),
                                    (baseline - displacement).norm(dim=-1).mean(1)), dim=1))
    return tuple(round(x, 3) for x in torch.cat(metrics).mean(0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--resume", type=Path, help="Initialize from a compatible synthetic checkpoint")
    parser.add_argument("--identities", type=int, default=112)
    parser.add_argument("--variants", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--lr", type=float, default=.001, help="AdamW learning rate")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.variants < 1 or not 1 <= args.identities < 2000:
        parser.error("epochs and variants must be positive; identities must be between 1 and 1999")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be a positive finite value")
    torch.manual_seed(31)
    torch.set_num_threads(3)
    flame, masks = get_flame(), load_masks()
    if args.manifest:
        splits = read_dataset(args.manifest, flame.faces, masks, len(flame.v_template))
    else:
        splits = {}
        for name, n, seed in (("train", args.identities, 6100), ("val", 12, 8100), ("test", 20, 9100)):
            splits[name] = make_synthetic(flame, masks, n, seed, args.variants)
            print(f"{name}: {len(splits[name])} örnek, {n} sentetik kimlik", flush=True)
    train, val, test = (loader(splits[name], 20, shuffle=name == "train") for name in ("train", "val", "test"))
    model = NoseRegressor().to(args.device)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["version"] != WEIGHT_VERSION:
            raise ValueError("Unsupported checkpoint version")
        model.load_state_dict(state["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.SmoothL1Loss(beta=.6)
    def state_dict():
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    best, validation_error = None, float("inf")
    if args.resume:
        _, validation_error = evaluate(model, val, args.device)
        best = state_dict()
        print(f"Başlangıç doğrulama: {validation_error:.3f} mm", flush=True)
    for epoch in range(args.epochs):
        model.train()
        for crops, poses, coeff, _, _ in train:
            if torch.rand(()) < .45:
                poses[:, 3:] = 0
            pred = model(crops.to(args.device, dtype=torch.float32), poses.to(args.device))
            loss = loss_fn(pred, coeff.to(args.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        _, score = evaluate(model, val, args.device)
        print(f"epoch {epoch + 1:02d}: doğrulama {score:.3f} mm", flush=True)
        if score < validation_error:
            validation_error = score
            best = state_dict()
    model.load_state_dict(best)
    report = {"source": "registered pairs" if args.manifest else "procedural FLAME renders",
              "counts": {name: len(rows) for name, rows in splits.items()},
              "parameters": sum(p.numel() for p in model.parameters()),
              "validation_mm": validation_error}
    for name, three in (("three_views", True), ("with_profiles_when_available", False)):
        before, after = evaluate(model, test, args.device, three)
        report[name] = {"baseline_mm": before, "model_mm": after}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": WEIGHT_VERSION, "state_dict": best}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
