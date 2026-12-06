"""Train the optional nose refinement model (v2 or v3) on paired photos and registered meshes."""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from backend.fit import Camera, get_flame
from backend.flame import load_masks, vertex_normals
from backend.learned_nose import (
    MAX_DISP_V3_MM, SIZE, SIZE_V3, VIEWS, VIEWS_V3, WEIGHT_VERSION, WEIGHT_VERSION_V3,
    NoseRegressor, NoseRegressorV3, crop_surface, crop_surface_v3, encode_view, encode_view_v3,
    input_views, input_views_v3, nose_anatomy_maps, nose_crop, nose_crop_v3, nose_fields, nose_fields_v3,
)
from scripts.nose_bench import rigid_align
from scripts.synth_test import face_colors


def target_coefficients(base, target, fields, nose):
    matrix = fields[:, nose].reshape(len(fields), -1).T
    displacement = (target[nose] - base[nose]).flatten() * 1000.0
    return np.linalg.lstsq(matrix, displacement, rcond=1e-4)[0].astype(np.float32)


def sample_camera(yaw, rng, pitch_center=0.0):
    pitch, roll = rng.normal([pitch_center, 0.0], [3.5, 2.5])
    R = np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("yxz", [yaw, pitch, roll], degrees=True).as_matrix()
    t = rng.normal([0.0, 0.02, 0.55], [0.007, 0.012, 0.05])
    return Camera(R, t, rng.uniform(900.0, 1280.0), 450.0, 600.0, 900, 1200)


# ---------------- v2 (WEIGHT_VERSION = 1) legacy pipeline ----------------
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
    nose = masks["nose"]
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
            records.append((crops, poses, (coeff * shrink).astype(np.float32), fields[:, nose],
                            ((target[nose] - base[nose]) * 1000.0).astype(np.float32)))
    return records


# ---------------- v3 (WEIGHT_VERSION = 2) realistic Stage-1-biased pipeline ----------------
def _render_crop_luma(target, faces, target_normals, target_albedo, actual_cam, corner, scale, rng):
    xy, z = actual_cam.project(target)
    from backend.raster import rasterize
    ids, bary, _ = rasterize((xy - corner) * scale, z, faces, SIZE_V3, SIZE_V3)
    vis = ids >= 0
    luma = np.full((SIZE_V3, SIZE_V3), rng.uniform(45.0, 200.0), dtype=np.float32)
    if vis.any():
        f_idx = faces[ids[vis]]
        w = bary[vis]
        n = (target_normals[f_idx] * w[:, :, None]).sum(axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        n_cam = n @ actual_cam.R.T
        alb = (target_albedo[f_idx] * w).sum(axis=1)
        l1 = np.array([rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.05), -1.0])
        l1 /= np.linalg.norm(l1)
        diff = np.maximum(n_cam @ l1, 0.0)
        # Half-vector specular for realistic skin highlight along nasal dorsum & tip
        h_vec = l1 + np.array([0.0, 0.0, -1.0])
        h_vec /= np.maximum(np.linalg.norm(h_vec), 1e-8)
        spec = np.maximum(n_cam @ h_vec, 0.0) ** rng.uniform(16.0, 32.0) * rng.uniform(0.05, 0.22)
        ambient = rng.uniform(0.28, 0.55)
        shade = np.clip(ambient + (1.0 - ambient) * diff + spec, 0.0, 1.35)
        luma[vis] = np.clip(alb * shade, 0.0, 255.0)
    if rng.random() < 0.35:
        luma = cv2.GaussianBlur(luma, (3, 3), rng.uniform(0.35, 0.75))
    luma += rng.normal(0.0, rng.uniform(1.2, 3.0), luma.shape).astype(np.float32)
    return np.clip(luma, 0.0, 255.0)


def _skin_luminance(gt, masks, rng):
    col = face_colors(gt, masks).astype(np.float32)
    # Vary skin tone brightness & subtle vestibule shadow under alar arches
    tone = rng.uniform(0.75, 1.15)
    col *= tone
    coords = gt * 1000.0
    tip, sub, root = coords[V_NOSE_TIP], coords[V_SUBNASALE], coords[V_NOSE_ROOT]
    axis = tip - root
    along = ((coords - root) @ axis) / max(float(axis @ axis), 1e-6)
    lat = np.abs(coords[:, 0] - tip[0])
    vestibule = (along > 0.85) & (coords[:, 1] < tip[1] - 0.5) & (coords[:, 1] >= sub[1] - 2.0) & (lat > 2.0) & (lat < 10.5) & (coords[:, 2] < tip[2] - 3.5)
    col[vestibule] *= rng.uniform(0.42, 0.62)
    return (0.299 * col[:, 0] + 0.587 * col[:, 1] + 0.114 * col[:, 2]).astype(np.float32)


def synthetic_crops_v3(base, target, faces, masks, rng):
    crops = np.zeros((len(VIEWS_V3), 9, SIZE_V3, SIZE_V3), dtype=np.float16)
    poses = np.zeros((len(VIEWS_V3), 5), dtype=np.float32)
    before_normals = vertex_normals(base, faces)
    target_normals = vertex_normals(target, faces)
    u_vert, v_vert, nose_v = nose_anatomy_maps(base, masks)
    nose_faces = nose_v[faces].all(axis=1)
    albedo_luma = _skin_luminance(target, masks, rng)

    # View dropout schedule matching real evaluation conditions (3v, 4v, 5v, optional calibrated 6v)
    mode = rng.random()
    include = [True, True, True, False, False, False]
    if mode < 0.35:
        pass  # 3-view only
    elif mode < 0.60:
        include[3 if rng.random() < 0.5 else 4] = True  # 4-view (1 profile accepted)
    elif mode < 0.94:
        include[3] = True
        include[4] = True  # 5-view
    else:
        include[3] = True
        include[4] = True
        include[5] = True  # 6-view with calibrated basal view

    view_angles = ((0.0, 0.0), (45.0, 0.0), (-45.0, 0.0), (90.0, 0.0), (-90.0, 0.0), (0.0, -38.0))
    for view, ((yaw0, pitch0), keep) in enumerate(zip(view_angles, include)):
        if not keep:
            continue
        cam = sample_camera(yaw0 + rng.normal(0.0, 4.0), rng, pitch_center=pitch0)
        corner, scale = nose_crop_v3(base, cam)
        corner += rng.normal(0.0, 1.0, 2) / scale
        surf, valid, nose_vis, u_map, v_map = crop_surface_v3(
            base, faces, before_normals, nose_faces, u_vert, v_vert, cam, corner, scale
        )
        # PnP-invariant focal/depth and pivot rotation jitter between fitted `cam` and true `actual_cam`
        c_head = base[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]].mean(axis=0)
        dR = Rotation.from_euler("yxz", rng.normal(0.0, [1.5, 1.2, 0.8]), degrees=True).as_matrix()
        f_scale = float(np.clip(rng.normal(1.0, 0.035), 0.90, 1.10))
        R_act = dR @ cam.R
        p_cam = cam.R @ c_head + cam.t
        p_act = np.array([p_cam[0], p_cam[1], p_cam[2] * f_scale]) + rng.normal(0.0, 0.00075, 3)
        t_act = p_act - R_act @ c_head
        actual_cam = Camera(R_act, t_act, cam.f * f_scale, cam.cx, cam.cy, cam.W, cam.H)
        luma = _render_crop_luma(target, faces, target_normals, albedo_luma, actual_cam, corner, scale, rng)
        crops[view] = encode_view_v3(luma, surf, valid, nose_vis, u_map, v_map).astype(np.float16)
        poses[view] = [*cam.R[2], float(cam.R[1, 2]), 1.0]
    return crops, poses


def _flatten_ridge(verts, masks, strength=1.0):
    coords = verts * 1000.0
    root, tip = coords[[V_NOSE_ROOT, V_NOSE_TIP]]
    axis = tip - root
    L = max(float(axis @ axis), 1e-6)
    along = ((coords - root) @ axis) / L
    lat = np.abs(coords[:, 0] - (root[0] + np.clip(along, 0.0, 1.0) * axis[0]))
    a = axis / math.sqrt(L)
    nd = np.array([0.0, -a[2], a[1]])
    nd *= np.sign(nd[2]) / max(float(np.linalg.norm(nd)), 1e-6)
    h = (coords - root) @ nd
    ss = lambda e0, e1, x: (t := np.clip((x - e0) / (e1 - e0), 0.0, 1.0)) * t * (3.0 - 2.0 * t)
    d_nose = np.linalg.norm(coords - coords[masks["nose"]].mean(0), axis=1) * 0.0 + 1.0
    w = np.zeros(len(verts), dtype=np.float32)
    w[masks["nose"]] = 1.0
    w *= ss(0.06, 0.20, along) * ss(0.95, 0.78, along) * ss(12.0, 4.5, lat) * strength
    out = verts.copy()
    out -= (np.maximum(h, 0.0) * w / 1000.0)[:, None] * nd
    return out


def make_synthetic_v3(flame, masks, n, first_identity, variants):
    rng = np.random.default_rng(first_identity)
    records = []
    nose = masks["nose"]
    face = masks["face"]
    scales_target = np.array([3.2, 3.2, 3.2, 3.0, 4.0, 4.2, 3.8, 1.8, 2.5, 2.8, 2.8, 2.4, 2.4, 2.2, 2.2])
    scales_bias = np.array([2.2, 2.4, 2.2, 2.0, 2.6, 2.8, 2.5, 1.2, 1.8, 2.2, 2.2, 1.8, 1.8, 1.5, 1.5])
    anchor_static = None
    for identity in range(first_identity, first_identity + n):
        shape = np.random.default_rng(identity).normal(0.0, 0.85, 60)
        with torch.no_grad():
            gt_face = flame(torch.tensor(shape, dtype=torch.float32, device=flame.device)).cpu().numpy()
        f_gt = nose_fields_v3(gt_face, masks)
        if anchor_static is None:
            anchor_static = face[~np.any(f_gt[:, face], axis=(0, 2))]

        for v_idx in range(variants):
            target = gt_face.copy()
            # Balance flat bridges, structured dorsal humps, long/short, asymmetric alae, droopy/upturned tips
            if v_idx % 4 == 0:
                target = _flatten_ridge(target, masks, strength=rng.uniform(0.8, 1.0))
                coeff_t = rng.uniform(-1.0, 1.0, len(f_gt)) * scales_target
                coeff_t[:4] *= 0.15  # keep ridge flat
            else:
                coeff_t = rng.uniform(-1.0, 1.0, len(f_gt)) * scales_target
            d_t = np.einsum("k,kvd->vd", coeff_t, f_gt)
            d_t *= min(1.0, 5.6 / max(float(np.linalg.norm(d_t, axis=1).max()), 1e-6))
            target = target + (0.001 * d_t).astype(gt_face.dtype)

            # Simulate Stage-1 base mesh with template-shrinkage + false dorsal hump bias + minor shape residual
            s_noise = shape + rng.normal(0.0, 0.22, 60)
            with torch.no_grad():
                base_raw = flame(torch.tensor(s_noise, dtype=torch.float32, device=flame.device)).cpu().numpy()
            base_face = rigid_align(base_raw, gt_face, anchor_static).astype(np.float32)
            # Pull partially toward target plus independent Stage-1 bias (e.g. false hump on flat target)
            pull = rng.uniform(0.15, 0.55)
            base_nose_pull = base_face.copy()
            base_nose_pull[nose] = (1.0 - pull) * base_face[nose] + pull * target[nose]
            f_b = nose_fields_v3(base_nose_pull, masks)
            coeff_b = rng.uniform(-1.0, 1.0, len(f_b)) * scales_bias
            if rng.random() < 0.35:
                coeff_b[1:4] += rng.uniform(0.4, 1.4, 3)  # Stage-1 positive dorsal hump bias
            d_b = np.einsum("k,kvd->vd", coeff_b, f_b)
            d_b *= min(1.0, 4.2 / max(float(np.linalg.norm(d_b, axis=1).max()), 1e-6))
            base = base_nose_pull + (0.001 * d_b).astype(np.float32)

            f_eval = nose_fields_v3(base, masks)
            coeff_gt = target_coefficients(base, target, f_eval, nose)
            crops, poses = synthetic_crops_v3(base, target, flame.faces, masks, rng)
            records.append((crops, poses, coeff_gt, f_eval[:, nose],
                            ((target[nose] - base[nose]) * 1000.0).astype(np.float32)))
    return records


def read_dataset(manifest, faces, masks, vertex_count, arch="v2"):
    """Read human or synthetic pairs already registered to the same FLAME vertices."""
    root = manifest.parent
    splits, subjects = {"train": [], "val": [], "test": []}, {}
    views_tuple = VIEWS_V3 if arch == "v3" else VIEWS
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
            if slot not in views_tuple:
                continue
            image = Image.open(root / view["image"]).convert("RGB")
            c = view["camera"]
            cams[slot] = Camera(np.asarray(c["R"]), np.asarray(c["t"]), c["f"], c["cx"], c["cy"], c["W"], c["H"])
            if image.size != (c["W"], c["H"]):
                raise ValueError(f"{subject}/{slot}: photo resolution differs from the calibration")
            images[slot] = np.asarray(image)
        if any(slot not in images for slot in views_tuple[:3]):
            raise ValueError(f"{subject}: front and both oblique views are required")
        if arch == "v3":
            crops, poses = input_views_v3(base, faces, masks, images, cams)
            fields = nose_fields_v3(base, masks)
        else:
            crops, poses = input_views(base, faces, images, cams)
            fields = nose_fields(base, masks)
        nose = masks["nose"]
        coeff = target_coefficients(base, target, fields, nose)
        splits[split].append((crops.astype(np.float16), poses, coeff, fields[:, nose],
                              ((target[nose] - base[nose]) * 1000.0).astype(np.float32)))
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


def _v3_loss_groups(template, masks):
    nose = masks["nose"]
    nose_idx = {int(v): i for i, v in enumerate(nose)}
    coords = template * 1000.0
    rt, tp = coords[[V_NOSE_ROOT, V_NOSE_TIP]]
    ax = tp - rt
    L = max(float(ax @ ax), 1e-6)
    u = ((coords[nose] - rt) @ ax) / L
    lat = coords[nose, 0] - (rt[0] + np.clip(u, 0.0, 1.0) * ax[0])
    mid_sel = np.flatnonzero((np.abs(lat) < 4.5) & (u >= 0.14) & (u <= 0.80))
    mid_sorted = mid_sel[np.argsort(u[mid_sel])]
    landmarks = [nose_idx[v] for v in (V_NOSE_TIP, V_SUBNASALE, V_NOSE_ROOT) if v in nose_idx]
    ala_l = np.flatnonzero((u >= 0.72) & (u <= 1.04) & (lat > 7.5))
    ala_r = np.flatnonzero((u >= 0.72) & (u <= 1.04) & (lat < -7.5))
    return mid_sorted, np.asarray(landmarks), ala_l, ala_r


@torch.inference_mode()
def evaluate(model, batches, device, three_views=False, clamp_mm=5.0):
    model.eval()
    metrics = []
    for crops, poses, _, fields, baseline in batches:
        poses = poses.clone()
        if three_views:
            poses[:, 3:] = 0
        pred = model(crops.to(device, dtype=torch.float32), poses.to(device)).cpu()
        displacement = torch.einsum("bk,bkvd->bvd", pred, fields)
        peak = displacement.norm(dim=-1).amax(dim=1).clamp(min=clamp_mm)
        displacement = displacement * (clamp_mm / peak)[:, None, None]
        metrics.append(torch.stack((baseline.norm(dim=-1).mean(1),
                                    (baseline - displacement).norm(dim=-1).mean(1)), dim=1))
    return tuple(round(x, 3) for x in torch.cat(metrics).mean(0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--mix-manifest", type=Path, help="Optional paired manifest to mix with synthetic v3 training")
    parser.add_argument("--resume", type=Path, help="Initialize from a compatible checkpoint")
    parser.add_argument("--arch", choices=("v2", "v3"), default="v2")
    parser.add_argument("--identities", type=int, default=112)
    parser.add_argument("--variants", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=0, help="Save periodic block checkpoints every N epochs")
    parser.add_argument("--lr", type=float, default=.001, help="AdamW learning rate")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.variants < 1 or not 1 <= args.identities < 3000:
        parser.error("epochs and variants must be positive; identities must be between 1 and 2999")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be a positive finite value")
    torch.manual_seed(31)
    torch.set_num_threads(3)

    arch = args.arch
    version = WEIGHT_VERSION_V3 if arch == "v3" else WEIGHT_VERSION
    clamp_mm = MAX_DISP_V3_MM if arch == "v3" else 5.0

    flame, masks = get_flame(), load_masks()
    if args.manifest:
        splits = read_dataset(args.manifest, flame.faces, masks, len(flame.v_template), arch=arch)
    else:
        mk = make_synthetic_v3 if arch == "v3" else make_synthetic
        splits = {}
        for name, n, seed in (("train", args.identities, 6100), ("val", 24 if arch == "v3" else 12, 8100),
                              ("test", 32 if arch == "v3" else 20, 9100)):
            splits[name] = mk(flame, masks, n, seed, args.variants)
            print(f"{name}: {len(splits[name])} örnek, {n} sentetik kimlik", flush=True)
        if args.mix_manifest:
            extra = read_dataset(args.mix_manifest, flame.faces, masks, len(flame.v_template), arch=arch)
            splits["train"].extend(extra["train"] * 3)
            print(f"mix-manifest eklendi: +{len(extra['train']) * 3} üretim çifti örneği", flush=True)

    train, val, test = (loader(splits[name], args.batch_size, shuffle=name == "train")
                        for name in ("train", "val", "test"))
    model = (NoseRegressorV3() if arch == "v3" else NoseRegressor()).to(args.device)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["version"] != version:
            raise ValueError(f"Unsupported checkpoint version {state['version']} for arch {arch}")
        model.load_state_dict(state["state_dict"])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4 if arch == "v3" else 0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1) if arch == "v3" else None
    loss_fn = torch.nn.SmoothL1Loss(beta=.6)

    if arch == "v3":
        mid_idx, lmk_idx, ala_l, ala_r = _v3_loss_groups(flame.v_template.cpu().numpy(), masks)
        mid_t = torch.tensor(mid_idx, device=args.device)
        lmk_t = torch.tensor(lmk_idx, device=args.device)
        ala_l_t = torch.tensor(ala_l, device=args.device)
        ala_r_t = torch.tensor(ala_r, device=args.device)

    def state_dict():
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    best, validation_error = None, float("inf")
    if args.resume or arch == "v3":
        _, validation_error = evaluate(model, val, args.device, clamp_mm=clamp_mm)
        best = state_dict()
        print(f"Başlangıç doğrulama: {validation_error:.3f} mm", flush=True)

    for epoch in range(args.epochs):
        model.train()
        for crops, poses, coeff, fields_b, delta_b in train:
            poses = poses.clone()
            if torch.rand(()) < .45:
                poses[:, 3:] = 0
            pred = model(crops.to(args.device, dtype=torch.float32), poses.to(args.device))
            if arch == "v2":
                loss = loss_fn(pred, coeff.to(args.device))
            else:
                c_dev = coeff.to(args.device)
                f_dev = fields_b.to(args.device)
                d_dev = delta_b.to(args.device)
                disp = torch.einsum("bk,bkvd->bvd", pred, f_dev)
                err = disp - d_dev
                l_vert = torch.nn.functional.smooth_l1_loss(disp, d_dev, beta=0.45)
                l_coeff = torch.nn.functional.smooth_l1_loss(pred, c_dev, beta=0.6)
                mid_err = err[:, mid_t]
                l_ridge = mid_err.abs().mean() + (mid_err[:, 1:] - mid_err[:, :-1]).abs().mean()
                l_tip = err[:, lmk_t].abs().mean()
                l_width = (disp[:, ala_l_t, 0].mean(1) - disp[:, ala_r_t, 0].mean(1)
                           - (d_dev[:, ala_l_t, 0].mean(1) - d_dev[:, ala_r_t, 0].mean(1))).abs().mean()
                l_asym = (disp[:, ala_l_t, 0].mean(1) + disp[:, ala_r_t, 0].mean(1)
                          - (d_dev[:, ala_l_t, 0].mean(1) + d_dev[:, ala_r_t, 0].mean(1))).abs().mean()
                l_ala = err[:, ala_l_t].abs().mean() + err[:, ala_r_t].abs().mean()
                loss = l_vert + 0.35 * l_coeff + 0.75 * l_ridge + 0.60 * l_tip + 0.35 * (l_ala + l_width + l_asym)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if sched is not None:
            sched.step()
        _, score = evaluate(model, val, args.device, clamp_mm=clamp_mm)
        print(f"epoch {epoch + 1:02d}: doğrulama {score:.3f} mm", flush=True)
        if score < validation_error:
            validation_error = score
            best = state_dict()
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            block_path = args.out.with_name(f"{args.out.stem}-ep{epoch + 1:03d}.pt")
            torch.save({"version": version, "arch": arch, "state_dict": best}, block_path)

    model.load_state_dict(best)
    report = {"arch": arch,
              "version": version,
              "source": "registered pairs" if args.manifest else "procedural FLAME renders",
              "counts": {name: len(rows) for name, rows in splits.items()},
              "parameters": sum(p.numel() for p in model.parameters()),
              "validation_mm": validation_error}
    for name, three in (("three_views", True), ("with_profiles_when_available", False)):
        before, after = evaluate(model, test, args.device, three, clamp_mm=clamp_mm)
        report[name] = {"baseline_mm": before, "model_mm": after}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": version, "arch": arch, "state_dict": best}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
