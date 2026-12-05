"""Fit a smooth local displacement to corresponding nose landmarks across views."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import load_masks
from .raster import rasterize


def _edge_rows(verts, flame, cam, target, field):
    """Use the visible leading edge where the cheek cannot explain the outline."""

    if target is None or not len(target):
        return [], []
    ref = verts[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]]
    ref_px, _ = cam.project(ref)
    direction = np.sign(cam.R[0, 2])
    if abs(cam.R[0, 2]) < .38:
        return [], []
    xy, depth = cam.project(verts)
    scale = 640 / max(cam.W, cam.H)
    shape = (round(cam.H * scale), round(cam.W * scale))
    faces = flame.faces
    local = field[faces].max(axis=(1, 2)) > .12
    ids = np.flatnonzero(local)
    fid, bary, _ = rasterize(xy * scale, depth, faces[ids], *shape)
    cheek, _, _ = rasterize(xy * scale, depth, faces[~local], *shape)
    design, residuals = [], []
    for row in range(max(0, int(ref_px[0, 1]*scale)), min(shape[0], int(ref_px[2, 1]*scale)+1), 2):
        xs = np.flatnonzero(fid[row] >= 0)
        adjacent = np.flatnonzero(cheek[row] >= 0)
        if not len(xs) or not len(adjacent):
            continue
        x = xs[-1] if direction > 0 else xs[0]
        band = target[np.abs(target[:, 1]*scale-row-.5) < 1.]
        if not len(band):
            continue
        observed = direction * np.max(direction * band[:, 0])
        gap = direction * (observed * scale - (adjacent[-1] if direction > 0 else adjacent[0]))
        if gap < 2 or abs(observed * scale - x) > 12:
            continue
        tri, b = faces[ids[fid[row, x]]], bary[row, x]
        P = (verts[tri] * b[:, None]).sum(0)
        uv, z = cam.project(P[None])
        jac = cam.R[0] - (uv[0, 0]-cam.cx)/cam.f * cam.R[2]
        coeff = b @ field[tri]
        design.append((coeff[:, None]*jac).ravel())
        residuals.append((observed-uv[0, 0])*1000*z[0]/cam.f)
    return design, residuals


def refine_nose(verts, flame, cams, views, landmark_ids, outlines, oblique_drop=(), oblique_yaw=20.0):
    # Keep cameras fixed so that local evidence changes the nose rather than head pose.
    if len(cams) < 3:
        return verts
    directions = np.array([cam.R[2] for cam in cams])
    if np.min(directions @ directions.T) > np.cos(np.radians(35)):
        return verts

    selected = np.isin(flame.mp_indices, list(landmark_ids))
    ids = flame.mp_indices[selected]
    faces = flame.lmk_faces.cpu().numpy()[selected]
    bary = flame.lmk_bary.cpu().numpy()[selected]
    anchors = (verts[faces] * bary[..., None]).sum(axis=1)
    masks = load_masks()
    nose = masks["nose"]
    field = np.zeros((len(verts), len(ids)))
    # Smoothly anchor the border to the cheeks and upper lip.
    distance = cKDTree(verts[nose]).query(verts)[0]
    support = np.flatnonzero(distance < .008)
    protected = np.r_[masks["lips"], masks["eye_region"]]
    clearance = cKDTree(verts[protected]).query(verts[support])[0]
    t = np.minimum(1 - distance[support] / .008, np.minimum(1., clearance / .008))
    field[support] = np.exp(-.5 * (cdist(verts[support], anchors) / .009)**2) * (t*t*(3-2*t))[:, None]
    # Fade displacement into the fixed nasal root to avoid a step at the brow.
    axis = verts[V_NOSE_TIP] - verts[V_NOSE_ROOT]
    along = ((verts - verts[V_NOSE_ROOT]) @ axis) / (axis @ axis)
    blend = np.clip(along / .65, 0, 1)
    field *= (blend**2 * (3 - 2*blend))[:, None]
    weights = (field[faces] * bary[..., None]).sum(axis=1)
    design, residuals = [], []
    for cam, view in zip(cams, views):
        px, z = cam.project(anchors)
        if np.any(z <= 0):
            return verts
        # Jacobian of perspective projection, normalized to model millimetres.
        normalized = (px - [cam.cx, cam.cy]) / cam.f
        jac = cam.R[:2] - normalized[..., None] * cam.R[2]
        # çapraz görünümde MediaPipe burun ucu/kanadı şablona döner: o satırlar sıfırlanır
        keep = np.ones(len(ids))
        if abs(view.get("info", {}).get("yaw", 0)) > oblique_yaw:
            keep = (~np.isin(ids, list(oblique_drop))).astype(float)
        design.append((weights[:, None, :, None] * jac[:, :, None, :]).reshape(len(ids), 2, -1) * keep[:, None, None])
        residuals.append((view["lmk"][ids, :2] - px) * (1000 * z / cam.f)[:, None] * keep[:, None])
    A = np.concatenate(design)
    b = np.concatenate(residuals)
    if not np.isfinite(b).all():
        return verts
    coeff = np.zeros(A.shape[-1])
    edges, offsets = [], []
    for cam, target in zip(cams, outlines):
        rows, values = _edge_rows(verts, flame, cam, target, field)
        edges.extend(rows)
        offsets.extend(values)
    E = np.asarray(edges).reshape(-1, len(coeff))
    d = np.asarray(offsets)
    for _ in range(4):
        errors = np.linalg.norm(A @ coeff - b, axis=1)
        w = np.sqrt(np.minimum(1, 1.5 / np.maximum(errors, 1e-8)))
        Aw = (A * w[:, None, None]).reshape(-1, len(coeff))
        bw = (b * w[:, None]).ravel()
        if len(E):
            ew = np.sqrt(.5 * np.minimum(1, 1.5 / np.maximum(abs(E @ coeff - d), 1e-8)))
            Aw = np.vstack((Aw, E * ew[:, None]))
            bw = np.r_[bw, d * ew]
        coeff = np.linalg.solve(Aw.T @ Aw + .24 * np.eye(len(coeff)), Aw.T @ bw)
    displacement = field @ coeff.reshape(-1, 3)
    displacement *= min(1., 6. / max(np.linalg.norm(displacement, axis=1).max(), 1e-8))
    candidate = verts + (.001 * displacement).astype(verts.dtype)
    moved = (candidate[faces] * bary[..., None]).sum(axis=1)
    for cam, view in zip(cams, views):
        sel = np.ones(len(ids), bool)
        if abs(view.get("info", {}).get("yaw", 0)) > oblique_yaw:
            sel = ~np.isin(ids, list(oblique_drop))
        target = view["lmk"][ids[sel], :2]
        before = np.linalg.norm(cam.project(anchors[sel])[0] - target, axis=1)
        after = np.linalg.norm(cam.project(moved[sel])[0] - target, axis=1)
        if after.mean() > before.mean() + .15:
            return verts
    return candidate
