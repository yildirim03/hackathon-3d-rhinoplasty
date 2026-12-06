"""Choose a local correction using evidence in the input photographs."""
import numpy as np

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .learned_nose import SIZE, nose_crop
from .raster import rasterize

SCORE_SIZE = 128
FRACTIONS = (.25, .5, .75, 1.)
MIN_GAIN_MM = .04
MAX_VIEW_REGRESSION_MM = .20
MAX_PROFILE_REGRESSION_MM = .15
MAX_PROFILE_TIP_REGRESSION_MM = .08
FRONT_POINTS = (2, 4, 98, 327, 129, 358)


def _leading_edge(verts, faces, cam, corner, scale, side):
    xy, z = cam.project(verts)
    ids, _, _ = rasterize((xy - corner) * scale, z, faces, SCORE_SIZE, SCORE_SIZE)
    mask = ids >= 0
    columns = np.arange(SCORE_SIZE)
    lead = np.where(mask, side * columns, -np.inf).max(axis=1) * side
    return lead, ids


def _outline_evidence(base, faces, nose_faces, cam, target, profile):
    side = np.sign(cam.R[0, 2])
    if target is None or len(target) < 20 or abs(cam.R[0, 2]) < .40:
        return None
    corner, scale = nose_crop(base, cam)
    scale *= SCORE_SIZE / SIZE
    model, ids = _leading_edge(base, faces, cam, corner, scale, side)
    (root, tip, sub), depth = cam.project(base[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]])
    if np.any(depth <= 0):
        return None
    lower, upper = sorted((root[1] + .17 * (tip[1] - root[1]), sub[1]))
    y_min, y_max = (np.array([lower, upper]) - corner[1]) * scale
    projected = (target - corner) * scale
    same_scale_mm = 1000 * depth[1] / (cam.f * scale)
    rows, x_target = [], []
    for row in range(max(0, int(np.ceil(y_min))), min(SCORE_SIZE, int(np.floor(y_max)) + 1)):
        if not np.isfinite(model[row]) or not nose_faces[ids[row, int(model[row])]]:
            continue
        band = projected[np.abs(projected[:, 1] - row - .5) < 1.]
        if not len(band):
            continue
        x = side * np.max(side * band[:, 0]) - .5
        if abs(model[row] - x) * same_scale_mm <= 8.0:
            rows.append(row)
            x_target.append(x)
    if len(rows) < 7:
        return None
    rows = np.asarray(rows)
    tip_y = (tip[1] - corner[1]) * scale
    tip_rows = np.abs(rows + .5 - tip_y) * same_scale_mm <= 5. if profile else np.zeros(len(rows), dtype=bool)
    return cam, corner, scale, side, rows, np.asarray(x_target), same_scale_mm, tip_rows


def _outline_error(verts, faces, evidence):
    cam, corner, scale, side, rows, target, mm_per_pixel, tip_rows = evidence
    model, _ = _leading_edge(verts, faces, cam, corner, scale, side)
    residual = np.minimum(np.abs(model[rows] - target) * mm_per_pixel, 8.)
    whole = .8 * residual.mean() + .2 * np.quantile(residual, .9)
    tip = residual[tip_rows].mean() if tip_rows.sum() >= 4 else 0.
    return whole, tip


def _front_error(verts, triangles, bary, target, cam):
    anchors = (verts[triangles] * bary[..., None]).sum(axis=1)
    projected, depth = cam.project(anchors)
    return float((np.linalg.norm(projected - target, axis=1) * 1000 * depth / cam.f).mean())


def _triangle_normals(mesh, faces):
    triangles = mesh[faces]
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def select_nose_correction(base, proposal, flame, masks, views, cameras, outlines, profile_error):
    """Keep a fraction only when it improves visible edges and respects the other views."""
    if not np.isfinite(proposal).all():
        return base, {"applied": False, "fraction": 0., "reason": "invalid_prediction"}
    faces = flame.faces
    nose = np.isin(faces, masks["nose"]).any(axis=1)
    evidence = []
    for name, target in outlines.items():
        if name not in cameras:
            continue
        item = _outline_evidence(base, faces, nose, cameras[name], target, name.endswith("90"))
        if item is not None:
            evidence.append(item)
    if not evidence:
        return base, {"applied": False, "fraction": 0., "reason": "insufficient_outline"}
    base_errors, base_tips = np.array([_outline_error(base, faces, item) for item in evidence]).T
    base_profiles = profile_error(base)

    front = next((view for view in views if view["name"] == "front"), None)
    front_cam = cameras.get("front")
    if front is not None and front_cam is not None:
        matches = np.isin(flame.mp_indices, FRONT_POINTS)
        triangles = flame.lmk_faces.cpu().numpy()[matches]
        bary = flame.lmk_bary.cpu().numpy()[matches]
        target = front["lmk"][flame.mp_indices[matches], :2]
        front_args = (triangles, bary, target, front_cam)
        base_front = _front_error(base, *front_args)
    else:
        front_args, base_front = None, 0.

    best, best_errors, chosen = base, base_errors, 0.
    direction = proposal - base
    moving = (np.abs(direction).max(axis=1) > 1e-8)[faces].any(axis=1)
    changed_faces = faces[moving]
    normals = _triangle_normals(base, changed_faces)
    stable = np.linalg.norm(normals, axis=1) > 1e-7
    changed_faces, normals = changed_faces[stable], normals[stable]
    for fraction in FRACTIONS:
        candidate = base + fraction * direction
        candidate_normals = _triangle_normals(candidate, changed_faces)
        if np.any((candidate_normals * normals).sum(axis=1) <= 0):
            continue
        errors, tips = np.array([_outline_error(candidate, faces, item) for item in evidence]).T
        if np.any(tips > base_tips + MAX_PROFILE_TIP_REGRESSION_MM):
            continue
        if errors.mean() > best_errors.mean() - MIN_GAIN_MM or np.any(errors > base_errors + MAX_VIEW_REGRESSION_MM):
            continue
        if front_args and _front_error(candidate, *front_args) > base_front + .45:
            continue
        profiles = profile_error(candidate)
        if any(profiles.get(name, np.inf) > prior + MAX_PROFILE_REGRESSION_MM
               for name, prior in base_profiles.items()):
            continue
        best, best_errors, chosen = candidate, errors, fraction

    return best, {
        "applied": chosen > 0,
        "fraction": chosen,
        "evidence_views": len(evidence),
        "before_mm": round(float(base_errors.mean()), 3),
        "after_mm": round(float(best_errors.mean()), 3),
        "reason": "improved_visible_outline" if chosen else "insufficient_gain",
    }
