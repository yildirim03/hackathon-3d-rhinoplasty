"""Choose a local correction using evidence in the input photographs."""
import numpy as np

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .learned_nose import SIZE, nose_crop
from .raster import rasterize

SCORE_SIZE = 128
FRACTIONS = (.25, .5, .75, 1.)
MIN_GAIN_MM = .025
MIN_OUTLINE_ROWS = 5
MAX_VIEW_REGRESSION_MM = .20
MAX_PROFILE_REGRESSION_MM = .12
MAX_PROFILE_TIP_REGRESSION_MM = .08
MAX_FRONT_REGRESSION_MM = 1.35
FRONT_POINTS = (2, 4, 98, 327, 129, 358)


def _ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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
    lower, upper = sorted((root[1] + .15 * (tip[1] - root[1]), sub[1]))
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
    if len(rows) < MIN_OUTLINE_ROWS:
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


def _split_sagittal_coronal(base, direction):
    """Separate midline sagittal adjustments from bilateral alar/groove/rim adjustments."""
    coords = base * 1000.0
    root, tip = coords[[V_NOSE_ROOT, V_NOSE_TIP]]
    axis = tip - root
    L = max(float(axis @ axis), 1e-6)
    along = ((coords - root) @ axis) / L
    mid_x = root[0] + np.clip(along, 0.0, 1.0) * axis[0]
    ax_loc = np.abs(coords[:, 0] - mid_x)
    cor_w = _ss(4.0, 8.5, ax_loc) * _ss(0.50, 0.72, along)
    d_cor = direction * cor_w[:, None]
    return direction - d_cor, d_cor


def select_nose_correction(base, proposal, flame, masks, views, cameras, outlines, profile_error,
                           allow_coronal_prior=False):
    """Keep sagittal & coronal fractions when they respect geometry, profiles, and visible edges."""
    if not np.isfinite(proposal).all():
        return base, {"applied": False, "fraction": 0., "reason": "invalid_prediction"}
    faces = flame.faces
    nose = np.isin(faces, masks["nose"]).any(axis=1)
    evidence = []
    for name, target in outlines.items():
        if name not in cameras:
            continue
        item = _outline_evidence(base, faces, nose, cameras[name], target, name.split("_")[0].endswith("90"))  # right90_v, left90_2 de profil
        if item is not None:
            evidence.append(item)
    if not evidence and not allow_coronal_prior:
        return base, {"applied": False, "fraction": 0., "reason": "insufficient_outline"}

    base_errors, base_tips = (np.array([_outline_error(base, faces, item) for item in evidence]).T
                              if evidence else (np.zeros(0), np.zeros(0)))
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

    direction = proposal - base
    moving = (np.abs(direction).max(axis=1) > 1e-8)[faces].any(axis=1)
    changed_faces = faces[moving]
    normals = _triangle_normals(base, changed_faces)
    stable = np.linalg.norm(normals, axis=1) > 1e-7
    changed_faces, normals = changed_faces[stable], normals[stable]

    def valid_candidate(candidate, max_view_reg=MAX_VIEW_REGRESSION_MM,
                        max_prof_reg=MAX_PROFILE_REGRESSION_MM,
                        max_tip_reg=MAX_PROFILE_TIP_REGRESSION_MM,
                        max_front_reg=MAX_FRONT_REGRESSION_MM):
        if len(changed_faces):
            cand_n = _triangle_normals(candidate, changed_faces)
            if np.any((cand_n * normals).sum(axis=1) <= 0):
                return None
        if evidence:
            errors, tips = np.array([_outline_error(candidate, faces, item) for item in evidence]).T
            if np.any(tips > base_tips + max_tip_reg) or np.any(errors > base_errors + max_view_reg):
                return None
        else:
            errors = np.zeros(0)
        if front_args and _front_error(candidate, *front_args) > base_front + max_front_reg:
            return None
        profiles = profile_error(candidate)
        if any(profiles.get(name, np.inf) > prior + max_prof_reg
               for name, prior in base_profiles.items()):
            return None
        return errors

    d_sag, d_cor = _split_sagittal_coronal(base, direction)

    # Stage 1: select sagittal fraction strictly by visible outline gain without regressing profiles or front landmarks.
    sag_mesh, best_errors, f_sag = base, base_errors, 0.0
    if evidence:
        v_reg = 0.35 if allow_coronal_prior else MAX_VIEW_REGRESSION_MM
        p_reg = 0.25 if allow_coronal_prior else MAX_PROFILE_REGRESSION_MM
        t_reg = 0.25 if allow_coronal_prior else MAX_PROFILE_TIP_REGRESSION_MM
        f_reg = 1.80 if allow_coronal_prior else MAX_FRONT_REGRESSION_MM
        for fraction in FRACTIONS:
            cand = base + fraction * d_sag
            errors = valid_candidate(cand, max_view_reg=v_reg, max_prof_reg=p_reg,
                                     max_tip_reg=t_reg, max_front_reg=f_reg)
            thresh = float(base_errors.mean()) - 0.015 if f_sag == 0.0 else float(best_errors.mean()) - 0.005
            if errors is not None and float(errors.mean()) <= thresh:
                sag_mesh, best_errors, f_sag = cand, errors, fraction

    # Stage 2: independently test bilateral coronal/alar refinement (width, asymmetry, groove, rim)
    # on top of sag_mesh without regressing accepted 90° profiles, visible outlines, or front nose points.
    best, f_cor = sag_mesh, 0.0
    if np.linalg.norm(d_cor, axis=1).max() * 1000.0 >= 0.35:
        if evidence:
            cur_m = float(best_errors.mean())
            limit = cur_m - 0.015 if not allow_coronal_prior else cur_m + 0.005
            for fraction in FRACTIONS:
                cand = sag_mesh + fraction * d_cor
                errors = valid_candidate(cand, max_view_reg=0.20, max_prof_reg=0.18,
                                         max_tip_reg=0.15, max_front_reg=1.20)
                if errors is not None and float(errors.mean()) <= limit:
                    best, best_errors, f_cor = cand, errors, fraction
                    limit = min(limit, float(errors.mean()))
        elif allow_coronal_prior and front_args is not None:
            for fraction in (0.5, 0.25):
                cand = sag_mesh + fraction * d_cor
                errors = valid_candidate(cand, max_prof_reg=0.12, max_tip_reg=0.08, max_front_reg=0.35)
                if errors is not None:
                    best, best_errors, f_cor = cand, errors, fraction
                    break

    chosen = max(f_sag, f_cor)
    if chosen == 0.0:
        reason = "insufficient_gain"
    elif f_sag > 0.0 and f_cor > 0.0:
        reason = "improved_visible_outline_and_alar"
    elif f_cor > 0.0:
        reason = "safe_coronal_refinement"
    else:
        reason = "improved_visible_outline"

    return best, {
        "applied": chosen > 0,
        "fraction": chosen,
        "sagittal_fraction": f_sag,
        "alar_fraction": f_cor,
        "evidence_views": len(evidence),
        "before_mm": round(float(base_errors.mean()), 3) if len(base_errors) else 0.0,
        "after_mm": round(float(best_errors.mean()), 3) if len(best_errors) else 0.0,
        "reason": reason,
    }
