"""Kamera ve burun sabitken yüz konturu ve arka kafa hacmini düzelt."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .raster import model_silhouette


def _ramp(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _fields(template, masks):
    x, y, z = template.T
    face = template[masks["face"]]
    chin = face[:, 1].min()
    ears = template[np.r_[masks["left_ear"], masks["right_ear"]]]
    ear_z = np.median(ears[:, 2])
    protected = np.concatenate([masks[k] for k in ("nose", "lips", "eye_region",
                                                   "left_ear", "right_ear",
                                                   "left_eyeball", "right_eyeball")])
    dist = cKDTree(template[protected]).query(template)[0]
    # Bölge sınırlarında hız da sıfıra iner. Ölçüler FLAME metresidir.
    lower_face = (_ramp(dist / .018) * _ramp((z - ear_z + .015) / .040)
                  * _ramp((y - chin + .030) / .025) * _ramp((chin + .115 - y) / .045))
    fields = np.zeros((len(x), 3, 3), dtype=template.dtype)
    fields[:, 0, 0] = np.sign(x) * _ramp((abs(x) - .023) / .032) * lower_face
    fields[:, 1, 1] = -lower_face * _ramp((chin + .047 - y) / .035)

    back_z = np.percentile(template[masks["scalp"], 2], 2)
    fields[:, 2, 2] = (-_ramp((ear_z - z) / max(.025, ear_z - back_z))
                        * _ramp((y - chin + .006) / .045) * _ramp(dist / .018))
    return fields


def rear_skin_outline(seg, foreground):
    """Saç, giysi ve kadraj kenarı arka kafa derinliğine gözlem sağlamaz."""
    from .landmarks import SEG_FACE, SEG_BODY

    skin = np.isin(seg, (SEG_FACE, SEG_BODY))
    outer = cv2.dilate(((seg == 0) & ~foreground).astype(np.uint8), np.ones((5, 5), np.uint8))
    edge = skin & foreground & outer.astype(bool)
    edge[:3] = edge[-3:] = False
    edge[:, :3] = edge[:, -3:] = False
    y, x = np.nonzero(edge)
    return np.column_stack((x, y)) + .5


def _observations(verts, faces, fields, cam, target):
    if target is None or len(target) < 12:
        return None
    allowed = np.abs(fields).max(axis=(1, 2))[faces].max(axis=1) > .15
    fi, bary, _ = model_silhouette(verts, faces, cam, allowed, allowed, raster_side=512)
    if len(fi) < 12:
        return None
    tri = faces[fi]
    points = np.einsum("nk,nkd->nd", bary, verts[tri])
    px, depth = cam.project(points)
    ds, idx = cKDTree(target).query(px)
    keep = ds * depth / cam.f < .012
    if keep.sum() < 12 or np.ptp(px[keep, 1]) * np.median(depth[keep]) / cam.f < .020:
        return None
    delta = np.einsum("nk,nkmd->nmd", bary, fields[tri])
    # Bir mm hareketin görüntüdeki karşılığı; ölçek farklarını metreye geri çevir.
    cols = []
    for direction in delta.transpose(1, 0, 2):
        shifted, _ = cam.project(points + .001 * direction)
        cols.append((shifted - px) * (depth / cam.f)[:, None])
    design = np.stack(cols, axis=-1)
    residual = (target[idx] - px) * (depth / cam.f)[:, None]
    return design[keep], residual[keep]


def _solve(observations, count, limit):
    """Her kamera eşit ağırlıklı; aykırı sınır piksellerinin etkisini sınırla."""
    rows, rhs = [], []
    for design, residual in observations:
        w = np.sqrt(np.minimum(1, .003 / np.maximum(np.linalg.norm(residual, axis=1), 1e-9))
                    / len(residual))
        rows.append((design * w[:, None, None]).reshape(-1, count))
        rhs.append((residual * w[:, None]).ravel())
    A, b = np.vstack(rows), np.concatenate(rhs)
    step = np.linalg.solve(A.T @ A + np.eye(count) * len(rows) * 1e-7, A.T @ b)
    step = np.clip(step, -limit, limit)
    # Bir açı kazanırken başka açının belirgin biçimde bozulmasına izin verme.
    for design, residual in observations:
        before = np.linalg.norm(residual, axis=1)
        after = np.linalg.norm(residual - design @ step, axis=1)
        if np.minimum(after, .006).mean() > np.minimum(before, .006).mean() + .0001:
            return np.zeros(count)
    return step


def refine_head(verts, template, faces, masks, face_views, profile_views):
    fields = _fields(template, masks)
    coeff = np.zeros(3)
    observations = [_observations(verts, faces, fields[:, :2], cam, target)
                    for cam, target in face_views]
    observations = [obs for obs in observations if obs is not None]
    if len(observations) >= 2:
        coeff[:2] = _solve(observations, 2, 5)

    observations = [_observations(verts, faces, fields[:, 2:], cam, target)
                    for cam, target in profile_views]
    observations = [obs for obs in observations if obs is not None]
    if observations:
        coeff[2:] = _solve(observations, 1, 7)
    else:
        # Görünmeyen arkada, yüz genişliğine ölçeklenmiş şablonun derinliğini
        # yumuşak bir alt sınır olarak kullan. Zaten dolgun bir başı küçültme.
        def dimensions(mesh):
            width = np.ptp(np.percentile(mesh[masks["face"], 0], [2, 98]))
            depth = np.median(mesh[masks["left_ear"], 2]) - np.percentile(mesh[masks["scalp"], 2], 2)
            return width, depth

        width, depth = dimensions(verts)
        ref_width, ref_depth = dimensions(template)
        coeff[2] = np.clip(1000 * (ref_depth * width / ref_width - depth), 0, 7)
    return verts + np.einsum("nmd,m->nd", fields, (.001 * coeff).astype(verts.dtype)), coeff
