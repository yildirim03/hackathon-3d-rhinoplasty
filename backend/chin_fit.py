"""Çene çıkıklığı oturtması.

Silüet aşamasının serbest ofsetleri yalnız burun çevresinde çalışır; çene şekli yalnız FLAME şekil katsayılarından
gelir ve neredeyse her kişide ortalama çeneye düşer. Çenenin öne çıkışı ise çapraz ve profil fotoğraflarında alt
yüz kenarında açıkça görünür. Burada çene bölgesine iki yumuşak alan uygulanır:
  0: çene ileri/geri (alt dudak altından boyuna kadar, orta hatta tam, yanlara doğru söner)
  1: çene eğimi (çene ucunun altı üstüne göre ileri/geri: sivri-çıkık / geri kaçan çene)
  2: çene boyu (menton aşağı/yukarı, alt dudakta sıfır)
Katsayılar head_contour'daki gibi silüetten en küçük karelerle çözülür; herhangi bir görünüm kötüleşirse adım
reddedilir (head_contour._solve).
"""
import numpy as np
from scipy.spatial import cKDTree

from .head_contour import _ramp
from .raster import model_silhouette

CHIN_FIT = True
CHIN_LIMITS = (6.0, 4.0, 5.0)  # mm: ileri/geri, eğim, aşağı/yukarı (çene boyu)
CHIN_ITERS = 4
CHIN_CORE = .5          # gözlem yalnız bu ağırlığın üstündeki çene üçgenlerinden (boyun/yanak karışmasın)
CHIN_MATCH_MM = 8.0     # fotoğraf kenarına bundan uzak model noktası eşleşmez
CHIN_PROFILE_W = 2.0    # profil çene çıkıklığını en doğrudan gösterir
CHIN_WORSEN_MM = .10    # bir görünümün ortalama kenar hatası en çok bu kadar artabilir


def chin_fields(template, masks):
    x, y, z = template.T
    face = template[masks["face"]]
    lips = template[masks["lips"]]
    mid = np.abs(face[:, 0]) < .006
    chin_y = face[mid, 1].min()        # menton (yüz maskesinin orta hattaki en alt noktası)
    lip_y = lips[:, 1].min()           # alt dudak alt sınırı
    ear_z = np.median(template[np.r_[masks["left_ear"], masks["right_ear"]], 2])
    d_lip = cKDTree(lips).query(template)[0]
    w = (_ramp((lip_y - y) / .010)                     # alt dudağın altında başlar
         * _ramp((y - (chin_y - .035)) / .025)         # çene altından boyuna doğru söner
         * _ramp((.042 - np.abs(x)) / .022)            # orta hatta tam, çene köşesine doğru söner
         * _ramp((z - ear_z - .030) / .035)            # yalnız yüzün önü
         * _ramp(d_lip / .006))                        # dudaklar yerinde kalır
    for k in ("left_ear", "right_ear", "left_eyeball", "right_eyeball", "nose"):
        w[masks[k]] = 0
    mid_y = .5 * (lip_y + chin_y)
    tilt = np.clip((mid_y - y) / max(lip_y - chin_y, 1e-3), -1, 1.5)  # altı +, üstü -
    down = np.clip((lip_y - y) / max(lip_y - chin_y, 1e-3), 0, 1.2)  # dudakta 0, mentonda 1
    fields = np.zeros((len(x), 3, 3), dtype=template.dtype)  # (köşe, alan, xyz) - head_contour düzeni
    fields[:, 0, 2] = w
    fields[:, 1, 2] = w * tilt
    fields[:, 2, 1] = -w * down
    return fields


def _observations(verts, faces, fields, cam, target):
    """Çene çekirdeğinin silüet noktaları: (tasarım [n,2,m] metre/mm, artık [n,2] metre). Yoksa None."""
    if target is None or len(target) < 12:
        return None
    core = np.abs(fields[:, 0, 2])[faces].min(axis=1) > CHIN_CORE
    fi, bary, _ = model_silhouette(verts, faces, cam, core, core, raster_side=512)
    if len(fi) < 8:
        return None
    tri = faces[fi]
    points = np.einsum("nk,nkd->nd", bary, verts[tri])
    px, depth = cam.project(points)
    ds, idx = cKDTree(target).query(px)
    keep = ds * depth / cam.f < CHIN_MATCH_MM / 1000
    if keep.sum() < 8:
        return None
    delta = np.einsum("nk,nkmd->nmd", bary, fields[tri])
    cols = []
    for direction in delta.transpose(1, 0, 2):
        shifted, _ = cam.project(points + .001 * direction)
        cols.append((shifted - px) * (depth / cam.f)[:, None])
    design = np.stack(cols, axis=-1)
    residual = (target[idx] - px) * (depth / cam.f)[:, None]
    return design[keep], residual[keep]


def _err(obs, step):
    design, residual = obs
    return float(np.minimum(np.linalg.norm(residual - design @ step, axis=1), .006).mean())


def _solve(observations, weights, limit):
    rows, rhs = [], []
    for (design, residual), vw in zip(observations, weights):
        w = np.sqrt(vw * np.minimum(1, .003 / np.maximum(np.linalg.norm(residual, axis=1), 1e-9))
                    / len(residual))
        rows.append((design * w[:, None, None]).reshape(-1, design.shape[-1]))
        rhs.append((residual * w[:, None]).ravel())
    A, b = np.vstack(rows), np.concatenate(rhs)
    n = A.shape[1]
    step = np.clip(np.linalg.solve(A.T @ A + np.eye(n) * len(rows) * 1e-7, A.T @ b), -limit, limit)
    # Hiçbir görünüm belirgin kötüleşmesin: kötüleşirse adımı yarıya indir.
    base = [_err(o, np.zeros(n)) for o in observations]
    for _ in range(5):
        if all(_err(o, step) <= e + CHIN_WORSEN_MM / 1000 for o, e in zip(observations, base)):
            return step
        step = step / 2
    return np.zeros(n)


def _bias_mm(obs):
    """Fotoğraf kenarı model çenesine göre ortalama nerede (görüntü x, y; mm)."""
    return None if obs is None else [round(float(v), 2) for v in 1000 * np.median(obs[1], axis=0)]


def _gap_mm(obs):
    """Çene çekirdeği silüet noktalarının fotoğraf kenarına medyan uzaklığı (mm)."""
    return None if obs is None else float(1000 * np.median(np.linalg.norm(obs[1], axis=1)))


def chin_gaps(verts, faces, fields, views):
    return [_gap_mm(_observations(verts, faces, fields, cam, target)) for cam, target in views]


def fit_chin(verts, template, faces, masks, views, log=print):
    """views: (kamera, silüet hedefi, profil mi) üçlüleri. Döndürür: (köşeler, bilgi)."""
    views = [v for v in views if v[1] is not None and len(v[1]) >= 12]
    fields = chin_fields(template, masks)
    lim = np.array(CHIN_LIMITS)
    apply = lambda c: verts + np.einsum("nmd,m->nd", fields, (.001 * c).astype(verts.dtype))
    before = chin_gaps(verts, faces, fields, [v[:2] for v in views])
    coeff = np.zeros(3)
    for _ in range(CHIN_ITERS):
        cur = apply(coeff)
        pairs = [(_observations(cur, faces, fields, cam, t), CHIN_PROFILE_W if prof else 1.0)
                 for cam, t, prof in views]
        pairs = [p for p in pairs if p[0] is not None]
        if len(pairs) < 2:
            break
        step = _solve([p[0] for p in pairs], [p[1] for p in pairs], lim)
        new = np.clip(coeff + step, -lim, lim)
        done = np.abs(new - coeff).max() < .05
        coeff = new
        if done:
            break
    out = apply(coeff)
    bias = [_bias_mm(_observations(out, faces, fields, cam, t)) for cam, t, _ in views]
    after = chin_gaps(out, faces, fields, [v[:2] for v in views])
    info = dict(forward_mm=round(float(coeff[0]), 2), tilt_mm=round(float(coeff[1]), 2),
                down_mm=round(float(coeff[2]), 2), bias_after_mm=bias,
                gap_before_mm=[None if g is None else round(g, 2) for g in before],
                gap_after_mm=[None if g is None else round(g, 2) for g in after])
    log(f"Çene oturtması: ileri {coeff[0]:+.2f} mm, eğim {coeff[1]:+.2f} mm, aşağı {coeff[2]:+.2f} mm; kenar farkı (mm) "
        f"{info['gap_before_mm']} -> {info['gap_after_mm']}")
    return out, info
