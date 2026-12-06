"""Kulak oturtma: FLAME kulağı her kişide şablondan gelir (MediaPipe'ta kulak noktası yok, silüet kulağı görmez).
Profil fotoğrafında kulağın arka/üst/alt kenarı saç ya da arka planla sınır oluşturur. Model kulağının bu kenarlara
düşen dış çizgisi fotoğraftaki ten sınırına 2B benzerlik dönüşümüyle (ölçek + kaydırma) ICP ile oturtulur ve
kulak köşelerine (çevresinde yumuşak geçişle) 3B olarak uygulanır. Kulağın ön kenarı yanakla birleştiği için
fotoğrafta sınır yoktur, kullanılmaz. Güvenilir eşleşme yoksa ya da hata azalmıyorsa kulağa dokunulmaz.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .landmarks import SEG_BODY, SEG_FACE
from .raster import rasterize

EAR_FALLOFF_MM = 18.0   # kulak köşelerinden bu uzaklıkta düzeltme sıfıra iner (saçlı deri / boyun geçişi)
EAR_SCALE_RANGE = (0.92, 1.08)  # ölçek kenardan zayıf belirlenir: dar tutulur
EAR_SHIFT_MM = 10.0     # en büyük kulak kaydırması; daha büyüğü profil kamerası açı hatasıdır
EAR_MATCH_DIST = 0.30   # eşleşme uzaklığı sınırı (kulak yüksekliğinin oranı)
EAR_MIN_GAIN = 0.75     # kabul: medyan kenar hatası bu orana inmeli
EAR_MIN_MATCH = 0.35    # kabul: arka/üst/alt model kenarının en az bu kadarı eşleşmeli


def _outline(mask):
    m = mask.astype(np.uint8)
    e = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
    ys, xs = np.nonzero(e)
    return np.stack([xs, ys], 1).astype(np.float64) + 0.5


def _edge_error(verts, faces, ear_f, cam, seg, tip):
    """Kulağın arka/üst/alt model kenarının fotoğraftaki ten sınırına medyan uzaklığı (px) ya da None."""
    H, W = seg.shape[:2]
    xy, z = cam.project(verts)
    fid, _, _ = rasterize(xy, z, faces, H, W)
    ok = fid >= 0
    ear_m = np.zeros((H, W), bool)
    ear_m[ok] = ear_f[fid[ok]]
    if ear_m.sum() < 150:
        return None
    ys, xs = np.nonzero(ear_m)
    cx, eh, ew = xs.mean(), float(np.ptp(ys) + 1), float(np.ptp(xs) + 1)
    dirx = np.sign(cam.project(tip[None])[0][0, 0] - cx) or 1.0
    P = _outline(ear_m)
    P = P[dirx * (P[:, 0] - cx) <= 0.2 * ew]
    skin = cv2.morphologyEx(np.isin(seg, (SEG_FACE, SEG_BODY)).astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    T = _outline(skin)
    T = T[(np.abs(T[:, 0] - cx) < 1.5 * ew) & (T[:, 1] > ys.min() - 0.6 * eh) & (T[:, 1] < ys.max() + 0.6 * eh)]
    if len(T) < 30 or len(P) < 30:
        return None
    d = cKDTree(T).query(P)[0]
    return float(np.median(d))


def _fit_view(verts, faces, ear_f, cam, seg, tip, log, name):
    """Döndürür: (ölçek, kaydırma_px (2,), kulak merkezi px, kulak derinliği, bilgi) ya da None."""
    H, W = seg.shape[:2]
    xy, z = cam.project(verts)
    fid, _, _ = rasterize(xy, z, faces, H, W)
    ok = fid >= 0
    ear_m = np.zeros((H, W), bool)
    ear_m[ok] = ear_f[fid[ok]]
    if ear_m.sum() < 150:
        return None
    ys, xs = np.nonzero(ear_m)
    cx, cy = xs.mean(), ys.mean()
    eh = float(ys.max() - ys.min() + 1)
    ew = float(xs.max() - xs.min() + 1)
    tip_px, _ = cam.project(tip[None])
    dirx = np.sign(tip_px[0, 0] - cx) or 1.0
    P = _outline(ear_m)
    P = P[dirx * (P[:, 0] - cx) <= 0.2 * ew]  # ön kenar (yanakla birleşen) hariç
    # fotoğraf: ten (yüz/vücut) ile ten olmayan (saç, arka plan, giysi) sınırı, kulak çevresi penceresinde
    skin = np.isin(seg, (SEG_FACE, SEG_BODY)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    T = _outline(skin)
    pad_x, pad_y = 1.2 * ew, 0.45 * eh
    win = ((T[:, 0] > xs.min() - pad_x) & (T[:, 0] < xs.max() + pad_x)
           & (T[:, 1] > ys.min() - pad_y) & (T[:, 1] < ys.max() + pad_y)
           & (dirx * (T[:, 0] - cx) <= 0.35 * ew))
    T = T[win]
    if len(T) < 30 or len(P) < 30:
        return None
    tree = cKDTree(T)
    c = np.array([cx, cy])
    zc = float(np.median(z[np.unique(faces[ear_f])]))
    shift_lim = EAR_SHIFT_MM / 1000.0 * cam.f / zc
    s, t = 1.0, np.zeros(2)
    lim = EAR_MATCH_DIST * eh
    d0 = tree.query(P)[0]
    before = float(np.median(d0[d0 < lim])) if (d0 < lim).sum() > 10 else float(np.median(d0))
    for _ in range(12):
        Q = c + s * (P - c) + t
        d, j = tree.query(Q)
        keep = d < lim
        if keep.sum() < 0.25 * len(P):
            return None
        keep &= d <= np.percentile(d[keep], 85)
        A = np.zeros((2 * keep.sum(), 3))
        rel = P[keep] - c
        A[0::2, 0], A[0::2, 1] = rel[:, 0], 1
        A[1::2, 0], A[1::2, 2] = rel[:, 1], 1
        b = (T[j[keep]] - c).reshape(-1)
        s, tx, ty = np.linalg.lstsq(A, b, rcond=None)[0]
        s = float(np.clip(s, *EAR_SCALE_RANGE))
        t = np.array([tx, ty])
        n = float(np.linalg.norm(t))
        if n > shift_lim:
            t *= shift_lim / n
    Q = c + s * (P - c) + t
    d = tree.query(Q)[0]
    matched = float((d < 0.12 * eh).mean())
    after = float(np.median(d[d < lim])) if (d < lim).sum() > 10 else float(np.median(d))
    info = dict(view=name, scale=round(s, 3), shift_px=[round(float(t[0]), 1), round(float(t[1]), 1)],
                before_px=round(before, 1), after_px=round(after, 1), matched=round(matched, 2))
    if after > EAR_MIN_GAIN * before or matched < EAR_MIN_MATCH:
        log(f"{name}: kulak oturtması reddedildi {info}")
        return None
    return s, t, c, zc, info


def fit_ears(verts, faces, masks, prof_cams, prof_segs, tip_idx, log=print, check_cams=None, check_segs=None):
    """verts (5023,3) metre. prof_cams/prof_segs: profil adı -> kamera / bölütleme. check_*: çapraz/ön görünümler;
    bir kulağın düzeltmesi oradaki kulak kenarını kötüleştirirse o kulak geri alınır. Döndürür (verts, bilgi)."""
    verts = np.asarray(verts, dtype=np.float64)
    out = verts.copy()
    ears = {k: np.asarray(masks[k]) for k in ("left_ear", "right_ear")}
    done, infos = {}, []
    for name, cam in prof_cams.items():
        seg = prof_segs.get(name)
        if seg is None:
            continue
        # kameraya yakın kulak bu profilde görünen kulaktır
        zs = {k: float(np.median((verts[v] @ np.asarray(cam.R).T + np.asarray(cam.t))[:, 2])) for k, v in ears.items()}
        side = min(zs, key=zs.get)
        ear_f = np.isin(faces, ears[side]).all(1)
        r = _fit_view(verts, faces, ear_f, cam, seg, verts[tip_idx], log, name)
        if r is None:
            continue
        s, t, c, zc, info = r
        R = np.asarray(cam.R)
        shift = R.T @ np.array([t[0] * zc / cam.f, t[1] * zc / cam.f, 0.0])
        done[side] = (s, shift)
        info["ear"] = side
        infos.append(info)
    if not done:
        return verts, dict(applied=False, views=infos)
    # yalnız bir kulak oturduysa diğerine aynası (x ekseninde yansıtılmış kaydırma) uygulanır
    for side, other in (("left_ear", "right_ear"), ("right_ear", "left_ear")):
        if side not in done and other in done:
            s, sh = done[other]
            done[side] = (s, sh * np.array([-1.0, 1.0, 1.0]))
    protect = np.setdiff1d(np.r_[masks["face"], masks["left_eyeball"], masks["right_eyeball"]],
                           np.r_[ears["left_ear"], ears["right_ear"]])
    d_face = cKDTree(verts[protect]).query(verts)[0] * 1000.0
    g = np.clip(d_face / 8.0, 0, 1)
    g = g * g * (3 - 2 * g)  # yüz maskesine 8 mm kala düzeltme yumuşakça sıfıra iner (yanakta basamak olmaz)
    for side, (s, shift) in done.items():
        idx = ears[side]
        C = verts[idx].mean(0)
        d = cKDTree(verts[idx]).query(verts)[0] * 1000.0
        u = np.clip(1 - d / EAR_FALLOFF_MM, 0, 1)
        w = u * u * (3 - 2 * u)
        w[idx] = 1.0
        w = w * np.where(np.isin(np.arange(len(verts)), idx), 1.0, g)
        tgt = C + s * (verts - C) + shift
        out += w[:, None] * (tgt - verts)
    # tutarlılık: profil kamerası yanlış açıyla oturduysa kulak "doğru" görünür ama çaprazda kayar
    reverted = []
    for side in list(done):
        ear_f = np.isin(faces, ears[side]).all(1)
        worse = False
        for name, cam in (check_cams or {}).items():
            seg = (check_segs or {}).get(name)
            if seg is None or not name.endswith("45"):  # önde kulak saçla karışır, ölçü gürültülü
                continue
            zs = {k: float(np.median((verts[v] @ np.asarray(cam.R).T + np.asarray(cam.t))[:, 2])) for k, v in ears.items()}
            if min(zs, key=zs.get) != side:
                continue
            e0 = _edge_error(verts, faces, ear_f, cam, seg, verts[tip_idx])
            e1 = _edge_error(out, faces, ear_f, cam, seg, verts[tip_idx])
            if e0 is not None and e1 is not None:
                infos.append(dict(check=name, ear=side, before_px=round(e0, 1), after_px=round(e1, 1)))
                if e1 > 1.15 * e0 + 1.0:
                    worse = True
        if worse:
            idx = ears[side]
            d = cKDTree(verts[idx]).query(verts)[0] * 1000.0
            near = d < EAR_FALLOFF_MM + 1
            out[near] = verts[near]
            reverted.append(side)
            del done[side]
    if not done:
        log(f"Kulak oturtması geri alındı (çapraz görünümde kötüleşti): {infos}")
        return verts, dict(applied=False, views=infos, reverted=reverted)
    info = dict(applied=True, views=infos, reverted=reverted,
                ears={k: dict(scale=round(v[0], 3), shift_mm=[round(float(x) * 1000, 1) for x in v[1]])
                      for k, v in done.items()})
    log(f"Kulak oturtması: {info}")
    return out, info
