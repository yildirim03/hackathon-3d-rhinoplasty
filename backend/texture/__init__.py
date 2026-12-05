"""Kişinin fotoğraflarından UV dokusu (saf numpy + OpenCV, torch yok).

Sahibi: feature/backend

Akış (bake):
  1. UV rasterizasyonu (topoloji+boyut başına önbellek): texel -> üçgen, bary, 3D konum, normal.
  2. Her kamera için: görüntü uzayında id-buffer (painter's) -> görünürlük; ağırlık
     a = feather * visible * cos^3.
  3. Önce en frontal görünüm referans; diğerleri yumuşak kazanç haritasıyla ona renk/pozlama
     eşitlenir.
  4. 2 bantlı harman: düşük frekans yumuşak ağırlıkla (dikişsiz), yüksek frekans (göz/kaş/dudak)
     keskin ağırlık + ön görünüm önceliği ile (hayaletlenme yok).
  5. Görünmeyen texel: kafa üstü/arkası = saç medyanı, yüz/boyun = ten medyanı, görünen
     bölgeye yumuşak geçiş. Gutter: island kenarları dışa taşırılır.
  6. cameras boşsa: düz medyan renk (eski davranış).

UV KONVENSİYONU: fit.uv v-yukarı (OpenGL/trimesh). Doku satırı r = (1 - v) * H
(görüntünün üst satırı v=1). trimesh GLB'ye yazarken v'yi 1-v yapar, glTF'de başlangıç sol-üst
olduğundan export.to_glb ile doğru yönde görünür (selftest doğrular).

Kamera: fit.cameras[view.name] = {"K","R","t"}, bkz. shared/CONTRACT.md (OpenCV, x_cam=R X+t).
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from app.types import FitResult, Preprocessed

_RASTER_CACHE: dict = {}
_K_COS = 3.0          # baz ağırlık: cos^3
_FRONT_BONUS = 2.5    # ön görünümün keskin bantta önceliği
_SHARP_P = 3.0        # keskin bant: (a)^p


# ----------------------------------------------------------------------------- helpers
def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    V = V.astype(np.float64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)  # alan ağırlıklı
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    # dış yön: topoloji/oryantasyon bağımsız olsun diye merkezden dışa bak
    if np.mean(np.einsum("ij,ij->i", vn, V - V.mean(0))) < 0:
        vn = -vn
    return vn.astype(np.float32)


def _raster_uv(fit: FitResult, size: int) -> dict:
    F = np.ascontiguousarray(fit.faces, np.int32)
    key = (hashlib.md5(F.tobytes()).hexdigest(), hashlib.md5(np.ascontiguousarray(fit.uv, np.float32).tobytes()).hexdigest(), size)
    r = _RASTER_CACHE.get(key)
    if r is None:
        r = _raster_uv_build(F, fit.uv.astype(np.float64), size)
        _RASTER_CACHE.clear()  # tek topoloji tut (bellek)
        _RASTER_CACHE[key] = r
    # konum/normal vertex'lere bağlı (deformasyonla değişebilir): ucuz, her seferinde
    return _raster_attrs(r, fit)


def _raster_uv_build(F, uv, S):
    P = np.stack([uv[:, 0] * S, (1.0 - uv[:, 1]) * S], -1)     # texel uzayı, merkez = j+0.5
    tri = P[F]                                                  # F,3,2
    pts = np.round((tri - 0.5) * 16).astype(np.int32)           # cv2: piksel merkezi = tam sayı
    ids = np.full((S, S), -1, np.int32)
    fill = cv2.fillConvexPoly
    for f in range(len(F)):
        fill(ids, pts[f], f, cv2.LINE_8, 4)
    ys, xs = np.nonzero(ids >= 0)
    fid = ids[ys, xs]
    A, B, C = tri[fid, 0], tri[fid, 1], tri[fid, 2]
    p = np.stack([xs + 0.5, ys + 0.5], -1)
    v0, v1, v2 = B - A, C - A, p - A
    d = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / d
    b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / d
    bary = np.stack([1 - b1 - b2, b1, b2], -1).clip(0, 1)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-9)
    return {"S": S, "ys": ys, "xs": xs, "fid": fid, "bary": bary.astype(np.float32),
            "covered": ids >= 0}


def _raster_attrs(r, fit):
    F = fit.faces
    V = fit.vertices.astype(np.float32)
    N = _vertex_normals(V, F)
    vi = F[r["fid"]]                      # n,3
    bw = r["bary"]
    pos = sum(V[vi[:, k]] * bw[:, k:k + 1] for k in range(3))
    nrm = sum(N[vi[:, k]] * bw[:, k:k + 1] for k in range(3))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    out = dict(r)
    out.update(pos=pos, nrm=nrm, V=V, N=N)
    return out


def _cam(cam):
    K = np.asarray(cam["K"], np.float64).reshape(3, 3)
    R = np.asarray(cam["R"], np.float64).reshape(3, 3)
    t = np.asarray(cam["t"], np.float64).reshape(3)
    return K, R, t


def render_id_buffer(V, F, K, R, t, hw, vn=None):
    """Painter's algorithm: görüntü uzayında üçgen id'leri. Döner (ids HxW int32, zmax_face F)."""
    H, W = hw
    Xc = V.astype(np.float64) @ R.T + t
    z = Xc[:, 2]
    p = Xc @ K.T
    uv = p[:, :2] / np.maximum(p[:, 2:3], 1e-6)
    tri = uv[F]
    zf = z[F]
    ok = (zf.min(1) > 0.01)
    if vn is not None:  # arka yüzleri çizme (kapalı meshte örtücü olamazlar), siluet için pay bırak
        C = -R.T @ t
        fnv = vn[F].sum(1)
        dv = C[None] - V[F].mean(1)
        ok &= np.einsum("ij,ij->i", fnv, dv) > -0.25 * np.linalg.norm(fnv, axis=1) * np.linalg.norm(dv, axis=1)
    lo, hi = tri.min(1), tri.max(1)
    ok &= (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < W) & (lo[:, 1] < H)
    idx = np.nonzero(ok)[0]
    idx = idx[np.argsort(-zf[idx].mean(1), kind="stable")]  # uzaktan yakına
    pts = np.round(np.clip(tri, -4000, 6000) * 16).astype(np.int32)
    ids = np.full((H, W), -1, np.int32)
    fill = cv2.fillConvexPoly
    for f in idx.tolist():
        fill(ids, pts[f], f, cv2.LINE_8, 4)
    return ids, zf.max(1)


# ----------------------------------------------------------------------------- per view
def _view_layer(view, cam, ras, fit, S):
    K, R, t = _cam(cam)
    img = view.image
    H, W = img.shape[:2]
    ids, zmax = render_id_buffer(ras["V"], fit.faces, K, R, t, (H, W), ras["N"])
    pos, nrm = ras["pos"], ras["nrm"]
    f32 = np.float32
    C = (-R.T @ t).astype(f32)
    d = C[None] - pos
    d /= np.maximum(np.sqrt(np.einsum("ij,ij->i", d, d)), 1e-9)[:, None]
    cos_all = np.einsum("ij,ij->i", nrm, d)
    cand = np.flatnonzero(cos_all > 0.0)              # sadece öne bakan texel'ler
    cos = cos_all[cand]
    Xc = pos[cand] @ R.T.astype(f32) + t.astype(f32)
    z = Xc[:, 2]
    p = Xc @ K.T.astype(f32)
    u = p[:, 0] / np.maximum(p[:, 2], 1e-6)
    v = p[:, 1] / np.maximum(p[:, 2], 1e-6)
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (z > 0.01)
    uc, vc = np.clip(ui, 0, W - 1), np.clip(vi, 0, H - 1)
    pid = ids[vc, uc]
    vis = inside & (pid >= 0) & (z <= zmax[np.maximum(pid, 0)] + 5e-4)

    ys, xs = ras["ys"], ras["xs"]
    ys, xs = ys[cand], xs[cand]
    vis_uv = np.zeros((S, S), np.uint8)
    vis_uv[ys[vis], xs[vis]] = 1
    # UV maskesinde mesh dışı texel'leri 'görünür' say: island kenarında sahte fade olmasın
    vis_uv = cv2.morphologyEx(vis_uv, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # grazing gurultusunu at
    dtmask = (vis_uv | (~ras["covered"]).astype(np.uint8)).astype(np.uint8)
    dist = cv2.distanceTransform(dtmask, cv2.DIST_L2, 3)
    feather_uv = np.clip(dist / (0.012 * S), 0, 1)
    bd = np.minimum(np.minimum(u, W - 1 - u), np.minimum(v, H - 1 - v))
    f_img = _smoothstep(bd / (0.03 * min(H, W)))
    a = np.zeros((S, S), np.float32)
    a[ys, xs] = (np.where(vis, np.maximum(cos, 0), 0) ** _K_COS) * f_img.astype(np.float32)
    a *= feather_uv
    mx = np.full((S, S), -1, np.float32)
    my = np.full((S, S), -1, np.float32)
    mx[ys[vis], xs[vis]] = u[vis]
    my[ys[vis], xs[vis]] = v[vis]
    col = cv2.remap(np.ascontiguousarray(img), mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    cosimg = np.zeros((S, S), np.float32)
    cosimg[ys, xs] = cos
    return {"name": view.name, "img": col, "a": a, "cos": cosimg, "vis": vis_uv.astype(bool),
            "ids": ids, "hw": (H, W), "K": K, "R": R, "t": t}


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def _small(layer, s):
    """Dusuk cozunurluk normalize edilmis renk + agirlik (gorunur texel'ler uzerinden)."""
    m = (layer["a"] > 1e-3).astype(np.float32)
    rs = lambda x: cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)
    ms = rs(m)
    c = rs(layer["img"] * m[..., None]) / np.maximum(ms, 1e-4)[..., None]
    return c, rs(layer["a"]), ms


def _match_colors(layers, order):
    """Her gorunumu (referanstan baslayip) o ana kadarki kompozite yumusak kazancla esitle."""
    S = layers[0]["a"].shape[0]
    s = max(S // 8, 32)
    sig = s / 14
    acc = None
    for i in order:
        L = layers[i]
        c, w, ms = _small(L, s)
        if acc is not None:
            ref = acc[0] / np.maximum(acc[1], 1e-6)[..., None]
            ov = ((acc[1] > 0.02) & (w > 0.02) & (ms > 0.5)).astype(np.float32)
            if ov.sum() > 8:
                num = _blur(ref * ov[..., None], sig)
                den = _blur(c * ov[..., None], sig)
                mb = _blur(ov, sig)[..., None]
                g_glob = (ref * ov[..., None]).sum((0, 1)) / np.maximum((c * ov[..., None]).sum((0, 1)), 1e-3)
                al = np.clip(mb / 0.04, 0, 1)
                g = al * (num / np.maximum(den, 1e-3)) + (1 - al) * g_glob
                g = np.clip(g, 0.6, 1.6).astype(np.float32)
                L["img"] = np.clip(L["img"] * cv2.resize(g, (S, S), interpolation=cv2.INTER_LINEAR), 0, 255)
                c = np.clip(c * g, 0, 255)
                L["gain_global"] = g_glob
        if acc is None:
            acc = [c * w[..., None], w.copy()]
        else:
            acc[0] += c * w[..., None]
            acc[1] += w


def _pick_order(pre, views):
    def key(i):
        v = views[i]
        return abs(v.yaw) if v.yaw is not None else (0 if v.pose == "front" else 45)
    return sorted(range(len(views)), key=key)


def _blend(layers, order, S):
    """2 bant: dusuk frekans yumusak agirlikla, yuksek frekans keskin agirlik + on oncelik."""
    s = S // 4
    sig = max(s / 25.0, 1.5)
    ws, wh, lows, highs = [], [], [], []
    for rank, i in enumerate(order):
        L = layers[i]
        a = L["a"]
        m = (a > 1e-3).astype(np.float32)
        ms = cv2.resize(m, (s, s), interpolation=cv2.INTER_AREA)
        cs = cv2.resize(L["img"] * m[..., None], (s, s), interpolation=cv2.INTER_AREA)
        cs = _blur(cs, sig) / np.maximum(_blur(ms, sig), 1e-3)[..., None]
        low = cv2.resize(cs.astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
        low = np.where(m[..., None] > 0, low, L["img"])
        lows.append(low)
        highs.append((L["img"] - low) * m[..., None])
        ws.append(a)
        wh.append(a ** _SHARP_P * (_FRONT_BONUS if rank == 0 else 1.0))
    sw, shw = sum(ws), sum(wh)
    low = sum(l * w[..., None] for l, w in zip(lows, ws)) / np.maximum(sw, 1e-8)[..., None]
    high = sum(h * w[..., None] for h, w in zip(highs, wh)) / np.maximum(shw, 1e-12)[..., None]
    conf = _blur(np.clip(np.max(np.stack(ws), 0) / 0.15, 0, 1).astype(np.float32), 2.0)
    return np.clip(low + high, 0, 255), conf


def _nearest_fill(res, seen, S):
    """Görünen texel renklerini görünmeyenlere yumuşakça yay. Döner (renk, uzaklık[texel])."""
    from scipy import ndimage as ndi
    s = max(S // 4, 64)
    m = cv2.resize(seen.astype(np.float32), (s, s), interpolation=cv2.INTER_AREA)
    c = cv2.resize(res * seen[..., None], (s, s), interpolation=cv2.INTER_AREA) / np.maximum(m, 1e-4)[..., None]
    ok = m > 0.5
    if not ok.any():
        return None, None
    d, (iy, ix) = ndi.distance_transform_edt(~ok, return_indices=True)
    near = c[iy, ix]
    near = _blur(near.astype(np.float32), s / 40.0)
    return (cv2.resize(near, (S, S), interpolation=cv2.INTER_LINEAR),
            cv2.resize(d.astype(np.float32) * (S / s), (S, S), interpolation=cv2.INTER_LINEAR))


def _gutter(tex, covered, iters=0):
    """Island disindaki texel'lere en yakin dolu texel'in rengini ver (mip/filtre tasmasi icin)."""
    if covered.all():
        return tex, covered
    inv = (~covered).astype(np.uint8)
    _, lab = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    src = np.flatnonzero(covered.ravel())          # etiketler tarama sirasiyla 1..n
    idx = src[np.clip(lab.ravel() - 1, 0, len(src) - 1)]
    out = tex.reshape(-1, 3)[idx].reshape(tex.shape)
    return np.where(covered[..., None], tex, out), np.ones_like(covered)


def _flat_color(pre):
    front = pre.by_pose("front") or (pre.views[0] if pre.views else None)
    color = np.array([205, 170, 150], np.uint8)
    if front is not None:
        h, w, _ = front.image.shape
        crop = front.image[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
        color = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    return color


# ----------------------------------------------------------------------------- core
def _bake_core(pre: Preprocessed, fit: FitResult, size: int, debug: bool = False):
    S = size
    cams = fit.cameras or {}
    views = [v for v in pre.views if v.name in cams]
    if not views:
        return np.broadcast_to(_flat_color(pre), (S, S, 3)).copy(), None
    ras = _raster_uv(fit, S)
    layers = [_view_layer(v, cams[v.name], ras, fit, S) for v in views]
    order = _pick_order(pre, views)
    _match_colors(layers, order)
    res, conf = _blend(layers, order, S)

    ys, xs, pos = ras["ys"], ras["xs"], ras["pos"]
    V = ras["V"]
    y_top, z_max = float(V[:, 1].max()), float(V[:, 2].max())
    y_brow = y_top - 0.095
    z_back = z_max - 0.13
    s_raw = np.zeros((S, S), np.float32)
    s_raw[ys, xs] = np.maximum(_smoothstep((pos[:, 1] - y_brow) / 0.02), _smoothstep((z_back - pos[:, 2]) / 0.03))
    scalp = _blur(s_raw, S / 200.0)

    seen = conf > 0.5
    # saç / ten medyanları
    skin_sel = np.zeros((S, S), bool)
    skin_sel[ys, xs] = (np.abs(pos[:, 0]) < 0.04) & (pos[:, 2] > z_max - 0.05) & (pos[:, 1] < y_brow - 0.02)
    ok = skin_sel & (conf > 0.9) & (scalp < 0.05)
    skin = np.median(res[ok], 0) if ok.sum() > 100 else _flat_color(pre).astype(np.float32)
    hs = (scalp > 0.9) & (conf > 0.9)
    if hs.sum() > 200:
        hair = np.median(res[hs], 0)
    else:  # fotoğrafta kafa siluetinin hemen üstü
        L0 = layers[order[0]]
        rows = np.nonzero((L0["ids"] >= 0).any(1))[0]
        img = views[order[0]].image
        if len(rows) and rows[0] > 45:
            r0 = rows[0]
            hair = np.median(img[r0 - 40: r0 - 8, img.shape[1] // 3: 2 * img.shape[1] // 3].reshape(-1, 3), 0).astype(np.float32)
        else:
            hair = skin * 0.35
    cls = scalp[..., None] * hair[None, None] + (1 - scalp[..., None]) * skin[None, None]

    near, dist = _nearest_fill(res, seen, S)
    if near is None:
        fillc = cls
    else:
        a = np.maximum(_smoothstep(dist / (0.04 * S)), scalp)[..., None]
        fillc = near * (1 - a) + cls * a
    tex = res * conf[..., None] + fillc * (1 - conf[..., None])
    covered = ras["covered"]
    tex, _ = _gutter(tex, covered)
    out = np.clip(tex + 0.5, 0, 255).astype(np.uint8)
    dbg = None
    if debug:
        dbg = {"conf": conf, "covered": covered, "scalp": scalp, "skin_color": skin, "hair_color": hair,
               "views": {L["name"]: {"weight": L["a"], "visible": L["vis"], "cos": L["cos"], "layer": L["img"]}
                         for L in layers}}
    return out, dbg


def bake(pre: Preprocessed, fit: FitResult, size: int = 1024) -> np.ndarray:
    """H×W×3 uint8 RGB doku. Satır r = (1-v)*H (bkz. modül başlığı)."""
    return _bake_core(pre, fit, size)[0]


def debug_layers(pre: Preprocessed, fit: FitResult, size: int = 1024) -> dict:
    """bake() + ara katmanlar: {'texture','conf','covered','scalp','views':{name:{weight,visible,cos,layer}}}."""
    tex, dbg = _bake_core(pre, fit, size, debug=True)
    return {"texture": tex, **(dbg or {})}
