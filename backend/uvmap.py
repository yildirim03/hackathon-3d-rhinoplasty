"""FLAME topolojisi için bir kez hesaplanan UV atlası ve texel -> (üçgen, barisentrik) haritası.

FLAME paketinde UV gelmediği için atlası kendimiz üretiyoruz:
- Yüz (yüz + burun + dudak) TEK PARÇA, dikişsiz bir haritadır: göz/ağız delikleri geçici bir
  yelpazeyle kapatılıp disk yapılır, dış sınır bir dikdörtgene sabitlenir ve iç köşeler ortalama değer
  (mean-value) ağırlıklı Tutte gömmesiyle yerleştirilir (pozitif ağırlık + dışbükey sınır: üçgen dönmez).
  Dokunun sol FACE_FRAC kısmını kaplar.
- Geri kalanı (saç bölgesi, kulaklar, boyun, göz küreleri) xatlas ile parçalanır ve sağdaki şeride
  raf (shelf) yöntemiyle paketlenir.
Böylece burun ve yüzün içinde hiç dikiş olmaz, burna düşen doku çözünürlüğü artar.
"""
import numpy as np

from .config import CACHE, TEX_SIZE
from .flame import FLAME, load_masks
from .raster import rasterize

UV_VERSION = 2
UV_CACHE = CACHE / f"uv_atlas_v{UV_VERSION}.npz"
FACE_FRAC = 0.70  # yüz haritasının doku genişliğindeki payı
PAD = 6 / TEX_SIZE  # parçalar arası boşluk
STRETCH_ITERS = 6  # yüz haritasında gerilme azaltma turu
STRETCH_ETA = 1.0
# sağ şeritte küçük ama önemli parçaları büyüt (xatlas parça boyunu 3B boyuttan alır)
REST_SCALE = {"left_eyeball": 3.0, "right_eyeball": 3.0, "left_ear": 1.6, "right_ear": 1.6}


def _boundary_loops(faces):
    """Bir kez kullanılan kenarlardan sıralı sınır döngüleri (yönlü, üçgen yönüyle uyumlu)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]
    nxt = {int(a): int(c) for a, c in b}
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        loops.append(np.array(loop))
    return loops


def _mean_value_weights(P, faces):
    """Ortalama değer koordinatı ağırlıkları (her zaman pozitif): w_ij = (tan(a/2)+tan(b/2)) / |e_ij|."""
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, l = faces[:, k], faces[:, (k + 1) % 3], faces[:, (k + 2) % 3]
        # i köşesindeki açı (j ve l arası)
        a = P[j] - P[i]
        c = P[l] - P[i]
        cosang = (a * c).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(c, axis=1) + 1e-12)
        ang = np.arccos(np.clip(cosang, -1, 1))
        t = np.tan(ang / 2)
        # i'nin (i,j) ve (i,l) kenarlarına katkısı
        for o in (j, l):
            rows.append(i)
            cols.append(o)
            vals.append(t / (np.linalg.norm(P[o] - P[i], axis=1) + 1e-12))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def _face_chart(v, f, masks):
    """Yüz haritası: (köşe indisleri, uv (n,2) [0,1]², üçgen maskesi f üzerinde)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    sel = np.zeros(len(v), bool)
    for k in ("face", "nose", "lips"):
        sel[masks[k]] = True
    for k in ("left_eyeball", "right_eyeball"):
        sel[masks[k]] = False
    fm = sel[f].all(1)
    # en büyük bağlı parça
    ff = f[fm]
    e = np.concatenate([ff[:, [0, 1]], ff[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v))),
                                  directed=False)
    big = np.bincount(lab[ff[:, 0]]).argmax()
    keep = lab[ff[:, 0]] == big
    fidx = np.nonzero(fm)[0][keep]
    ff = f[fidx]
    verts = np.unique(ff)
    loc = -np.ones(len(v), int)
    loc[verts] = np.arange(len(verts))
    F = loc[ff]
    P = v[verts].astype(np.float64)

    loops = _boundary_loops(F)
    lens = [np.linalg.norm(P[lp] - P[np.roll(lp, -1)], axis=1).sum() for lp in loops]
    outer = loops[int(np.argmax(lens))]
    # delikleri (gözler, ağız) yelpazeyle kapat -> disk
    Pc, Fc = [P], [F]
    n = len(P)
    for k, lp in enumerate(loops):
        if lp is outer:
            continue
        Pc.append(P[lp].mean(0, keepdims=True))
        # yelpaze: sınır yönünün tersiyle (delik içi dolgu, komşu üçgenlerle tutarlı yön)
        Fc.append(np.stack([np.roll(lp, -1), lp, np.full(len(lp), n)], 1))
        n += 1
    P2, F2 = np.concatenate(Pc), np.concatenate(Fc)

    # dış sınır -> dikdörtgen (en x FACE_FRAC oranı), yay uzunluğuyla; çene altından başlar
    start = int(np.argmin(P[outer, 1]))
    outer = np.roll(outer, -start)
    # yön: önden bakışta (x, y) saat yönünün tersi olsun
    xy = P[outer][:, :2]
    if np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]) < 0:
        outer = np.concatenate([outer[:1], outer[1:][::-1]])
    seg = np.linalg.norm(P[outer] - P[np.roll(outer, -1)], axis=1)
    s = np.concatenate([[0], np.cumsum(seg)[:-1]]) / seg.sum()
    W, H = 1.0, 1.0  # birim karede çöz, sonra yerleştir
    per = 2 * (W + H)
    d = (s * per + W / 2) % per  # alt kenarın ortasından başla
    bu = np.empty((len(outer), 2))
    for i, t in enumerate(d):
        if t < W:
            bu[i] = (t, 0)
        elif t < W + H:
            bu[i] = (W, t - W)
        elif t < 2 * W + H:
            bu[i] = (W - (t - W - H), H)
        else:
            bu[i] = (0, H - (t - 2 * W - H))

    r, c, w0 = _mean_value_weights(P2, F2)
    N = len(P2)
    is_b = np.zeros(N, bool)
    is_b[outer] = True
    inner = np.nonzero(~is_b)[0]
    real = np.arange(len(F2)) < len(F)  # yelpaze üçgenleri gerilme hesabına girmez
    A3 = 0.5 * np.linalg.norm(np.cross(P2[F2[:, 1]] - P2[F2[:, 0]], P2[F2[:, 2]] - P2[F2[:, 0]]), axis=1)

    def solve(w):
        Wm = coo_matrix((w, (r, c)), shape=(N, N)).tocsr()
        L = (coo_matrix((np.asarray(Wm.sum(1)).ravel(), (np.arange(N), np.arange(N))), shape=(N, N)) - Wm).tocsr()
        UV = np.zeros((N, 2))
        UV[outer] = bu
        rhs = -L[inner][:, outer] @ bu
        A = L[inner][:, inner].tocsc()
        UV[inner, 0] = spsolve(A, rhs[:, 0])
        UV[inner, 1] = spsolve(A, rhs[:, 1])
        return UV

    # Gerilme azaltma (Yoshizawa vd. 2004): sıkışan bölgelere (burun) giden ağırlıklar düşürülür,
    # o bölge haritada genişler. Ağırlıklar pozitif kaldığından gömme geçerli kalır.
    w = w0.copy()
    UV = solve(w)
    for _ in range(STRETCH_ITERS):
        T = UV[F2]
        Auv = 0.5 * np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1])
                           - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1]))
        sig_f = np.sqrt((A3 / A3[real].sum()) / np.maximum(Auv / Auv[real].sum(), 1e-12))
        sig_f[~real] = 1.0
        acc = np.zeros(N)
        cnt = np.zeros(N)
        for k in range(3):
            np.add.at(acc, F2[:, k], sig_f ** 2 * A3)
            np.add.at(cnt, F2[:, k], A3)
        sig_v = np.sqrt(acc / np.maximum(cnt, 1e-12))
        w = w / np.clip(sig_v[c], 0.2, 5.0) ** STRETCH_ETA
        UV = solve(w)
    uv = UV[:len(P)]
    tri = uv[F]
    area = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - \
           (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1])
    flips = int((np.sign(area) != np.sign(np.median(area))).sum())
    fmask = np.zeros(len(f), bool)
    fmask[fidx] = True
    return verts, uv, fmask, flips, len(loops) - 1


def _shelf_pack(charts, W, H):
    """charts: [(uv (n,2), ...)] -> her parça için (ölçek, öteleme); tek tip ölçek ikili aramayla en büyük."""
    boxes = [(c.min(0), c.max(0) - c.min(0)) for c in charts]
    order = np.argsort([-b[1][1] for b in boxes])

    def place(scale):
        pos = [None] * len(boxes)
        x = y = row_h = 0.0
        for k in order:
            bw, bh = boxes[k][1] * scale
            if x + bw + PAD > W:
                x, y = 0.0, y + row_h + PAD
                row_h = 0.0
            if y + bh > H or bw + PAD > W:
                return None
            pos[k] = (x, y)
            x += bw + PAD
            row_h = max(row_h, bh)
        return pos

    lo, hi = 1e-3, 10.0
    for _ in range(40):
        mid = (lo + hi) / 2
        (lo, hi) = (mid, hi) if place(mid) is not None else (lo, mid)
    return lo, place(lo), boxes


def build_uv_atlas(log=print):
    import xatlas
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    flame = FLAME()
    v = flame.v_template.numpy().astype(np.float64)
    f = flame.faces.astype(np.int64)
    masks = load_masks()

    fverts, fuv, fmask, flips, holes = _face_chart(v, f, masks)
    log(f"yüz haritası: {len(fverts)} köşe, {fmask.sum()} üçgen, {holes} delik kapatıldı, dönen üçgen {flips}")

    # geri kalanı xatlas ile
    rf = f[~fmask]
    rverts = np.unique(rf)
    loc = -np.ones(len(v), int)
    loc[rverts] = np.arange(len(rverts))
    vr = v.copy()
    for k, sc in REST_SCALE.items():
        idx = masks[k]
        c0 = v[idx].mean(0)
        vr[idx] = c0 + (v[idx] - c0) * sc
    atlas = xatlas.Atlas()
    atlas.add_mesh(vr[rverts].astype(np.float32), loc[rf].astype(np.uint32))
    atlas.generate()
    rvmap, rind, ruv = atlas[0]
    rvmap = rverts[rvmap]
    # xatlas parçalarını (bağlı bileşenler) sağ şeride yeniden paketle
    nA = len(rvmap)
    g = coo_matrix((np.ones(len(rind) * 3), (np.repeat(rind[:, 0], 3), rind.ravel())), shape=(nA, nA))
    _, comp = connected_components(g, directed=False)
    charts = [ruv[comp == k].astype(np.float64) for k in range(comp.max() + 1)]
    x0 = FACE_FRAC + PAD
    sw, sh = 1.0 - x0 - PAD, 1.0 - 2 * PAD
    # parçaları, 3B boyutlarıyla orantılı tutmak için xatlas uv'sini olduğu gibi ölçekle
    scale, pos, boxes = _shelf_pack(charts, sw, sh)
    ruv2 = np.zeros_like(ruv, dtype=np.float64)
    for k, (bmin, _) in enumerate(boxes):
        sel = comp == k
        ruv2[sel] = (ruv[sel] - bmin) * scale + np.array(pos[k]) + [x0, PAD]

    # yüz haritası: sol bölge, en-boy oranı korunmadan dikdörtgene yerleşir
    fuv2 = fuv * [FACE_FRAC - 2 * PAD, 1 - 2 * PAD] + PAD

    vmap = np.concatenate([fverts, rvmap])
    uvs = np.concatenate([fuv2, ruv2]).astype(np.float32)
    floc = -np.ones(len(v), int)
    floc[fverts] = np.arange(len(fverts))
    faces = np.concatenate([floc[f[fmask]], rind.astype(np.int64) + len(fverts)])
    np.savez(UV_CACHE, vmap=vmap.astype(np.int64), faces=faces.astype(np.int64), uvs=uvs)
    _raster_cache().unlink(missing_ok=True)  # atlas değişti: texel rasteri yeniden hesaplanmalı
    log(f"atlas: {len(vmap)} köşe, sağ şeritte {len(charts)} parça (ölçek {scale:.3f})")
    global _cached
    _cached = None
    return load_uv_atlas()


_cached = None


def _raster_cache():
    return CACHE / f"uv_raster_v{UV_VERSION}_{TEX_SIZE}.npz"


REGION_PBR_CACHE = CACHE / f"region_pbr_v{UV_VERSION}_512.png"


def get_region_pbr_path():
    """Kanonik FLAME maskelerinden 512x512 bölgesel PBR haritası (R: mikro-bump maskesi, G: roughness)."""
    if REGION_PBR_CACHE.exists():
        return REGION_PBR_CACHE
    import cv2
    from PIL import Image

    uv = load_uv_atlas()
    flame = FLAME()
    vt = flame.v_template.numpy().astype(np.float64)
    n = len(vt)
    m = load_masks()
    faces = flame.faces.astype(np.int64)

    # Komşuluk grafı (3 iterasyon yumuşatma için)
    from scipy.sparse import coo_matrix

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
    adj = coo_matrix((np.ones(len(edges), np.float32), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(adj.sum(1)).ravel().astype(np.float32), 1.0)

    def _mask(k):
        b = np.zeros(n, bool)
        b[m[k]] = True
        return b

    eye_ball = _mask("left_eyeball") | _mask("right_eyeball")
    eye_reg = _mask("eye_region") & ~eye_ball
    lips = _mask("lips")
    nose = _mask("nose")
    scalp = _mask("scalp")
    neck = _mask("neck")
    ears = _mask("left_ear") | _mask("right_ear")
    face = _mask("face") & ~scalp

    # R: mikro-bump maskesi (yalnız saf yüz/burun teni = 1.0; dudak, göz, göz çevresi, saç = 0.0)
    bump_v = (face & ~eye_ball & ~eye_reg & ~lips & ~ears).astype(np.float32)
    # G: fiziksel roughness (cilt 0.72, burun 0.68, dudak 0.64, göz küresi 0.34, göz çevresi 0.78, saç/kulak/boyun 0.88)
    rough_v = np.full(n, 0.72, np.float32)
    rough_v[nose] = 0.68
    rough_v[lips] = 0.64
    rough_v[eye_reg] = 0.78
    rough_v[ears | neck | scalp] = 0.88
    rough_v[eye_ball] = 0.34

    # Göz küresini izole tutup cilt/dudak/göz çevresi geçişlerini yumuşat
    non_eye = (~eye_ball).astype(np.float32)
    adj_ne = adj.multiply(non_eye[:, None]).multiply(non_eye[None, :])
    deg_ne = np.maximum(np.asarray(adj_ne.sum(1)).ravel().astype(np.float32), 1.0)
    for _ in range(3):
        bump_v = 0.5 * bump_v + 0.5 * (adj @ bump_v) / deg
        r_s = 0.5 * rough_v + 0.5 * (adj_ne @ rough_v) / deg_ne
        rough_v = np.where(eye_ball, 0.34, r_s)

    S = 512
    xy = np.stack([uv["uvs"][:, 0] * S, (1.0 - uv["uvs"][:, 1]) * S], 1)
    fid, bary, _ = rasterize(xy, np.zeros(len(xy)), uv["faces"], S, S)
    valid = fid >= 0
    tv = uv["vmap"][uv["faces"][fid[valid]]]
    bv = bary[valid].astype(np.float32)

    img = np.zeros((S, S, 3), np.float32)
    img[..., 0] = 0.0
    img[..., 1] = 0.72
    img[..., 2] = 1.0
    r_vals = (bump_v[tv] * bv).sum(1)
    g_vals = (rough_v[tv] * bv).sum(1)
    img[valid, 0] = np.clip(r_vals, 0.0, 1.0)
    img[valid, 1] = np.clip(g_vals, 0.0, 1.0)

    # 6 px ada taşırma
    mask = valid.copy()
    for _ in range(6):
        mf = mask.astype(np.float32)
        den = cv2.boxFilter(mf, -1, (3, 3), normalize=False)
        num = cv2.boxFilter(img * mf[..., None], -1, (3, 3), normalize=False)
        grow = (~mask) & (den > 1e-4)
        if not grow.any():
            break
        img[grow] = num[grow] / den[grow, None]
        mask |= grow

    out_u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(out_u8).save(REGION_PBR_CACHE)
    return REGION_PBR_CACHE


def load_uv_atlas():
    """vmap: atlas köşesi -> FLAME köşesi, faces: atlas üçgenleri, uvs: (A,2) [0,1] (v yukarı)."""
    global _cached
    if _cached is not None:
        return _cached
    if not UV_CACHE.exists():
        return build_uv_atlas()
    d = np.load(UV_CACHE)
    uv = {k: d[k] for k in d.files}
    # Doku uzayı rasteri: her texel hangi atlas üçgeninde, hangi ağırlıklarla
    rcache = _raster_cache()
    if rcache.exists():
        r = np.load(rcache)
        uv["tex_fid"], uv["tex_bary"] = r["fid"], r["bary"]
    else:
        xy = np.stack([uv["uvs"][:, 0] * TEX_SIZE, (1 - uv["uvs"][:, 1]) * TEX_SIZE], 1)
        fid, bary, _ = rasterize(xy, np.zeros(len(xy)), uv["faces"], TEX_SIZE, TEX_SIZE)
        np.savez(rcache, fid=fid, bary=bary)
        uv["tex_fid"], uv["tex_bary"] = fid, bary
    _cached = uv
    return uv


if __name__ == "__main__":
    import time

    t = time.time()
    if UV_CACHE.exists():
        UV_CACHE.unlink()
    uv = build_uv_atlas()
    cov = (uv["tex_fid"] >= 0).mean()
    print(f"atlas köşe={len(uv['vmap'])} üçgen={len(uv['faces'])} doluluk={cov:.2%} süre={time.time()-t:.1f}s")
