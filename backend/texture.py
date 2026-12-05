"""Fotoğrafları UV atlasına izdüşürüp harmanlayarak ten dokusu çıkarır; GLB dışa aktarır."""
import cv2
import numpy as np

from .config import TEX_SIZE
from .flame import vertex_normals
from .raster import rasterize

VIS_EPS = 0.004  # m; görünürlük derinlik toleransı
ZBUF_SIDE = 768
BAND_SIGMA = 3.0   # texel; bu ölçeğin altı (gözenek, kaş, kirpik) yüksek frekans bandı sayılır
HIGH_POWER = 8     # yüksek bant ağırlığı (maksimuma göre normalize): hayalet olmaz, eğik açıda sönmez
HAIR_DILATE = 5    # px; yüz texellerine saç kenarı da yazılmasın
VIS_FEATHER = 4.0  # texel; görünürlük/maske sınırında ağırlık bu ölçekte yumuşakça sıfıra iner


def _visible(cam, verts, faces, px, depth):
    s = ZBUF_SIDE / max(cam.W, cam.H)
    H, W = round(cam.H * s), round(cam.W * s)
    xy, z = cam.project(verts)
    _, _, zbuf = rasterize(xy * s, z, faces, H, W)
    # kenarlarda yanlış örtmeyi azaltmak için küçük min-olmayan pencere: en uzak değeri al
    zbuf = np.where(np.isinf(zbuf), 1e9, zbuf)
    zbuf = cv2.dilate(zbuf, np.ones((3, 3), np.uint8))
    xi = np.clip((px[:, 0] * s).astype(int), 0, W - 1)
    yi = np.clip((px[:, 1] * s).astype(int), 0, H - 1)
    return depth <= zbuf[yi, xi] + VIS_EPS


def _bilinear(img, px):
    H, W = img.shape[:2]
    x = np.clip(px[:, 0] - 0.5, 0, W - 1.001).astype(np.float32)
    y = np.clip(px[:, 1] - 0.5, 0, H - 1.001).astype(np.float32)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return ((im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx) * (1 - fy)
            + (im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx) * fy)


def push_pull(img, w, min_w=1e-3):
    """Ağırlığı düşük texelleri komşulardan doldurur (piramit)."""
    levels = [(img.astype(np.float32) * w[..., None].astype(np.float32), w.astype(np.float32))]
    while min(levels[-1][1].shape) > 1:
        ci, cw = levels[-1]
        h, wd = max(ci.shape[0] // 2, 1), max(ci.shape[1] // 2, 1)
        levels.append((cv2.resize(ci, (wd, h), interpolation=cv2.INTER_AREA),
                       cv2.resize(cw, (wd, h), interpolation=cv2.INTER_AREA)))
    ci, cw = levels[-1]
    col = ci / np.maximum(cw, min_w)[..., None]
    for li in range(len(levels) - 2, -1, -1):
        ci, cw = levels[li]
        up = cv2.resize(col, (cw.shape[1], cw.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(cw, 0, 1)[..., None]
        own = ci / np.maximum(cw, min_w)[..., None]
        col = a * own + (1 - a) * up
    return col


def gutter_alpha(wt, valid, sigma=6.0):
    """Görülen doku ile bölge dolgusu arasındaki geçiş ağırlığı. Normalize konvolüsyon: bulanıklık
    yalnız atlas içi texellerden hesaplanır, ada kenarındaki boş texeller tam görünen texeli soldurmaz."""
    vf = valid.astype(np.float32)
    den = cv2.GaussianBlur(vf, (0, 0), sigma)
    return np.clip(cv2.GaussianBlur(wt * vf, (0, 0), sigma) / np.maximum(den, 1e-4) * 1.5, 0, 1)


_region_cache = {}
_noise_cache = {}


def _texel_regions(uv, F, B):
    """Her geçerli texel için (bölge, yüz_mü, saç_reddi_mü, hair_prob).
    bölge: 1 = kafa üstü/arkası (saç), 2 = göz küresi, 0 = diğer (ten).
    hair_prob: saç ve ten/ense bölgesi arasında 3B mesafeye dayalı yumuşak geçiş (0..1)."""
    if "r" not in _region_cache:
        from scipy.spatial import cKDTree

        from .fit import get_flame
        from .flame import load_masks

        m = load_masks()
        n = int(uv["vmap"].max()) + 1
        lab = np.zeros(n, np.int8)
        lab[m["scalp"]] = 1
        lab[m["left_eyeball"]] = 2
        lab[m["right_eyeball"]] = 2
        face = np.zeros(n, bool)
        face[m["face"]] = True
        face[m["scalp"]] = False

        vt = get_flame().v_template.cpu().numpy().astype(np.float64)
        scalp_pure = np.setdiff1d(m["scalp"], m["neck"])
        skin_base = np.unique(np.concatenate([m["face"], m["neck"], m["left_ear"], m["right_ear"]]))
        ear_v = np.unique(np.concatenate([m["left_ear"], m["right_ear"]]))
        d_hair, _ = cKDTree(vt[scalp_pure]).query(vt)
        d_skin, _ = cKDTree(vt[skin_base]).query(vt)
        d_ear, _ = cKDTree(vt[ear_v]).query(vt)
        t = np.clip((d_skin - d_hair + 0.010) / 0.020, 0.0, 1.0)
        hp_v = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        hp_v[scalp_pure] = np.maximum(hp_v[scalp_pure], 0.95)
        hp_v[m["left_eyeball"]] = 0.0
        hp_v[m["right_eyeball"]] = 0.0
        hp_v[m["face"]] = np.minimum(hp_v[m["face"]], 0.35)

        inner_face = face & (d_hair > 0.018) & (d_ear > 0.020)
        tv = uv["vmap"][F]
        hair_prob = (hp_v[tv] * B).sum(1).astype(np.float32)
        _region_cache["r"] = (lab[tv[:, 0]], face[tv].all(1), inner_face[tv].all(1), hair_prob)
    return _region_cache["r"]


def _feather(vis, valid, vf_blur):
    """İkili görünürlüğü (örtme, maske, saç reddi) atlas uzayında yumuşak ağırlığa çevirir: sınırda 0,
    ~2 sigma içeride 1."""
    V = np.zeros(valid.shape, np.float32)
    V[valid] = vis
    f = cv2.GaussianBlur(V, (0, 0), VIS_FEATHER) / np.maximum(vf_blur, 1e-4)
    return np.clip(2.0 * f[valid] - 1.0, 0, 1) * vis


def _equalize_views(cols, ws, log):
    """Görünümler arası küresel renk/pozlama eşitleme (ön görünüme göre)."""
    for i in range(1, len(cols)):
        both = (ws[0] > 0.2) & (ws[i] > 0.2)
        if both.sum() > 500:
            g = np.median(cols[0][both][::8], 0) / np.maximum(np.median(cols[i][both][::8], 0), 1.0)
            g = np.clip(g, 0.75, 1.35).astype(np.float32)
            cols[i] = np.clip(cols[i] * g, 0, 255)
            log(f"görünüm {i} renk kazancı: {np.round(g, 3).tolist()}")


def _multiband(cols, ws, valid):
    """İki bantlı harmanlama (atlas uzayında). Alçak bant yumuşak ağırlıklarla karışır: görünümler arası
    renk/ışık geçişi dikiş bırakmaz. Yüksek bant maksimuma göre normalize keskin ağırlıkla gelir:
    kaş/kirpik ikilenmez, eğik açılarda float32 underflow yaşanmaz."""
    shp = valid.shape
    low = np.zeros(shp + (3,), np.float32)
    high = np.zeros(shp + (3,), np.float32)
    wl = np.zeros(shp, np.float32)
    wh = np.zeros(shp, np.float32)
    Wmax = np.zeros(shp, np.float32)
    Wmax[valid] = np.maximum.reduce(ws).astype(np.float32)
    for c, w in zip(cols, ws):
        T = np.zeros(shp + (3,), np.float32)
        Wi = np.zeros(shp, np.float32)
        T[valid] = c
        Wi[valid] = w
        m = (Wi > 0).astype(np.float32)
        den = cv2.GaussianBlur(m, (0, 0), BAND_SIGMA)[..., None]
        L = cv2.GaussianBlur(T * m[..., None], (0, 0), BAND_SIGMA) / np.maximum(den, 1e-4)
        H = (T - L) * m[..., None]
        low += L * Wi[..., None]
        wl += Wi
        sh = ((Wi / np.maximum(Wmax, 1e-6)) ** HIGH_POWER) * m
        high += H * sh[..., None]
        wh += sh
    out = low / np.maximum(wl, 1e-8)[..., None] + high / np.maximum(wh, 1e-12)[..., None]
    return out[valid].astype(np.float32)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _delight_face(C, N, seen, face_tx, region):
    """Hafif 2. derece Spherical Harmonics (SH) aydınlatma dengeleme + sürekli parlama yumuşatma."""
    fit_mask = seen & face_tx
    if fit_mask.sum() < 500:
        return C
    Y_all = 0.299 * C[:, 0] + 0.587 * C[:, 1] + 0.114 * C[:, 2]
    lo, hi = np.percentile(Y_all[fit_mask], [25, 92])
    sel = fit_mask & (Y_all >= lo) & (Y_all <= hi)
    if sel.sum() < 300:
        return C

    def sh_basis(n):
        nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]
        return np.stack([
            np.ones_like(nx), nx, ny, nz,
            nx * ny, nx * nz, ny * nz,
            nx * nx - ny * ny, 3.0 * nz * nz - 1.0,
        ], axis=1)

    idx = np.nonzero(sel)[0]
    idx = idx[::max(1, len(idx) // 50000)]
    B_sel = sh_basis(N[idx]).astype(np.float32)
    A_mat = B_sel.T @ B_sel + 1e-4 * np.eye(9, dtype=np.float32)
    coef = np.linalg.solve(A_mat, B_sel.T @ Y_all[idx].astype(np.float32))

    ten = region == 0
    if not ten.any():
        return C
    pred = sh_basis(N[ten]).astype(np.float32) @ coef
    fit_idx = np.nonzero(fit_mask)[0][::8]
    med = float(np.median(sh_basis(N[fit_idx]).astype(np.float32) @ coef))
    if med > 1e-3:
        ratio = np.clip(pred / med, 0.82, 1.22).astype(np.float32)
        C[ten] = np.clip(C[ten] / (ratio[:, None] ** 0.38), 0, 255)

    # Sürekli yumuşak parlama yumuşatma (eşik basamağı olmadan)
    C_ten = C[ten]
    Y_ten = 0.299 * C_ten[:, 0] + 0.587 * C_ten[:, 1] + 0.114 * C_ten[:, 2]
    y92 = float(np.percentile((0.299 * C[:, 0] + 0.587 * C[:, 1] + 0.114 * C[:, 2])[fit_mask], 92))
    mx = C_ten.max(1)
    mn = C_ten.min(1)
    sat = (mx - mn) / (mx + 1.0)
    k = _smoothstep(0.0, 18.0, Y_ten - y92) * _smoothstep(0.32, 0.16, sat)
    Y_new = Y_ten - 0.42 * k * np.maximum(Y_ten - y92, 0.0)
    C[ten] = np.clip(C_ten * (Y_new / np.maximum(Y_ten, 1.0))[:, None], 0, 255)
    return C


def _tile_blur_256(arr, sx, sy):
    tiled = np.tile(arr, (3, 3))
    blurred = cv2.GaussianBlur(tiled, (0, 0), sigmaX=sx, sigmaY=sy)
    return blurred[256:512, 256:512]


def _get_noise_textures():
    if "h" not in _noise_cache:
        rng = np.random.default_rng(42)
        n1 = _tile_blur_256(rng.standard_normal((256, 256)).astype(np.float32), 0.9, 9.0)
        n2 = _tile_blur_256(rng.standard_normal((256, 256)).astype(np.float32), 3.5, 18.0)
        h_tex = 0.65 * (n1 / (n1.std() + 1e-6)) + 0.35 * (n2 / (n2.std() + 1e-6))
        s_raw = _tile_blur_256(rng.standard_normal((256, 256)).astype(np.float32), 1.3, 1.3)
        s_tex = (s_raw / (s_raw.std() + 1e-6)) * 2.5
        _noise_cache["h"] = h_tex.astype(np.float32)
        _noise_cache["s"] = s_tex.astype(np.float32)
    return _noise_cache["h"], _noise_cache["s"]


def _sample_wrap_256(tex, u, v):
    x = np.mod(u * 256.0, 256.0).astype(np.float32)
    y = np.mod(v * 256.0, 256.0).astype(np.float32)
    x0 = np.floor(x).astype(np.int32) & 255
    y0 = np.floor(y).astype(np.int32) & 255
    x1 = (x0 + 1) & 255
    y1 = (y0 + 1) & 255
    fx = x - np.floor(x)
    fy = y - np.floor(y)
    return ((tex[y0, x0] * (1.0 - fx) + tex[y0, x1] * fx) * (1.0 - fy)
            + (tex[y1, x0] * (1.0 - fx) + tex[y1, x1] * fx) * fy)


def _synth_back_fill(P, hair_prob, skin, hair_palette):
    """Kafanın arkasındaki ve kenarlarındaki görünmeyen bölgeler için 3B-dikişsiz otomatik dolgu:
    anizotropik saç gürültüsüyle doğal saç telleri + ense geçişi + organik mikro ten dokusu."""
    c = P.mean(0)
    d = P - c
    r = np.linalg.norm(d, axis=1) + 1e-8
    az = np.arctan2(d[:, 0], d[:, 2])
    el = np.arcsin(np.clip(d[:, 1] / r, -1.0, 1.0))

    u = (az / (2.0 * np.pi) + 0.5) % 1.0
    v = np.clip(el / np.pi + 0.5, 0.0, 0.999)
    h_noise, s_noise = _get_noise_textures()

    skin_micro = _sample_wrap_256(s_noise, (u * 3.0) % 1.0, (v * 3.0) % 1.0)
    skin_tex = np.clip(skin[None, :] + skin_micro[:, None], 0, 255).astype(np.float32)

    if hair_palette is not None:
        hp_arr = np.asarray(hair_palette, dtype=np.float32)
        dark, mid, light = hp_arr[0], hp_arr[1], hp_arr[2]

        h_val = _sample_wrap_256(h_noise, (u * 2.5) % 1.0, (v * 1.5) % 1.0)
        t = np.clip(0.5 + 0.22 * h_val, 0.0, 1.0).astype(np.float32)
        ao = np.clip(0.88 + 0.12 * el, 0.80, 1.0).astype(np.float32)
        low_col = dark[None, :] + (t[:, None] / 0.5) * (mid - dark)[None, :]
        high_col = mid[None, :] + ((t[:, None] - 0.5) / 0.5) * (light - mid)[None, :]
        hair_tex = np.where(t[:, None] < 0.5, low_col, high_col) * ao[:, None]
        hp = hair_prob[:, None]
    else:
        hair_tex = skin_tex
        hp = np.zeros((len(P), 1), np.float32)

    return np.clip(hp * hair_tex + (1.0 - hp) * skin_tex, 0, 255).astype(np.float32)


def bake(verts, faces, cams, images, uv, masks=None, hair_color=None, hair_palette=None, hair_masks=None, log=print):
    A = verts[uv["vmap"]].astype(np.float32)
    af = uv["faces"]
    vn = vertex_normals(verts, faces)[uv["vmap"]].astype(np.float32)
    fid = uv["tex_fid"]
    valid = fid >= 0
    F = af[fid[valid]]
    B = uv["tex_bary"][valid].astype(np.float32)
    P = (A[F] * B[..., None]).sum(1)
    N = (vn[F] * B[..., None]).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    region, face_tx, reject_hair_tx, hair_prob = _texel_regions(uv, F, B)

    vf_blur = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), VIS_FEATHER)
    cols, vis_raw_list, vis_nohair_list, cos_w_list = [], [], [], []
    for vi, (cam, img) in enumerate(zip(cams, images)):
        px, depth = cam.project(P)
        inside = (px[:, 0] >= 1) & (px[:, 1] >= 1) & (px[:, 0] < cam.W - 2) & (px[:, 1] < cam.H - 2)
        vis_raw = _visible(cam, verts, faces, px, depth) & inside
        if masks is not None:
            m = masks[vi]
            xi = np.clip(px[:, 0].astype(int), 0, cam.W - 1)
            yi = np.clip(px[:, 1].astype(int), 0, cam.H - 1)
            vis_raw &= m[yi, xi]
        vis_nohair = vis_raw.copy()
        if hair_masks is not None:
            hm = cv2.dilate(hair_masks[vi].astype(np.uint8), np.ones((2 * HAIR_DILATE + 1,) * 2, np.uint8))
            xi = np.clip(px[:, 0].astype(int), 0, cam.W - 1)
            yi = np.clip(px[:, 1].astype(int), 0, cam.H - 1)
            hit = reject_hair_tx & (hm[yi, xi] > 0) & vis_raw
            vis_nohair &= ~hit
            if hit.any():
                log(f"görünüm {vi}: {hit.sum()} yüz texeline saç yazılmadı")
        d = (cam.center()[None] - P).astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        cos = (N * d).sum(1)
        cos_w_list.append(np.clip((cos - 0.15) / 0.85, 0, 1) ** 4)
        vis_raw_list.append(vis_raw)
        vis_nohair_list.append(vis_nohair)
        cols.append(_bilinear(img, px))

    any_skin = np.any(vis_nohair_list, axis=0)
    ws = []
    for vi in range(len(cams)):
        vis = np.where(any_skin, vis_nohair_list[vi], vis_raw_list[vi])
        ws.append((cos_w_list[vi] * _feather(vis, valid, vf_blur)).astype(np.float32))

    _equalize_views(cols, ws, log)

    Wsum = np.sum(ws, 0)
    C = _multiband(cols, ws, valid)
    seen = Wsum > 0.3
    C = _delight_face(C, N, seen, face_tx, region)

    tex = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.float32)
    wt = np.zeros((TEX_SIZE, TEX_SIZE), np.float32)
    tex[valid] = C
    wt[valid] = np.clip(Wsum / 0.05, 0, 1)  # az görülen texeller yumuşakça komşulardan dolsun
    out = push_pull(tex, wt)

    # Görülmeyen bölgeler (ense, kafa üstü, kulak arkası): 3B-dikişsiz otomatik saç + ten dolgusu
    skin = np.median(C[seen & (region == 0)], 0) if (seen & (region == 0)).sum() > 100 else np.median(C[seen], 0)
    if hair_palette is None and hair_color is not None:
        hc = np.asarray(hair_color, dtype=np.float32)
        hair_palette = np.stack([hc * 0.82, hc, np.clip(hc * 1.15, 0, 255)])
    fill_col = _synth_back_fill(P, hair_prob, skin, hair_palette)

    fill_full = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.float32)
    fill_full[valid] = fill_col
    vf = valid.astype(np.float32)
    fill_s = cv2.resize(fill_full, (512, 512), interpolation=cv2.INTER_AREA)
    vf_s = cv2.resize(vf, (512, 512), interpolation=cv2.INTER_AREA)
    fill_bg = cv2.resize(push_pull(fill_s, vf_s), (TEX_SIZE, TEX_SIZE), interpolation=cv2.INTER_LINEAR)
    fill_full = np.where(valid[..., None], fill_full, fill_bg)

    a = gutter_alpha(wt, valid)
    a_scalp = np.clip(
        cv2.GaussianBlur(wt * vf, (0, 0), 4.0) / np.maximum(cv2.GaussianBlur(vf, (0, 0), 4.0), 1e-4),
        0, 1,
    )
    scalp_map = np.zeros(valid.shape, bool)
    scalp_map[valid] = region == 1
    a = np.where(scalp_map, a_scalp, a)
    # Göz küresinin fotoğraflarda göz kapağı altında kalan kısmı ten rengiyle değil, göz küresinden dolar
    eye = np.zeros(valid.shape, bool)
    eye[valid] = region == 2
    a = np.where(eye, 1.0, a)[..., None]
    out = a * out + (1 - a) * fill_full

    # Kenar taşırma: atlas dışı texeller en yakın adanın rengini alır (valid texeller korunur)
    out_s = cv2.resize(out * vf[..., None], (512, 512), interpolation=cv2.INTER_AREA)
    vf_s2 = cv2.resize(vf, (512, 512), interpolation=cv2.INTER_AREA)
    pad_s = push_pull(out_s / np.maximum(vf_s2, 1e-4)[..., None], (vf_s2 > 0.05).astype(np.float32))
    pad_full = cv2.resize(pad_s, (TEX_SIZE, TEX_SIZE), interpolation=cv2.INTER_LINEAR)
    out = np.where(valid[..., None], out, pad_full)

    coverage = float((Wsum > 1e-3).mean())
    return np.clip(out, 0, 255).astype(np.uint8), coverage


def export_glb(verts, uv, tex_rgb) -> bytes:
    import trimesh
    from PIL import Image

    A = verts[uv["vmap"]]
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex_rgb),
                                              metallicFactor=0.0, roughnessFactor=0.75)
    vis = trimesh.visual.TextureVisuals(uv=uv["uvs"], material=mat)
    mesh = trimesh.Trimesh(vertices=A, faces=uv["faces"], visual=vis, process=False)
    return mesh.export(file_type="glb")
