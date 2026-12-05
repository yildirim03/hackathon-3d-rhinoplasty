"""Fotoğrafları UV atlasına izdüşürüp harmanlayarak ten dokusu çıkarır; GLB dışa aktarır."""
import io

import cv2
import numpy as np

from .config import TEX_SIZE
from .flame import vertex_normals
from .raster import rasterize

VIS_EPS = 0.004  # m; görünürlük derinlik toleransı
ZBUF_SIDE = 768
BAND_SIGMA = 3.0   # texel; bu ölçeğin altı (gözenek, kaş, kirpik) yüksek frekans bandı sayılır
HIGH_POWER = 8     # yüksek bant ağırlığı w**8: pratikte en dik bakan görünüm kazanır, hayalet olmaz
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
    x = np.clip(px[:, 0] - 0.5, 0, W - 1.001)
    y = np.clip(px[:, 1] - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return ((im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx) * (1 - fy)
            + (im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx) * fy).astype(np.float64)


def push_pull(img, w, min_w=1e-3):
    """Ağırlığı düşük texelleri komşulardan doldurur (piramit)."""
    levels = [(img * w[..., None], w)]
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


def _norm_blur(img, vf, sigma):
    den = cv2.GaussianBlur(vf, (0, 0), sigma)[..., None]
    return cv2.GaussianBlur(img * vf[..., None], (0, 0), sigma) / np.maximum(den, 1e-4)


_region_cache = {}


def _texel_regions(uv, F):
    """Her geçerli texel için (bölge, yüz_mü). bölge: 1 = kafa üstü/arkası (saç), 2 = göz küresi,
    0 = diğer (ten). yüz_mü: alın-çene arası yüz yüzeyi; buraya fotoğraftaki saç pikselleri yazılmaz."""
    if "r" not in _region_cache:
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
        tv = uv["vmap"][F]  # üçgenin üç köşesi de yüzdeyse
        _region_cache["r"] = (lab[tv[:, 0]], face[tv].all(1))
    return _region_cache["r"]


def _feather(vis, valid, vf_blur):
    """İkili görünürlüğü (örtme, maske, saç reddi) atlas uzayında yumuşak ağırlığa çevirir: sınırda 0,
    ~2 sigma içeride 1. Sert kesik (derinlik tamponu pikselleri) göz kapağı gibi yerlerde basamaklı
    çizgi bırakıyordu; sınırdaki, örten nesnenin rengine bulaşmış pikseller de böylece dışarıda kalır."""
    V = np.zeros(valid.shape, np.float32)
    V[valid] = vis
    f = cv2.GaussianBlur(V, (0, 0), VIS_FEATHER) / np.maximum(vf_blur, 1e-4)
    return np.clip(2.0 * f[valid] - 1.0, 0, 1) * vis


def _multiband(cols, ws, valid):
    """İki bantlı harmanlama (atlas uzayında). Alçak bant yumuşak ağırlıklarla karışır: görünümler arası
    renk/ışık geçişi dikiş bırakmaz. Yüksek bant keskin ağırlıklarla neredeyse tek görünümden gelir:
    hafif hizalama hatası kaş/kirpik gibi ayrıntıyı ikilemez."""
    shp = valid.shape
    low = np.zeros(shp + (3,), np.float32)
    high = np.zeros(shp + (3,), np.float32)
    wl = np.zeros(shp, np.float32)
    wh = np.zeros(shp, np.float32)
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
        sh = Wi ** HIGH_POWER
        high += H * sh[..., None]
        wh += sh
    out = low / np.maximum(wl, 1e-8)[..., None] + high / np.maximum(wh, 1e-20)[..., None]
    return out[valid].astype(np.float64)


def bake(verts, faces, cams, images, uv, masks=None, hair_color=None, hair_masks=None, log=print):
    A = verts[uv["vmap"]]
    af = uv["faces"]
    vn = vertex_normals(verts, faces)[uv["vmap"]]
    fid = uv["tex_fid"]
    valid = fid >= 0
    F = af[fid[valid]]
    B = uv["tex_bary"][valid].astype(np.float64)
    P = (A[F] * B[..., None]).sum(1)
    N = (vn[F] * B[..., None]).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    region, face_tx = _texel_regions(uv, F)  # region: 0 ten, 1 saç bölgesi

    vf_blur = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), VIS_FEATHER)
    cols, ws = [], []
    for vi, (cam, img) in enumerate(zip(cams, images)):
        px, depth = cam.project(P)
        inside = (px[:, 0] >= 1) & (px[:, 1] >= 1) & (px[:, 0] < cam.W - 2) & (px[:, 1] < cam.H - 2)
        vis = _visible(cam, verts, faces, px, depth) & inside
        if masks is not None:
            m = masks[vi]
            xi = np.clip(px[:, 0].astype(int), 0, cam.W - 1)
            yi = np.clip(px[:, 1].astype(int), 0, cam.H - 1)
            vis &= m[yi, xi]
        if hair_masks is not None:
            hm = cv2.dilate(hair_masks[vi].astype(np.uint8), np.ones((2 * HAIR_DILATE + 1,) * 2, np.uint8))
            xi = np.clip(px[:, 0].astype(int), 0, cam.W - 1)
            yi = np.clip(px[:, 1].astype(int), 0, cam.H - 1)
            hit = face_tx & (hm[yi, xi] > 0) & vis
            vis &= ~hit
            if hit.any():
                log(f"görünüm {vi}: {hit.sum()} yüz texeline saç yazılmadı")
        d = cam.center()[None] - P
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cos = (N * d).sum(1)
        w = np.clip((cos - 0.15) / 0.85, 0, 1) ** 4 * _feather(vis, valid, vf_blur)
        cols.append(_bilinear(img, px))
        ws.append(w)

    # Görünümler arası renk/pozlama eşitleme (ön görünüme göre)
    for i in range(1, len(cols)):
        both = (ws[0] > 0.2) & (ws[i] > 0.2)
        if both.sum() > 500:
            g = np.median(cols[0][both], 0) / np.maximum(np.median(cols[i][both], 0), 1)
            g = np.clip(g, 0.7, 1.4)
            cols[i] = np.clip(cols[i] * g, 0, 255)
            log(f"görünüm {i} renk kazancı: {np.round(g, 3).tolist()}")

    Wsum = np.sum(ws, 0)
    C = _multiband(cols, ws, valid)

    tex = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.float32)
    wt = np.zeros((TEX_SIZE, TEX_SIZE), np.float32)
    tex[valid] = C
    wt[valid] = np.clip(Wsum / 0.05, 0, 1)  # az görülen texeller yumuşakça komşulardan dolsun
    out = push_pull(tex, wt)

    # Görülmeyen bölgeler (ense, kafa üstü): bölgeye göre tek renk -> UV parçaları arasında yama izi olmaz
    seen = Wsum > 0.3
    skin = np.median(C[seen & (region == 0)], 0) if (seen & (region == 0)).sum() > 100 else np.median(C[seen], 0)
    if hair_color is not None:
        hair = np.asarray(hair_color, dtype=np.float64)
    else:
        hair = np.median(C[seen & (region == 1)], 0) if (seen & (region == 1)).sum() > 100 else skin
    fill = np.zeros_like(out)
    fill[valid] = np.where(region[:, None] == 1, hair, skin)
    fill = push_pull(fill, valid.astype(np.float32))
    vf = valid.astype(np.float32)
    a = gutter_alpha(wt, valid)
    # Göz küresinin fotoğraflarda göz kapağı altında kalan kısmı (modelde kapak açıklığı biraz geniş
    # olabiliyor) ten rengiyle değil, göz küresinin görülen kısmından (push-pull) dolar
    eye = np.zeros(valid.shape, bool)
    eye[valid] = region == 2
    a = np.where(eye, 1.0, a)[..., None]
    out = a * out + (1 - a) * _norm_blur(fill, vf, 3)
    # Kenar taşırma: atlas dışı texeller en yakın adanın rengini alır (mipmap/bilinear sızıntısı olmaz)
    out = push_pull(out, vf)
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
