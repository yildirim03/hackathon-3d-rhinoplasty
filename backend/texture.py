"""Fotoğrafları UV atlasına izdüşürüp harmanlayarak ten dokusu çıkarır; GLB dışa aktarır."""
import cv2
import numpy as np

from .config import TEX_SIZE, V_NOSE_TIP, V_SUBNASALE
from .flame import load_masks, vertex_normals
from .raster import rasterize
from .uvmap import FACE_FRAC

VIS_EPS = 0.004         # m; görünürlük derinlik toleransı (burun deliği/çene altı kesintilerini önler)
VIS_EPS_PROF = 0.002    # m; profil kameraları için daha sıkı derinlik toleransı (kenar taşmasını önler)
ZBUF_SIDE = 1024        # z-buffer çözünürlüğü
BAND_SIGMA_FACE = 10.0  # texel; yüz haritası alçak frekans bandı (alın/yanak geçişini dikişsiz eritir)
BAND_SIGMA_REST = 3.0   # texel; sağ şerit alçak frekans bandı (PAD=6 px içinde kalır)
HIGH_POWER = 8          # yüksek bant ağırlığı (maksimuma göre normalize): hayalet olmaz, eğik açıda sönmez
HAIR_DILATE = 5         # px; yüz texellerine saç kenarı da yazılmasın
VIS_FEATHER_FACE = 4.5  # texel; tek parça yüz haritasında görünürlük sınırı yumuşatma
VIS_FEATHER_REST = 3.0  # texel; sağ şerit adalarında yumuşatma (ortak dikişte dengeli geçiş)
PROFILE_NOSE_FULL = 0.35  # profilin burun ağırlığı bu değere ulaşınca o texelde profil baskın
# Burun deliği boşluğu: fotoğrafta delik içi gölgede (koyu) görünür; modelin delik iç yüzü ise çoğu fotoğrafta
# burun ucunun/kanadın tenine izdüşüyor ve ten rengiyle doluyordu: önden ve 45°'den "parlak beyaz delik" (6 kişide
# de). Boşluk, şablon burnun dış bükey zarfına uzaklıkla bulunur (delik içi 5–10 mm, kanat oluğu 1–2 mm) ve
# tenin koyu tonuna çekilir.
NOSTRIL_DEPTH = (0.0025, 0.005)  # zarf derinliği (m): bu aralıkta 0 -> 1
NOSTRIL_DARK = 0.03  # delik içi rengi = ten (doğrusal) x bu (neredeyse siyah)
NOSTRIL_MAX = 0.97  # en derin noktada karışım oranı
# kolumella orta şeridi karartılmaz: orta çizgiden bu aralıkta (m) karartma 0 -> 1. 2-4 mm kolumella yan
# duvarlarını kısmen karartıp alt görünümde iki delik arasında koyu çizgi bırakıyordu (kisi4)
COLUMELLA_KEEP = (0.0035, 0.0055)
COLUMELLA_BAND = 0.0045  # bu genişliğe kadar kolumella alt yüz aydınlatmasına girer
NOSTRIL_TOP = 0.012  # delik boşluğu uç seviyesinin bu kadar üstüne çıkar (önceki 2 mm, deliğin derin ortası açık kalıyordu)
# Burun alt yüzü (aşağı bakan ten: kolumella altı, kanat altları) fotoğraflarda üstten ışıkla gölgede kalır;
# bu gölge dokuya işlenince model kendi ışığıyla bir kez daha karartıp burun altında siyah bir şerit oluşuyordu.
# Alt yüz parlaklığı burnun ışık alan teninin parlaklığına doğru kaldırılır (renk tonu korunur).
UNDER_LIFT = 0.85  # 0: kapalı, 1: tam eşitle
UNDER_GAIN_MAX = 2.5
UNDER_FLOOR = 0.65  # alt yüz parlaklığının alt sınırı (ışık alan burun teninin oranı)
UNDER_FLOOR_GAIN_MAX = 8.0
UNDER_HUE = 0.8  # kaldırılan alt yüzde tonun ışık alan burun tenine çekilme oranı (0: eski davranış)
PROFILE_NOSE_DOM = 0.78   # profil baskınken ön/çapraz ağırlıklarının düşürülme oranı
PROFILE_SIDE_EYE_MM = 30.0  # göz küresine bu uzaklığın içinde profil yan dokusu kullanılmaz (+10 mm geçiş)
PROFILE_SIDE_NX = 0.55    # yüzey normalinin yana bakma eşiği: üstünde profil fotoğrafı yan yüz/kulak dokusuna katılır
# Burun çevresi (kanat tabanı, kolumella, delik kenarı) fotoğraflarda çok yatık görülür: model kenarı birkaç mm
# kayınca bıyık kılı ya da delik içi gölgesi burun tenine basılıyordu (laz/ahmet: kanat tabanında bıyık, abla2:
# kanat oluğunda siyah nokta). O görünümdeki burun teni medyanının bu oranından koyu ve yatık görülen örnek
# atılır, boşluk komşu burun teninden dolar (delik içi ayrıca karartılır).
NOSE_DARK_FRAC = 0.45
NOSE_DARK_COS = 0.45  # yalnız bu açıdan yatık görülen (normal-bakış cos < bu) koyu örnek atılır
# Profil fotoğrafı yan yüze katılırken kulağın çevresinde kullanılmaz: FLAME kulağı fotoğraftaki kulakla birkaç mm
# örtüşmeyince fotoğraftaki kulak kenarı çevreye ten rengi yay olarak basılıyordu (ahmet).
EAR_GUARD_MM = (6.0, 16.0)  # kulak köşelerine uzaklık: bu aralıkta 0 -> 1


def _build_srgb_luts():
    u = np.arange(256, dtype=np.float32) / 255.0
    srgb_to_lin = np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4).astype(np.float32)

    lin = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055)
    lin_to_srgb = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    return srgb_to_lin, lin_to_srgb


_SRGB_TO_LIN_LUT, _LIN_TO_SRGB_LUT = _build_srgb_luts()


def _lin_to_srgb(lin_img):
    idx = np.clip(np.round(lin_img * 4095.0), 0, 4095).astype(np.int32)
    return _LIN_TO_SRGB_LUT[idx]


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _visible(cam, verts, faces, px, depth, eps=VIS_EPS):
    s = ZBUF_SIDE / max(cam.W, cam.H)
    H, W = round(cam.H * s), round(cam.W * s)
    xy, z = cam.project(verts)
    _, _, zbuf = rasterize(xy * s, z, faces, H, W)
    # kenarlarda yanlış örtmeyi azaltmak için küçük min-olmayan pencere: en uzak değeri al
    zbuf = np.where(np.isinf(zbuf), 1e9, zbuf)
    zbuf = cv2.dilate(zbuf, np.ones((3, 3), np.uint8))
    xi = np.clip((px[:, 0] * s).astype(int), 0, W - 1)
    yi = np.clip((px[:, 1] * s).astype(int), 0, H - 1)
    return depth <= zbuf[yi, xi] + eps


def _bilinear(img, px):
    """Piksel merkezli çift doğrusal örnekleme (cv2.remap; eski numpy sürümüyle aynı sınır kırpması)."""
    H, W = img.shape[:2]
    x = np.clip(px[:, 0] - 0.5, 0, W - 1.001).astype(np.float32)
    y = np.clip(px[:, 1] - 0.5, 0, H - 1.001).astype(np.float32)
    im = img if img.dtype == np.float32 else img.astype(np.float32)
    out = []
    for i in range(0, len(x), 1 << 20):  # remap haritası en fazla 32767 genişlik: sütun parçaları
        xs, ys = x[i:i + (1 << 20)], y[i:i + (1 << 20)]
        n = len(xs)
        cols = 1024
        rows = -(-n // cols)
        pad = rows * cols - n
        mx = np.pad(xs, (0, pad)).reshape(rows, cols)
        my = np.pad(ys, (0, pad)).reshape(rows, cols)
        r = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(r.reshape(rows * cols, -1)[:n])
    res = np.concatenate(out)
    return res if im.ndim == 3 else res[:, 0]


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


def gutter_alpha(wt, valid, sigma=6.0, face_chart_map=None):
    """Görülen doku ile bölge dolgusu arasındaki geçiş ağırlığı. Normalize konvolüsyon: bulanıklık
    yalnız atlas içi texellerden hesaplanır; face_chart_map verilirse yüz ve sağ şerit izole edilir."""
    if face_chart_map is None:
        vf = valid.astype(np.float32)
        den = cv2.GaussianBlur(vf, (0, 0), sigma)
        return np.clip(cv2.GaussianBlur(wt * vf, (0, 0), sigma) / np.maximum(den, 1e-4) * 1.5, 0, 1)

    split_x = int(wt.shape[1] * FACE_FRAC)
    out = np.zeros_like(wt, dtype=np.float32)

    vf_f = (valid[:, :split_x] & face_chart_map[:, :split_x]).astype(np.float32)
    den_f = cv2.GaussianBlur(vf_f, (0, 0), 6.0)
    out[:, :split_x] = np.clip(
        cv2.GaussianBlur(wt[:, :split_x] * vf_f, (0, 0), 6.0) / np.maximum(den_f, 1e-4) * 1.5, 0, 1
    )

    vf_r = (valid[:, split_x:] & ~face_chart_map[:, split_x:]).astype(np.float32)
    den_r = cv2.GaussianBlur(vf_r, (0, 0), 4.0)
    out[:, split_x:] = np.clip(
        cv2.GaussianBlur(wt[:, split_x:] * vf_r, (0, 0), 4.0) / np.maximum(den_r, 1e-4) * 1.5, 0, 1
    )
    return out


_region_cache = {}
_noise_cache = {}


def _build_adj(n, faces, node_mask=None):
    from scipy.sparse import coo_matrix

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    if node_mask is not None:
        keep = node_mask[edges[:, 0]] & node_mask[edges[:, 1]]
        edges = edges[keep]
    edges = np.unique(edges, axis=0)
    adj = coo_matrix((np.ones(len(edges), np.float32), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    deg = np.asarray(adj.sum(1)).ravel().astype(np.float32)
    return adj, deg


def _side_visible(vt, faces, T0):
    """Burun çevresinde yandan (yaw ±60..90°, hafif üstten) görünen köşeler: 0..1."""
    from .fit import Camera
    from .raster import rasterize

    vis = np.zeros(len(vt), np.float32)
    for yaw in (-90, -75, -60, 60, 75, 90):
        for pitch in (0, 10):
            y, p = np.radians(yaw), np.radians(pitch)
            d = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
            cpos = T0 + 0.5 * d
            z = -d
            x = np.cross([0.0, 1.0, 0.0], z)
            x /= np.linalg.norm(x)
            R = np.stack([x, -np.cross(z, x), z])
            cam = Camera(R, -R @ cpos, 3000.0, 400.0, 400.0, 800, 800)
            xy, zz = cam.project(vt)
            fid, _, _ = rasterize(xy, zz, faces, 800, 800)
            vis[np.unique(faces[fid[fid >= 0]])] = 1.0
    return vis


def _texel_regions(uv, F, B):
    """Her geçerli texel için bölge etiketleri, sürekli barycentric ağırlıklar ve 3B ten komşuluk grafı."""
    if "r10" not in _region_cache:
        from scipy.spatial import cKDTree

        from .fit import get_flame
        from .flame import load_masks

        flame = get_flame()
        m = load_masks()
        vt = flame.v_template.cpu().numpy().astype(np.float64)
        n = len(vt)
        lab = np.zeros(n, np.int8)
        lab[m["scalp"]] = 1
        lab[m["left_eyeball"]] = 2
        lab[m["right_eyeball"]] = 2
        eyeball_v = (lab == 2)
        eyeball_face = eyeball_v[flame.faces].all(1)

        face = np.zeros(n, bool)
        face[m["face"]] = True
        face[m["scalp"]] = False

        detail = np.zeros(n, bool)
        for k in ("lips", "eye_region", "left_eyeball", "right_eyeball"):
            detail[m[k]] = True
        pure_skin = face & ~detail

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

        # Sürekli vertex ağırlıkları (4 iterasyon komşu yumuşatması -> sıfır çokgen/üçgen sınırı)
        full_adj, full_deg = _build_adj(n, flame.faces)
        lower_nose = np.zeros(n, bool)
        lower_nose[m["nose"]] = vt[m["nose"], 1] < vt[V_NOSE_TIP, 1] + 0.008
        # Göz küresi, göz kapağı ve dudaklarda yapay delighting sıfırlanır (iris ve dudak kontrastı korunur)
        delight_v = np.where(detail, 0.0, np.where(lower_nose, 0.15, 1.0)).astype(np.float32)
        hl_v = np.where(pure_skin & ~lower_nose, 1.0, np.where(lower_nose, 0.15, 0.0)).astype(np.float32)
        lip_v = np.zeros(n, np.float32)
        lip_v[m["lips"]] = 1.0
        d_eyeball = cKDTree(vt[eyeball_v]).query(vt)[0]
        eye_lid_v = (np.isin(np.arange(n), m["eye_region"]) & ~eyeball_v).astype(np.float32) * _smoothstep(0.010, 0.002, d_eyeball)

        nose_v = np.zeros(n, bool)
        nose_v[m["nose"]] = True
        excl = np.zeros(n, bool)
        for k in ("lips", "eye_region", "left_eyeball", "right_eyeball"):
            excl[m[k]] = True
        nose_ring = nose_v.copy()
        for _ in range(2):
            nose_ring = (nose_ring | ((full_adj @ nose_ring.astype(np.float32)) > 0)) & ~excl
        ax_v = np.abs(vt[:, 0] - vt[V_NOSE_TIP, 0])
        lat_gate = _smoothstep(0.0055, 0.0105, ax_v)
        y_gate = _smoothstep(vt[V_NOSE_TIP, 1] + 0.022, vt[V_NOSE_TIP, 1] + 0.010, vt[:, 1])
        nose_w_v = (nose_ring.astype(np.float32) * lat_gate * y_gate).astype(np.float32)

        for _ in range(4):
            delight_v = 0.5 * delight_v + 0.5 * (full_adj @ delight_v) / np.maximum(full_deg, 1.0)
            hl_v = 0.5 * hl_v + 0.5 * (full_adj @ hl_v) / np.maximum(full_deg, 1.0)
            nose_w_v = 0.5 * nose_w_v + 0.5 * (full_adj @ nose_w_v) / np.maximum(full_deg, 1.0)
        for _ in range(2):
            lip_v = 0.5 * lip_v + 0.5 * (full_adj @ lip_v) / np.maximum(full_deg, 1.0)
            eye_lid_v = 0.5 * eye_lid_v + 0.5 * (full_adj @ eye_lid_v) / np.maximum(full_deg, 1.0)

        reject_hair_v = np.where(
            face,
            _smoothstep(0.014, 0.028, d_hair) * _smoothstep(0.016, 0.028, d_ear),
            0.0,
        ).astype(np.float32)

        skin_node = lab == 0
        skin_adj, skin_deg = _build_adj(n, flame.faces, skin_node)

        tv = uv["vmap"][F]
        hair_prob = (hp_v[tv] * B).sum(1).astype(np.float32)
        delight_w = (delight_v[tv] * B).sum(1).astype(np.float32)
        hl_w = (hl_v[tv] * B).sum(1).astype(np.float32)
        lip_w = (lip_v[tv] * B).sum(1).astype(np.float32)
        eye_lid_w = (eye_lid_v[tv] * B).sum(1).astype(np.float32)
        reject_hair_w = (reject_hair_v[tv] * B).sum(1).astype(np.float32)

        # burun deliği boşluğu: burun çevresi kutusunun dış bükey zarfına göre derinlik
        from scipy.spatial import ConvexHull

        T0 = vt[V_NOSE_TIP]
        box = ((np.abs(vt[:, 0] - T0[0]) < 0.025) & (vt[:, 1] > T0[1] - 0.022) & (vt[:, 1] < T0[1] + 0.010)
               & (vt[:, 2] > T0[2] - 0.030))
        bi = np.nonzero(box)[0]
        eq = ConvexHull(vt[bi]).equations
        hull_d = np.zeros(n, np.float32)
        hull_d[bi] = -(vt[bi] @ eq[:, :3].T + eq[:, 3]).max(1)
        # kolumella/subnasale orta şeridi önden tendir (delik değil): orta çizgiden 2–4 mm ve subnasale üstü
        nostril_v = (_smoothstep(*NOSTRIL_DEPTH, hull_d) * nose_v * (vt[:, 1] < T0[1] + NOSTRIL_TOP)
                     * _smoothstep(*COLUMELLA_KEEP, np.abs(vt[:, 0] - T0[0]))
                     * _smoothstep(vt[V_SUBNASALE, 1] - 0.0005, vt[V_SUBNASALE, 1] + 0.002, vt[:, 1])).astype(np.float32)
        # Yandan (profil / 60-90°) görünen delik duvarı karartılmaz: modelde kanat kenarı fotoğraftakinden biraz
        # yüksek kaldığında delik yandan görünüyor, siyah boyanınca burun ucunun altında siyah yarık oluşuyordu.
        # Siyah yalnız alttan görünen derin boşlukta kalır; yandan görünen duvar ten rengine çekilir (aşağıda).
        side_vis = _side_visible(vt, flame.faces, T0)
        side_cav = (nostril_v * side_vis).astype(np.float32)
        nostril_v = (nostril_v * (1.0 - side_vis)).astype(np.float32)
        for _ in range(2):
            nostril_v = 0.5 * nostril_v + 0.5 * (full_adj @ nostril_v) / np.maximum(full_deg, 1.0)
        # burun alt yüzü: aşağı bakan normal, burun + 2 halka (kolumella tabanı), delik içi hariç
        from .flame import vertex_normals

        nrm = vertex_normals(vt, flame.faces)
        under_v = (_smoothstep(0.2, 0.55, -nrm[:, 1]) * nose_ring * (vt[:, 1] < T0[1] + 0.004)
                   * (1.0 - np.clip(nostril_v * 1.5, 0.0, 1.0))).astype(np.float32)
        under_v = np.maximum(under_v, side_cav)
        # kolumella şeridi (yan duvarları dahil) alt yüz sayılır: ön fotoğraf delik içi gölgesini buraya işliyor
        colu = (nose_v * _smoothstep(COLUMELLA_BAND + 0.0015, COLUMELLA_BAND, np.abs(vt[:, 0] - T0[0]))
                * (vt[:, 1] < T0[1] + 0.004) * (vt[:, 1] > vt[V_SUBNASALE, 1] - 0.001)).astype(np.float32)
        under_v = np.maximum(under_v, colu)
        for _ in range(2):
            under_v = 0.5 * under_v + 0.5 * (full_adj @ under_v) / np.maximum(full_deg, 1.0)
        # ışık alan burun teni (referans parlaklık): burun, öne/yukarı bakan, alt yüz değil
        lit_v = (nose_v & (nrm[:, 1] > -0.1) & (nrm[:, 2] > 0.3)).astype(np.float32)

        _region_cache["r10"] = dict(
            region=lab[tv[:, 0]],
            eyeball_face=eyeball_face,
            face_tx=face[tv].all(1),
            pure_skin_tx=pure_skin[tv].all(1),
            delight_w=delight_w,
            hl_w=hl_w,
            lip_w=lip_w,
            eye_lid_w=eye_lid_w,
            reject_hair_w=reject_hair_w,
            hair_prob=hair_prob,
            ear_tx=np.isin(tv, ear_v).all(1),
            nose_w=(nose_w_v[tv] * B).sum(1).astype(np.float32),
            nostril_w=(nostril_v[tv] * B).sum(1).astype(np.float32),
            under_w=(under_v[tv] * B).sum(1).astype(np.float32),
            lit_w=(lit_v[tv] * B).sum(1).astype(np.float32),
            tv=tv,
            n_verts=n,
            skin_node=skin_node,
            skin_adj=skin_adj,
            skin_deg=skin_deg,
            full_adj=full_adj,
            full_deg=full_deg,
            hair_prior_v=hp_v,
            eye_v=(lab == 2),
        )
    return _region_cache["r10"]


def _feather(vis, valid, face_vf_blur, rest_vf_blur):
    """İkili görünürlüğü ada-güvenli biçimde yumuşak ağırlığa çevirir (yüz ve sağ şerit izole)."""
    split_x = int(valid.shape[1] * FACE_FRAC)
    V = np.zeros(valid.shape, np.float32)
    V[valid] = vis

    f_face = cv2.GaussianBlur(V[:, :split_x], (0, 0), VIS_FEATHER_FACE) / np.maximum(face_vf_blur, 1e-4)
    f_rest = cv2.GaussianBlur(V[:, split_x:], (0, 0), VIS_FEATHER_REST) / np.maximum(rest_vf_blur, 1e-4)

    F = np.empty(valid.shape, np.float32)
    F[:, :split_x] = f_face
    F[:, split_x:] = f_rest
    return np.clip(2.0 * F[valid] - 1.0, 0.0, 1.0) * vis


def _equalize_views(cols, ws, N, pure_skin_tx, face_tx, log, nose_only=None):
    """Lineer uzayda saf-ten odaklı küresel beyaz dengesi + düzenlileştirilmiş normal pozlama eşitleme."""
    nose_only = list(nose_only) if nose_only is not None else [False] * len(cols)
    Y0 = 0.2126 * cols[0][:, 0] + 0.7152 * cols[0][:, 1] + 0.0722 * cols[0][:, 2]
    for i in range(1, len(cols)):
        if nose_only[i]:
            continue
        both = (ws[0] > 0.15) & (ws[i] > 0.15) & pure_skin_tx
        if both.sum() < 300:
            both = (ws[0] > 0.15) & (ws[i] > 0.15) & face_tx
        if both.sum() < 300:
            both = (ws[0] > 0.15) & (ws[i] > 0.15)
        if both.sum() < 200:
            continue

        Yi = 0.2126 * cols[i][:, 0] + 0.7152 * cols[i][:, 1] + 0.0722 * cols[i][:, 2]
        lo0, hi0 = np.percentile(Y0[both], [15, 85])
        sel = both & (Y0 >= lo0) & (Y0 <= hi0) & (Yi > 1e-3)
        if sel.sum() < 200:
            sel = both & (Yi > 1e-3)
        if sel.sum() < 100:
            continue

        g = np.median(cols[0][sel][::4], 0) / np.maximum(np.median(cols[i][sel][::4], 0), 1e-4)
        g = np.clip(g, 0.55, 1.85).astype(np.float32)
        cols[i] = np.clip(cols[i] * g, 0.0, 1.0)

        Yi_s = 0.2126 * cols[i][:, 0] + 0.7152 * cols[i][:, 1] + 0.0722 * cols[i][:, 2]
        idx = np.nonzero(sel & (Yi_s > 1e-4))[0]
        if len(idx) >= 150:
            idx = idx[::max(1, len(idx) // 30000)]
            y_rat = np.log(np.clip(Y0[idx] / np.maximum(Yi_s[idx], 1e-4), 0.5, 2.0)).astype(np.float32)
            B = np.column_stack([np.ones(len(idx), np.float32), N[idx]])
            reg = np.diag([1e-3, 0.45, 0.45, 0.45]).astype(np.float32) * len(idx)
            coef = np.linalg.solve(B.T @ B + reg, B.T @ y_rat)
            B_all = np.column_stack([np.ones(len(N), np.float32), N])
            gain_dir = np.exp(np.clip(B_all @ coef, np.log(0.86), np.log(1.16))).astype(np.float32)
            cols[i] = np.clip(cols[i] * gain_dir[:, None], 0.0, 1.0)
            log(f"görünüm {i} renk kazancı: {np.round(g, 3).tolist()}, normal eğimi: {np.round(coef[1:], 3).tolist()}")
        else:
            log(f"görünüm {i} renk kazancı: {np.round(g, 3).tolist()}")

    # Profil görünümleri yalnız burunda kullanıldığı için bastırılmamış (eşitlenmiş) ön/45° birleşimine göre
    # yalnız küresel renk kazancı g uygulanır; küçük yamada normal eğimi uydurulmaz.
    base_idx = [k for k in range(len(cols)) if not nose_only[k]]
    if base_idx and any(nose_only):
        ref_den = np.zeros(len(N), np.float32)
        ref_num = np.zeros((len(N), 3), np.float32)
        for k in base_idx:
            ref_num += cols[k] * ws[k][:, None]
            ref_den += ws[k]
        C_ref = ref_num / np.maximum(ref_den, 1e-6)[:, None]
        Y_ref = 0.2126 * C_ref[:, 0] + 0.7152 * C_ref[:, 1] + 0.0722 * C_ref[:, 2]
        for i in range(len(cols)):
            if not nose_only[i]:
                continue
            both = (ref_den > 0.15) & (ws[i] > 0.15) & pure_skin_tx
            if both.sum() < 300:
                both = (ref_den > 0.15) & (ws[i] > 0.15) & face_tx
            if both.sum() < 150:
                both = (ref_den > 0.10) & (ws[i] > 0.08)
            if both.sum() < 80:
                continue
            Yi = 0.2126 * cols[i][:, 0] + 0.7152 * cols[i][:, 1] + 0.0722 * cols[i][:, 2]
            lo_r, hi_r = np.percentile(Y_ref[both], [20, 88])
            sel = both & (Y_ref >= lo_r) & (Y_ref <= hi_r) & (Yi > 1e-3)
            if sel.sum() < 80:
                sel = both & (Yi > 1e-3)
            if sel.sum() < 50:
                continue
            g = np.median(C_ref[sel][::2], 0) / np.maximum(np.median(cols[i][sel][::2], 0), 1e-4)
            g = np.clip(g, 0.45, 2.0).astype(np.float32)
            cols[i] = np.clip(cols[i] * g, 0.0, 1.0)
            log(f"görünüm {i} profil renk kazancı: {np.round(g, 3).tolist()}")


def _multiband(cols, ws, valid):
    """Tek çözünürlüklü, ada-güvenli 2-bantlı harmanlama (lineer uzayda).
    Yüz haritasında sigma=10.0 texel alın/yanak geçişini taşmasız eritir; sağ şeritte sigma=3.0 PAD içinde kalır."""
    shp = valid.shape
    split_x = int(shp[1] * FACE_FRAC)

    low = np.zeros(shp + (3,), np.float32)
    high = np.zeros(shp + (3,), np.float32)
    wl = np.zeros(shp, np.float32)
    wh = np.zeros(shp, np.float32)

    Wmax = np.zeros(shp, np.float32)
    Wmax[valid] = np.maximum.reduce(ws).astype(np.float32)

    T = np.zeros(shp + (3,), np.float32)
    Wi = np.zeros(shp, np.float32)
    L = np.empty(shp + (3,), np.float32)

    for c, w in zip(cols, ws):
        T.fill(0.0)
        Wi.fill(0.0)
        T[valid] = c
        Wi[valid] = w
        m = (Wi > 0).astype(np.float32)

        # Sol yüz haritası (tek parça ada)
        mf = m[:, :split_x]
        den_f = np.maximum(cv2.GaussianBlur(mf, (0, 0), BAND_SIGMA_FACE), 1e-4)[..., None]
        L[:, :split_x] = cv2.GaussianBlur(T[:, :split_x] * mf[..., None], (0, 0), BAND_SIGMA_FACE) / den_f

        # Sağ şerit (xatlas adaları)
        mr = m[:, split_x:]
        den_r = np.maximum(cv2.GaussianBlur(mr, (0, 0), BAND_SIGMA_REST), 1e-4)[..., None]
        L[:, split_x:] = cv2.GaussianBlur(T[:, split_x:] * mr[..., None], (0, 0), BAND_SIGMA_REST) / den_r

        H = (T - L) * m[..., None]
        low += L * Wi[..., None]
        wl += Wi
        sh = ((Wi / np.maximum(Wmax, 1e-6)) ** HIGH_POWER) * m
        high += H * sh[..., None]
        wh += sh

    out = low / np.maximum(wl, 1e-8)[..., None] + high / np.maximum(wh, 1e-12)[..., None]
    return np.clip(out[valid], 0.0, 1.0).astype(np.float32)


def _delight_face(C, N, Wsum, pure_skin_tx, face_tx, delight_w, hl_w, region, lip_w=None):
    """Üçgen-sınırsız, burun-altı korumalı SH dengeleme + sürekli parlama ve dudak beyaz benek onarımı."""
    seen = Wsum > 0.25
    fit_mask = seen & pure_skin_tx
    if fit_mask.sum() < 400:
        fit_mask = seen & face_tx
    if fit_mask.sum() < 400:
        return C

    Y_all = 0.2126 * C[:, 0] + 0.7152 * C[:, 1] + 0.0722 * C[:, 2]
    lo, hi = np.percentile(Y_all[fit_mask], [20, 90])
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
    # Aşağı bakan burun deliği ve çene altı gölgelerini yapay aydınlatmadan koru
    down_guard = _smoothstep(-0.42, -0.05, N[ten, 1]).astype(np.float32)
    pred = sh_basis(N[ten]).astype(np.float32) @ coef
    fit_idx = np.nonzero(fit_mask)[0][::8]
    med = float(np.median(sh_basis(N[fit_idx]).astype(np.float32) @ coef))
    if med > 1e-4:
        ratio = np.clip(pred / med, 0.80, 1.25).astype(np.float32)
        strength = (0.36 * delight_w[ten] * down_guard)[:, None]
        C[ten] = np.clip(C[ten] / (ratio[:, None] ** strength), 0.0, 1.0)

    # Sürekli, sınırsız parlama onarımı (referans istatistik saf-ten üzerinden, uygulama sürekli ağırlıkla)
    ref_mask = seen & pure_skin_tx
    if ref_mask.sum() < 200:
        return C
    C_ref = C[ref_mask]
    Y_ref = 0.2126 * C_ref[:, 0] + 0.7152 * C_ref[:, 1] + 0.0722 * C_ref[:, 2]
    y92 = float(np.percentile(Y_ref, 92))
    non_hl = (Y_ref <= y92) & (Y_ref > 0.02)
    med_chroma = None
    if non_hl.any():
        med_col = np.median(C_ref[non_hl][::8], 0)
        med_y = max(float(0.2126 * med_col[0] + 0.7152 * med_col[1] + 0.0722 * med_col[2]), 1e-4)
        med_chroma = (med_col / med_y).astype(np.float32)

    C_ten = C[ten]
    Y_ten = 0.2126 * C_ten[:, 0] + 0.7152 * C_ten[:, 1] + 0.0722 * C_ten[:, 2]
    mx = C_ten.max(1)
    mn = C_ten.min(1)
    sat = (mx - mn) / (mx + 1e-4)
    w_hl = hl_w[ten] * np.clip(Wsum[ten] / 0.25, 0.0, 1.0) * down_guard
    k = w_hl * _smoothstep(0.0, 0.10, Y_ten - y92) * _smoothstep(0.30, 0.14, sat)
    if np.any(k > 1e-3):
        Y_new = Y_ten - 0.42 * k * np.maximum(Y_ten - y92, 0.0)
        if med_chroma is not None:
            cur_chroma = C_ten / np.maximum(Y_ten, 1e-4)[:, None]
            bk = (0.55 * k)[:, None]
            new_chroma = (1.0 - bk) * cur_chroma + bk * med_chroma[None, :]
            C[ten] = np.clip(new_chroma * Y_new[:, None], 0.0, 1.0)
        else:
            C[ten] = np.clip(C_ten * (Y_new / np.maximum(Y_ten, 1e-4))[:, None], 0.0, 1.0)

    # Dudak/ağız çevresi yapay beyaz flaş/nem parlama noktalarını doğal dudak tonuna çek
    if lip_w is not None:
        lip_ref = seen & (lip_w > 0.65)
        if lip_ref.sum() >= 150:
            C_lr = C[lip_ref]
            Y_lr = 0.2126 * C_lr[:, 0] + 0.7152 * C_lr[:, 1] + 0.0722 * C_lr[:, 2]
            y_l85 = float(np.percentile(Y_lr, 85))
            y_lmed = float(np.median(Y_lr))
            y_thr = max(y_l85, 1.38 * y_lmed)
            non_hl_l = (Y_lr <= y_l85) & (Y_lr > 0.015)
            if non_hl_l.any():
                l_col = np.median(C_lr[non_hl_l][::4], 0)
                l_y = max(float(0.2126 * l_col[0] + 0.7152 * l_col[1] + 0.0722 * l_col[2]), 1e-4)
                l_chroma = (l_col / l_y).astype(np.float32)
                lip_app = seen & (lip_w > 0.15)
                C_la = C[lip_app]
                Y_la = 0.2126 * C_la[:, 0] + 0.7152 * C_la[:, 1] + 0.0722 * C_la[:, 2]
                mx_l = C_la.max(1)
                sat_l = (mx_l - C_la.min(1)) / (mx_l + 1e-4)
                kl = lip_w[lip_app] * _smoothstep(0.0, 0.08, Y_la - y_thr) * _smoothstep(0.22, 0.08, sat_l)
                if np.any(kl > 1e-3):
                    Y_lnew = Y_la - 0.65 * kl * np.maximum(Y_la - y_thr, 0.0)
                    cur_lc = C_la / np.maximum(Y_la, 1e-4)[:, None]
                    bkl = (0.75 * kl)[:, None]
                    C[lip_app] = np.clip(((1.0 - bkl) * cur_lc + bkl * l_chroma[None, :]) * Y_lnew[:, None], 0.0, 1.0)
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
        s_tex = (s_raw / (s_raw.std() + 1e-6)) * 0.0025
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


HAIR_NONPROF_W = 0.04  # profil varken ön/çapraz saç gözleminin saç rengi ağırlığı
HAIR_PRIOR_MU = 0.08
# görülen/dolgu geçişinin mesh üzerinde yumuşatma adımı ve kırpma katı. 3 / 1.6 çene altında keskin, tırtıklı
# bir sınır bırakıyordu (kisi10 alt görünüm); 15 / 1.0 geçişi ~1 cm'ye yayar, 45° ve profilde fark yok
SOFT_EDGE_ITERS = 15
SOFT_EDGE_GAIN = 1.0
FILL_OBS_LAM = 40.0    # gözlenen köşe renklerine bağlılık (harmonik dolgu)
# Saç: herkese aynı üslupta düzgün, ince taneli kısa saç başlığı (kişinin saç renginde). Fotoğraftan saç dokusu
# (yan/arka saç, döşenen saç örneği) hizalama kaymasıyla yamalı, keskin kenarlı ve kulak çevresinde hayaletli
# çıkıyordu. Başlık şablon saç bölgesini kaplar; yüz haritası (alın, yanaklar) fotoğraftan kalır.
HAIR_CAP = True
HAIR_CAP_EDGE = (0.45, 0.85)  # şablon saç olasılığı: bu aralıkta başlık 0 -> 1 (yumuşak saç çizgisi)
HAIR_CAP_GRAIN = 0.30         # ince tane genliği (log parlaklık)
HAIR_CAP_GRAIN_MM = 16.0      # tane karosunun boyu (256 px)
HAIR_CAP_VAR = 0.07           # geniş ölçekli ton değişimi genliği
HAIR_CAP_DEFAULT = (112, 86, 66)  # saç rengi bulunamazsa (sRGB; temsili modeldeki kahve)
# Fotoğraftaki saç pikselleri gölgeyle çok koyu çıkıyor (siyah başlık): kişinin saç tonu korunur, parlaklığı
# bu aralığa çekilir (doğrusal göreli parlaklık)
HAIR_CAP_LUM = (0.075, 0.16)
HAIR_CAP_TONE = 0.55  # kişinin saç tonunun temsili kahveye çekilme oranı (koyu saçın tonu açılınca mora kayıyordu)
EAR_TINT = (1.03, 0.97, 0.95)  # kulak: yüz teni ortancası, hafif pembe
HAIR_CAP_LINE_MM = 16.0  # başlık yüz haritasına kafa derisi sınırından bu kadar iner (yumuşak)
EAR_SOFT_ITERS = 1  # kulak kökü geçişi: kulak ağırlığının köşe komşuluğunda yayılma adımı
HAIR_CAP_SMOOTH = 10  # saç çizgisi köşe komşuluğu yumuşatma adımı (sert ense çizgisi olmasın)


def _harmonic_fill(adj, deg, obs, conf, prior=None, mu=1e-3):
    """Mesh grafında yumuşak kısıtlı harmonik dolgu: (L + lam C + mu I) x = lam C o + mu prior.
    Gözlenen köşeler kendi renginde kalır, görülmeyenler komşulardan düzgünce (dikişsiz) dolar."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    n = len(deg)
    L = diags(deg.astype(np.float64)) - adj.astype(np.float64)
    c = FILL_OBS_LAM * np.clip(conf, 0.0, 1.0).astype(np.float64)
    M = (L + diags(c + mu)).tocsc()
    if prior is None:
        prior = np.zeros_like(obs)
    rhs = c.reshape(-1, *([1] * (obs.ndim - 1))) * obs + mu * prior
    return splu(M).solve(np.asarray(rhs, np.float64).reshape(n, -1)).reshape(obs.shape).astype(np.float32)


def _triplanar(tile, tile_mm, P, N):
    """Dikişsiz üç düzlemli örnekleme (küresel açı haritasındaki arka orta dikiş yok)."""
    Q = P * 1000.0 / tile_mm
    w = np.abs(N) ** 4
    w /= w.sum(1, keepdims=True) + 1e-9
    sx = _sample_wrap_256(tile, Q[:, 2], -Q[:, 1])  # yan yüzey: profil fotoğrafı yönü
    sz = _sample_wrap_256(tile, Q[:, 0], -Q[:, 1])  # arka
    sy = _sample_wrap_256(tile, Q[:, 0], Q[:, 2])   # tepe
    return w[:, 0] * sx + w[:, 1] * sy + w[:, 2] * sz


def _hair_cap(P, N, hair_rgb):
    """Kişinin saç renginde düzgün kısa saç başlığı (doğrusal renk): ince tane + hafif geniş ölçekli ton."""
    if "cap" not in _noise_cache:
        rng = np.random.default_rng(7)
        g = _tile_blur_256(rng.standard_normal((256, 256)).astype(np.float32), 0.6, 0.6)
        _noise_cache["cap"] = (g / (g.std() + 1e-6)).astype(np.float32)
    grain = _triplanar(_noise_cache["cap"], HAIR_CAP_GRAIN_MM, P, N)
    h_tex, _ = _get_noise_textures()
    var = _triplanar(h_tex, 70.0, P, N)
    base = _srgb_vec_to_lin(hair_rgb if hair_rgb is not None else HAIR_CAP_DEFAULT)
    Y = np.array([0.2126, 0.7152, 0.0722], np.float32)
    lum = float(base @ Y)
    if lum < 1e-3:  # tam siyah ölçülen saç (karanlık fotoğraf): ton yok, temsili kahve kullanılır
        base = _srgb_vec_to_lin(HAIR_CAP_DEFAULT)
        lum = float(base @ Y)
    base = base * (np.clip(lum, *HAIR_CAP_LUM) / max(lum, 1e-4))
    ref = _srgb_vec_to_lin(HAIR_CAP_DEFAULT)
    ref = ref * (float(base @ Y) / float(ref @ Y))
    base = (1.0 - HAIR_CAP_TONE) * base + HAIR_CAP_TONE * ref
    mult = np.exp(HAIR_CAP_GRAIN * grain + HAIR_CAP_VAR * var)
    return np.clip(base[None, :] * mult[:, None], 0.0, 1.0).astype(np.float32)


def _srgb_vec_to_lin(arr):
    u = np.clip(np.asarray(arr, dtype=np.float32) / 255.0, 0.0, 1.0)
    return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _splat(idx, val, n):
    """np.add.at yerine bincount (çok daha hızlı); val (N,) ya da (N,C)."""
    if val.ndim == 1:
        return np.bincount(idx, weights=val, minlength=n)
    return np.stack([np.bincount(idx, weights=val[:, c], minlength=n) for c in range(val.shape[1])], 1)


def _observed_fill(C, Wsum, ws, hair_raw_list, B, P, N, reg, skin_global, wt_valid, face_tx,
                   nose_only=None, log=print):
    """Görülmeyen yüzey (arka kafa, kulaklar, çene altı, boyun) dolgusu: gözlenen texel renkleri köşelere
    toplanıp tüm mesh grafında harmonik dolgu; saç ve ten ayrı yayılıp saç oranıyla karışır. Kulaklar yalnız ten."""
    tv, nV = reg["tv"], reg["n_verts"]
    conf_t = (np.clip((Wsum - 0.05) / 0.25, 0.0, 1.0) * (reg["region"] != 2)).astype(np.float32)
    hair_t = np.zeros(len(Wsum), np.float32)
    for w_, h_ in zip(ws, hair_raw_list):
        hair_t += w_ * h_
    hair_t /= np.maximum(Wsum, 1e-6)
    num = np.zeros((nV, 3), np.float64)
    hnum = np.zeros(nV, np.float64)
    den = np.zeros(nV, np.float64)
    cnt = np.zeros(nV, np.float64)
    for k in range(3):
        wk = conf_t * B[:, k]
        num += _splat(tv[:, k], C * wk[:, None], nV)
        hnum += _splat(tv[:, k], hair_t * wk, nV)
        den += _splat(tv[:, k], wk, nV)
        cnt += _splat(tv[:, k], B[:, k], nV)
    conf_v = den / np.maximum(cnt, 1e-6)
    o = num / np.maximum(den, 1e-9)[:, None]
    ho = hnum / np.maximum(den, 1e-9)
    adj, deg = reg["full_adj"], reg["full_deg"]
    # saç ve ten rengi ayrı yayılır (tek alan arka saçı boyun/kulak tenine doğru açıyordu), saç oranıyla karışır
    hnum_c = np.zeros((nV, 3), np.float64)
    hden = np.zeros(nV, np.float64)
    # arka saç rengine en iyi tanık yan saçtır (profil fotoğrafı dik bakar); ön/çapraz fotoğrafın yatık
    # gördüğü tepe saçı derinin parlamasıyla açık görünüyor, arka saçı yan saçtan açık yapıyordu
    hw = conf_t * hair_t
    if nose_only is not None and any(nose_only):
        prof_share = np.sum([w_ for w_, p_ in zip(ws, nose_only) if p_], 0) / np.maximum(Wsum, 1e-6)
        hw = hw * (HAIR_NONPROF_W + (1.0 - HAIR_NONPROF_W) * np.clip(prof_share, 0.0, 1.0))
    for k in range(3):
        wk = hw * B[:, k]
        hnum_c += _splat(tv[:, k], C * wk[:, None], nV)
        hden += _splat(tv[:, k], wk, nV)
    sden = np.zeros(nV, np.float64)
    snum_c = np.zeros((nV, 3), np.float64)
    for k in range(3):
        wk = conf_t * (1.0 - hair_t) * B[:, k]
        snum_c += _splat(tv[:, k], C * wk[:, None], nV)
        sden += _splat(tv[:, k], wk, nV)
    hconf = hden / np.maximum(cnt, 1e-6)
    sconf = sden / np.maximum(cnt, 1e-6)
    hair_med = (hnum_c.sum(0) / max(hden.sum(), 1e-9)) if hden.sum() > 1.0 else skin_global * 0.5
    hair_col = _harmonic_fill(adj, deg, hnum_c / np.maximum(hden, 1e-9)[:, None], hconf,
                              prior=np.broadcast_to(hair_med, o.shape))
    skin_col = _harmonic_fill(adj, deg, snum_c / np.maximum(sden, 1e-9)[:, None], sconf,
                              prior=np.broadcast_to(skin_global, o.shape))
    hair_v = _harmonic_fill(adj, deg, ho, conf_v, prior=reg["hair_prior_v"].astype(np.float64), mu=HAIR_PRIOR_MU)
    # ten saçtan ~5 kat parlak: %15 ten karışımı bile arka saçı belirgin açıyordu -> saç oranı keskinleştirilir
    h_t = (_smoothstep(0.25, 0.75, (hair_v[tv] * B).sum(1)) * ~reg["ear_tx"]).astype(np.float32)
    hc = (hair_col[tv] * B[..., None]).sum(1)
    sc = (skin_col[tv] * B[..., None]).sum(1)
    fill = np.clip(h_t[:, None] * hc + (1.0 - h_t[:, None]) * sc, 0.0, 1.0)

    _, s_noise = _get_noise_textures()
    c = P.mean(0)
    d = P - c
    u = (np.arctan2(d[:, 0], -d[:, 2]) / (2.0 * np.pi) + 0.5) % 1.0  # dikiş yüz önünde (orada gözlem var)
    v = np.clip(np.arcsin(np.clip(d[:, 1] / (np.linalg.norm(d, axis=1) + 1e-8), -1, 1)) / np.pi + 0.5, 0, 0.999)
    noise_mask = np.clip(1.0 - wt_valid * 2.0, 0.0, 1.0) * (1.0 - face_tx.astype(np.float32)) * (1.0 - h_t)
    fill = fill + (_sample_wrap_256(s_noise, (u * 3.0) % 1.0, (v * 3.0) % 1.0) * noise_mask)[:, None]
    log(f"arka dolgu: gözlenen köşe oranı {(conf_v > 0.3).mean():.2f}")
    return np.clip(fill, 0.0, 1.0).astype(np.float32)


def _dilate_gutter(out, valid, iters=8):
    """Tam 2048 px çözünürlükte ada kenarlarını 8 px taşırır; kalan uzak boşluğu 512 push-pull doldurur."""
    padded = out.copy()
    mask = valid.copy()
    for _ in range(iters):
        mf = mask.astype(np.float32)
        den = cv2.boxFilter(mf, -1, (3, 3), normalize=False)
        num = cv2.boxFilter(padded * mf[..., None], -1, (3, 3), normalize=False)
        grow = (~mask) & (den > 1e-4)
        if not grow.any():
            break
        padded[grow] = num[grow] / den[grow, None]
        mask |= grow

    if not mask.all():
        mf = mask.astype(np.float32)
        out_s = cv2.resize(padded * mf[..., None], (512, 512), interpolation=cv2.INTER_AREA)
        mf_s = cv2.resize(mf, (512, 512), interpolation=cv2.INTER_AREA)
        pad_s = push_pull(out_s / np.maximum(mf_s, 1e-4)[..., None], (mf_s > 0.05).astype(np.float32))
        pad_full = cv2.resize(pad_s, (TEX_SIZE, TEX_SIZE), interpolation=cv2.INTER_LINEAR)
        padded = np.where(mask[..., None], padded, pad_full)
    return padded


def bake(verts, faces, cams, images, uv, masks=None, hair_color=None, hair_palette=None, hair_masks=None,
         nose_only=None, log=print):
    """nose_only: kamera başına bool; True olan (profil) görünümler burun dokusuna ve yana bakan yüzeye (yanak yanı,
    şakak, kulak önü; 45° fotoğrafın çok yatık gördüğü yerler) katılır. Kulaklar fotoğraftan alınmaz: herkese
    komşu tenden düzgün kulak (fotoğraf kulağıyla FLAME kulağı örtüşmeyince parça parça/hayaletli çıkıyordu).
    Saçlı bölge HAIR_CAP ile tek üslupta başlık."""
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

    reg = _texel_regions(uv, F, B)
    region = reg["region"]
    face_tx = reg["face_tx"]
    pure_skin_tx = reg["pure_skin_tx"]
    delight_w = reg["delight_w"]
    hl_w = reg["hl_w"]
    lip_w = reg["lip_w"]
    eye_lid_w = reg["eye_lid_w"]
    reject_hair_w = reg["reject_hair_w"]
    hair_prob = reg["hair_prob"]
    eye_tx = region == 2

    split_x = int(TEX_SIZE * FACE_FRAC)
    face_chart_map = np.zeros(valid.shape, bool)
    face_chart_map[:, :split_x] = True
    vf = valid.astype(np.float32)
    face_vf_blur = cv2.GaussianBlur(vf[:, :split_x], (0, 0), VIS_FEATHER_FACE)
    rest_vf_blur = cv2.GaussianBlur(vf[:, split_x:], (0, 0), VIS_FEATHER_REST)

    nose_only = list(nose_only) if nose_only is not None else [False] * len(cams)
    nose_w = reg["nose_w"]
    ear_tx = reg["ear_tx"]
    # yana bakan yüzey (|normal x| büyük): profil fotoğrafı buraya dik bakar, 45° fotoğraf çok yatık
    lat = np.clip((np.abs(N[:, 0]) - PROFILE_SIDE_NX) / 0.25, 0.0, 1.0)
    side_w = (lat * lat * (3 - 2 * lat)).astype(np.float32)
    # göz çevresi hariç: profil kamerası birkaç px kaymışsa göz köşesinde hayalet kapak çizgisi bırakıyordu (kisi2)
    eye_tv = reg["tv"][reg["region"] == 2]
    if len(eye_tv):
        from scipy.spatial import cKDTree

        eye_v = np.unique(eye_tv)
        de_v = (cKDTree(verts[eye_v]).query(verts)[0] * 1000.0).astype(np.float32)
        de = (de_v[reg["tv"]] * B).sum(1)
        g = np.clip((de - PROFILE_SIDE_EYE_MM) / 10.0, 0.0, 1.0)
        side_w *= (g * g * (3 - 2 * g)).astype(np.float32)
    # kulak çevresi: profil kafa derisi/yan katkısı kulaktan uzaklaştıkça açılır
    from scipy.spatial import cKDTree as _KD

    _m = load_masks()
    ear_vid = np.r_[_m["left_ear"], _m["right_ear"]]
    dear_v = (_KD(verts[ear_vid]).query(verts)[0] * 1000.0).astype(np.float32)
    ear_far = _smoothstep(*EAR_GUARD_MM, (dear_v[reg["tv"]] * B).sum(1)).astype(np.float32)
    nose_area = (reg["nose_w"] > 0.25) | (reg["under_w"] > 0.2)
    nose_ref = nose_area & (reg["nostril_w"] < 0.1)
    cols, vis_raw_list, hair_hit_list, vis_clean_list, cos_w_list, hair_raw_list = [], [], [], [], [], []
    for vi, (cam, img) in enumerate(zip(cams, images)):
        px, depth = cam.project(P)
        inside = (px[:, 0] >= 1) & (px[:, 1] >= 1) & (px[:, 0] < cam.W - 2) & (px[:, 1] < cam.H - 2)
        vis_raw = _visible(cam, verts, faces, px, depth, eps=VIS_EPS_PROF if nose_only[vi] else VIS_EPS) & inside
        xi = np.clip(px[:, 0].astype(int), 0, cam.W - 1)
        yi = np.clip(px[:, 1].astype(int), 0, cam.H - 1)
        if masks is not None:
            vis_raw &= masks[vi][yi, xi]
        col = _bilinear(_SRGB_TO_LIN_LUT[img], px)
        vis_raw &= ~ear_tx  # kulak fotoğraftan alınmaz
        d = (cam.center()[None] - P).astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        cos = (N * d).sum(1)
        nose_vis = nose_ref & vis_raw
        if nose_vis.sum() > 200:
            # Yalnız yatık görülen (cos küçük) koyu örnek atılır: bıyık/gölge kayması yatık bakışta olur. Dik
            # görülen koyu örnek (önden kanat kenarı, delik ağzı) gerçektir; onu da atınca boşluk komşu tenden
            # düz dolup burnun alt kısmında açık renkli keskin bir halka kalıyordu (ahmet önden).
            lum = col @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            bad = (nose_area & vis_raw & (cos < NOSE_DARK_COS)
                   & (lum < NOSE_DARK_FRAC * np.median(lum[nose_vis])))
            if bad.any():
                vis_raw &= ~bad
                log(f"görünüm {vi}: {bad.sum()} burun çevresi texelinde yatık koyu örnek (bıyık/gölge) atıldı")
        hair_hit = np.zeros_like(vis_raw)
        hair_raw_list.append((hair_masks[vi][yi, xi] > 0) & vis_raw if hair_masks is not None else hair_hit)
        if hair_masks is not None:
            hm = cv2.dilate(hair_masks[vi].astype(np.uint8), np.ones((2 * HAIR_DILATE + 1,) * 2, np.uint8))
            hair_hit = (hm[yi, xi] > 0) & vis_raw
            inner_hit = (reject_hair_w > 0.5) & hair_hit
            if inner_hit.any():
                log(f"görünüm {vi}: {inner_hit.sum()} iç yüz texelinde saç bastırıldı")
        if nose_only[vi]:
            cos_w_list.append(np.clip((cos - 0.45) / 0.55, 0.0, 1.0) ** 2.5)
        else:
            c_base = np.clip((cos - 0.14) / 0.86, 0.0, 1.0)
            cw = c_base ** (3.2 + 2.0 * eye_lid_w)
            cos_w_list.append(cw.astype(np.float32))
        vis_raw_list.append(vis_raw)
        hair_hit_list.append(hair_hit)
        vc = vis_raw & ~(hair_hit & (reject_hair_w > 0.5))
        if nose_only[vi]:
            vc &= (nose_w > 0.5) | (side_w > 0.5)
        vis_clean_list.append(vc)
        cols.append(col)

    any_clean = np.any(vis_clean_list, axis=0)
    ws = []
    for vi in range(len(cams)):
        # İç yüzde (reject_hair_w > 0.85) sert feather kesimi, alın saç çizgisi boyunca sürekli (1 - reject_hair_w) sönümü
        vis_eff = np.where(any_clean, vis_raw_list[vi] & ~(hair_hit_list[vi] & (reject_hair_w > 0.85)), vis_raw_list[vi])
        hair_suppress = np.where(any_clean & hair_hit_list[vi], 1.0 - reject_hair_w, 1.0).astype(np.float32)
        ws.append((cos_w_list[vi] * _feather(vis_eff, valid, face_vf_blur, rest_vf_blur) * hair_suppress).astype(np.float32))

    # Profil görünümlerinin renk eşitlemesi tam yanak+burun örtüşmesi üzerinden yapılır; ardından yalnız yan burun/kanatta tutulur
    _equalize_views(cols, ws, N, pure_skin_tx, face_tx, log, nose_only=nose_only)

    prof_idx = [i for i, p in enumerate(nose_only) if p]
    if prof_idx:
        for p in prof_idx:
            ws[p] = (ws[p] * np.maximum(nose_w, side_w * ear_far)).astype(np.float32)
        dom = np.clip(np.max([ws[p] for p in prof_idx], 0) / PROFILE_NOSE_FULL, 0.0, 1.0)
        for vi in range(len(cams)):
            if not nose_only[vi]:
                ws[vi] = (ws[vi] * (1.0 - PROFILE_NOSE_DOM * dom)).astype(np.float32)
        log(f"profil burun dokusu: {int((dom > 0.5).sum())} texelde profil baskın")

    # Göz küresi yalnız en önden bakan kameradan: kişi her fotoğrafta kameraya bakıyor, FLAME göz küresi ise
    # hep düz ileri bakıyor. 45° fotoğraflar küre önüne beyaz sklerayı, ön fotoğraf irisi yansıtıyordu;
    # harmanlama irisi süt beyazı/griye çeviriyordu (p1, batu).
    front_cam_idx = 0
    if eye_tx.any() and len(cams) > 1:
        c0 = verts.mean(0)
        fz = [((cam.center() - c0) / (np.linalg.norm(cam.center() - c0) + 1e-12))[2] for cam in cams]
        front_cam_idx = int(np.argmax(fz))
        for vi in range(len(cams)):
            if vi != front_cam_idx:
                ws[vi] = np.where(eye_tx, 0.0, ws[vi]).astype(np.float32)

    Wsum = np.sum(ws, 0)
    C = _multiband(cols, ws, valid)
    if eye_tx.any() and len(cams) > 0:
        # Ön kamerada net görünen göz küresi texellerinde multiband bulanıklığı atlanıp iris keskinliği korunur
        eye_direct = eye_tx & vis_raw_list[front_cam_idx] & (ws[front_cam_idx] > 0.04)
        C[eye_direct] = cols[front_cam_idx][eye_direct]
    C = _delight_face(C, N, Wsum, pure_skin_tx, face_tx, delight_w, hl_w, region, lip_w=lip_w)

    tex = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.float32)
    wt = np.zeros((TEX_SIZE, TEX_SIZE), np.float32)
    tex[valid] = C
    wt_valid = np.clip(Wsum / 0.025, 0.0, 1.0)
    wt[valid] = wt_valid
    out = push_pull(tex, wt)

    # Görülmeyen bölgeler (çene altı sakalı, burun deliği, boyun/kulak): 3B mesh harmonik ten dolgusu
    seen = Wsum > 0.25
    pure_seen = seen & pure_skin_tx
    skin_seen = seen & (region == 0)
    if pure_seen.sum() > 100:
        skin_global = np.median(C[pure_seen], 0)
    elif skin_seen.sum() > 100:
        skin_global = np.median(C[skin_seen], 0)
    else:
        skin_global = np.median(C[seen], 0) if seen.any() else np.array([0.45, 0.30, 0.22], np.float32)

    fill_col = _observed_fill(C, Wsum, ws, hair_raw_list, B, P, N, reg, skin_global, wt_valid, face_tx,
                              nose_only, log)

    fill_full = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.float32)
    fill_full[valid] = fill_col
    fill_s = cv2.resize(fill_full, (512, 512), interpolation=cv2.INTER_AREA)
    vf_s = cv2.resize(vf, (512, 512), interpolation=cv2.INTER_AREA)
    fill_bg = cv2.resize(push_pull(fill_s, vf_s), (TEX_SIZE, TEX_SIZE), interpolation=cv2.INTER_LINEAR)
    fill_full = np.where(valid[..., None], fill_full, fill_bg)

    a = gutter_alpha(wt, valid, face_chart_map=face_chart_map)
    a_scalp = np.clip(
        cv2.GaussianBlur(wt * vf, (0, 0), 4.0) / np.maximum(cv2.GaussianBlur(vf, (0, 0), 4.0), 1e-4),
        0, 1,
    )
    scalp_map = np.zeros(valid.shape, bool)
    scalp_map[valid] = region == 1
    a = np.where(scalp_map, a_scalp, a)
    # Görülen/dolgu geçişi 3B yüzeyde de yumuşatılır: atlas bulanıklığı sağ şeritte yalnız 1-2 mm ediyordu ve
    # yüz haritası kenarında (çene altı) hiç yoktu; profil saç bölgesi ve çene altında keskin kenarlı leke kalıyordu
    tv = reg["tv"]
    nV = reg["n_verts"]
    cv_ = _splat(tv.ravel(), (wt_valid[:, None] * B).ravel(), nV) / np.maximum(_splat(tv.ravel(), B.ravel(), nV), 1e-6)
    adj, deg = reg["full_adj"], np.maximum(reg["full_deg"], 1.0)
    for _ in range(SOFT_EDGE_ITERS):
        cv_ = 0.5 * cv_ + 0.5 * (adj @ cv_) / deg
    a_soft = np.ones(valid.shape, np.float32)
    a_soft[valid] = np.clip((cv_[tv] * B).sum(1) * SOFT_EDGE_GAIN, 0.0, 1.0)
    a = a * a_soft  # yüz haritası kenarı (çene altı dikişi) dahil; gözlenen yüzde a_soft ~1
    eye = np.zeros(valid.shape, bool)
    eye[valid] = eye_tx
    a = np.where(eye, 1.0, a)[..., None]
    out = a * out + (1.0 - a) * fill_full

    uw, lw = reg["under_w"], reg["lit_w"]
    if UNDER_LIFT > 0 and uw.max() > 0 and (lw > 0.9).sum() > 50:
        lum = out[valid] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        ref = float(np.median(lum[lw > 0.9]))
        gain = np.clip(ref / np.maximum(lum, 1e-4), 1.0, UNDER_GAIN_MAX)
        u = np.clip(uw, 0.0, 1.0) * UNDER_LIFT
        g = 1.0 + (gain - 1.0) * u
        # Kolumella yan duvarlarına ön fotoğraftan delik içi gölgesi işleniyor (alt görünümde iki delik arası
        # koyu leke). Alt yüz teni burun teninin UNDER_FLOOR katından koyu kalmaz; delik içi aşağıda ayrıca karartılır.
        floor = np.minimum(UNDER_FLOOR * ref / np.maximum(lum, 1e-4), UNDER_FLOOR_GAIN_MAX)
        g = np.maximum(g, 1.0 + (floor - 1.0) * u)
        cur = out[valid]
        lifted = cur * g[:, None]
        # Gölgedeki ten fotoğrafta kırmızıya kayık; yalnız çarpmak bu tonu büyütüp burun deliği çevresinde
        # doymuş kırmızı hale bırakıyordu. Ton ışık alan burun teninden alınır, parlaklık ayrıntısı korunur.
        lit_col = np.median(cur[lw > 0.9], 0)
        hue = lit_col[None, :] * ((lum * g) / max(ref, 1e-4))[:, None]
        k = (u * UNDER_HUE)[:, None]
        out[valid] = (1.0 - k) * lifted + k * hue

    nw = reg["nostril_w"]
    if nw.max() > 0:
        dark = (skin_global * NOSTRIL_DARK).astype(np.float32)
        k = np.zeros(valid.shape, np.float32)
        k[valid] = np.clip(nw, 0.0, 1.0) * NOSTRIL_MAX
        k = k[..., None]
        out = out * (1.0 - k) + np.minimum(out, dark) * k

    # kulak: herkeste aynı düzgün kulak, kişinin yüz teni renginde (ışık/gölgeyi görüntüleyici verir)
    # Kulak kökünde keskin dikiş olmasın: kulak ağırlığı köşe komşuluğunda birkaç adım yayılır, kulak rengi ve
    # saç başlığı bu yumuşak ağırlıkla karışır (kulak içi tam kulak rengi)
    _me = load_masks()
    ear_v = np.zeros(reg["n_verts"], np.float64)
    ear_v[np.r_[_me["left_ear"], _me["right_ear"]]] = 1.0
    _adj, _deg = reg["full_adj"], np.maximum(reg["full_deg"], 1.0)
    for _ in range(EAR_SOFT_ITERS):
        ear_v = np.maximum(ear_v, 0.5 * ear_v + 0.5 * (_adj @ ear_v) / _deg)
    ear_w = np.maximum(ear_tx.astype(np.float32),
                       _smoothstep(0.4, 1.0, (ear_v[reg["tv"]] * B).sum(1)).astype(np.float32))
    ear_k = np.zeros(valid.shape, np.float32)
    ear_k[valid] = ear_w
    ear_col = (skin_global * np.array(EAR_TINT, np.float32))[None, None, :]
    out = out * (1.0 - ear_k[..., None]) + ear_col * ear_k[..., None]

    if HAIR_CAP:
        hair_rgb = hair_palette[1] if hair_palette is not None else hair_color
        # köşe düzeyinde yumuşak başlık ağırlığı: şablon saç olasılığı, yüz ve kulak dışında
        tvv, nV = reg["tv"], reg["n_verts"]
        adj, deg = reg["full_adj"], np.maximum(reg["full_deg"], 1.0)
        cnt = _splat(tvv.ravel(), B.ravel(), nV)
        avg = lambda x: _splat(tvv.ravel(), (x[:, None] * B).ravel(), nV) / np.maximum(cnt, 1e-6)
        cap_v = _smoothstep(*HAIR_CAP_EDGE, reg["hair_prior_v"].astype(np.float64)) * (1.0 - avg(face_tx.astype(np.float32)))
        # yüz haritasının saç çizgisi: fotoğrafta saç görünen texeller (yüze saç yazılmasın diye bastırılıp tenle
        # doluyordu, alnın üstünde açık renkli düz bir bant kalıyordu) de başlığa katılır; kaş/sakal değil
        num = np.zeros(len(P), np.float32)
        den = np.zeros(len(P), np.float32)
        for cw, vr, hr in zip(cos_w_list, vis_raw_list, hair_raw_list):
            num += cw * hr
            den += cw * vr
        seen_hair = _smoothstep(0.3, 0.7, num / np.maximum(den, 1e-6)) * (den > 0.02)
        top = _smoothstep(0.05, 0.2, hair_prob)
        cap_v = np.maximum(cap_v, avg((seen_hair * top * face_tx).astype(np.float32)))
        # herkeste aynı saç çizgisi: kafa derisi sınırından HAIR_CAP_LINE_MM aşağıya kadar (yalnız kaşların üstü).
        # Alnın en üst şeridi fotoğraflarda çok yatık görülüyor, açık renkli köşeli bir bant kalıyordu (laz)
        _m = load_masks()
        scalp_v = np.setdiff1d(_m["scalp"], _m["neck"])
        from scipy.spatial import cKDTree as _KD2

        d_sc = _KD2(verts[scalp_v]).query(verts)[0] * 1000.0
        brow_y = verts[_m["eye_region"], 1].max() * 1000.0
        line_v = _smoothstep(HAIR_CAP_LINE_MM, HAIR_CAP_LINE_MM * 0.35, d_sc) * _smoothstep(brow_y + 4.0, brow_y + 14.0, verts[:, 1] * 1000.0)
        cap_v = np.maximum(cap_v, line_v)
        for _ in range(HAIR_CAP_SMOOTH):
            cap_v = 0.5 * cap_v + 0.5 * (adj @ cap_v) / deg
        cap_k = np.clip((cap_v[tvv] * B).sum(1) * 1.4 * (1.0 - ear_w) * (1.0 - (region == 2)), 0.0, 1.0).astype(np.float32)
        cap = np.zeros_like(out)
        cap[valid] = _hair_cap(P, N, hair_rgb)
        k = np.zeros(valid.shape, np.float32)
        k[valid] = cap_k
        out = out * (1.0 - k[..., None]) + cap * k[..., None]

    # Tam 2048 px çözünürlükte ada kenarı taşırma + uzak boşluk için 512 yedeği
    out = _dilate_gutter(out, valid)

    coverage = float((Wsum > 1e-3).mean())
    return _lin_to_srgb(out), coverage


# FLAME'in ağız deliği açık: dudaklar azıcık aralanınca arkadaki arka plan beyaz bir çizgi olarak görünüyordu.
# Dışa aktarmada iç dudak sınırı, 2 mm geride bir merkez köşeyle yelpaze olarak kapatılır. Merkez köşe dizinin
# SONUNA eklenir: vmap (ilk len(vmap) köşe) ve araç ağırlıkları değişmez, görüntüleyici yalnız onları oynatır.
MOUTH_PLUG = True
MOUTH_PLUG_DEPTH = 0.002


def _mouth_plug(A, faces, uvs, vmap):
    from .flame import load_masks
    from .uvmap import _boundary_loops

    lips = np.zeros(int(np.max(vmap)) + 1, bool)
    lips[load_masks()["lips"]] = True
    is_lip = lips[np.asarray(vmap)]
    best = None
    for lp in _boundary_loops(faces):
        if len(lp) >= 8 and is_lip[lp].mean() > .75 and (best is None or len(lp) > len(best)):
            best = lp
    if best is None:
        return A, faces, uvs
    c = A[best].mean(0) - np.array([0, 0, MOUTH_PLUG_DEPTH], dtype=A.dtype)
    n = len(A)
    fan = np.stack([np.roll(best, -1), best, np.full(len(best), n)], 1)
    return (np.vstack([A, c[None]]), np.vstack([faces, fan]),
            np.vstack([uvs, uvs[best].mean(0, keepdims=True)]))


def export_glb(verts, uv, tex_rgb, cut_y=None) -> bytes:
    """cut_y (m) verilirse bu yüksekliğin altındaki boyun üçgenleri atılır; kalan kenar düz bir çizgiye
    oturtulur. Köşe sırası korunur (vmap / araç ağırlıkları değişmez), atılan köşeler yalnız kullanılmaz."""
    import trimesh
    from PIL import Image

    A = verts[uv["vmap"]].copy()
    faces = uv["faces"]
    if cut_y is not None:
        # kesim düzlemine değen her üçgen tutulur, düzlemin altındaki köşeleri düzleme çekilir: kalan kenarın
        # bütün köşeleri tam cut_y'de olur (ağırlık merkezine göre atınca kenar üçgen üçgen tırtıklı kalıyordu)
        faces = faces[A[faces][:, :, 1].max(1) > cut_y]
        used = np.unique(faces)
        A[used, 1] = np.maximum(A[used, 1], cut_y)
    uvs = uv["uvs"]
    if MOUTH_PLUG:
        A, faces, uvs = _mouth_plug(A, faces, uvs, uv["vmap"])
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex_rgb),
                                              metallicFactor=0.0, roughnessFactor=0.75)
    vis = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
    mesh = trimesh.Trimesh(vertices=A, faces=faces, visual=vis, process=False)
    return mesh.export(file_type="glb")
