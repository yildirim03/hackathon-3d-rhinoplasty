"""Burun düzenleme araçlarının ağırlık alanları (FLAME köşe uzayında, kişiye uyarlanmış).

Her araç: köşe başına ağırlık w (0..1) ve bir hareket türü. Tarayıcı, kaydırıcı değeri v için:
  translate : p += w * v * dir           (v mm)
  lateral   : p.x += sign(x) * w * v / 2   (v mm, toplam genişlik değişimi)
  rotate    : p = pivot + Rx(-v°·w) (p - pivot)
Ağırlıklar burun maskesinin kenarına doğru yumuşakça sıfıra iner (yırtılma/basamak olmaz).
"""
import numpy as np
from scipy.spatial import cKDTree

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import load_masks

V_GLABELLA = 3704
KEMER_T = 0.42  # belirgin kemer yoksa kemer aracının merkezi (kök 0, uç 1)
KEMER_HALF = 0.32  # yarı genişlik
KEMER_MIN_MM = 0.4  # bu kadar taşma yoksa kemer yok sayılır
KEMER_REST = 0.55  # kemer yoksa merkez: kök-uç üstü aralığının bu oranı
V_COLUMELLA = 3573


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def gauss(d, s):
    return np.exp(-0.5 * (d / s) ** 2)


def window(t, c, h):
    """t'de merkezi c, yarı genişliği h olan cos² penceresi."""
    x = np.clip((t - c) / h, -1, 1)
    return np.cos(x * np.pi / 2) ** 2


def _kemer_center(t, h, mid_m):
    """Kişiye özel kemer: (merkez, yarı genişlik, uç üstü noktası) - kök 0, uç 1 ölçeğinde.

    Uç üstü noktası (supratip): sırt çizgisinin uç lobülüne ulaştığı yer, %60–92 arasında sırtın en yüksek
    noktası. Kemer kök ile bu nokta arasındadır: düz çizgiden belirgin taşma (kemer) varsa taşmanın ağırlık
    merkezi, yoksa kök-uç üstü aralığının %55'i (kemik-kıkırdak birleşimi civarı). Genişlik de bu aralığa
    göre ölçeklenir; araç uç üstünden sonra hareket etmez (burun ucu sivrilmez)."""
    if not mid_m.any():
        return KEMER_T, KEMER_HALF, 0.78
    tp = np.concatenate([[0.0], t[mid_m], [1.0]])
    hp = np.concatenate([[0.0], h[mid_m], [0.0]])
    g = np.linspace(0.0, 1.0, 101)
    K = np.exp(-0.5 * ((g[:, None] - tp[None, :]) / 0.07) ** 2)
    hr = (K @ hp) / np.maximum(K.sum(1), 1e-6)
    sup = (g >= 0.60) & (g <= 0.92)
    e = int(np.flatnonzero(sup)[np.argmax(hr[sup])])
    t_sup = float(g[e])
    base = hr[0] + (hr[e] - hr[0]) * g / max(t_sup, 1e-6)
    rng = (g >= 0.18) & (g <= t_sup - 0.12)
    dev = np.where(rng, hr - base, 0.0)
    if dev.max() >= KEMER_MIN_MM:
        pos = np.maximum(dev - 0.5 * dev.max(), 0.0)
        c = float((pos * g).sum() / pos.sum())
    else:
        c = KEMER_REST * t_sup
    half = float(np.clip(0.42 * t_sup, 0.25, 0.36))
    return c, half, t_sup


PROFILE_KP_MAX_MM = 9.0  # profilden bulunan nokta sabit FLAME köşesinden bundan uzaksa köşe kullanılır


def _midline_profile(P, faces, x_mid):
    """Orta hat (x = x_mid) kesitinin ön yüzü: 0,5 mm'lik y dilimlerinde en öndeki z. (y, z) dizileri, mm."""
    a = P[faces] - np.array([x_mid, 0.0, 0.0])
    sx = a[:, :, 0] <= 0  # tam x_mid üzerindeki köşe (ör. uç köşesinin kendisi) de kenar kesişimine girer
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        m = sx[:, i] != sx[:, j]
        u = a[m, i, 0] / (a[m, i, 0] - a[m, j, 0])
        pts.append(a[m, i] + u[:, None] * (a[m, j] - a[m, i]))
    q = np.concatenate(pts)
    if len(q) < 20:
        return None
    yb = np.round(q[:, 1] * 2.0) / 2.0
    order = np.lexsort((-q[:, 2], yb))
    yb, ys, zs = yb[order], q[order, 1], q[order, 2]
    first = np.r_[True, yb[1:] != yb[:-1]]
    # dilimin en öndeki kesişiminin gerçek y'si (dilim merkezi değil: noktalar 0,5 mm'ye yuvarlanmasın)
    return ys[first], zs[first]


def profile_keypoints(verts: np.ndarray, faces: np.ndarray = None):
    """Kişinin kendi orta hat profilinden glabella, nasion (kök çukuru), pronasale (uç) ve subnazal; mm.

    Sabit FLAME köşeleri (V_NOSE_ROOT/TIP/SUBNASALE) şablon yüzünde doğru yerdedir; oturtma, öğrenilmiş burun ve
    profil oymaları burnu ve kökü kaydırınca (laz: uç ~6 mm aşağı) kök/uç noktası, kemer ve uç üstü araçlarının
    0-1 ekseni ve ölçüm çizgileri kişinin burnundan kayıyordu."""
    P = verts * 1000.0
    Rt0, T0, S0 = P[V_NOSE_ROOT], P[V_NOSE_TIP], P[V_SUBNASALE]
    out = dict(nasion=Rt0, tip=T0, subnasale=S0, glabella=P[V_GLABELLA])
    prof = _midline_profile(P, faces, float(T0[0])) if faces is not None else None
    if prof is None:
        return out
    y, z = prof
    out["profile"] = prof

    def arg(fn, lo, hi):
        # yalnız pencerenin içinde kalan uç değer (kenara düşerse gerçek çukur/tepe yok: FLAME köşesi kalır)
        m = (y >= lo) & (y <= hi)
        if m.sum() < 3:
            return None
        i = np.flatnonzero(m)[fn(z[m])]
        if min(y[i] - lo, hi - y[i]) < 1.0:
            return None
        return np.array([T0[0], y[i], z[i]])

    found = {}
    tip = arg(np.argmax, T0[1] - 12.0, T0[1] + 10.0)
    if tip is not None:
        found["tip"] = tip
        glab = arg(np.argmax, Rt0[1] + 4.0, Rt0[1] + 30.0)
        if glab is not None:
            found["glabella"] = glab
        nas = arg(np.argmin, tip[1] + 12.0, (glab[1] if glab is not None else Rt0[1] + 20.0) - 3.0)
        if nas is not None:
            found["nasion"] = nas
        # subnazal: uç ile üst dudak arasındaki en derin nokta (kolumella altı dudakla birleşim)
        lip = arg(np.argmax, S0[1] - 22.0, S0[1] - 4.0)
        if lip is not None:
            sub = arg(np.argmin, lip[1] + 1.0, tip[1] - 4.0)
            if sub is not None:
                found["subnasale"] = sub
    for k, v in found.items():
        if np.linalg.norm(v - out[k]) <= PROFILE_KP_MAX_MM:
            out[k] = v
    return out


def build_tools(verts: np.ndarray, mp_lmk3d: dict, faces: np.ndarray = None):
    """verts: (V,3) metre. mp_lmk3d: MediaPipe indeksi -> 3B konum (FLAME çerçevesi, m)."""
    P = verts * 1000.0  # mm
    masks = load_masks()
    nose = masks["nose"]
    is_nose = np.zeros(len(P), bool)
    is_nose[nose] = True
    # burun kenarına uzaklık -> yumuşak sınır
    d_in, _ = cKDTree(P[~is_nose]).query(P)
    b = np.where(is_nose, smoothstep(0.0, 6.0, d_in), 0.0)
    # Ucu taşıyan araçlar için geniş taban geçişi: burun tabanı (subnasale, delik tabanı, kanat birleşimi)
    # yüze yapışık kalır, ağırlık maske kenarından uca uzaklığın ~%75'i boyunca artar. 6 mm'lik b ile
    # 5 mm'lik uç hareketi o dar şeride yığılıp deriyi %20'ye sıkıştırıyor, kırışık/katlanma yapıyordu.
    ramp_len = float(np.clip(0.75 * d_in[V_NOSE_TIP], 8.0, 16.0))
    b_base = np.where(is_nose, smoothstep(0.0, ramp_len, d_in), 0.0)

    # kök, uç, subnazal kişinin kendi orta hat profilinden (sabit FLAME köşeleri oturtmadan sonra kayabiliyor)
    pk = profile_keypoints(verts, faces)
    T, Rt, S, Col = pk["tip"], pk["nasion"], pk["subnasale"], P[V_COLUMELLA]
    axis = T - Rt
    L = max(float(np.linalg.norm(axis)), 1e-6)
    t = ((P - Rt) @ axis) / (L * L)  # 0 kök, 1 uç

    # Yerel orta hat (kökten uca doğru burun eğriliğini izler)
    x_mid = Rt[0] + np.clip(t, 0.0, 1.0) * (T[0] - Rt[0])
    x_loc = P[:, 0] - x_mid
    ax_loc = np.abs(x_loc)
    dT = np.linalg.norm(P - T, axis=1)

    # sırt dışa normali (sagital düzlemde, eksene dik, öne doğru)
    a = axis / L
    nd = np.array([0.0, -a[2], a[1]])
    if nd[2] < 0:
        nd = -nd
    nd = nd / max(float(np.linalg.norm(nd)), 1e-6)
    h = (P - Rt) @ nd  # kök-uç çizgisine göre öne çıkıklık (mm)

    face = np.zeros(len(P), bool)
    face[masks["face"]] = True
    face[nose] = True

    alar = {}
    for side, idx in (("R", 129), ("L", 358)):
        if idx in mp_lmk3d:
            alar[side] = np.asarray(mp_lmk3d[idx]) * 1000.0
    if "R" in alar and "L" in alar:
        W_alar = float(np.linalg.norm(alar["L"] - alar["R"]))
        mid_x_alar = 0.5 * float(alar["L"][0] + alar["R"][0])
    else:
        W_alar = 36.0
        mid_x_alar = float(T[0])

    # Yeniden kurulmuş burun sırtı kemer profilini algıla (Gauss çekirdek regresyonu)
    mid_m = is_nose & (ax_loc < 5.0) & (t >= 0.02) & (t <= 0.94) & (h > -5.0)
    if mid_m.any():
        t_pts = np.concatenate([[0.0], t[mid_m], [1.0]])
        h_pts = np.concatenate([[0.0], h[mid_m], [0.0]])
        K = np.exp(-0.5 * ((t[:, None] - t_pts[None, :]) / 0.11) ** 2)
        h_ridge = (K @ h_pts) / np.maximum(K.sum(axis=1), 1e-6)
        h_pos = np.maximum(h_ridge, 0.0)
        h_max = float(h_pos[mid_m].max())
        h_crest = float(np.maximum(h[mid_m], 0.0).max())
        t_hump = float(np.clip(t[mid_m][np.argmax(h_pos[mid_m])], 0.22, 0.65))
    else:
        h_pos = np.zeros(len(P))
        h_max = 0.0
        h_crest = 0.0
        t_hump = 0.45

    def norm1(w):
        mx = float(np.max(w))
        return w / mx if mx > 1e-6 else w

    tools = []

    def add(tid, name, unit, lo, hi, view, kind, w, level="temel", **kw):
        w = np.asarray(w, dtype=np.float64)
        sel = np.nonzero(w > 1e-3)[0]
        tools.append(dict(id=tid, name=name, unit=unit, min=lo, max=hi, view=view, kind=kind, level=level,
                          idx=sel.tolist(), w=np.round(w[sel], 4).tolist(), **kw))

    # 1) Burun sırtı kemeri: kişiye özel merkez. Kemer, kökten uç üstüne (supratip, ~%75) çekilen düz çizgiden
    # sırtın en çok taştığı yerdir (yalnız %25–65 aralığında aranır). Kök-uç çizgisine göre en yüksek nokta
    # kullanıldığında uç lobülü / dolgun uç üstü tepeyi %67–80'e çekiyor, kaydırıcı burun ucunu sivriltiyordu.
    # Belirgin kemer yoksa (taşma < KEMER_MIN_MM) varsayılan anatomik konum (%42). Ucun %80'inden sonrası oynamaz.
    t_kemer, k_half, t_sup = _kemer_center(t, h, mid_m)
    prof_t = window(t, t_kemer, k_half)
    dorsal = smoothstep(-5.0, 0.0, h)
    sx = np.clip(0.25 * W_alar, 8.0, 11.5)
    w = norm1(b * prof_t * dorsal * smoothstep(0.02, 0.14, t) * smoothstep(t_sup + 0.04, t_sup - 0.14, t)
              * gauss(x_loc, sx))
    lo_kemer = -int(np.clip(np.ceil(h_crest + 1.2), 4, 8))
    add("kemer", "Burun sırtı kemeri", "mm", lo_kemer, 2, "profil", "translate", w, dir=nd.tolist())

    # 2) Uç çıkıklığı (burun uzunluğuna uyarlı yarıçap)
    r_tip = np.clip(0.28 * L, 8.5, 13.0)
    w = norm1(b_base * gauss(dT, r_tip) * smoothstep(0.25, 0.75, t))
    add("uc_cikiklik", "Burun ucu çıkıklığı", "mm", -5, 4, "profil", "translate", w, dir=[0.0, 0.0, 1.0])

    # 3) Uç kalkıklığı (uç-kolumella lobül segmenti ve burun uzunluğuna uyarlı pivot)
    seg = Col - T
    seg_l2 = max(float(np.dot(seg, seg)), 1e-6)
    u_lob = np.clip(((P - T) @ seg) / seg_l2, 0.0, 1.0)
    d_lobule = np.linalg.norm(P - (T + u_lob[:, None] * seg), axis=1)
    r_rot = np.clip(0.32 * L, 10.0, 14.5)
    pivot = np.array([T[0], S[1] + 0.15 * L, S[2] - 0.16 * L])
    w = norm1(b_base * gauss(d_lobule, r_rot) * smoothstep(0.40, 0.78, t))
    add("uc_kalkiklik", "Burun ucu kalkıklığı", "°", -15, 20, "profil", "rotate", w,
        pivot=(pivot / 1000).tolist(), axis=[1.0, 0.0, 0.0])

    # 4) Uç genişliği
    r_tw = np.clip(0.24 * L, 8.0, 11.5)
    w = norm1(b * gauss(dT, r_tw) * smoothstep(0.5, 4.0, ax_loc) * smoothstep(0.55, 0.85, t))
    add("uc_genislik", "Burun ucu genişliği", "mm", -3, 2, "on", "lateral", w, mid_x=float(T[0] / 1000.0))

    # 5) Kanat tabanı genişliği (yüze birleşim bölgesi ve gerçek kanat genişliğine uyarlı)
    r_alar = np.clip(0.18 * W_alar, 5.5, 8.5)
    x_alar = P[:, 0] - mid_x_alar
    ax_alar = np.abs(x_alar)
    w = np.zeros(len(P))
    for side, c in alar.items():
        sgn_c = np.sign(c[0] - mid_x_alar)
        s = np.sign(x_alar) == sgn_c
        w = np.maximum(w, face * s * gauss(np.linalg.norm(P - c, axis=1), r_alar))
    w = norm1(w * smoothstep(2.0, 6.0, ax_alar))
    add("kanat_tabani", "Kanat tabanı genişliği", "mm", -4, 2, "alt", "lateral", w, mid_x=float(mid_x_alar / 1000.0))

    # 6) Burun sırtı genişliği (sırt kemer bölgesine ve alar genişliğe uyarlı)
    c_sg = 0.5 * (t_hump + 0.45) if h_max > 1.2 else 0.48
    sx_sg = np.clip(0.24 * W_alar, 8.0, 11.5)
    w = norm1(b * window(t, c_sg, 0.42) * smoothstep(-8.0, -1.0, h) * smoothstep(0.5, 3.5, ax_loc) * gauss(x_loc, sx_sg))
    add("sirt_genislik", "Burun sırtı genişliği", "mm", -3, 2, "on", "lateral", w,
        mid_x=float(0.5 * (Rt[0] + T[0]) / 1000.0))

    # ---- Ek araçlar (F14) ----
    # Göz ve dudaktan uzaklık: kök ve kolumella araçları burun maskesi kenarına yakın, korunan bölgeye taşmasın
    d_eye = cKDTree(P[np.r_[masks["eye_region"], masks["left_eyeball"], masks["right_eyeball"]]]).query(P)[0]
    d_lip = cKDTree(P[masks["lips"]]).query(P)[0]
    guard = smoothstep(1.0, 6.0, d_eye) * smoothstep(1.0, 5.0, d_lip)

    # 7) Burun kökü yüksekliği: gözler arasındaki başlangıç noktası öne/arkaya. FLAME eye_region maskesi
    # kökü de kapsadığından (guard kökte 0, araç kökü oynatamıyor, etkisi ~7 mm aşağı sırta kayıyordu)
    # burada yalnız göz kürelerine yakınlık (kapaklar) korunur; kök göz küresinden ~30 mm uzakta.
    d_ball = cKDTree(P[np.r_[masks["left_eyeball"], masks["right_eyeball"]]]).query(P)[0]
    guard_root = smoothstep(4.0, 12.0, d_ball) * smoothstep(1.0, 5.0, d_lip)
    r_root = np.clip(0.22 * L, 7.0, 10.0)
    w = norm1(face * guard_root * gauss(np.linalg.norm(P - Rt, axis=1), r_root) * gauss(x_loc, 9.0)
              * smoothstep(-0.35, -0.05, t) * smoothstep(0.55, 0.25, t))
    add("kok", "Burun kökü", "mm", -3, 3, "profil", "translate", w, level="ek", dir=[0.0, 0.0, 1.0])

    # 8) Burun uzunluğu: uç kök->uç ekseni boyunca uzar/kısalır, kökte sıfır; taban yüze yapışık (b_base)
    w = norm1(b_base * guard * smoothstep(0.05, 0.85, t) * gauss(x_loc, 0.45 * W_alar))
    add("uzunluk", "Burun uzunluğu", "mm", -5, 5, "profil", "translate", w, level="ek", dir=a.tolist())

    # 9) Delikler arası köprü (kolumella): yandan görünürlüğü için aşağı/yukarı
    r_col = np.clip(0.14 * L, 4.5, 7.0)
    below_tip = smoothstep(T[1] + 1.0, T[1] - 3.0, P[:, 1])
    w = norm1(face * guard * gauss(np.linalg.norm(P - Col, axis=1), r_col) * gauss(x_loc, 4.0) * below_tip)
    add("kolumella", "Delikler arası köprü", "mm", -3, 3, "profil", "translate", w, level="ek", dir=[0.0, -1.0, 0.0])

    # 10) Kanat açıklığı: burun deliklerinin dışa açılması (kanat lobülü, tabanı değil)
    w = np.zeros(len(P))
    for side, c in alar.items():
        sgn_c = np.sign(c[0] - mid_x_alar)
        c_lob = c + 0.30 * (T - c)  # kanat tabanından uca doğru kanat lobülü
        s = np.sign(x_alar) == sgn_c
        w = np.maximum(w, b * s * gauss(np.linalg.norm(P - c_lob, axis=1), np.clip(0.16 * W_alar, 5.0, 7.5)))
    w = norm1(w * smoothstep(3.0, 7.0, ax_alar))
    add("kanat_acikligi", "Kanat açıklığı", "mm", -2, 2, "alt", "lateral", w, level="ek",
        mid_x=float(mid_x_alar / 1000.0))

    # 11) Eğrilik düzeltme: burun orta hattını yüzün orta hattına çeker (yüzde)
    lip_x = float(np.asarray(mp_lmk3d[0])[0] * 1000.0) if 0 in mp_lmk3d else float(S[0])
    face_mid = 0.5 * (float(P[V_GLABELLA][0]) + lip_x)
    dev = (x_mid - face_mid) * smoothstep(0.0, 0.35, t)  # kökte sıfır, uca doğru tam sapma
    sgn_dev = 1.0 if float(np.sum(b * dev)) >= 0 else -1.0
    # öteleme türü: p += w * v * 0.001 * dir; v=100 iken sapma (mm) kadar orta hatta gelsin
    w = b * np.maximum(sgn_dev * dev, 0.0) / 100.0
    add("egrilik", "Eğrilik düzeltme", "%", 0, 100, "on", "translate", w, level="ek",
        dir=[-sgn_dev, 0.0, 0.0], deviation_mm=round(float(np.max(np.abs(dev[is_nose]))), 2))

    # 12) Uç üstü çukurluğu (supratip): + değer çukuru derinleştirir
    # pencere 0.20 -> 0.26: kaba FLAME ağında 3-4 üçgenlik alan köşeli "V" çentik veriyordu; uçta ağırlık ~0.06
    w = norm1(b * window(t, float(np.clip(t_sup, 0.68, 0.88)), 0.26) * gauss(x_loc, 7.0) * smoothstep(-6.0, -1.0, h))
    # referans görünüm profil: çukur sırt çizgisinde, 45°den bakınca 2 mm'lik değişim neredeyse görünmüyor
    add("uc_ustu", "Uç üstü çukurluğu", "mm", -2, 2, "profil", "translate", w, level="ek", dir=(-nd).tolist())

    # rhinion (kemik-kıkırdak birleşimi): kemer merkezinde orta hat profili üzerinde. MediaPipe 195 bazı kişilerde
    # uç üstüne düşüyor, alın-burun açısı ölçümü kayıyordu.
    rhinion = np.asarray(mp_lmk3d[195]) if 195 in mp_lmk3d else (Rt + T) / 2000.0
    if "profile" in pk:
        py, pz = pk["profile"]
        yr = Rt[1] + float(np.clip(t_kemer, 0.3, 0.5)) * (T[1] - Rt[1])
        if py.min() <= yr <= py.max():
            rhinion = np.array([0.5 * (Rt[0] + T[0]), yr, float(np.interp(yr, py, pz))]) / 1000.0
    keypoints = dict(
        tip=(T / 1000).tolist(),
        root=(Rt / 1000).tolist(),
        nasion=(Rt / 1000).tolist(),
        glabella=(pk["glabella"] / 1000).tolist(),
        rhinion=rhinion.tolist(),
        columella=(Col / 1000).tolist(),
        subnasale=(S / 1000).tolist(),
        hump_t=round(t_hump, 3),
        kemer_t=round(t_kemer, 3),
        supratip_t=round(t_sup, 3),
        hump_mm=round(h_crest, 2),
    )
    if 0 in mp_lmk3d:
        keypoints["upper_lip"] = np.asarray(mp_lmk3d[0]).tolist()
    if "R" in alar:
        keypoints["alar_right"] = (alar["R"] / 1000).tolist()
    if "L" in alar:
        keypoints["alar_left"] = (alar["L"] / 1000).tolist()
    return tools, keypoints
