"""Profil fotoğraflarındaki burun dış hattına son ince oturtma (sırt kamburu / uç üstü çukuru).

Silüet aşaması burun tabanını ve serbest ofsetleri medyan hataya göre oturtur; medyan 0,5 mm iken sırtın
üst yarısında +1,5 mm kambur, uç üstünde -2 mm çukur kalabiliyor (gözle çok belirgin). Burada burun orta
hattı boyunca düzgün bir eğri (profil açısına göre B-spline) ile köşeler yüzey normali yönünde (yalnız
y-z düzleminde) itilir; hedef, kabul edilmiş profil kameralarında fotoğraf kenarına noktadan-doğruya
uzaklıktır. Bu, kullanıcının kemer / uç çıkıklığı kaydırıcılarıyla elle yaptığını otomatik yapar; sonuç
modelin kendisi olur (araçlar bu şekilden sıfırdan başlar).
"""
import numpy as np
from scipy.spatial import cKDTree

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import load_masks, vertex_normals
from .raster import model_silhouette

CARVE_K = 15  # kontrol noktası sayısı (profil açısı boyunca)
CARVE_ITERS = 8
CARVE_SMOOTH = 8.0  # kontrol noktalarında ikinci fark düzgünlüğü
CARVE_RIDGE = 0.1
CARVE_MAX_MM = 4.0
CARVE_HUBER_MM = 1.0
CARVE_OUTLIER_MM = 6.0
CARVE_MIDLINE_MM = 9.0  # orta hattan uzaklaştıkça etki azalır (kanatlar yerinde kalır)
CARVE_GUARD_MM = 0.15  # ön burun silüeti en çok bu kadar kötüleşebilir
# Korumaya yalnız ön görünüm girer: 45° fotoğraflarda burun kenarı yanak/gölgeyle karışıp sırt şeklini
# bozuyor (kullanıcı kararı: şekilde öncelik 90° profiller ve ön). 45° değerleri yalnız özete yazılır.
CARVE_GUARD_VIEWS = ("front",)
# ön fotoğrafta burun yüzün içinde kaldığından silüetle ölçülemiyor: ön burun noktalarına (MediaPipe)
# ortalama uzaklık bu kadar mm'den fazla artarsa oturtma geri alınır
CARVE_FRONT_MM = 0.3
# iki yan ayrı eğri: sol profil uçta +2 mm, sağ profil 0 diyebiliyor (gerçek asimetri / kamera); simetrik eğri
# ikisini birden karşılayamıyordu. Yanlar orta hatta CARVE_SIDE_MM genişliğinde yumuşakça birleşir.
CARVE_SIDE_MM = 1.5
CARVE_WORSE_PEN = 3.0  # başlangıcından kötüleşen profil hatasının cezası
CARVE_SYM = 2.0  # iki yan eğrinin farkına ceza (veri gerektirmedikçe simetrik kalır)
# Alt yüz: FLAME şekil uzayı dudak/çene profilini ortalamaya yakın bırakıyor (herkeste benzer çene); aynı
# yöntemle profil fotoğrafının dudak-çene hattına oturtulur. Dudak ve çene burundan geniş.
LOWER_MIDLINE_MM = 16.0


def _ss(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0, 1)
    return u * u * (3 - 2 * u)


def _field(verts, faces):
    """Köşe başına (ağırlık, profil parametresi s, y-z normal yönü)."""
    masks = load_masks()
    P = verts * 1000.0
    nose = np.zeros(len(P), bool)
    nose[masks["nose"]] = True
    d_in = cKDTree(P[~nose]).query(P)[0]
    b = np.where(nose, _ss(0.0, 5.0, d_in), 0.0)
    Rt, T, S = P[V_NOSE_ROOT], P[V_NOSE_TIP], P[V_SUBNASALE]
    w = b * np.exp(-0.5 * ((P[:, 0] - T[0]) / CARVE_MIDLINE_MM) ** 2)
    # profil parametresi: kök-subnazal ortasından bakış açısı (kök 0, uç ~0.5, subnazal 1)
    C = 0.5 * (Rt + S)
    ang = lambda Q: np.arctan2(Q[..., 2] - C[2], Q[..., 1] - C[1])
    a0, a1 = ang(Rt), ang(S)
    s = (ang(P) - a0) / (a1 - a0)
    n = vertex_normals(verts, faces).copy()
    n[:, 0] = 0.0
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    side = 1.0 / (1.0 + np.exp(-(P[:, 0] - T[0]) / CARVE_SIDE_MM))
    return w, s, n, side


def _field_lower(verts, faces):
    """Alt yüz (üst dudak, dudaklar, dudak altı çukuru, çene, çene altı başlangıcı) için (ağırlık, s, normal, yan).
    s: dudak-çene profilinin arkasındaki bir noktadan bakış açısı (subnazal 0, çenenin en alt noktası 1)."""
    masks = load_masks()
    P = verts * 1000.0
    nose = np.zeros(len(P), bool)
    nose[masks["nose"]] = True
    face = np.zeros(len(P), bool)
    face[masks["face"]] = True
    for k in ("left_eyeball", "right_eyeball", "left_ear", "right_ear"):
        face[masks[k]] = False
    Sb = P[V_SUBNASALE]
    mid = face & (np.abs(P[:, 0] - Sb[0]) < 8.0)
    M = P[mid][np.argmin(P[mid, 1])]  # çenenin en alt orta noktası
    d_nose = cKDTree(P[nose]).query(P)[0]
    w = (face * _ss(2.0, 6.0, d_nose) * _ss(Sb[1] - 1.0, Sb[1] - 6.0, P[:, 1])
         * np.exp(-0.5 * ((P[:, 0] - Sb[0]) / LOWER_MIDLINE_MM) ** 2))
    C = np.array([Sb[0], 0.5 * (Sb[1] + M[1]), Sb[2] - 30.0])
    ang = lambda Q: np.arctan2(Q[..., 2] - C[2], Q[..., 1] - C[1])
    a0, a1 = ang(Sb), ang(M)
    s = (ang(P) - a0) / (a1 - a0)
    w = w * _ss(1.45, 1.25, s)  # boyuna inmesin
    n = vertex_normals(verts, faces).copy()
    n[:, 0] = 0.0
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    side = 1.0 / (1.0 + np.exp(-(P[:, 0] - Sb[0]) / CARVE_SIDE_MM))
    return w, s, n, side


def _basis(s, side, s_max=1.1):
    """s -> (N, 2K) düzgün çan tabanı (kontrol noktaları -0.1..s_max), iki yan için ayrı."""
    ck = np.linspace(-0.1, s_max, CARVE_K)
    h = ck[1] - ck[0]
    B = np.exp(-0.5 * ((s[:, None] - ck[None]) / h) ** 2)
    return np.concatenate([B * side[:, None], B * (1.0 - side[:, None])], 1)


def _target_normals(tg):
    tree = cKDTree(tg)
    _, nb = tree.query(tg, k=min(9, len(tg)))
    Q = tg[nb] - tg[nb].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", Q, Q)
    _, vec = np.linalg.eigh(cov)
    return tree, vec[:, :, 0]  # en küçük özdeğer: kenar normali


def _rows(verts, faces, cam, tree, tn, tg, allowed_f, face_w, w, Bv, n):
    f, bb, ww = model_silhouette(verts, faces, cam, allowed_f, face_w)
    keep = ww > 0.15
    f, bb = f[keep], bb[keep]
    if len(f) < 10:
        return None
    tri = faces[f]
    Pm = (verts[tri] * bb[..., None]).sum(1)
    px, z = cam.project(Pm)
    d, j = tree.query(px)
    q, nq = tg[j], tn[j]
    mm = 1000.0 * z / cam.f
    r = ((q - px) * nq).sum(1) * mm
    ok = (np.abs(r) < CARVE_OUTLIER_MM) & (d * mm < CARVE_OUTLIER_MM)
    if ok.sum() < 10:
        return None
    tri, bb, px, nq, r = tri[ok], bb[ok], px[ok], nq[ok], r[ok]
    uvn = (px - [cam.cx, cam.cy]) / cam.f
    G = cam.R[None, :2, :] - uvn[:, :, None] * cam.R[None, 2:3, :]  # (N,2,3) mm -> mm (görüntü düzlemi)
    g = np.einsum("ni,nij->nj", nq, G)  # (N,3)
    coef = (bb[..., None, None] * (w[tri][..., None, None] * Bv[tri][..., :, None] * n[tri][..., None, :])).sum(1)  # (N,K,3)
    A = np.einsum("nj,nkj->nk", g, coef)
    return A, r


def carve_profile_nose(verts, flame, prof, guard, profile_match, log=print, front_check=None, region="nose"):
    """prof: [(ad, kamera, hedef)] kabul edilmiş profiller; guard: [(ad, kamera, hedef)] ön/çapraz görünümler.
    region: "nose" (burun sırtı/ucu) ya da "lower" (dudaklar/çene). Döndürür (köşeler, özet)."""
    lower = region == "lower"
    title = "Alt yüz (dudak/çene) profil oturtması" if lower else "Profil burun hattı oturtması"
    faces = flame.faces
    from .fit import _sil_setup

    S = _sil_setup(flame)
    allowed_f = S["allowed_f"]
    w, s, n, side = (_field_lower if lower else _field)(verts.astype(np.float64), faces)
    face_w = w[faces].max(1)
    tgs = [(name, cam, *_target_normals(tg), tg) for name, cam, tg in prof if tg is not None and len(tg) > 50]
    if not tgs:
        return verts, None
    Bv = _basis(s, side, s_max=1.4 if lower else 1.1)
    K = CARVE_K
    D2 = np.diff(np.eye(K), 2, axis=0)
    one = CARVE_SMOOTH * D2.T @ D2 + CARVE_RIDGE * np.eye(K)
    Z = np.zeros((K, K))
    reg = np.block([[one, Z], [Z, one]]) + CARVE_SYM * np.block([[np.eye(K), -np.eye(K)], [-np.eye(K), np.eye(K)]])
    c = np.zeros(2 * K)
    base = verts.astype(np.float64)

    def apply(cc):
        disp = (w * (Bv @ cc))[:, None] * n
        m = np.abs(disp).max()
        if m > CARVE_MAX_MM:
            disp *= CARVE_MAX_MM / m
        return base + disp / 1000.0

    def err(V):
        out = {}
        for name, cam, tree, tn, tg in tgs:
            rr = _rows(V, faces, cam, tree, tn, tg, allowed_f, face_w, w, Bv, n)
            out[name] = float(np.mean(np.abs(rr[1]))) if rr is not None else None
        return out

    def cost(e, cc):
        vals = [v for v in e.values() if v is not None]
        if not vals:
            return np.inf
        # bir profili iyileştirirken ötekini bozmasın: başlangıcından kötüleşen görünüm ağır cezalı
        worse = sum(max(0.0, v - before[k]) for k, v in e.items() if v is not None and before.get(k) is not None)
        return np.mean(vals) + CARVE_WORSE_PEN * worse + 1e-3 * float(cc @ reg @ cc)

    before = err(base)
    V = base
    cur = cost(before, c)
    for _ in range(CARVE_ITERS):
        As, bs = [], []
        for name, cam, tree, tn, tg in tgs:
            rr = _rows(V, faces, cam, tree, tn, tg, allowed_f, face_w, w, Bv, n)
            if rr is None:
                continue
            A, r = rr
            hw = np.sqrt(np.minimum(1.0, CARVE_HUBER_MM / np.maximum(np.abs(r), 1e-6)))
            As.append(A * hw[:, None] / np.sqrt(len(r)) * 10)
            bs.append(r * hw / np.sqrt(len(r)) * 10)
        if not As:
            break
        A, b = np.concatenate(As), np.concatenate(bs)
        dc = np.linalg.solve(A.T @ A + reg, A.T @ b - reg @ c)
        # adım küçültme: yalnız hatayı azaltan adım kabul edilir (eşleşmeler değişince doğrusal model sapabiliyor)
        for alpha in (1.0, 0.5, 0.25):
            V_try = apply(c + alpha * dc)
            e_try = err(V_try)
            if cost(e_try, c + alpha * dc) < cur - 1e-3:
                c, V, cur = c + alpha * dc, V_try, cost(e_try, c + alpha * dc)
                break
        else:
            break
    after = err(V)
    summary = dict(before={k: round(v, 2) for k, v in before.items() if v is not None},
                   after={k: round(v, 2) for k, v in after.items() if v is not None},
                   max_mm=round(float(np.abs((V - base) * 1000).max()), 2))
    gain = [before[k] - after[k] for k in before if before[k] is not None and after.get(k) is not None]
    if not gain or np.mean(gain) < 0.05 or min(gain) < -0.05:
        summary["applied"] = False
        log(f"{title} uygulanmadı: {summary}")
        return verts, summary
    # ön burun silüeti bozulmasın (çaprazlar yalnız raporlanır)
    summary["guard_mm"] = {}
    for name, cam, tg in ([] if lower else guard):
        if tg is None:
            continue
        m0, m1 = profile_match(base, cam, tg), profile_match(V, cam, tg)
        if m0 and m1:
            summary["guard_mm"][name] = (round(m0[1], 2), round(m1[1], 2))
    for name, (g0, g1) in summary["guard_mm"].items():
        if name in CARVE_GUARD_VIEWS and g1 > g0 + CARVE_GUARD_MM:
            summary.update(applied=False, guard=name)
            log(f"Profil burun hattı oturtması geri alındı ({name} silüeti kötüleşti): {summary}")
            return verts, summary
    if front_check is not None:
        f0, f1 = front_check(base), front_check(V)
        summary["front_mm"] = (round(f0, 2), round(f1, 2))
        if f1 > f0 + CARVE_FRONT_MM:
            summary.update(applied=False, guard="front")
            log(f"{title} geri alındı (ön fotoğraf noktaları kötüleşti): {summary}")
            return verts, summary
    summary["applied"] = True
    log(f"{title} (ort. mm, önce -> sonra): {summary}")
    return V.astype(verts.dtype), summary


# Burun yüzeyi yumuşatma: serbest ofsetler, öğrenilmiş düzeltme ve oymalar FLAME'in seyrek burun ağında
# köşe köşe yumru bırakabiliyor (abla2 alttan bakınca tırtıklı). Şablondan fark (ofset) alanı bi-Laplace ile
# yumuşatılır; şablonun kendi yapısı (kanat oluğu, burun delikleri) korunur. Profil/ön uyumu bozulursa
# daha zayıf denenir, o da olmazsa uygulanmaz.
NOSE_SMOOTH_ALPHAS = (2.0, 1.0, 0.5)
NOSE_SMOOTH_RAMP_MM = 4.0  # burun maskesi kenarından içeri bu mesafede tam etki (yanakla dikiş olmasın)
NOSE_SMOOTH_WORSE_MM = 0.05  # her profilde izin verilen kötüleşme
NOSE_SMOOTH_FRONT_MM = 0.15


def smooth_nose(verts, flame, prof, profile_match, log=print, front_check=None):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    faces = np.asarray(flame.faces)
    V0 = verts.astype(np.float64)
    T = flame.v_template.detach().cpu().numpy().astype(np.float64)
    n = len(V0)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    Adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    Adj.data[:] = 1.0
    L = sp.eye(n) - sp.diags(1.0 / np.asarray(Adj.sum(1)).ravel()) @ Adj
    nose = np.zeros(n, bool)
    nose[load_masks()["nose"]] = True
    P = V0 * 1000.0
    b = np.where(nose, _ss(0.0, NOSE_SMOOTH_RAMP_MM, cKDTree(P[~nose]).query(P)[0]), 0.0)
    D = V0 - T
    wfix = 1.0 + 1e4 * (1.0 - b)
    LL = (L.T @ L).tocsc()

    def errs(V):
        out = {}
        for name, cam, tg in prof:
            m = profile_match(V, cam, tg) if tg is not None else None
            if m is not None:
                out[name] = m[1]
        return out

    e0 = errs(V0)
    f0 = front_check(V0) if front_check is not None else None
    summary = dict(before={k: round(v, 2) for k, v in e0.items()})
    for alpha in NOSE_SMOOTH_ALPHAS:
        lu = spl.splu((sp.diags(wfix) + alpha * LL).tocsc())
        Ds = np.stack([lu.solve(wfix * D[:, k]) for k in range(3)], 1)
        V = T + D + b[:, None] * (Ds - D)
        e1 = errs(V)
        bad = [k for k in e0 if k in e1 and e1[k] > e0[k] + NOSE_SMOOTH_WORSE_MM]
        f1 = front_check(V) if front_check is not None else None
        if not bad and (f0 is None or f1 <= f0 + NOSE_SMOOTH_FRONT_MM):
            summary.update(applied=True, alpha=alpha, after={k: round(v, 2) for k, v in e1.items()},
                           max_mm=round(float(np.abs(V - V0).max() * 1000), 2),
                           front_mm=None if f0 is None else (round(f0, 2), round(f1, 2)))
            log(f"Burun yüzeyi yumuşatma: {summary}")
            return V.astype(verts.dtype), summary
    summary["applied"] = False
    log(f"Burun yüzeyi yumuşatma uygulanmadı (profil uyumu bozuluyordu): {summary}")
    return verts, summary
