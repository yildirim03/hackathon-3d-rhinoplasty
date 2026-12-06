"""Çok açılı FLAME oturtma: yüz noktaları + kayan yanak/çene konturu."""
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .depth_cue import extract_oblique_nose_contour
from .raster import model_silhouette
from .head_contour import refine_head
from .chin_fit import CHIN_FIT, fit_chin
from .nose_fit import refine_nose
from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import FLAME, load_masks, rodrigues

V_COLUMELLA = 3573

FOCAL_FACTOR = 0.9  # telefon kamerası için kaba odak (piksel = faktör * uzun kenar)
# Kırpılmış fotoğraf / ekran görüntüsünde yüz kareyi doldurur; sabit odakla kamera başa 0,34 m'ye
# oturuyor, yanlış (aşırı) perspektif 3B burnu çarpıtıyordu. Kırpma perspektifi değiştirmez: gerçek çekim
# uzaklığı ~0,5 m. İlk pozun uzaklığı bundan kısaysa odağı oranla büyüt (kırpılmamışlar 0,45–0,53 m: dokunulmaz).
CAM_DIST_MIN = 0.45

# MediaPipe alt yüz ovali (yanak -> çene -> yanak)
MP_OVAL = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
           377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
MP_NOSE = {168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358}
MP_NOSE_ALAR = {129, 98, 327, 358}
FRONT_ALAR_BOOST = 3.5  # ön görünümde burun kanadı noktalarının ağırlığı (silüet aşaması; 1 = kapalı)
MP_NOSE_BRIDGE = {6, 197, 195, 5}
MP_NOSE_PROFILE = {6, 197, 195, 5, 4}
# 45° görünümde MediaPipe burun ucu/kanat noktaları kendi ortalama şablonuna döner (sentetik testte uzun
# burunda 13-23 px geride kalıyor, scripts/nose_bench.py). Çapraz görünümde bunlara güvenilmez; kök noktaları kalır.
MP_NOSE_OBLIQUE_DROP = {197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358}
OBLIQUE_NOSE_SCALE = 0.15  # çapraz görünümde bu noktaların ağırlık çarpanı. Sentetik: bizim test (SAM+Pixel3DMM,
# 4 burun) 0 -> 0.83, 0.15 -> 0.79, 1 -> 0.83 mm; scripts/nose_bench.py (2 seed, aşırı uzun burunlar dahil)
# 0 -> 3.50, 0.15 -> 3.56, 1 -> 4.87 mm
OBLIQUE_YAW = 20.0
HEAD_REFINE = True  # yanak/çene/arka kafa kontur düzeltmesi + burun düzeltmesi (backend/head_contour.py)
NOSE_REFINE = True  # oturtma sonrası yüz noktası + ön kenar ile yerel burun düzeltmesi (backend/nose_fit.py)
# silüet aşamasında burun sırtı/çıkıntı için ayrı yüz noktası ağırlıkları (kapalı: sentetikte +0.06 mm)
SIL_LMK_WEIGHTS = False
MP_INNER_LIP = {13, 14, 78, 308, 80, 81, 82, 87, 88, 95, 178, 191, 310, 311, 312, 317, 318, 324, 402, 415}


def _lmk_weight(i):
    if i in MP_NOSE:
        return 3.0
    if i in MP_INNER_LIP:
        return 2.0
    return 1.0


def _lmk_sil_weight(i):
    if i in MP_NOSE_BRIDGE:
        return 0.4
    if i in MP_NOSE or i in MP_INNER_LIP:
        return 2.0
    return 1.0


def _lmk_sil_overhang_weight(i):
    if i in MP_NOSE_PROFILE:
        return 0.15
    return _lmk_sil_weight(i)


@dataclass
class Camera:
    R: np.ndarray  # (3,3) FLAME -> kamera (OpenCV: x sağ, y aşağı, z ileri)
    t: np.ndarray  # (3,)
    f: float
    cx: float
    cy: float
    W: int
    H: int

    def project(self, X):
        Xc = X @ self.R.T + self.t
        return np.stack([self.f * Xc[:, 0] / Xc[:, 2] + self.cx, self.f * Xc[:, 1] / Xc[:, 2] + self.cy], 1), Xc[:, 2]

    def center(self):
        """Kamera merkezinin FLAME çerçevesindeki konumu."""
        return -self.R.T @ self.t

    def to_dict(self):
        return dict(R=self.R.tolist(), t=self.t.tolist(), f=self.f, cx=self.cx, cy=self.cy, W=self.W, H=self.H)


_flame = None


def get_flame():
    global _flame
    if _flame is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _flame = FLAME(dev)
        _flame.face_mask = torch.tensor(load_masks()["face"], device=dev)
    return _flame


def _init_pose(flame, lmk2d, K):
    X = flame.landmarks(flame.v_template).detach().cpu().numpy().astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(X, lmk2d, K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(X, lmk2d, K, None, rvec, tvec, useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    return rvec.ravel(), tvec.ravel()


SIL_ITERS = (6, 30)  # silüet aşaması: (eşleşme turu, tur başına adım)


# ifade: nötr fotoğraf; 30 bileşen/zayıf önsel ifadenin burun şeklini üstlenmesine izin veriyordu
EXPR_REG = 1e-2
SHAPE_REG = 2e-4  # yüz noktası aşaması şekil önseli
# silüet aşaması şekil önseli. 2e-4 yüzleri ortalamaya çekiyordu (|şekil| 1,2-2,2; herkeste benzer çene/ağız):
# dudak/çene profil hattını ayrıca profile_carve (region="lower") oturtur
SHAPE_REG_SIL = 2e-5
N_EXPR_FIT = 10


def fit(views, n_shape=120, n_expr=None, iters=(80, 350), sil_targets=None, sil_iters=None,
        profiles=None, log=print, stages=None, depth_maps=None):
    """views: [{'lmk': (478,3), 'W','H'}]. sil_targets: görünüm başına (N,2) ten/arka plan sınır pikselleri.
    profiles: yüz noktası kullanılmayan profil görünümleri [{'W','H','name','targets','pair'}]; kamera
    yüz noktalarıyla oturtulmuş modelden silüete hizalanır, hizalanamazsa atlanır.
    depth_maps: görünüm başına sıkı yüz derinlik haritası sözlüğü veya None.

    Döndürür: (verts (V,3) np, [Camera] (views + kabul edilen profiller), params, kabul edilen profil adları)."""
    sil_iters = sil_iters or SIL_ITERS
    n_expr = n_expr or N_EXPR_FIT
    flame = get_flame()
    dev = flame.device
    mp_list = [int(i) for i in flame.mp_indices]
    lw_base = np.array([_lmk_weight(i) for i in mp_list], dtype=np.float32)
    if SIL_LMK_WEIGHTS:
        lw_sil_base = np.array([_lmk_sil_weight(i) for i in mp_list], dtype=np.float32)
        lw_over_base = np.array([_lmk_sil_overhang_weight(i) for i in mp_list], dtype=np.float32)
    else:
        lw_sil_base = lw_over_base = lw_base
    drop = torch.tensor([float(i in MP_NOSE_OBLIQUE_DROP) for i in mp_list], device=dev)
    # görünüm başına çarpan: çapraz görünümlerde güvenilmez burun noktaları zayıflatılır
    view_mul = [1 - (1 - OBLIQUE_NOSE_SCALE) * drop if abs(v.get("info", {}).get("yaw", 0)) > OBLIQUE_YAW
                else torch.ones_like(drop) for v in views]

    targets, scales, Ks, rv0, tv0 = [], [], [], [], []
    lw_views, lw_sil_views, lw_over_views = [], [], []
    for v in views:
        W, H = v["W"], v["H"]
        f = FOCAL_FACTOR * max(W, H)
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        l2 = v["lmk"][flame.mp_indices, :2]
        r, t = _init_pose(flame, l2, K)
        d0 = float(np.linalg.norm(t))
        if 0 < d0 < CAM_DIST_MIN:
            f *= CAM_DIST_MIN / d0
            K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
            r, t = _init_pose(flame, l2, K)
            log(f"{v.get('name', '?')}: yakın/kırpılmış kare ({d0:.2f} m), odak x{CAM_DIST_MIN / d0:.2f} -> {np.linalg.norm(t):.2f} m")
        Ks.append(K)
        rv0.append(r)
        tv0.append(t)
        targets.append(torch.tensor(l2, dtype=torch.float32, device=dev))
        oval = torch.tensor(v["lmk"][MP_OVAL, :2], dtype=torch.float32, device=dev)
        v["_oval"] = oval
        # ölçek: yüz noktalarının yayılımı (piksel)
        scales.append(float(np.linalg.norm(l2 - l2.mean(0), axis=1).mean()))

        # ön görünümde burun kanatlarını güçlendir
        R0 = cv2.Rodrigues(r)[0]
        cam_c = -R0.T @ t
        yaw_deg = float(np.degrees(np.arctan2(cam_c[0], cam_c[2])))
        front_boost = np.array([FRONT_ALAR_BOOST if (abs(yaw_deg) <= 15.0 and idx in MP_NOSE_ALAR) else 1.0 for idx in mp_list],
                               dtype=np.float32)
        lw_views.append(torch.tensor(lw_base, device=dev))
        lw_sil_views.append(torch.tensor(np.where(front_boost > 1.0, front_boost, lw_sil_base), device=dev))
        lw_over_views.append(torch.tensor(np.where(front_boost > 1.0, front_boost, lw_over_base), device=dev))

    nv = len(views)
    params_extra = {}
    shape = torch.zeros(n_shape, device=dev, requires_grad=True)
    expr = torch.zeros(n_expr, device=dev, requires_grad=True)
    jaw_open = torch.zeros(1, device=dev, requires_grad=True)  # yalnız açılma ekseni
    rvec = torch.tensor(np.array(rv0), dtype=torch.float32, device=dev, requires_grad=True)
    tvec = torch.tensor(np.array(tv0), dtype=torch.float32, device=dev, requires_grad=True)
    Kt = torch.tensor(np.array(Ks), dtype=torch.float32, device=dev)

    def project(X, i):
        R = rodrigues(rvec[i])
        Xc = X @ R.T + tvec[i]
        uv = Xc[:, :2] / Xc[:, 2:3]
        return uv * Kt[i, 0, 0] + Kt[i, :2, 2], R

    zero2 = torch.zeros(2, device=dev)

    def jaw_vec():
        # açılma pozitif yönde, en fazla ~0.15 rad
        return torch.cat([0.15 * torch.sigmoid(jaw_open * 4 - 3), zero2])

    def loss_fn(use_contour):
        jaw = jaw_vec()
        verts = flame(shape, expr, jaw)
        L = flame.landmarks(verts)
        total = 0.0
        for i in range(nv):
            p, R = project(L, i)
            e = ((p - targets[i]) / scales[i]).pow(2).sum(1)
            total = total + (lw_views[i] * view_mul[i] * e).mean()
            if use_contour:
                total = total + 0.5 * _contour_loss(flame, verts, i, R, project, views[i]["_oval"], scales[i])
        reg = SHAPE_REG * shape.pow(2).sum() + EXPR_REG * expr.pow(2).sum() + 0.5 * jaw.pow(2).sum()
        return total / nv + reg

    t_fit = time.time()
    opt = torch.optim.Adam([rvec, tvec], lr=0.01)
    for _ in range(iters[0]):
        opt.zero_grad()
        loss = loss_fn(False)
        loss.backward()
        opt.step()
    opt = torch.optim.Adam([
        {"params": [shape], "lr": 0.05}, {"params": [expr, jaw_open], "lr": 0.02},
        {"params": [rvec], "lr": 0.005}, {"params": [tvec], "lr": 0.002}])
    for it in range(iters[1]):
        opt.zero_grad()
        loss = loss_fn(it > iters[1] // 3)
        loss.backward()
        opt.step()
    t_main = time.time()
    log(f"oturtma kaybı: {loss.item():.5f} ({t_main - t_fit:.1f} sn)")
    if stages is not None:
        with torch.no_grad():
            stages["landmark"] = flame(shape, expr, jaw_vec()).cpu().numpy()

    offsets = None
    cam_info = [dict(W=v["W"], H=v["H"], oblique=abs((v.get("info") or {}).get("yaw") or 0.0) > 20,
                     p3d=v.get("p3d")) for v in views]
    accepted = []
    if sil_targets is not None:
        sil_targets = list(sil_targets)
        def add_profiles(vnp):
            nonlocal rvec, tvec, Kt
            new_r, new_t = [], []
            for pr in profiles:
                try:
                    res = _init_profile_cam(flame, vnp, views, rvec, tvec, Ks, scales, pr, log)
                except Exception as e:  # noqa: BLE001 - isteğe bağlı profil akışı hiçbir koşulda durdurmamalı
                    log(f"{pr['name']}: profil hizalama hatası: {e}")
                    res = None
                if res is None:
                    continue
                r, t, K, sc = res
                new_r.append(r)
                new_t.append(t)
                Ks.append(K)
                scales.append(sc)
                sil_targets.append(pr["targets"])
                cam_info.append(dict(W=pr["W"], H=pr["H"], profile=True))
                accepted.append(pr["name"])
            if new_r:
                # closure'daki project yeni kameraları görsün diye yaprak tensörler yeniden kurulur
                rvec = torch.cat([rvec.detach(), torch.tensor(np.array(new_r), dtype=torch.float32, device=dev)])
                tvec = torch.cat([tvec.detach(), torch.tensor(np.array(new_t), dtype=torch.float32, device=dev)])
                rvec.requires_grad_(True)
                tvec.requires_grad_(True)
                Kt = torch.tensor(np.array(Ks), dtype=torch.float32, device=dev)

        if profiles and PROFILE_IN_GEOMETRY:
            with torch.no_grad():
                v0 = flame(shape, expr, jaw_vec()).cpu().numpy().astype(np.float64)
            add_profiles(v0)
            log(f"profil hizalama: {time.time() - t_main:.1f} sn")
        t_sil = time.time()
        if sil_iters[0] > 0 and sil_iters[1] > 0:
            offsets = _silhouette_stage(flame, cam_info, nv, sil_targets, shape, expr, jaw_vec, rvec, tvec, Ks,
                                        targets, scales, lw_sil_views, lw_over_views, sil_iters, depth_maps, log,
                                        view_mul)
            log(f"silüet aşaması süresi: {time.time() - t_sil:.1f} sn ({len(cam_info)} kamera)")
        if profiles and not PROFILE_IN_GEOMETRY:
            with torch.no_grad():
                v_fin = flame(shape, expr, jaw_vec())
                if offsets is not None:
                    v_fin = v_fin + offsets()
                v_fin = v_fin.cpu().numpy().astype(np.float64)
            add_profiles(v_fin)

    with torch.no_grad():
        jaw = jaw_vec()
        verts = flame(shape, expr, jaw)
        if offsets is not None:
            verts = verts + offsets()
        verts = verts.cpu().numpy()
        if stages is not None:
            stages["silhouette"] = verts.copy()
        cams = []
        for i, ci in enumerate(cam_info):
            R = rodrigues(rvec[i]).cpu().numpy().astype(np.float64)
            K = Ks[i]
            cams.append(Camera(R, tvec[i].cpu().numpy().astype(np.float64), K[0, 0], K[0, 2], K[1, 2], ci["W"], ci["H"]))
        if sil_targets is not None and HEAD_REFINE:
            by_name = {p["name"]: p for p in profiles or []}
            rear_views = [(cam, by_name[name].get("rear_targets"))
                          for cam, name in zip(cams[nv:], accepted)]
            verts, adjustment = refine_head(verts, flame.v_template.cpu().numpy(), flame.faces,
                                            load_masks(), zip(cams[:nv], sil_targets), rear_views)
            log("Kontur düzeltmesi (mm), yanak / çene / arka: " +
                " / ".join(f"{value:.2f}" for value in adjustment))
            if stages is not None:
                stages["contour"] = verts.copy()
            if CHIN_FIT:
                verts, chin_info = fit_chin(verts, flame.v_template.cpu().numpy(), flame.faces, load_masks(),
                                            [(c, t, i >= nv) for i, (c, t) in enumerate(zip(cams, sil_targets))], log=log)
                params_extra["chin"] = chin_info
            proposal = verts if not NOSE_REFINE or (NOSE_PROFILE_ONLY and accepted) else refine_nose(verts, flame, cams[:nv], views, MP_NOSE, sil_targets[:nv],
                                   MP_NOSE_OBLIQUE_DROP if OBLIQUE_NOSE_SCALE < 1 else (), OBLIQUE_YAW)
            # Preserve previously accepted profile contours.
            for cam, target in zip(cams[nv:], sil_targets[nv:]):
                before = profile_match(verts, cam, target)
                after = profile_match(proposal, cam, target)
                if before and (after is None or after[1] > before[1] + .1):
                    break
            else:
                verts = proposal
        L = flame.landmarks(torch.as_tensor(verts, device=dev)).cpu().numpy()
        for i, cam in enumerate(cams[:nv]):
            p, _ = cam.project(L)
            views[i]["reproj_px"] = float(np.linalg.norm(p - targets[i].cpu().numpy(), axis=1).mean())
    params = dict(shape=shape.detach().cpu().numpy().tolist(), expr=expr.detach().cpu().numpy().tolist(),
                  jaw=jaw.detach().cpu().numpy().tolist(), **params_extra)
    return verts, cams, params, accepted


SIL_RASTER_SIDE = 640
SIL_FACE_WEIGHT = 1.0  # burun dışı (yanak/çene/dudak) silüet ağırlığı (1.5 profil kamerasını yüze çekip burnu bozuyordu)
SIL_NOSE_WEIGHT = 7.0  # burun silüet ağırlığı (halkada yüz ağırlığına iner); yüzle oranı ~5:1 korunur
NOSE_RING_MM = 10.0  # 15 sentetikte +0.02 mm
SIL_DELTA_LR = 8e-4  # burun ofseti öğrenme hızı
# serbest ofset düzenlemesi: (Laplace, bi-Laplace, büyüklük). Büyük şekil değişimi anatomik burun
# tabanından gelir; serbest ofset yalnız ince ayrıntı içindir ve sıkı tutulur (yana şişmeyi önler).
SIL_REG = (1000.0, 0.0, 1.0)
SIL_REV_DIST = 0.14  # ters eşleşme uzaklık sınırı (* ölçek)
SIL_PROFILE_DIST = 0.16  # profilde ileri eşleşme uzaklık sınırı (* ölçek)
# çapraz açılarda çıkıntılı burun kenarı eşleşmesi. Kapalı: gerçek fotoğrafta (p2) kenarı yanak/gölgeye
# bağlayıp burun ucunu 7 mm şişirdi (kapalıyken 1.3 mm); sentetikte 0.40 -> 0.56 mm kötüleştirdi.
NOSE_OVERHANG = False
# 90° profil kabul edildiğinde serbest ofset Laplace düzgünlüğünün çarpanı. 0.1 (gevşek) gerçek profillerde
# burnu buruşturuyordu (sırtta yumru, kolumella/dudak bozulması), bu yüzden profilde de baz düzgünlük.
# Sentetik (5 foto, gölgeli, 4 burun, ağırlık 0.9): 0.1 -> ort 0.73 mm, 1.0 -> 0.72 mm.
PROFILE_SIL_REG_SCALE = 1.0
# Depth Anything V2 ile 45° iç burun-yanak kenarı (backend/depth_cue.py); dış silüet burnu görmediğinde.
# Kapalı (deneysel): bu makinede transformers kurulu olmadığından hiç çalışmıyordu; kurulu makinede ise gerçek
# fotoğraflarla doğrulanmamış bir yol devreye girerdi. Sentetik ablasyonda katkısı küçük (2,75 -> 2,72 mm).
DEPTH_CUE = False
REV_MIN_W = 1.0  # ters eşleşme yalnız burun ve yakın halkasında (tüm yüze açmak burnu kötüleştirdi)


# Anatomik burun tabanı: burnun tamamını birlikte hareket ettiren düzgün alanlar (sırt yüksekliği 3 bölge,
# uç çıkıklığı, uç dikey konumu, burun uzunluğu, genel ölçek, uç ve sırt genişliği). Serbest köşe ofsetleri
# 45° kenarını burnu yana şişirerek karşılıyordu (büyük burun "normal", normal burun "top" görünüyordu);
# taban katsayıları iki çapraz görünümü birlikte karşılamak için burnu öne/aşağı uzatır.
NOSE_BASIS = True
NOSE_BASIS_REG = 1e-4  # katsayı önseli: NOSE_BASIS_REG * (c / NOSE_BASIS_SIGMA)^2
NOSE_BASIS_SIGMA = 6.0  # mm
NOSE_BASIS_SIGMA_W = 1.5  # genişlik alanları (ön görünümde kenar yok, zayıf gözlenir)
NOSE_BASIS_LR = 0.1  # mm / adım
# Profil (90°) kabul edildiyse burun şekli 45° görünümlerden sürülmez: 45°'de burnun dış hattı yanağın önünde
# kalır, MediaPipe burnu şablona çeker, Pixel3DMM UV'si kemeri ve ucu düzleştirir; profil ise kemeri/ucu
# doğrudan görür. 45°'lerin burun silüeti, UV, normal ve yüz noktası katkısı ve refine_nose kapanır;
# yüzün geri kalanı 45°'lerden oturtulmaya devam eder.
NOSE_PROFILE_ONLY = False  # 7 kişi: profil burun -0,10 mm, 45° burun +1,09 mm (laz 0,57 -> 3,48); kapalı
NOSE_LMK_OBLIQUE = 0.15  # silüet aşamasında çapraz görünümlerde burun profil noktalarının (MediaPipe) ağırlığı

# Pixel3DMM (backend/p3dmm.py) yoğun ipuçları: piksel başına yüzey normali (FLAME çerçevesi) ve FLAME UV
# eşleşmesi. Silüet yalnız dış kenarı görür; normal alanı burun sırtındaki kemer/çukur gibi iç şekli,
# UV eşleşmesi burnun iç bölgesinin görüntüdeki yerini verir. Görünümde 'p3d' yoksa kayıplar devre dışı.
P3D_NORMAL_W = 0.25  # gölgeli sentetik test (3 foto, 4 burun): 0 -> 0.87 mm, 0.02 -> 0.86, 0.05 -> 0.86, 0.15 -> 0.84
# UV eşleşmesi yalnız çapraz (45°) görünümlerde ve burunda. Sentetik yer gerçeğiyle ölçülen burun hatası
# (4 burun ort.): MediaPipe burun noktaları 0° 1.6 mm, 45° 4.2 mm; Pixel3DMM UV 0° 2.9 mm, 45° 3.2-4.4 mm.
# Önde MediaPipe daha iyi, çaprazda UV biraz daha iyi. Gölgeli sentetik test (3 foto): kapalı 0.87 mm,
# yalnız normal 0.84, normal + çapraz burun UV 0.81 mm (profil çizgisi 1.07 -> 0.96). Tüm yüze UV: 0.89 mm.
P3D_UV_W = 0.3
P3D_STRIDE = 4  # 512 kırpmada örnekleme adımı
P3D_NOSE_W = 3.5  # burun üçgenlerinin ağırlığı (diğer yüz 1)
P3D_N_MAX_DEG = 40.0  # model normalinden bu açıdan fazla sapan tahmin pikseli (saç, gölge, kenar) atılır
P3D_UV_MAX = 0.12  # UV eşleşmesi: güncel modelde izdüşüm hatası bu * ölçekten büyükse atılır
P3D_UV_OBLIQUE_NOSE = True  # UV yalnız çapraz görünümlerde ve burunda (MediaPipe burnunun zayıf olduğu yer)


def _p3d_uv_lookup(flame):
    """Pixel3DMM FLAME UV düzleminde üçgen rasteri: uv -> (üçgen, barisentrik). Göz çevresi hariç."""
    if not hasattr(flame, "_p3d_uv"):
        from . import p3dmm
        from .raster import rasterize

        uvc = np.load(p3dmm.SRC / "assets" / "flame_uv_coords.npy")
        valid = np.zeros(len(uvc), bool)
        valid[np.load(p3dmm.SRC / "assets" / "uv_valid_verty_noEyes_debug.npy")] = True
        fok = _sil_setup(flame)["allowed_f"] & valid[flame.faces].all(1)
        fidx = np.nonzero(fok)[0]
        N = 1024
        fid, bary, _ = rasterize(uvc * N, np.zeros(len(uvc)), flame.faces[fok], N, N)
        flame._p3d_uv = (N, np.where(fid >= 0, fidx[np.maximum(fid, 0)], -1), bary)
    return flame._p3d_uv


def _p3d_samples(p3d, key):
    st = P3D_STRIDE
    a = p3d[key][st // 2::st, st // 2::st]
    m = p3d["mask"][st // 2::st, st // 2::st]
    ys, xs = np.nonzero(m)
    return a[ys, xs], xs * st + st // 2, ys * st + st // 2


def _p3d_uv_corr(p3d, flame):
    """Sabit yoğun eşleşmeler: (FLAME üçgeni, barisentrik, görüntü pikseli)."""
    N, fid_uv, bary_uv = _p3d_uv_lookup(flame)
    uv, xs, ys = _p3d_samples(p3d, "uv_map")
    iu = np.clip((uv[:, 0] * N).astype(int), 0, N - 1)
    iv = np.clip((uv[:, 1] * N).astype(int), 0, N - 1)
    f = fid_uv[iv, iu]
    ok = f >= 0
    x0, y0, side = p3d["box"]
    s = 512 / side
    px = np.stack([x0 + (xs + 0.5) / s, y0 + (ys + 0.5) / s], 1)
    return f[ok], bary_uv[iv[ok], iu[ok]].astype(np.float32), px[ok]


def _p3d_normal_corr(vnp, flame, cam, p3d, S):
    """Güncel modeli 512 kırpmaya rasterleyip her örnek pikselde (üçgen, barisentrik, hedef normal, ağırlık).
    Tahminin genel yön sapması (Pixel3DMM'in baş yönelimi bizimkinden birkaç derece farklı olabilir)
    yüz geneline Kabsch ile hizalanarak çıkarılır; yalnız yerel şekil farkı kayba kalır."""
    from .raster import rasterize

    x0, y0, side = p3d["box"]
    s = 512 / side
    xy, z = cam.project(vnp)
    fid, bary, _ = rasterize((xy - [x0, y0]) * s, z, flame.faces, 512, 512)
    st = P3D_STRIDE
    fid, bary = fid[st // 2::st, st // 2::st], bary[st // 2::st, st // 2::st]
    nt = p3d["normals"][st // 2::st, st // 2::st]
    m = (fid >= 0) & p3d["mask"][st // 2::st, st // 2::st]
    m[m] = S["allowed_f"][fid[m]]
    if m.sum() < 50:
        return None
    f, b, nt = fid[m], bary[m], nt[m].astype(np.float64)
    tri = vnp[flame.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(vnp)
    for k in range(3):
        np.add.at(vn, flame.faces[:, k], fn)
    nm = (vn[flame.faces[f]] * b[..., None]).sum(1)
    nm /= np.linalg.norm(nm, axis=1, keepdims=True) + 1e-12
    U, _, Vt = np.linalg.svd(nt.T @ nm)
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    nt = nt @ R.T
    keep = (nt * nm).sum(1) > np.cos(np.radians(P3D_N_MAX_DEG))
    w = np.where(S["nose_f_strict"][f], P3D_NOSE_W, 1.0)
    rot = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return f[keep], b[keep].astype(np.float32), nt[keep].astype(np.float32), w[keep].astype(np.float32), rot


def _nose_basis(vnp):
    """vnp: (V,3) m. Döndürür: (K,V,3) m - her alan için 1 birim (en büyük yer değiştirme 1 mm) ve adlar."""
    from scipy.spatial import cKDTree

    masks = load_masks()
    P = vnp * 1000.0
    is_nose = np.zeros(len(P), bool)
    is_nose[masks["nose"]] = True
    d_in, _ = cKDTree(P[~is_nose]).query(P)
    tt = np.clip(d_in / 6.0, 0, 1)
    b = np.where(is_nose, tt * tt * (3 - 2 * tt), 0.0)

    def ss(e0, e1, x):
        u = np.clip((x - e0) / (e1 - e0), 0, 1)
        return u * u * (3 - 2 * u)

    def win(t, c, h):
        return np.cos(np.clip((t - c) / h, -1, 1) * np.pi / 2) ** 2

    def g(d, s):
        return np.exp(-0.5 * (d / s) ** 2)

    T, Rt, S, Col = P[V_NOSE_TIP], P[V_NOSE_ROOT], P[V_SUBNASALE], P[V_COLUMELLA]
    axis = T - Rt
    L = max(float(np.linalg.norm(axis)), 1e-6)
    a = axis / L
    t = ((P - Rt) @ axis) / (L * L)
    x_loc = P[:, 0] - (Rt[0] + np.clip(t, 0, 1) * (T[0] - Rt[0]))
    ax = np.abs(x_loc)
    dT = np.linalg.norm(P - T, axis=1)
    nd = np.array([0.0, -a[2], a[1]])
    nd = nd if nd[2] >= 0 else -nd
    nd /= max(float(np.linalg.norm(nd)), 1e-6)
    side = np.sign(x_loc)[:, None] * np.array([1.0, 0.0, 0.0])
    r_tip = np.clip(0.28 * L, 8.5, 13.0)
    tip_w = b * g(dT, r_tip) * ss(0.25, 0.75, t)
    tip_mid = tip_w * g(x_loc, 7.5)

    face = np.zeros(len(P), bool)
    face[masks["face"]] = True
    face[is_nose] = True
    d_ball = cKDTree(P[np.r_[masks["left_eyeball"], masks["right_eyeball"]]]).query(P)[0]
    d_lip = cKDTree(P[masks["lips"]]).query(P)[0]
    guard_root = ss(4.0, 12.0, d_ball) * ss(1.0, 5.0, d_lip)
    guard_col = ss(1.0, 5.0, d_lip)
    fields, names = [], []

    def add(name, f):
        mx = np.linalg.norm(f, axis=1).max()
        if mx > 1e-9:
            fields.append(f / mx)
            names.append(name)

    for c in (0.25, 0.5, 0.75):
        add(f"sirt_{c}", (b * win(t, c, 0.3) * g(x_loc, 10.0))[:, None] * nd)
    add("uc_cikiklik", tip_w[:, None] * np.array([0.0, 0.0, 1.0]))
    add("uc_dikey", tip_mid[:, None] * np.array([0.0, 1.0, 0.0]))
    add("uzunluk", (b * ss(0.1, 1.0, t) * g(x_loc, 10.5))[:, None] * a)
    add("olcek", b[:, None] * (P - Rt) / L)
    add("uc_genislik", (b * g(dT, np.clip(0.24 * L, 8.0, 11.5)) * ss(0.5, 4.0, ax) * ss(0.55, 0.85, t))[:, None] * side)
    add("sirt_genislik", (b * win(t, 0.45, 0.42) * ss(0.5, 3.5, ax))[:, None] * side)
    add("kok", (face * guard_root * g(np.linalg.norm(P - Rt, axis=1), 8.5) * g(x_loc, 8.5)
                * ss(-0.30, -0.05, t) * ss(0.45, 0.18, t))[:, None] * np.array([0.0, 0.0, 1.0]))
    col_mask = (face * guard_col * g(np.linalg.norm(P - Col, axis=1), 6.5) * g(x_loc, 6.0)
                * ss(T[1] + 2.0, T[1] - 3.5, P[:, 1]))
    add("kolumella_y", col_mask[:, None] * np.array([0.0, 1.0, 0.0]))
    add("kolumella_z", col_mask[:, None] * np.array([0.0, 0.0, 1.0]))
    add("kanat_yukseklik", (b * ss(6.0, 10.0, ax) * g(ax - 11.0, 4.5) * ss(0.62, 0.88, t)
                            * ss(T[1] + 5.0, T[1] - 1.5, P[:, 1]))[:, None] * np.array([0.0, 1.0, 0.0]))
    return np.stack(fields) * 0.001, names


def _sil_setup(flame):
    """Silüette katılan üçgenler, burun ofset ağırlıkları ve Laplace matrisi (bir kez)."""
    if hasattr(flame, "_sil"):
        return flame._sil
    from scipy.spatial import cKDTree

    masks = load_masks()
    V = flame.v_template.shape[0]
    faces = flame.faces
    allowed_v = np.zeros(V, bool)
    allowed_v[masks["face"]] = True
    allowed_v[masks["nose"]] = True
    for k in ("left_eyeball", "right_eyeball", "left_ear", "right_ear", "scalp"):
        allowed_v[masks[k]] = False
    allowed_f = allowed_v[faces].all(1)
    nose_v = np.zeros(V, bool)
    nose_v[masks["nose"]] = True
    nose_f = nose_v[faces].any(1)
    # burun + çevresinde 10 mm'lik halka: içeride 1, halkada yumuşakça 0'a iner
    vt = flame.v_template.cpu().numpy()
    d, _ = cKDTree(vt[nose_v]).query(vt)
    t = np.clip(1 - d * 1000 / NOSE_RING_MM, 0, 1)
    wv = np.where(nose_v, 1.0, t * t * (3 - 2 * t))
    for k in ("left_eyeball", "right_eyeball"):
        wv[masks[k]] = 0
    sel = np.nonzero(wv > 1e-3)[0]
    # tekdüze Laplace (komşu ortalamasından fark)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(np.concatenate([e, e[:, ::-1]]), 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=V).astype(np.float32)
    dev = flame.device
    idx = torch.tensor(np.stack([np.concatenate([e[:, 0], np.arange(V)]),
                                 np.concatenate([e[:, 1], np.arange(V)])]), device=dev)
    val = torch.tensor(np.concatenate([-1.0 / deg[e[:, 0]], np.ones(V, np.float32)]), dtype=torch.float32, device=dev)
    lap = torch.sparse_coo_tensor(idx, val, (V, V)).coalesce()
    # silüet ağırlığı: burunda 3, 10 mm halkada (burun altı, üst dudak, yanak geçişi) yumuşakça
    # SIL_FACE_WEIGHT'e iner; burun altı girintisi de burun kadar önemli
    fw = np.where(nose_f, 1.0, wv[faces].max(1))
    sil_w = (SIL_FACE_WEIGHT + (SIL_NOSE_WEIGHT - SIL_FACE_WEIGHT) * fw).astype(np.float32)
    # Profil varken burun ucu ve kolumelladaki keskin alt dönüş için Laplace sertliğini lokal yumuşat
    Rt_t, T_t = vt[V_NOSE_ROOT], vt[V_NOSE_TIP]
    ax_t = T_t - Rt_t
    L_t = max(float(np.dot(ax_t, ax_t)), 1e-12)
    t_t = ((vt - Rt_t) @ ax_t) / L_t
    x_t = np.abs(vt[:, 0] - T_t[0]) * 1000.0
    u_tip = np.clip((t_t - 0.72) / 0.23, 0.0, 1.0)
    s_tip = u_tip * u_tip * (3.0 - 2.0 * u_tip)
    u_x = np.clip((11.0 - x_t) / 4.0, 0.0, 1.0)
    s_x = u_x * u_x * (3.0 - 2.0 * u_x)
    lap_w = (1.0 - 0.68 * np.where(nose_v, s_tip * s_x, 0.0)).astype(np.float32)
    flame._sil = dict(allowed_f=allowed_f, nose_f=sil_w, nose_f_strict=nose_f,
                      sel=torch.tensor(sel, device=dev),
                      wsel=torch.tensor(wv[sel], dtype=torch.float32, device=dev), lap=lap,
                      lap_w=torch.tensor(lap_w, dtype=torch.float32, device=dev),
                      faces_t=torch.tensor(faces, device=dev))
    return flame._sil


def _nose_overhang_corr(vnp, faces, cam: "Camera", S, tg, scale, ctr3d):
    """Çapraz açılarda modelin burnu karşı yanağın arkasında kalsa bile fotoğraf silüetindeki
    çıkıntılı burun kenarını yalnız burun üçgenlerinin profil kenarına doğrudan eşler."""
    from .raster import rasterize

    tip_px, _ = cam.project(vnp[[V_NOSE_TIP]])
    root_px, _ = cam.project(vnp[[V_NOSE_ROOT]])
    sub_px, _ = cam.project(vnp[[V_SUBNASALE]])
    ctr_px, _ = cam.project(ctr3d[None])
    dx_turn = float(tip_px[0, 0] - ctr_px[0, 0])
    if abs(dx_turn) < 0.06 * scale:
        return None
    y_lo = float(root_px[0, 1]) + 0.18 * (float(tip_px[0, 1]) - float(root_px[0, 1]))
    y_hi = float(sub_px[0, 1]) + 0.15 * abs(float(sub_px[0, 1]) - float(tip_px[0, 1]))
    dirx = 1.0 if dx_turn > 0 else -1.0
    s = SIL_RASTER_SIDE / max(cam.W, cam.H)
    H, W = round(cam.H * s), round(cam.W * s)
    xy, z = cam.project(vnp)
    fid_all, _, _ = rasterize(xy * s, z, faces, H, W)
    nose_idx = np.nonzero(S["nose_f_strict"])[0]
    fid_n, bary_n, _ = rasterize(xy * s, z, faces[nose_idx], H, W)
    yn, _ = np.nonzero(fid_n >= 0)
    if len(yn) == 0:
        return None
    fi_n, bi_n, ti_n, rows = [], [], [], []
    for y in range(int(yn.min()), int(yn.max()) + 1):
        y_img = (y + 0.5) / s
        if y_img < y_lo or y_img > y_hi:
            continue
        xs_n = np.nonzero(fid_n[y] >= 0)[0]
        if len(xs_n) == 0:
            continue
        xs_a = np.nonzero(fid_all[y] >= 0)[0]
        if len(xs_a) == 0:
            continue
        x_n = int(xs_n.max() if dirx > 0 else xs_n.min())
        x_a = int(xs_a.max() if dirx > 0 else xs_a.min())
        cand = tg[(np.abs(tg[:, 1] - y_img) < 2.5) & (dirx * (tg[:, 0] - ctr_px[0, 0]) > 0)]
        if len(cand) == 0:
            continue
        tg_lead = cand[int(np.argmax(dirx * cand[:, 0]))]
        x_n_img = (x_n + 0.5) / s
        x_a_img = (x_a + 0.5) / s
        if (dirx * (tg_lead[0] - x_a_img) > 1.0
                and dirx * (tg_lead[0] - x_n_img) > -3.0
                and abs(tg_lead[0] - x_n_img) < 0.28 * scale):
            fi_n.append(int(nose_idx[fid_n[y, x_n]]))
            bi_n.append(bary_n[y, x_n])
            ti_n.append(tg_lead)
            rows.append(y_img)
    if len(fi_n) < 8:
        return None
    return (np.array(fi_n, dtype=np.int64), np.array(bi_n, dtype=np.float32),
            np.array(ti_n, dtype=np.float64), np.full(len(fi_n), 3.0, dtype=np.float32),
            float(min(rows)), float(max(rows)), dirx, float(ctr_px[0, 0]))


def nose_edge_gap(verts_np, faces, cam: "Camera", tg, scale=None):
    """Çapraz/profil görünümde burun bandında (kök..burun altı) fotoğrafın ön kenarı ile modelin ön kenarı
    arasındaki işaretli fark: (medyan px, en büyük px, medyan mm) ya da None. Pozitif: fotoğraftaki burun
    modelden daha çıkık (model kısa kalmış)."""
    from .raster import rasterize

    (tip, root, sub), z3 = cam.project(verts_np[[V_NOSE_TIP, V_NOSE_ROOT, V_SUBNASALE]])
    ctr, _ = cam.project(verts_np.mean(0)[None])
    dirx = np.sign(tip[0] - ctr[0, 0])
    if dirx == 0 or (scale is not None and abs(tip[0] - ctr[0, 0]) < 0.06 * scale):
        return None
    s = min(1.0, 1280 / max(cam.W, cam.H))
    H, W = round(cam.H * s), round(cam.W * s)
    xy, z = cam.project(verts_np)
    fid, _, _ = rasterize(xy * s, z, faces, H, W)
    y0, y1 = sorted([root[1] + 0.2 * (tip[1] - root[1]), sub[1]])
    gaps = []
    for y in np.arange(np.ceil(y0), np.floor(y1) + 1):
        r = int(y * s)
        if not 0 <= r < H:
            continue
        xs = np.nonzero(fid[r] >= 0)[0]
        c = tg[np.abs(tg[:, 1] - y) < 1.0]
        c = c[dirx * (c[:, 0] - ctr[0, 0]) > 0]
        if len(xs) == 0 or len(c) == 0:
            continue
        xm = ((xs.max() if dirx > 0 else xs.min()) + 0.5) / s
        xp = c[np.argmax(dirx * c[:, 0]), 0]
        gaps.append(dirx * (xp - xm))
    if len(gaps) < 5:
        return None
    g = np.array(gaps)
    return float(np.median(g)), float(g[np.argmax(np.abs(g))]), float(np.median(g) * z3[0] / cam.f * 1000)


def _silhouette_stage(flame, cam_info, nv, sil_targets, shape, expr, jaw_vec, rvec, tvec, Ks,
                      targets, scales, lw_sil_views, lw_over_views, sil_iters, depth_maps, log, view_mul=None):
    """cam_info: tüm kameralar (ilk nv tanesi yüz noktalı görünümler, sonrakiler profiller)."""
    from scipy.spatial import cKDTree

    S = _sil_setup(flame)
    dev = flame.device
    faces_t = S["faces_t"]
    Kt_s = torch.tensor(np.array(Ks), dtype=torch.float32, device=dev)
    delta = torch.zeros(len(S["sel"]), 3, device=dev, requires_grad=True)
    V = flame.v_template.shape[0]
    face_mask_np = flame.face_mask.cpu().numpy()

    def proj_s(X, i):
        R = rodrigues(rvec[i])
        Xc = X @ R.T + tvec[i]
        uv = Xc[:, :2] / Xc[:, 2:3]
        return uv * Kt_s[i, 0, 0] + Kt_s[i, :2, 2], R
    if NOSE_BASIS:
        with torch.no_grad():
            v_base = flame(shape, expr, jaw_vec()).cpu().numpy().astype(np.float64)
        B_np, b_names = _nose_basis(v_base)
        B = torch.tensor(B_np, dtype=torch.float32, device=dev)
    else:
        B, b_names = torch.zeros(0, V, 3, device=dev), []
    coef = torch.zeros(len(b_names), device=dev, requires_grad=True)
    b_sigma = torch.tensor([
        NOSE_BASIS_SIGMA_W if "genislik" in n
        else (4.5 if n in ("kok", "kolumella_y", "kolumella_z", "kanat_yukseklik") else NOSE_BASIS_SIGMA)
        for n in b_names
    ], device=dev)

    def offsets():
        D = torch.zeros(V, 3, device=dev)
        D = D.index_add(0, S["sel"], delta * S["wsel"][:, None])
        if len(b_names):
            D = D + (coef[:, None, None] * B).sum(0)
        return D

    # çapraz görünümlerde MediaPipe'ın burun profil noktaları şablona yakın kalır (büyük burnu küçük gösterir)
    obl = torch.tensor([NOSE_LMK_OBLIQUE if int(i) in MP_NOSE_PROFILE else 1.0 for i in flame.mp_indices],
                       device=dev)
    trees = [cKDTree(t) if t is not None and len(t) > 20 else None for t in sil_targets]
    has_profile = any(c.get("profile") for c in cam_info)
    prof_nose = NOSE_PROFILE_ONLY and has_profile
    nose_drop0 = torch.tensor([0.0 if int(i) in MP_NOSE_OBLIQUE_DROP else 1.0 for i in flame.mp_indices], device=dev)
    if prof_nose:
        log("burun şekli profilden: 45° görünümlerin burun katkısı kapalı")
    opt = torch.optim.Adam([
        {"params": [delta], "lr": SIL_DELTA_LR}, {"params": [coef], "lr": NOSE_BASIS_LR},
        {"params": [shape], "lr": 0.01},
        {"params": [expr], "lr": 0.005}, {"params": [rvec], "lr": 0.001}, {"params": [tvec], "lr": 0.0005}])
    n_pairs = 0
    has_nose_overhang = [False] * len(cam_info)
    uv_all = [None] * len(cam_info)
    for i, v in enumerate(cam_info):
        p3d = v.get("p3d")
        if P3D_UV_W > 0 and p3d is not None and "uv_map" in p3d:
            f, b, px = _p3d_uv_corr(p3d, flame)
            if P3D_UV_OBLIQUE_NOSE:
                keep = (S["nose_f_strict"][f] if v.get("oblique") and not prof_nose
                        else np.zeros(len(f), bool))
                f, b, px = f[keep], b[keep], px[keep]
            if len(f) >= 50:
                uv_all[i] = (f, b, px)
    uv_corr = [None] * len(cam_info)
    n_corr = [None] * len(cam_info)
    for outer in range(sil_iters[0]):
        # 1) eşleşmeleri güncelle (türevsiz)
        with torch.no_grad():
            vnp = (flame(shape, expr, jaw_vec()) + offsets()).cpu().numpy().astype(np.float64)
        ctr3d = vnp[face_mask_np].mean(0)
        corr = []
        n_pairs = 0
        has_nose_overhang = [False] * len(cam_info)
        for i, v in enumerate(cam_info):
            if trees[i] is None:
                corr.append(None)
                continue
            K = Ks[i]
            cam = Camera(rodrigues(rvec[i].detach()).cpu().numpy().astype(np.float64),
                         tvec[i].detach().cpu().numpy().astype(np.float64), K[0, 0], K[0, 2], K[1, 2], v["W"], v["H"])
            f, b, w = model_silhouette(vnp, flame.faces, cam, S["allowed_f"], S["nose_f"], raster_side=SIL_RASTER_SIDE)
            fi = np.empty(0, dtype=np.int64)
            bi = np.empty((0, 3), dtype=np.float32)
            ti = np.empty((0, 2), dtype=np.float64)
            wi = np.empty(0, dtype=np.float32)
            px_sel = np.empty((0, 2), dtype=np.float64)
            if len(f) > 0:
                p = (vnp[flame.faces[f]] * b[..., None]).sum(1)
                px, _ = cam.project(p)
                dist, j = trees[i].query(px)
                # profilde çene altı-boyun gibi hedefi olmayan silüet parçaları uzak kenarlara bağlanmasın
                ok = dist < (SIL_PROFILE_DIST if v.get("profile") else 0.3) * scales[i]
                if ok.sum() >= 10:
                    fi, bi, ti, wi = f[ok], b[ok], sil_targets[i][j[ok]], w[ok]
                    px_sel = px[ok]
                    # ters yön: burun çevresindeki her hedef pikseli en yakın model silüet noktasını çeker.
                    dist2, k = cKDTree(px).query(sil_targets[i])
                    rev = (dist2 < SIL_REV_DIST * scales[i]) & (w[k] > REV_MIN_W)
                    if rev.any():
                        k = k[rev]
                        fi = np.concatenate([fi, f[k]])
                        bi = np.concatenate([bi, b[k]])
                        ti = np.concatenate([ti, sil_targets[i][rev]])
                        wi = np.concatenate([wi, w[k]])
                        px_sel = np.concatenate([px_sel, px[k]])
            over = (_nose_overhang_corr(vnp, flame.faces, cam, S, sil_targets[i], scales[i], ctr3d)
                    if NOSE_OVERHANG and not v.get("profile") else None)
            if over is not None:
                fi_n, bi_n, ti_n, wi_n, y_min, y_max, dirx, ctr_x = over
                if len(fi) > 0:
                    keep_sil = ~((wi <= 1.0) & (px_sel[:, 1] >= y_min) & (px_sel[:, 1] <= y_max)
                                 & (dirx * (px_sel[:, 0] - ctr_x) > 0))
                    fi, bi, ti, wi = fi[keep_sil], bi[keep_sil], ti[keep_sil], wi[keep_sil]
                fi = np.concatenate([fi, fi_n])
                bi = np.concatenate([bi, bi_n])
                ti = np.concatenate([ti, ti_n])
                wi = np.concatenate([wi, wi_n])
                has_nose_overhang[i] = True
            elif (DEPTH_CUE and not v.get("profile") and i < nv and depth_maps is not None
                  and i < len(depth_maps) and depth_maps[i] is not None):
                # Burun karşı yanağın içinde kalıyorsa Depth Anything V2 iç burun-yanak düşüşünü kullan
                over_d = extract_oblique_nose_contour(
                    depth_maps[i], vnp, flame.faces, S["nose_f_strict"], cam, scales[i], ctr3d,
                    raster_side=SIL_RASTER_SIDE)
                if over_d is not None and len(over_d[0]) >= 12:
                    fi_d, bi_d, ti_d, *_ = over_d
                    fi = np.concatenate([fi, fi_d])
                    bi = np.concatenate([bi, bi_d])
                    ti = np.concatenate([ti, ti_d])
                    wi = np.concatenate([wi, np.full(len(fi_d), 2.0, dtype=np.float32)])
                    has_nose_overhang[i] = True
            if prof_nose and v.get("oblique") and len(fi):
                keep_nf = ~S["nose_f_strict"][fi]
                fi, bi, ti, wi = fi[keep_nf], bi[keep_nf], ti[keep_nf], wi[keep_nf]
            if len(fi) < 10:
                corr.append(None)
                continue
            n_pairs += len(fi)
            corr.append((torch.tensor(fi, device=dev), torch.tensor(bi, dtype=torch.float32, device=dev),
                         torch.tensor(ti, dtype=torch.float32, device=dev),
                         torch.tensor(wi, dtype=torch.float32, device=dev)))
        lap1 = SIL_REG[0] * (PROFILE_SIL_REG_SCALE if has_profile else 1.0)
        lap2 = SIL_REG[1] * (PROFILE_SIL_REG_SCALE if has_profile else 1.0)
        # Pixel3DMM: normal hedefleri güncel modelin görünürlüğüyle, UV eşleşmelerinin aykırıları güncel
        # izdüşümle yeniden seçilir
        p3d_log = []
        for i, v in enumerate(cam_info):
            p3d = v.get("p3d")
            if p3d is None:
                continue
            K = Ks[i]
            cam = Camera(rodrigues(rvec[i].detach()).cpu().numpy().astype(np.float64),
                         tvec[i].detach().cpu().numpy().astype(np.float64), K[0, 0], K[0, 2], K[1, 2], v["W"], v["H"])
            n_corr[i] = None
            if P3D_NORMAL_W > 0 and "normals" in p3d:
                nc = _p3d_normal_corr(vnp, flame, cam, p3d, S)
                if nc is not None and prof_nose and v.get("oblique"):
                    kn = ~S["nose_f_strict"][nc[0]]
                    nc = (nc[0][kn], nc[1][kn], nc[2][kn], nc[3][kn], nc[4])
                if nc is not None and len(nc[0]) >= 50:
                    f, b, nt, w, rot = nc
                    n_corr[i] = (torch.tensor(f, device=dev), torch.tensor(b, device=dev),
                                 torch.tensor(nt, device=dev), torch.tensor(w, device=dev))
                    p3d_log.append(f"normal {i}: {len(f)} px, yön düzeltmesi {rot:.1f}°")
            uv_corr[i] = None
            if uv_all[i] is not None:
                f, b, px = uv_all[i]
                P = (vnp[flame.faces[f]] * b[..., None]).sum(1)
                q, _ = cam.project(P)
                ok = np.linalg.norm(q - px, axis=1) < P3D_UV_MAX * scales[i]
                if ok.sum() >= 50:
                    w = np.where(S["nose_f_strict"][f[ok]], P3D_NOSE_W, 1.0).astype(np.float32)
                    uv_corr[i] = (torch.tensor(f[ok], device=dev), torch.tensor(b[ok], device=dev),
                                  torch.tensor(px[ok], dtype=torch.float32, device=dev), torch.tensor(w, device=dev))
                    p3d_log.append(f"uv {i}: {int(ok.sum())}/{len(f)}")
        if p3d_log and outer in (0, sil_iters[0] - 1):
            log("Pixel3DMM: " + ", ".join(p3d_log))
        # 2) optimizasyon
        for _ in range(sil_iters[1]):
            opt.zero_grad()
            D = offsets()
            verts = flame(shape, expr, jaw_vec()) + D
            L = flame.landmarks(verts)
            total = 0.0
            vn = _vertex_normals_t(verts, flame) if any(c is not None for c in n_corr) else None
            for i in range(len(cam_info)):
                if n_corr[i] is not None:
                    f, b, nt, w = n_corr[i]
                    n = (vn[faces_t[f]] * b[..., None]).sum(1)
                    n = n / (n.norm(dim=1, keepdim=True) + 1e-12)
                    total = total + P3D_NORMAL_W * (w * (1 - (n * nt).sum(1))).mean()
                if uv_corr[i] is not None:
                    f, b, tg, w = uv_corr[i]
                    P = (verts[faces_t[f]] * b[..., None]).sum(1)
                    q, _ = proj_s(P, i)
                    total = total + P3D_UV_W * (w * ((q - tg) / scales[i]).pow(2).sum(1)).mean()
                if i < nv:
                    p, _ = proj_s(L, i)
                    lw_i = lw_over_views[i] if (has_nose_overhang[i] or has_profile) else lw_sil_views[i]
                    if view_mul is not None:
                        lw_i = lw_i * view_mul[i]
                    if cam_info[i].get("oblique"):
                        lw_i = lw_i * (nose_drop0 if prof_nose else obl)
                    total = total + (lw_i * ((p - targets[i]) / scales[i]).pow(2).sum(1)).mean()
                if corr[i] is not None:
                    f, b, tg, w = corr[i]
                    P = (verts[faces_t[f]] * b[..., None]).sum(1)
                    q, _ = proj_s(P, i)
                    cw = PROFILE_WEIGHT if cam_info[i].get("profile") else 1.0
                    total = total + cw * (w * ((q - tg) / scales[i]).pow(2).sum(1)).mean()
            reg = SHAPE_REG_SIL * shape.pow(2).sum() + EXPR_REG * expr.pow(2).sum()
            Df = D - (coef[:, None, None] * B).sum(0) if len(b_names) else D  # serbest kısım düzenlenir
            LD = torch.sparse.mm(S["lap"], Df)
            LLD = torch.sparse.mm(S["lap"], LD)
            lap_ld = (S["lap_w"][:, None] * LD.pow(2)).sum() if has_profile else LD.pow(2).sum()
            reg = reg + lap1 * lap_ld + lap2 * LLD.pow(2).sum() + SIL_REG[2] * Df.pow(2).sum()
            reg = reg + NOSE_BASIS_REG * (coef / b_sigma).pow(2).sum()
            loss = total / len(cam_info) + reg
            loss.backward()
            opt.step()
    with torch.no_grad():
        mx = offsets().norm(dim=1).max().item() * 1000
        vnp = (flame(shape, expr, jaw_vec()) + offsets()).cpu().numpy().astype(np.float64)
    log(f"silüet aşaması: kayıp {loss.item():.5f}, eşleşme {n_pairs}, en büyük burun ofseti {mx:.2f} mm")
    if len(b_names):
        log("burun tabanı (mm): " + ", ".join(f"{n} {c:+.1f}" for n, c in zip(b_names, coef.detach().cpu().tolist())))
    for i, v in enumerate(cam_info):
        if sil_targets[i] is None or len(sil_targets[i]) < 20:
            continue
        K = Ks[i]
        cam = Camera(rodrigues(rvec[i].detach()).cpu().numpy().astype(np.float64),
                     tvec[i].detach().cpu().numpy().astype(np.float64), K[0, 0], K[0, 2], K[1, 2], v["W"], v["H"])
        g = nose_edge_gap(vnp, flame.faces, cam, sil_targets[i], scales[i])
        if g is not None:
            log(f"burun kenar farkı (görünüm {i}): medyan {g[0]:+.1f} px ({g[2]:+.2f} mm), en büyük {g[1]:+.1f} px")
    return lambda: offsets().detach()


# Profil, yüz noktası olmadan hizalanan kamerayla silüet aşamasına katılır.
PROFILE_IN_GEOMETRY = True
# Sentetik (5 foto, gölgeli, 4 burun, tam düzgünlük): 1.5 -> ort 0.73 mm, 0.9 -> 0.72; gevşek düzgünlükte
# 3.0 -> 0.85 (profil silüetine aşırı uyup kanca/büyük burnu bozuyor). Abartılı burunlarda 1.5 en iyisi.
PROFILE_WEIGHT = 1.5


def profile_match(verts, cam: "Camera", targets):
    """Bitmiş modelin burun silüetinin profil fotoğrafındaki kenara medyan uzaklığı: (px, mm)."""
    from scipy.spatial import cKDTree

    S = _sil_setup(get_flame())
    fi, bi, wi = model_silhouette(verts, get_flame().faces, cam, S["allowed_f"], S["nose_f"], raster_side=SIL_RASTER_SIDE)
    nose = wi > 1.0
    if nose.sum() < 10:
        return None
    P = (verts[get_flame().faces[fi[nose]]] * bi[nose][..., None]).sum(1)
    px, z = cam.project(P)
    d, _ = cKDTree(targets).query(px)
    med = float(np.median(d))
    return med, float(med * np.median(z) / cam.f * 1000)
PROFILE_ICP = (6, 30)  # profil kamera hizalaması: (eşleşme turu, tur başına adım)
PROFILE_ACCEPT = 0.14  # profil hizalaması: burun dışı (alın/dudak/çene) medyan hatası < bu * ölçek
PROFILE_NOSE_MAX = 0.22  # büyük kemerli burunlarda bile üst güvenlik sınırı (alakasız foto elenir)
# "Profil" fotoğrafları çoğu zaman tam 90° değil (test setinde ~55–65°). Kamera 90° varsayılıp yalnız
# silüete hizalanınca açı düzelmiyor (silüet açıyı belirlemiyor): göz/kulak 40–50 px kayıyor ve 65°'lik dış
# hat modelin 90° profiline dayatılıp burun ucu/alt kenarı çarpılıyordu. MediaPipe yüzü bulduysa, kameranın
# yakın yarısındaki noktalar + oturtulmuş modelin 3B noktalarıyla PnP yapılıp açı oradan başlatılır.
PROFILE_PNP = True
PROFILE_PNP_YAW = (35.0, 100.0)  # kabul edilen göreli dönüş aralığı (derece, ön kameraya göre)
PROFILE_ICP_W = (1.5, 0.5)  # profil kamera hizalamasında (burun dışı, burun) ağırlıkları
PROFILE_FACE_MAX = 0.10  # yüz bu kadar kaçarsa burun ne kadar iyi otursa da reddet (yanlış görünüm)
PROFILE_NOSE_TIGHT = 0.03  # yüz 0.06-0.10 arasındaysa burun silüeti en çok bu kadar sapabilir


def _profile_pnp(flame, vnp, lmk, R_f, R_p, t_p, K, phi):
    """Profil kamerasının pozunu fotoğrafın MediaPipe noktalarından kestir. Uzak yarının noktaları tahmin
    olduğundan yalnız 90° varsayımındaki kameraya yakın yarı kullanılır. Döndürür (R, t, göreli yaw, artık px)
    ya da güvenilir değilse None."""
    if lmk is None:
        return None
    with torch.no_grad():
        L3 = flame.landmarks(torch.tensor(vnp, dtype=torch.float32, device=flame.device)).cpu().numpy()
    L3 = L3.astype(np.float64)
    l2 = np.asarray(lmk)[flame.mp_indices, :2].astype(np.float64)
    zc = (L3 @ R_p.T + t_p)[:, 2]
    near = zc < np.median(zc)
    ok, rv, tv = cv2.solvePnP(L3[near], l2[near], K, None, cv2.Rodrigues(R_p)[0], t_p.reshape(3, 1).copy(),
                              useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R_n, t_n = cv2.Rodrigues(rv)[0], tv.ravel()
    if t_n[2] <= 0:
        return None
    M = R_f.T @ R_n
    yaw = float(np.degrees(np.arctan2(M[0, 2], M[0, 0])))
    if np.sign(yaw) != np.sign(phi) or not PROFILE_PNP_YAW[0] <= abs(yaw) <= PROFILE_PNP_YAW[1]:
        return None
    pr_, _ = cv2.projectPoints(L3[near], rv, tv, K, None)
    err = float(np.linalg.norm(pr_[:, 0] - l2[near], axis=1).mean())
    return R_n, t_n, yaw, err


PROFILE_P3D_MIN_INLIERS = 400


def _profile_p3d_pnp(flame, vnp, corr, R_f, R_p, t_p, K, phi):
    """Yüz noktası bulunamayan profilde (MediaPipe tam profilde yüz bulamıyor) pozu Pixel3DMM'in yoğun UV
    eşleşmelerinden RANSAC PnP ile kestir. Yüz noktalı profillerde MediaPipe PnP ile 0–10° uyumlu (7 kişi);
    90° varsayımı ahmet'te gerçek ~65°'lik fotoğrafı -97°'ye oturtup modeli kaydırıyordu."""
    f, b, px = corr
    X = (vnp[flame.faces[f]] * b[..., None]).sum(1).astype(np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(X, np.asarray(px, np.float64), K, None, cv2.Rodrigues(R_p)[0],
                                         t_p.reshape(3, 1).copy(), True, 300, 4.0, 0.99)
    if not ok or inl is None or len(inl) < PROFILE_P3D_MIN_INLIERS:
        return None
    R_n, t_n = cv2.Rodrigues(rv)[0], tv.ravel()
    if t_n[2] <= 0:
        return None
    M = R_f.T @ R_n
    yaw = float(np.degrees(np.arctan2(M[0, 2], M[0, 0])))
    if np.sign(yaw) != np.sign(phi) or not PROFILE_PNP_YAW[0] <= abs(yaw) <= PROFILE_PNP_YAW[1]:
        return None
    pr_, _ = cv2.projectPoints(X[inl[:, 0]], rv, tv, K, None)
    err = float(np.median(np.linalg.norm(pr_[:, 0] - px[inl[:, 0]], axis=1)))
    return R_n, t_n, yaw, err


def _init_profile_cam(flame, vnp, views, rvec, tvec, Ks, scales, pr, log):
    """Profil kamerasını kur: yüz noktaları varsa PnP ile (_profile_pnp), yoksa ön kamerayı 90° döndürüp
    burun ucunu silüetin en uç noktasına taşıyarak; sonra kamerayı silüete hizala (ICP).
    Döndürür: (rvec, tvec, K, ölçek) ya da hizalama güvenilir değilse None."""
    from scipy.spatial import cKDTree

    names = [v.get("name") for v in views]
    T = pr["targets"]
    if T is None or len(T) < 50 or "front" not in names or pr["pair"] not in names:
        log(f"{pr['name']}: profil için silüet bulunamadı, atlandı")
        return None
    i_f, i_p = names.index("front"), names.index(pr["pair"])
    S = _sil_setup(flame)
    dev = flame.device
    with torch.no_grad():
        R_f = rodrigues(rvec[i_f]).cpu().numpy().astype(np.float64)
        R_45 = rodrigues(rvec[i_p]).cpu().numpy().astype(np.float64)
        t_f = tvec[i_f].cpu().numpy().astype(np.float64)
    M = R_f.T @ R_45  # = Ry(b): çaprazın başa göre dönüşü
    b = np.arctan2(M[0, 2], M[0, 0])
    phi = (np.sign(b) or (1.0 if pr["name"] == "right90" else -1.0)) * np.pi / 2
    c, s_ = np.cos(phi), np.sin(phi)
    R_p = R_f @ np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    W, H = pr["W"], pr["H"]
    f = (Ks[i_f][0, 0] / max(views[i_f]["W"], views[i_f]["H"])) * max(W, H)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    center = vnp[flame.face_mask.cpu().numpy()].mean(0)
    t_p = (R_f @ center + t_f) - R_p @ center  # baş kameradan aynı uzaklıkta
    pnp = _profile_pnp(flame, vnp, pr.get("lmk"), R_f, R_p, t_p, K, phi) if PROFILE_PNP else None
    if pnp is not None:
        R_p, t_p, yaw_p, err = pnp
        log(f"{pr['name']}: yüz noktalarıyla açı {yaw_p:.0f}° (90° varsayımı yerine), PnP artığı {err:.1f} px")
    elif PROFILE_PNP and pr.get("p3d_uv") is not None:
        pnp = _profile_p3d_pnp(flame, vnp, pr["p3d_uv"], R_f, R_p, t_p, K, phi)
        if pnp is not None:
            R_p, t_p, yaw_p, err = pnp
            log(f"{pr['name']}: yüz noktası yok, Pixel3DMM eşleşmeleriyle açı {yaw_p:.0f}°, medyan artık {err:.1f} px")
    cam = Camera(R_p, t_p, f, W / 2, H / 2, W, H)
    (tip_px, ctr_px), z = cam.project(np.stack([vnp[V_NOSE_TIP], center]))
    if pnp is None:
        # kaba öteleme: modelin burun ucu, silüetin yüzün baktığı yöndeki en uç noktasına
        dirx = np.sign(tip_px[0] - ctr_px[0]) or 1.0
        tgt_tip = T[np.argmax(dirx * T[:, 0])]
        t_p = t_p + np.array([(tgt_tip[0] - tip_px[0]) * z[0] / f, (tgt_tip[1] - tip_px[1]) * z[0] / f, 0.0])
    # ölçek (piksel): ön görünümün yüz ölçeği, odak ve uzaklık farkıyla
    sc = scales[i_f] * (f / Ks[i_f][0, 0]) * ((R_f @ center + t_f)[2] / z[1])

    tree = cKDTree(T)
    r = torch.tensor(cv2.Rodrigues(R_p)[0].ravel(), dtype=torch.float32, device=dev, requires_grad=True)
    t = torch.tensor(t_p, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([{"params": [r], "lr": 0.004}, {"params": [t], "lr": 0.002}])
    Vt = torch.tensor(vnp, dtype=torch.float32, device=dev)
    faces_t = S["faces_t"]

    def proj(X):
        Xc = X @ rodrigues(r).T + t
        return Xc[:, :2] / Xc[:, 2:3] * f + torch.tensor([W / 2, H / 2], device=dev)

    def match():
        cam = Camera(rodrigues(r.detach()).cpu().numpy().astype(np.float64),
                     t.detach().cpu().numpy().astype(np.float64), f, W / 2, H / 2, W, H)
        fi, bi, wi = model_silhouette(vnp, flame.faces, cam, S["allowed_f"], S["nose_f"], raster_side=640)
        if len(fi) < 30:
            return None
        px, _ = cam.project((vnp[flame.faces[fi]] * bi[..., None]).sum(1))
        d, j = tree.query(px)
        nose = wi > 1.0
        non_nose = ~nose
        med_nose = float(np.median(d[nose])) if nose.sum() > 10 else np.inf
        med_face = float(np.median(d[non_nose])) if non_nose.sum() > 15 else med_nose
        return fi, bi, wi, d, j, med_face, med_nose

    for outer in range(PROFILE_ICP[0]):
        m = match()
        if m is None:
            return None
        fi, bi, wi, d, j, _, _ = m
        keep = d <= np.quantile(d, 0.7)  # kırpılmış ICP: en uzak %30 (çene altı, saç) dışarıda
        fi_t = torch.tensor(fi[keep], device=dev)
        bi_t = torch.tensor(bi[keep], dtype=torch.float32, device=dev)
        tg = torch.tensor(T[j[keep]], dtype=torch.float32, device=dev)
        # kamera hizalamasında alın/dudak/çeneye 1.5, burna 0.5 ağırlık: kemer kamerayı kaydırmasın
        w_t = torch.tensor(np.where(wi[keep] <= 1.0, *PROFILE_ICP_W), dtype=torch.float32, device=dev)
        for _ in range(PROFILE_ICP[1]):
            opt.zero_grad()
            P = (Vt[faces_t[fi_t]] * bi_t[..., None]).sum(1)
            loss = (w_t * ((proj(P) - tg) / sc).pow(2).sum(1)).mean()
            loss.backward()
            opt.step()
    m = match()
    med_face, med_nose = (m[5], m[6]) if m is not None else (np.inf, np.inf)
    # Kabul: yüz (alın/dudak/çene) iyi oturuyorsa burun yalnız üst sınırla denetlenir (kemerli burun);
    # gerçek videoda saç/boyun yüzden ötürü yüz kenarı biraz kaçsa da burun sıkı oturuyorsa kabul.
    face_ok = med_face < PROFILE_ACCEPT * sc
    nose_ok = med_face < PROFILE_FACE_MAX * sc and med_nose < PROFILE_NOSE_TIGHT * sc
    ok = (face_ok or nose_ok) and med_nose < PROFILE_NOSE_MAX * sc
    log(f"{pr['name']}: profil hizalaması yüz {med_face:.1f} px (eşik {PROFILE_ACCEPT * sc:.1f}, "
        f"üst {PROFILE_FACE_MAX * sc:.1f}), burun {med_nose:.1f} px (sıkı {PROFILE_NOSE_TIGHT * sc:.1f}, "
        f"üst {PROFILE_NOSE_MAX * sc:.1f}) -> {'kullanılıyor' if ok else 'atlandı'}")
    if not ok:
        return None
    return r.detach().cpu().numpy(), t.detach().cpu().numpy(), K, sc


def silhouette_targets(seg: np.ndarray, sam_out=None):
    """Ten (yüz/vücut) ile arka plan arasındaki sınır pikselleri (N,2) x,y.

    sam_out = (fg, inner) verilirse sınır SAM ön planının kenarıdır: kişinin kendi saçı ve giysisi
    SAM maskesinin içinde kaldığından kenar yalnız kişi-arka plan sınırıdır; MediaPipe yalnız
    tene yakın kısmı seçmek için kullanılır. Böylece arkadaki koyu giysi gibi "arka plan" sayılmayan
    yerlerin önündeki yüz kenarı da hedefe girer.
    """
    from .landmarks import SEG_BODY, SEG_FACE, SEG_HAIR

    skin = np.isin(seg, (SEG_BODY, SEG_FACE)).astype(np.uint8)
    if sam_out is None:
        bg = (seg == 0).astype(np.uint8)
        edge = (skin > 0) & (cv2.dilate(bg, np.ones((3, 3), np.uint8)) > 0)
    else:
        fg, inner = sam_out
        m = fg.astype(np.uint8)
        k = max(3, round(0.004 * max(seg.shape)) * 2 + 1)
        edge = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
        edge &= inner & (cv2.dilate(skin, np.ones((k, k), np.uint8)) > 0)
        # dışı saç olan kenar (SAM saçı dışarıda bıraktıysa saç çizgisi) silüet değildir
        hair_out = ((seg == SEG_HAIR) & (m == 0)).astype(np.uint8)
        edge &= cv2.dilate(hair_out, np.ones((5, 5), np.uint8)) == 0
    ys, xs = np.nonzero(edge)
    return np.stack([xs, ys], 1).astype(np.float64) + 0.5


def _vertex_normals_t(verts, flame):
    if not hasattr(flame, "_faces_t"):
        flame._faces_t = torch.tensor(flame.faces, device=verts.device)
    f = flame._faces_t
    tri = verts[f]
    fn = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    vn = torch.zeros_like(verts)
    for k in range(3):
        vn.index_add_(0, f[:, k], fn)
    return vn / (vn.norm(dim=1, keepdim=True) + 1e-12)


def _contour_loss(flame, verts, i, R, project, oval, scale):
    """Yüz maskesinde görüş doğrultusuna dik (siluet) noktaları ovale en yakın olanlarla eşle."""
    fv = verts[flame.face_mask]
    with torch.no_grad():
        n = _vertex_normals_t(verts, flame)[flame.face_mask]
        vdir = R.T @ torch.tensor([0.0, 0.0, 1.0], device=verts.device)  # kamera bakış yönü (FLAME)
        sil = (n @ vdir).abs() < 0.3
    if sil.sum() < 10:
        return torch.zeros((), device=verts.device)
    p, _ = project(fv[sil], i)
    with torch.no_grad():
        d = torch.cdist(oval, p)
        j = d.argmin(1)
        ok = d.min(1).values < 0.35 * scale
    if ok.sum() == 0:
        return torch.zeros((), device=verts.device)
    e = ((p[j[ok]] - oval[ok]) / scale).pow(2).sum(1)
    return e.mean()
