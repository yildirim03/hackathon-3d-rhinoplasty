"""Çok açılı FLAME oturtma: yüz noktaları + kayan yanak/çene konturu."""
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .depth_cue import extract_oblique_nose_contour
from .raster import model_silhouette
from .head_contour import refine_head
from .nose_fit import refine_nose
from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import FLAME, load_masks, rodrigues

FOCAL_FACTOR = 0.9  # telefon kamerası için kaba odak (piksel = faktör * uzun kenar)

# MediaPipe alt yüz ovali (yanak -> çene -> yanak)
MP_OVAL = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
           377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
MP_NOSE = {168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358}
MP_NOSE_ALAR = {129, 98, 327, 358}
MP_NOSE_BRIDGE = {6, 197, 195, 5}
MP_NOSE_PROFILE = {6, 197, 195, 5, 4}
# 45° görünümde MediaPipe burun ucu/kanat noktaları kendi ortalama şablonuna döner (sentetik testte uzun
# burunda 13-23 px geride kalıyor, scripts/nose_bench.py). Çapraz görünümde bunlara güvenilmez; kök noktaları kalır.
MP_NOSE_OBLIQUE_DROP = {197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358}
OBLIQUE_NOSE_SCALE = 0.0  # çapraz görünümde bu noktaların ağırlık çarpanı
OBLIQUE_YAW = 20.0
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


def fit(views, n_shape=120, n_expr=30, iters=(80, 350), sil_targets=None, sil_iters=(6, 30),
        profiles=None, log=print, stages=None, depth_maps=None):
    """views: [{'lmk': (478,3), 'W','H'}]. sil_targets: görünüm başına (N,2) ten/arka plan sınır pikselleri.
    profiles: yüz noktası kullanılmayan profil görünümleri [{'W','H','name','targets','pair'}]; kamera
    yüz noktalarıyla oturtulmuş modelden silüete hizalanır, hizalanamazsa atlanır.
    depth_maps: görünüm başına sıkı yüz derinlik haritası sözlüğü veya None.

    Döndürür: (verts (V,3) np, [Camera] (views + kabul edilen profiller), params, kabul edilen profil adları)."""
    flame = get_flame()
    dev = flame.device
    mp_list = [int(i) for i in flame.mp_indices]
    lw_base = np.array([_lmk_weight(i) for i in mp_list], dtype=np.float32)
    lw_sil_base = np.array([_lmk_sil_weight(i) for i in mp_list], dtype=np.float32)
    lw_over_base = np.array([_lmk_sil_overhang_weight(i) for i in mp_list], dtype=np.float32)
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
        front_boost = np.array([3.5 if (abs(yaw_deg) <= 15.0 and idx in MP_NOSE_ALAR) else 1.0 for idx in mp_list],
                               dtype=np.float32)
        lw_views.append(torch.tensor(lw_base, device=dev))
        lw_sil_views.append(torch.tensor(np.where(front_boost > 1.0, front_boost, lw_sil_base), device=dev))
        lw_over_views.append(torch.tensor(np.where(front_boost > 1.0, front_boost, lw_over_base), device=dev))

    nv = len(views)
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
        reg = 2e-4 * shape.pow(2).sum() + 1e-3 * expr.pow(2).sum() + 0.5 * jaw.pow(2).sum()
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
    cam_info = [dict(W=v["W"], H=v["H"]) for v in views]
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
        if sil_targets is not None:
            by_name = {p["name"]: p for p in profiles or []}
            rear_views = [(cam, by_name[name].get("rear_targets"))
                          for cam, name in zip(cams[nv:], accepted)]
            verts, adjustment = refine_head(verts, flame.v_template.cpu().numpy(), flame.faces,
                                            load_masks(), zip(cams[:nv], sil_targets), rear_views)
            log("Kontur düzeltmesi (mm), yanak / çene / arka: " +
                " / ".join(f"{value:.2f}" for value in adjustment))
            if stages is not None:
                stages["contour"] = verts.copy()
            proposal = refine_nose(verts, flame, cams[:nv], views, MP_NOSE, sil_targets[:nv],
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
                  jaw=jaw.detach().cpu().numpy().tolist())
    return verts, cams, params, accepted


SIL_RASTER_SIDE = 640
SIL_FACE_WEIGHT = 0.5  # burun dışı (yanak/çene) silüet ağırlığı
NOSE_RING_MM = 15.0
LAP_W1, LAP_W2, DISP_W = 60.0, 600.0, 0.02  # 3 fotoğraflı akış için baz düzgünlük
LAP_W1_PROFILE, LAP_W2_PROFILE = 60.0, 600.0  # profilde de baz düzgünlük: 6/60 gerçek profillerde burnu
# buruşturuyordu (kisi1-4 net setleri: sırtta yumru, kolumella/dudak bozulması; sentetik dev_kemer 2.34->2.81 mm)
DELTA_LR = 8e-4
REV_MIN_W = 1.0  # ters eşleşme yalnız burun ve yakın halkasında (tüm yüze açmak burnu kötüleştirdi)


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
    sil_w = (SIL_FACE_WEIGHT + (3.0 - SIL_FACE_WEIGHT) * fw).astype(np.float32)
    flame._sil = dict(allowed_f=allowed_f, nose_f=sil_w, nose_f_strict=nose_f,
                      sel=torch.tensor(sel, device=dev),
                      wsel=torch.tensor(wv[sel], dtype=torch.float32, device=dev), lap=lap,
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

    def offsets():
        D = torch.zeros(V, 3, device=dev)
        return D.index_add(0, S["sel"], delta * S["wsel"][:, None])

    trees = [cKDTree(t) if t is not None and len(t) > 20 else None for t in sil_targets]
    has_profile = any(c.get("profile") for c in cam_info)
    opt = torch.optim.Adam([
        {"params": [delta], "lr": DELTA_LR}, {"params": [shape], "lr": 0.01},
        {"params": [expr], "lr": 0.005}, {"params": [rvec], "lr": 0.001}, {"params": [tvec], "lr": 0.0005}])
    n_pairs = 0
    has_nose_overhang = [False] * len(cam_info)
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
                ok = dist < (0.16 if v.get("profile") else 0.3) * scales[i]
                if ok.sum() >= 10:
                    fi, bi, ti, wi = f[ok], b[ok], sil_targets[i][j[ok]], w[ok]
                    px_sel = px[ok]
                    # ters yön: burun çevresindeki her hedef pikseli en yakın model silüet noktasını çeker.
                    dist2, k = cKDTree(px).query(sil_targets[i])
                    rev = (dist2 < 0.14 * scales[i]) & (w[k] > REV_MIN_W)
                    if rev.any():
                        k = k[rev]
                        fi = np.concatenate([fi, f[k]])
                        bi = np.concatenate([bi, b[k]])
                        ti = np.concatenate([ti, sil_targets[i][rev]])
                        wi = np.concatenate([wi, w[k]])
                        px_sel = np.concatenate([px_sel, px[k]])
            if not v.get("profile"):
                over = _nose_overhang_corr(vnp, flame.faces, cam, S, sil_targets[i], scales[i], ctr3d)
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
                elif i < nv and depth_maps is not None and i < len(depth_maps) and depth_maps[i] is not None:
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
            if len(fi) < 10:
                corr.append(None)
                continue
            n_pairs += len(fi)
            corr.append((torch.tensor(fi, device=dev), torch.tensor(bi, dtype=torch.float32, device=dev),
                         torch.tensor(ti, dtype=torch.float32, device=dev),
                         torch.tensor(wi, dtype=torch.float32, device=dev)))
        lap1 = LAP_W1_PROFILE if has_profile else LAP_W1
        lap2 = LAP_W2_PROFILE if has_profile else LAP_W2
        # 2) optimizasyon
        for _ in range(sil_iters[1]):
            opt.zero_grad()
            D = offsets()
            verts = flame(shape, expr, jaw_vec()) + D
            L = flame.landmarks(verts)
            total = 0.0
            for i in range(len(cam_info)):
                if i < nv:
                    p, _ = proj_s(L, i)
                    lw_i = lw_over_views[i] if (has_nose_overhang[i] or has_profile) else lw_sil_views[i]
                    if view_mul is not None:
                        lw_i = lw_i * view_mul[i]
                    total = total + (lw_i * ((p - targets[i]) / scales[i]).pow(2).sum(1)).mean()
                if corr[i] is not None:
                    f, b, tg, w = corr[i]
                    P = (verts[faces_t[f]] * b[..., None]).sum(1)
                    q, _ = proj_s(P, i)
                    cw = PROFILE_WEIGHT if cam_info[i].get("profile") else 1.0
                    total = total + cw * (w * ((q - tg) / scales[i]).pow(2).sum(1)).mean()
            LD = torch.sparse.mm(S["lap"], D)
            LLD = torch.sparse.mm(S["lap"], LD)
            reg = 2e-4 * shape.pow(2).sum() + 1e-3 * expr.pow(2).sum()
            reg = reg + lap1 * LD.pow(2).sum() + lap2 * LLD.pow(2).sum() + DISP_W * D.pow(2).sum()
            loss = total / len(cam_info) + reg
            loss.backward()
            opt.step()
    with torch.no_grad():
        mx = offsets().norm(dim=1).max().item() * 1000
    log(f"silüet aşaması: kayıp {loss.item():.5f}, eşleşme {n_pairs}, en büyük burun ofseti {mx:.2f} mm")
    return lambda: offsets().detach()


# Profil, yüz noktası olmadan hizalanan kamerayla silüet aşamasına katılır.
PROFILE_IN_GEOMETRY = True
PROFILE_WEIGHT = 1.5  # sentetik abartılı burunlar (nose_absurd, profilli ort.): 0.9 -> 3.40, 1.5 -> 3.30, 3.0 -> 3.44 mm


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


def _init_profile_cam(flame, vnp, views, rvec, tvec, Ks, scales, pr, log):
    """Profil kamerasını yüz noktası olmadan kur: ön kamerayı başın dikey ekseni etrafında 90° döndür,
    burun ucunu silüetin en uç noktasına taşı, sonra kamerayı silüete hizala (ICP).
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
    cam = Camera(R_p, t_p, f, W / 2, H / 2, W, H)
    # kaba öteleme: modelin burun ucu, silüetin yüzün baktığı yöndeki en uç noktasına
    (tip_px, ctr_px), z = cam.project(np.stack([vnp[V_NOSE_TIP], center]))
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
        w_t = torch.tensor(np.where(wi[keep] <= 1.0, 1.5, 0.5), dtype=torch.float32, device=dev)
        for _ in range(PROFILE_ICP[1]):
            opt.zero_grad()
            P = (Vt[faces_t[fi_t]] * bi_t[..., None]).sum(1)
            loss = (w_t * ((proj(P) - tg) / sc).pow(2).sum(1)).mean()
            loss.backward()
            opt.step()
    m = match()
    med_face, med_nose = (m[5], m[6]) if m is not None else (np.inf, np.inf)
    ok = (med_face < PROFILE_ACCEPT * sc) and (med_nose < PROFILE_NOSE_MAX * sc)
    log(f"{pr['name']}: profil hizalaması yüz {med_face:.1f} px (eşik {PROFILE_ACCEPT * sc:.1f}), "
        f"burun {med_nose:.1f} px (üst {PROFILE_NOSE_MAX * sc:.1f}) -> {'kullanılıyor' if ok else 'atlandı'}")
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
