"""Çok açılı FLAME oturtma: yüz noktaları + kayan yanak/çene konturu."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .flame import FLAME, load_masks, rodrigues

FOCAL_FACTOR = 0.9  # telefon kamerası için kaba odak (piksel = faktör * uzun kenar)

# MediaPipe alt yüz ovali (yanak -> çene -> yanak)
MP_OVAL = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
           377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
MP_NOSE = {168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358}
MP_INNER_LIP = {13, 14, 78, 308, 80, 81, 82, 87, 88, 95, 178, 191, 310, 311, 312, 317, 318, 324, 402, 415}


def _lmk_weight(i):
    if i in MP_NOSE:
        return 3.0
    if i in MP_INNER_LIP:
        return 2.0
    return 1.0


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


def fit(views, n_shape=120, n_expr=30, iters=(80, 350), sil_targets=None, sil_iters=(6, 25), log=print):
    """views: [{'lmk': (478,3), 'W','H'}]. sil_targets: görünüm başına (N,2) ten/arka plan sınır pikselleri.

    Döndürür: (verts (V,3) np, [Camera], params)."""
    flame = get_flame()
    dev = flame.device
    idx = torch.tensor(flame.mp_indices, device=dev)
    lw = torch.tensor([_lmk_weight(int(i)) for i in flame.mp_indices], device=dev)

    targets, scales, Ks, rv0, tv0 = [], [], [], [], []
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
            total = total + (lw * e).mean()
            if use_contour:
                total = total + 0.5 * _contour_loss(flame, verts, i, R, project, views[i]["_oval"], scales[i])
        reg = 2e-4 * shape.pow(2).sum() + 1e-3 * expr.pow(2).sum() + 0.5 * jaw.pow(2).sum()
        return total / nv + reg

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
    log(f"oturtma kaybı: {loss.item():.5f}")

    offsets = None
    if sil_targets is not None:
        offsets = _silhouette_stage(flame, views, sil_targets, shape, expr, jaw_vec, rvec, tvec, Ks,
                                    project, targets, scales, lw, sil_iters, log)

    with torch.no_grad():
        jaw = jaw_vec()
        verts = flame(shape, expr, jaw)
        if offsets is not None:
            verts = verts + offsets()
        verts = verts.cpu().numpy()
        cams = []
        for i, v in enumerate(views):
            R = rodrigues(rvec[i]).cpu().numpy().astype(np.float64)
            K = Ks[i]
            cams.append(Camera(R, tvec[i].cpu().numpy().astype(np.float64), K[0, 0], K[0, 2], K[1, 2], v["W"], v["H"]))
            # hata raporu (piksel)
            p, _ = cams[-1].project(flame.landmarks(torch.tensor(verts, device=dev)).cpu().numpy())
            v["reproj_px"] = float(np.linalg.norm(p - targets[i].cpu().numpy(), axis=1).mean())
    params = dict(shape=shape.detach().cpu().numpy().tolist(), expr=expr.detach().cpu().numpy().tolist(),
                  jaw=jaw.detach().cpu().numpy().tolist())
    return verts, cams, params


SIL_RASTER_SIDE = 640
SIL_FACE_WEIGHT = 0.5  # burun dışı (yanak/çene) silüet ağırlığı
NOSE_RING_MM = 10.0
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
    flame._sil = dict(allowed_f=allowed_f, nose_f=sil_w, sel=torch.tensor(sel, device=dev),
                      wsel=torch.tensor(wv[sel], dtype=torch.float32, device=dev), lap=lap,
                      faces_t=torch.tensor(faces, device=dev))
    return flame._sil


def _model_silhouette(verts_np, faces, cam: "Camera", allowed_f, face_w):
    """Modelin dış silüet pikselleri: (üçgen, barisentrik, ağırlık)."""
    from .raster import rasterize

    s = SIL_RASTER_SIDE / max(cam.W, cam.H)
    H, W = round(cam.H * s), round(cam.W * s)
    xy, z = cam.project(verts_np)
    fid, bary, _ = rasterize(xy * s, z, faces, H, W)
    m = (fid >= 0).astype(np.uint8)
    edge = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
    ys, xs = np.nonzero(edge)
    f = fid[ys, xs]
    ok = allowed_f[f]
    f, b = f[ok], bary[ys[ok], xs[ok]]
    w = face_w[f]
    return f, b, w


def _silhouette_stage(flame, views, sil_targets, shape, expr, jaw_vec, rvec, tvec, Ks,
                      project, targets, scales, lw, sil_iters, log):
    from scipy.spatial import cKDTree

    S = _sil_setup(flame)
    dev = flame.device
    faces_t = S["faces_t"]
    delta = torch.zeros(len(S["sel"]), 3, device=dev, requires_grad=True)
    V = flame.v_template.shape[0]

    def offsets():
        D = torch.zeros(V, 3, device=dev)
        return D.index_add(0, S["sel"], delta * S["wsel"][:, None])

    trees = [cKDTree(t) if t is not None and len(t) > 20 else None for t in sil_targets]
    opt = torch.optim.Adam([
        {"params": [delta], "lr": 3e-4}, {"params": [shape], "lr": 0.01},
        {"params": [expr], "lr": 0.005}, {"params": [rvec], "lr": 0.001}, {"params": [tvec], "lr": 0.0005}])
    n_pairs = 0
    for outer in range(sil_iters[0]):
        # 1) eşleşmeleri güncelle (türevsiz)
        with torch.no_grad():
            vnp = (flame(shape, expr, jaw_vec()) + offsets()).cpu().numpy().astype(np.float64)
        corr = []
        n_pairs = 0
        for i, v in enumerate(views):
            if trees[i] is None:
                corr.append(None)
                continue
            K = Ks[i]
            cam = Camera(rodrigues(rvec[i].detach()).cpu().numpy().astype(np.float64),
                         tvec[i].detach().cpu().numpy().astype(np.float64), K[0, 0], K[0, 2], K[1, 2], v["W"], v["H"])
            f, b, w = _model_silhouette(vnp, flame.faces, cam, S["allowed_f"], S["nose_f"])
            if len(f) == 0:
                corr.append(None)
                continue
            p = (vnp[flame.faces[f]] * b[..., None]).sum(1)
            px, _ = cam.project(p)
            dist, j = trees[i].query(px)
            ok = dist < 0.3 * scales[i]
            if ok.sum() < 10:
                corr.append(None)
                continue
            fi, bi, ti, wi = f[ok], b[ok], sil_targets[i][j[ok]], w[ok]
            # ters yön: burun çevresindeki her hedef pikseli en yakın model silüet noktasını çeker.
            # Tek yönlü eşleşme içbükey yerleri (burun altı girintisi) atlar; bu onları doldurur.
            dist2, k = cKDTree(px).query(sil_targets[i])
            rev = (dist2 < 0.08 * scales[i]) & (w[k] > REV_MIN_W)
            if rev.any():
                k = k[rev]
                fi = np.concatenate([fi, f[k]])
                bi = np.concatenate([bi, b[k]])
                ti = np.concatenate([ti, sil_targets[i][rev]])
                wi = np.concatenate([wi, w[k]])
            n_pairs += len(fi)
            corr.append((torch.tensor(fi, device=dev), torch.tensor(bi, dtype=torch.float32, device=dev),
                         torch.tensor(ti, dtype=torch.float32, device=dev),
                         torch.tensor(wi, dtype=torch.float32, device=dev)))
        # 2) optimizasyon
        for _ in range(sil_iters[1]):
            opt.zero_grad()
            D = offsets()
            verts = flame(shape, expr, jaw_vec()) + D
            L = flame.landmarks(verts)
            total = 0.0
            for i in range(len(views)):
                p, _ = project(L, i)
                total = total + (lw * ((p - targets[i]) / scales[i]).pow(2).sum(1)).mean()
                if corr[i] is not None:
                    f, b, tg, w = corr[i]
                    P = (verts[faces_t[f]] * b[..., None]).sum(1)
                    q, _ = project(P, i)
                    total = total + 1.0 * (w * ((q - tg) / scales[i]).pow(2).sum(1)).mean()
            reg = 2e-4 * shape.pow(2).sum() + 1e-3 * expr.pow(2).sum()
            reg = reg + 200.0 * torch.sparse.mm(S["lap"], D).pow(2).sum() + 0.1 * D.pow(2).sum()
            loss = total / len(views) + reg
            loss.backward()
            opt.step()
    with torch.no_grad():
        mx = offsets().norm(dim=1).max().item() * 1000
    log(f"silüet aşaması: kayıp {loss.item():.5f}, eşleşme {n_pairs}, en büyük burun ofseti {mx:.2f} mm")
    return lambda: offsets().detach()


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
