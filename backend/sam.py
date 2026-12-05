"""SAM 2.1 ile keskin kafa silüeti.

MediaPipe selfie segmentasyonu 256x256 çözünürlükte çalıştığı için burun kenarı birkaç piksel
bulanık kalır. Burada kafa çevresinden kırpılmış görüntüde SAM 2.1'e yüz noktalarını işaret olarak
verip alt piksel hassasiyetinde bir ön plan maskesi alırız. Silüet aşaması ve doku maskesi bunu kullanır.
"""
import time

import cv2
import numpy as np
import torch

from .config import SAM_CFG, SAM_CKPT

_predictor = None

# işaret noktaları (MediaPipe 478): burun ucu, burun sırtı, alın, çene, iki yanak
POS_POINTS = [4, 6, 10, 152, 50, 280]
NOSE_TIP_MARGIN = 0.7  # silüet hedef bölgesi: burun ucu çevresinde (burun uzunluğu * bu) yarıçaplı disk


def available() -> bool:
    return SAM_CKPT.exists()


def get_predictor():
    global _predictor
    if _predictor is None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_sam2(SAM_CFG, str(SAM_CKPT), device=dev)
        _predictor = SAM2ImagePredictor(model)
    return _predictor


def _crop_box(lmk, W, H):
    """Yüz noktalarından kafayı (saç dahil) içine alan kare kırpma kutusu."""
    x0, y0 = lmk[:, 0].min(), lmk[:, 1].min()
    x1, y1 = lmk[:, 0].max(), lmk[:, 1].max()
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.15 * h
    side = max(w, h) * 1.9
    bx0, by0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    bx1, by1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    return bx0, by0, bx1, by1


def _face_skin(seg):
    """MediaPipe yüz teninin en büyük bağlı parçası (profilde yüz noktası yokken yüzün yeri)."""
    from .landmarks import SEG_FACE

    n, lab, stats, _ = cv2.connectedComponentsWithStats((seg == SEG_FACE).astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return lab == k if stats[k, cv2.CC_STAT_AREA] > 2000 else None


def _profile_prompts(seg, W, H):
    """Yüz noktası olmadan (profil): kırpma kutusu, işaret noktaları ve yüz bölgesi tenden çıkarılır."""
    skin = _face_skin(seg)
    if skin is None:
        return None
    ys, xs = np.nonzero(skin)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    h = y1 - y0
    side = max(x1 - x0, h) * 1.9
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.15 * h
    box = (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
           int(min(W, cx + side / 2)), int(min(H, cy + side / 2)))
    core = cv2.erode(skin.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    cy_, cx_ = np.nonzero(core if core.sum() > 100 else skin)
    order = np.argsort(cy_)
    pts = np.array([[cx_[order[q]], cy_[order[q]]] for q in (len(order) // 5, len(order) // 2, 4 * len(order) // 5)],
                   np.float64)
    k = max(3, int(0.08 * h)) | 1
    zone = cv2.dilate(skin.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return box, pts, zone, ((x0 + x1) / 2, y0)


def head_foreground(img: np.ndarray, lmk, seg: np.ndarray, log=print):
    """(fg, inner) ya da None. fg (H,W) bool: kişi (yüz + saç + boyun + giysi) ön planı;
    inner: silüet hedefinin alınabileceği yüz çevresi (kırpma kenarı hariç).
    lmk None ise (profil) yer ve işaretler MediaPipe yüz teninden çıkarılır."""
    from .landmarks import SEG_BODY, SEG_FACE, SEG_HAIR

    t = time.time()
    H, W = img.shape[:2]
    if lmk is not None:
        bx0, by0, bx1, by1 = _crop_box(lmk, W, H)
        pts_full = lmk[POS_POINTS, :2]
        top_full = lmk[10, :2] + 0.25 * (lmk[10, :2] - lmk[152, :2])
    else:
        pp = _profile_prompts(seg, W, H)
        if pp is None:
            return None
        (bx0, by0, bx1, by1), pts_full, zone, top_full = pp
        top_full = np.array(top_full, np.float64)
    crop = np.ascontiguousarray(img[by0:by1, bx0:bx1])
    pred = get_predictor()
    pts = pts_full - [bx0, by0]
    # MediaPipe'ın kaba kafa bölgesi (saç + ten): kutusu SAM'e "bu nesne" der, maske seçiminde referans olur
    ref = np.isin(seg[by0:by1, bx0:bx1], (SEG_HAIR, SEG_BODY, SEG_FACE))
    ys, xs = np.nonzero(ref)
    if len(xs) < 100:
        return None
    # saç da nesnenin parçası: alnın üstüne en yakın saç pikselini işaret olarak ekle
    hy, hx = np.nonzero(seg[by0:by1, bx0:bx1] == SEG_HAIR)
    if len(hx) > 200:
        top = top_full - [bx0, by0]
        j = np.argmin((hx - top[0]) ** 2 + (hy - top[1]) ** 2)
        pts = np.vstack([pts, [hx[j], hy[j]]])
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        pred.set_image(crop)
        masks, scores, _ = pred.predict(point_coords=pts.astype(np.float32),
                                        point_labels=np.ones(len(pts), np.int32),
                                        box=box, multimask_output=True, return_logits=True)
    masks = np.asarray(masks, np.float32) > 0.0
    # MediaPipe bölgesiyle en uyumlu maskeyi seç (SAM bazen yalnız yüzü, bazen tüm kişiyi verir)
    best, best_iou = None, 0.0
    for m in masks:
        inter = (m & ref).sum()
        iou = inter / max((m | ref).sum(), 1)
        if iou > best_iou:
            best, best_iou = m, iou
    if best is None or best_iou < 0.6:
        log(f"SAM maskesi güvenilir değil (IoU {best_iou:.2f}), MediaPipe kullanılıyor")
        return None
    best = _clean(best)
    # kırpma dışı: SAM görmedi, MediaPipe'ın kafa bölgesi geçerli kalır
    full = np.isin(seg, (SEG_HAIR, SEG_BODY, SEG_FACE))
    full[by0:by1, bx0:bx1] = best
    # silüet hedefi yalnız SAM'in gerçekten gördüğü yerden (kırpma kenarı yapay sınırdır) ve
    # yüzün çevresinden alınır (boyun-yaka gibi kenarlar elenir)
    if lmk is not None:
        inner = np.zeros((H, W), np.uint8)
        c = lmk[:, :2].mean(0)
        hull = cv2.convexHull(((lmk[:, :2] - c) * 1.15 + c).astype(np.int32))
        cv2.fillConvexPoly(inner, hull, 1)
        # MediaPipe burnu şablona yakın tahmin eder: büyük/düşük burun ucunun kenarı yüz noktası zarfının
        # dışında kalıp hedeften düşüyordu. Burun ucu çevresinde burun uzunluğuyla orantılı bir disk eklenir.
        nose_len = float(np.linalg.norm(lmk[4, :2] - lmk[168, :2]))
        cv2.circle(inner, tuple(int(v) for v in lmk[4, :2]), int(NOSE_TIP_MARGIN * nose_len), 1, -1)
        inner = inner.astype(bool)
    else:
        inner = zone.copy()
    inner[:by0 + 3] = inner[by1 - 3:] = False
    inner[:, :bx0 + 3] = inner[:, bx1 - 3:] = False
    log(f"SAM: IoU {best_iou:.2f}, {time.time() - t:.2f} sn")
    return full, inner


def _clean(m: np.ndarray) -> np.ndarray:
    """En büyük bağlı parça + içindeki delikler doldurulur (giysi üzerindeki kırıntılar gider)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return m
    keep = lab == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    inv = (~keep).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = m.shape
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if x > 0 and y > 0 and x + bw < w and y + bh < h:  # kenara değmeyen boşluk = delik
            keep |= lab == i
    return keep
