"""Fotoğrafın hangi açıdan çekildiğini otomatik bulur (ön / sağ-sol çapraz / sağ-sol profil).

İşaret kuralı landmarks.estimate_yaw ile aynı: kişi KENDİ SAĞINA döndüğünde yaw < 0 ve burun
görüntünün soluna bakar (gerçek fotoğraflarla doğrulandı: sağ çapraz -37°, sol çapraz +39°).
Tam profilde MediaPipe yüz bulamayabilir; o zaman yön, bölütlemeden (yüz teni saçın önünde) çıkarılır.
"""
import numpy as np

from .landmarks import SEG_FACE, SEG_HAIR, estimate_yaw, segment

FRONT_MAX = 15     # |yaw| bundan küçükse ön
PROFILE_MIN = 55   # |yaw| bundan büyükse profil (pipeline.PROFILE_MIN_YAW ile aynı)


def _largest(mask: np.ndarray) -> np.ndarray:
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.astype(bool)
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def facing_from_seg(seg: np.ndarray) -> int:
    """-1: yüz görüntünün soluna bakıyor (sağ taraf), +1: sağına (sol taraf), 0: belirsiz."""
    face = _largest(seg == SEG_FACE)
    hair = seg == SEG_HAIR
    if face.sum() < 400 or hair.sum() < 400:
        return 0
    head = face | hair
    width = np.ptp(np.nonzero(head)[1]) + 1
    d = (np.nonzero(face)[1].mean() - np.nonzero(hair)[1].mean()) / width
    return 0 if abs(d) < 0.08 else (1 if d > 0 else -1)


def pose_from_yaw(yaw: float) -> str:
    side = "right" if yaw < 0 else "left"
    if abs(yaw) < FRONT_MAX:
        return "front"
    return f"{side}90" if abs(yaw) >= PROFILE_MIN else f"{side}45"


def classify(img: np.ndarray, lmk, M, seg: np.ndarray | None = None) -> dict:
    """{'pose': ad ya da None, 'yaw': derece ya da None, 'by': 'landmarks'|'silhouette'}"""
    if lmk is not None:
        yaw = estimate_yaw(M)
        return dict(pose=pose_from_yaw(yaw), yaw=round(yaw, 1), by="landmarks")
    d = facing_from_seg(segment(img) if seg is None else seg)
    pose = {-1: "right90", 1: "left90"}.get(d)
    return dict(pose=pose, yaw=None, by="silhouette")
