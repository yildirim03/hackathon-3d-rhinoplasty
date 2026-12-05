"""Fotoğraf yükleme, MediaPipe yüz noktaları ve kalite kontrolü."""
import io
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import MP_MODEL, MP_SEG_MODEL

MAX_SIDE = 2048
_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MP_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_facial_transformation_matrixes=True,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


_segmenter = None
# selfie_multiclass sınıfları: 0 arka plan, 1 saç, 2 vücut teni, 3 yüz teni, 4 kıyafet, 5 diğer
SEG_HAIR, SEG_BODY, SEG_FACE = 1, 2, 3


def _get_segmenter():
    global _segmenter
    if _segmenter is None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MP_SEG_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True,
        )
        _segmenter = vision.ImageSegmenter.create_from_options(opts)
    return _segmenter


def segment(img: np.ndarray, work_side: int = 1024) -> np.ndarray:
    """(H,W) uint8 sınıf maskesi (hız için küçültülmüş görüntüde hesaplanır)."""
    import mediapipe as mp

    H, W = img.shape[:2]
    s = min(1.0, work_side / max(H, W))
    small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    res = _get_segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    m = res.category_mask.numpy_view()
    m = m.reshape(m.shape[0], m.shape[1])
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) if s < 1 else m.copy()


def head_mask(seg: np.ndarray, erode_px: int = 4, fg: np.ndarray | None = None) -> np.ndarray:
    """Dokuya girebilecek pikseller: saç + ten (arka plan ve kıyafet hariç), kenardan biraz içeride.
    fg (SAM ön planı) verilirse arka planla sınır ondan alınır."""
    ok = np.isin(seg, (SEG_HAIR, SEG_BODY, SEG_FACE))
    if fg is not None:
        # SAM yalnız tenin arka planla sınırını keskinleştirir; saçı bazen dışarıda bıraktığı için
        # saç pikselleri MediaPipe'a göre kalır
        ok &= fg | (seg == SEG_HAIR)
    ok = ok.astype(np.uint8)
    if erode_px > 0:
        ok = cv2.erode(ok, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    return ok.astype(bool)


def load_image(data: bytes) -> np.ndarray:
    """Bayt -> RGB uint8 (EXIF yönü düzeltilmiş, en uzun kenar <= MAX_SIDE)."""
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.asarray(im)


def detect(img: np.ndarray):
    """(478,3) piksel koordinatlı yüz noktaları ve dönüşüm matrisi; yüz yoksa None."""
    import mediapipe as mp

    H, W = img.shape[:2]
    res = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    if not res.face_landmarks:
        return None, None
    pts = np.array([[p.x * W, p.y * H, p.z * W] for p in res.face_landmarks[0]], dtype=np.float64)
    M = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
    return pts, M


def estimate_yaw(M) -> float:
    """MediaPipe yüz dönüşüm matrisinden yaw (derece)."""
    if M is None:
        return 0.0
    R = np.asarray(M)[:3, :3]
    return float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))


def quality(img: np.ndarray, lmk, expected: str, M=None):
    """Kullanıcıya teknik olmayan dilde uyarı listesi döndürür."""
    warnings = []
    info = {}
    if lmk is None:
        if expected in ("right90", "left90"):
            return [], info  # tam profilde yüz noktaları bulunamayabilir; profil yalnız silüetiyle kullanılır
        return ["Bu fotoğrafta yüz bulunamadı. Yüzünüz kadrajda ve iyi aydınlatılmış olmalı."], info
    H, W = img.shape[:2]
    x0, y0 = lmk[:, :2].min(0)
    x1, y1 = lmk[:, :2].max(0)
    info["face_frac"] = float(max((x1 - x0) / W, (y1 - y0) / H))
    if info["face_frac"] < 0.25:
        warnings.append("Yüz kadrajda çok küçük. Telefonu biraz yaklaştırın.")
    crop = img[max(int(y0), 0):int(y1), max(int(x0), 0):int(x1)]
    if crop.size:
        g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (256, max(1, round(256 * g.shape[0] / g.shape[1]))))
        info["sharpness"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
        info["brightness"] = float(g.mean())
        if info["sharpness"] < 25:
            warnings.append("Fotoğraf bulanık görünüyor. Telefonu sabit tutup tekrar çekin.")
        if info["brightness"] < 60:
            warnings.append("Fotoğraf karanlık. Daha aydınlık bir yerde çekin.")
        elif info["brightness"] > 225:
            warnings.append("Fotoğraf aşırı parlak. Doğrudan ışıktan uzaklaşın.")
    yaw = estimate_yaw(M)
    info["yaw"] = yaw
    if expected == "front" and abs(yaw) > 15:
        warnings.append("Ön fotoğrafta yüz tam karşıya bakmıyor. Kameraya düz bakın.")
    if expected in ("right45", "left45") and not (20 <= abs(yaw) <= 70):
        warnings.append("Çapraz fotoğrafta baş yaklaşık 45° dönük olmalı.")
    if expected in ("right90", "left90") and abs(yaw) < 55:
        warnings.append("Profil fotoğrafında baş yaklaşık 90° yana dönük olmalı.")
    return warnings, info


def analyze(data: bytes, expected: str):
    return analyze_image(load_image(data), expected)


def analyze_image(img: np.ndarray, expected: str):
    lmk, M = detect(img)
    warns, info = quality(img, lmk, expected, M)
    return img, lmk, warns, info
