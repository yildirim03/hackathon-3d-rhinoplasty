"""Fotoğraf yükleme, MediaPipe yüz noktaları ve kalite kontrolü."""
import io
import threading

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import MP_MODEL, MP_SEG_MODEL

MAX_SIDE = 2048
# Profil / çapraz sınırı (MediaPipe yaw'ı, derece). MediaPipe tam profili olduğundan az ölçer: gerçek profiller
# 50–61° çıkıyor (ör. -50.1°), çaprazlar 30–40°. 55 sınırı gerçek profilleri çapraz sayıp reddediyordu.
PROFILE_MIN_YAW = 45
_landmarker = None
# FaceLandmarker iş parçacığı güvenli değil: /api/check ile arka plandaki pipeline.run aynı anda çağırabiliyor
_lm_lock = threading.Lock()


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
            output_face_blendshapes=True,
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


_tls = threading.local()  # son detect çağrısının ifade katsayıları (iş parçacığına özel)

# Nötr ifade denetimi (şartname: "nötr ifade"; sağlanmazsa kullanıcı uyarılmalı). MediaPipe ifade katsayıları;
# 37 nötr gerçek fotoğrafta en yüksekler: ağız açıklığı 0.02, kaş içi kalkık 0.21, ağız gerilmesi 0.28,
# göz açıklığı 0.07, ağız kenarı aşağı 0.04, gülümseme 0.61. Eşikler bunların belirgin üstünde.
EXPR_LIMITS = {"jawOpen": 0.15, "eyeWide": 0.35, "browInnerUp": 0.55, "mouthFrown": 0.30,
               "mouthStretch": 0.55, "mouthSmile": 0.85}
EXPR_WARNING = ("Yüz ifadesi nötr değil (ağız açık, kaşlar kalkık, ağlama ya da güçlü gülümseme gibi). Ağzınızı "
                "kapatıp rahat, nötr bir ifadeyle tekrar çekin; aksi halde yüz ve burun şekli bozulabilir.")


def last_blendshapes():
    return getattr(_tls, "blend", None)


def expression_scores(blend):
    """Sol/sağ çiftlerinin en büyüğüyle EXPR_LIMITS anahtarlarına indirgenmiş katsayılar."""
    if not blend:
        return {}
    out = {}
    for k in EXPR_LIMITS:
        out[k] = max((v for n, v in blend.items() if n == k or n in (k + "Left", k + "Right")), default=0.0)
    return out


def detect(img: np.ndarray):
    """(478,3) piksel koordinatlı yüz noktaları ve dönüşüm matrisi; yüz yoksa None."""
    import mediapipe as mp

    H, W = img.shape[:2]
    with _lm_lock:
        res = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    _tls.blend = ({c.category_name: float(c.score) for c in res.face_blendshapes[0]}
                  if getattr(res, "face_blendshapes", None) else None)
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


def quality(img: np.ndarray, lmk, expected: str, M=None, blend=None):
    """Kullanıcıya teknik olmayan dilde uyarı listesi döndürür. blend: detect'in ifade katsayıları
    (verilmezse aynı iş parçacığındaki son detect çağrısınınki)."""
    warnings = []
    info = {}
    if lmk is None:
        if expected in ("right90", "left90"):
            # tam profilde yüz noktaları bulunamayabilir; profil yalnız silüetiyle kullanılır
            _check_occlusion(img, None, expected, warnings, info)
            return warnings, info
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
    if expected in ("right90", "left90") and abs(yaw) < PROFILE_MIN_YAW:
        warnings.append("Profil fotoğrafında baş yaklaşık 90° yana dönük olmalı.")
    ex = expression_scores(blend if blend is not None else last_blendshapes())
    if ex and abs(yaw) < PROFILE_MIN_YAW:  # profilde ifade katsayıları güvenilmez
        info["expression"] = {k: round(v, 2) for k, v in ex.items()}
        over = [k for k, v in ex.items() if v > EXPR_LIMITS[k]]
        if over:
            info["expression_flags"] = over
            warnings.append(EXPR_WARNING)
    _check_occlusion(img, lmk, expected, warnings, info)
    return warnings, info


# Alt burun (uç, kanatlar, delikler, kolumella) ve dudak noktaları. Burun kökü/sırtı alınmaz: gözlük
# çerçevesi orada "diğer" sınıfına düşer ama burun şeklini bozmaz.
_OCC_IDS = [1, 2, 4, 5, 19, 94, 97, 98, 326, 327, 48, 278, 64, 294, 102, 331, 129, 358, 49, 279, 115, 344,
            220, 440, 45, 275,
            0, 13, 14, 17, 37, 267, 39, 269, 40, 270, 61, 291, 78, 308, 80, 310, 81, 311, 82, 312, 84, 314,
            87, 317, 88, 318, 91, 321, 95, 324, 146, 375, 178, 402, 181, 405, 185, 409, 191, 415]
_SEG_OTHER, _SEG_CLOTHES = 5, 4
# Ölçüm (6 kişi, 17 ön/çapraz fotoğraf): temiz fotoğraflarda en çok 0.09; ağzında kutu/elinde kutu
# olan çapraz/ön fotoğraflarda 0.50–0.94.
OCCLUSION_BLOCK = 0.30
# Profilde yüz noktası yok: yüz teni kutusu içinde "diğer" (kutu, telefon) pikseli / yüz teni pikseli.
# Temiz gerçek profiller <= 0.005; elinde kutuyla içen profil 0.058.
PROFILE_OTHER_BLOCK = 0.03
OCCLUDED_MSG = ("Burun veya ağız önünde el ya da bir cisim var (ör. içecek kutusu). Burun şekli ve dokusu "
                "doğru çıkmaz; yüzünüz açıkta olacak şekilde tekrar çekin.")


def _check_occlusion(img, lmk, expected, warnings, info):
    """Burun/ağız önündeki el, kutu vb. engeli; info['blocked']=True ise fotoğraf kullanılmamalı."""
    try:
        seg = segment(img)
    except Exception:  # noqa: BLE001 - segmentasyon yoksa kontrol atlanır, model yine üretilir
        return
    H, W = seg.shape
    if lmk is not None:
        xy = np.clip(np.rint(lmk[_OCC_IDS, :2]).astype(int), 0, [W - 1, H - 1])
        c = seg[xy[:, 1], xy[:, 0]]
        frac = float(np.isin(c, (SEG_BODY, _SEG_CLOTHES, _SEG_OTHER)).mean())
        info["occlusion"] = round(frac, 3)
        blocked = frac >= OCCLUSION_BLOCK
    elif expected in ("right90", "left90"):
        ys, xs = np.nonzero(seg == SEG_FACE)
        if len(xs) < 500:
            return
        x0, x1 = np.percentile(xs, [1, 99])
        y0, y1 = np.percentile(ys, [1, 99])
        w, h = x1 - x0, y1 - y0
        box = seg[int(max(y0, 0)):int(y1 + 0.1 * h), int(max(x0 - 0.15 * w, 0)):int(x1 + 0.15 * w)]
        frac = float((box == _SEG_OTHER).sum() / max((box == SEG_FACE).sum(), 1))
        info["occlusion"] = round(frac, 3)
        blocked = frac >= PROFILE_OTHER_BLOCK
    else:
        return
    if blocked:
        info["blocked"] = True
        warnings.insert(0, OCCLUDED_MSG)


def analyze(data: bytes, expected: str):
    return analyze_image(load_image(data), expected)


def analyze_image(img: np.ndarray, expected: str):
    lmk, M = detect(img)
    warns, info = quality(img, lmk, expected, M)
    return img, lmk, warns, info
