"""Fotoğraf/video okuma, yüz noktaları, poz sınıflama ve kalite uyarıları.

Sahibi: feature/backend

View alanlarının anlamı (types.py yorumundaki "normalize" ifadesinin yerine geçer):
  * View.landmarks: 478x3 float32. x,y = PİKSEL koordinatı (x*W, y*H; W,H = load_image
    sonrası görüntü boyutu). z = MediaPipe göreli derinliği * W (x ile aynı ölçek;
    küçük z = kameraya yakın).
  * View.yaw / pitch: derece. yaw > 0 = kişi başını KENDİ sağına çevirmiş (CONTRACT).
    pitch > 0 = baş yukarı kalkık.

Uyarı eşikleri:
  * blurry: yüz kırpımı 256 px genişliğe ölçeklenip gri Laplacian varyansı < BLUR_THRESHOLD.
  * low_light: yüz kırpımının ortalama parlaklığı (0-255) < LOW_LIGHT_THRESHOLD.
"""
from __future__ import annotations

import io
import math
import os
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.types import Preprocessed, View, Warning_

Image.MAX_IMAGE_PIXELS = 60_000_000  # dekompresyon bombasına karşı

MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "face_landmarker.task"

BLUR_THRESHOLD = 30.0        # 256 px'e ölçeklenmiş yüz kırpımında Laplacian varyansı
LOW_LIGHT_THRESHOLD = 70.0   # ortalama parlaklık (0-255)
VIDEO_MAX_FRAMES = 60
VIDEO_MAX_SIDE = 960
VIDEO_PICK_MIN, VIDEO_PICK_MAX = 8, 15
VIDEO_MAX_WALK = 9000          # en fazla taranacak kare (~5 dk @30fps); uzun/bozuk videoya karşı
VIDEO_TIME_BUDGET_S = 8.0      # video analizi için sert süre sınırı

# Poz -> ideal yaw (derece)
_IDEAL = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}
_POSE_NAMES_TR = {"front": "ön", "right45": "sağ 45°", "left45": "sol 45°",
                  "right90": "sağ profil", "left90": "sol profil"}

_landmarker = None
_lock = threading.Lock()


def _get_landmarker():
    global _landmarker
    with _lock:
        if _landmarker is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Yüz modeli bulunamadı: {MODEL_PATH}. "
                    "Önce şunu çalıştırın: python scripts/download_models.py (backend/ klasöründen)")
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=2,
                output_facial_transformation_matrixes=True,
            )
            _landmarker = vision.FaceLandmarker.create_from_options(opts)
        return _landmarker


def warmup() -> None:
    """Modeli önceden yükler ve bir boş çıkarım yapar (sunucu açılışında çağırın)."""
    lm = _get_landmarker()
    _detect(lm, np.zeros((64, 64, 3), np.uint8))


def load_image(data: bytes) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1600, 1600))  # hız için; landmark ve doku için yeterli
    return np.asarray(img)


# ---------------------------------------------------------------- yüz analizi
def _detect(lm, rgb: np.ndarray) -> list[dict]:
    """Yüzleri döndürür: {"landmarks": 478x3 piksel, "matrix": 4x4|None, "area": float}."""
    import mediapipe as mp
    h, w = rgb.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    faces = []
    for i, pts in enumerate(res.face_landmarks):
        a = np.array([(p.x * w, p.y * h, p.z * w) for p in pts], dtype=np.float32)
        mats = res.facial_transformation_matrixes
        m = np.array(mats[i], dtype=np.float64).reshape(4, 4) if i < len(mats) else None
        area = float(np.ptp(a[:, 0]) * np.ptp(a[:, 1]))
        faces.append({"landmarks": a, "matrix": m, "area": area})
    faces.sort(key=lambda f: -f["area"])
    return faces


def _geometry_yaw(lm: np.ndarray) -> float:
    """Landmark geometrisinden yaw: yanak noktaları 234 (kişinin sağ yanağı, görüntünün solu)
    ve 454 (kişinin sol yanağı). Kişi sağa dönünce sol yanak kameraya yaklaşır (z küçülür)."""
    d = lm[454] - lm[234]
    return math.degrees(math.atan2(-d[2], d[0]))


def _matrix_angles(m: np.ndarray | None) -> tuple[float, float] | None:
    """Dönüşüm matrisinden (yaw, pitch). Eksen işaretleri _geometry_yaw ile
    deneysel olarak eşlendi (bkz. test notu): MediaPipe kanonik uzayında +x görüntü sağı,
    +y yukarı, +z kameraya doğru; R yüz->kamera dönüşüdür."""
    if m is None:
        return None
    R = m[:3, :3]
    sc = np.cbrt(abs(np.linalg.det(R)))
    if sc < 1e-6:
        return None
    R = R / sc
    # Kamera uzayında yüzün ileri ekseni R[:,2] = (fx, fy, fz); +x görüntü sağı, +z kameraya.
    fx, fy, fz = R[0, 2], R[1, 2], R[2, 2]
    # Kişi kendi sağına dönünce yüz ekseni görüntünün soluna (fx<0) bakar.
    yaw = math.degrees(math.atan2(-fx, fz))
    pitch = math.degrees(math.atan2(fy, math.hypot(fx, fz)))
    return yaw, pitch


def _angles(face: dict) -> tuple[float, float]:
    g = _geometry_yaw(face["landmarks"])
    ma = _matrix_angles(face["matrix"])
    if ma is None:
        lmk = face["landmarks"]
        pitch = math.degrees(math.atan2(-(lmk[1][2] - lmk[168][2]), 1e-6 + abs(lmk[1][1] - lmk[168][1])))
        return g, 0.0
    return ma


def _face_crop(rgb: np.ndarray, lmk: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, x1 = int(max(lmk[:, 0].min(), 0)), int(min(lmk[:, 0].max(), w))
    y0, y1 = int(max(lmk[:, 1].min(), 0)), int(min(lmk[:, 1].max(), h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return rgb
    return rgb[y0:y1, x0:x1]


def _sharpness(crop: np.ndarray) -> float:
    """Yüz kırpımı 256 px genişliğe getirilir (boyuttan bağımsız), gri Laplacian varyansı."""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = np.clip(g.astype(np.float32) * (110.0 / max(float(g.mean()), 1.0)), 0, 255).astype(np.uint8)  # pozlamadan bağımsız
    s = 256.0 / max(g.shape[1], 1)
    g = cv2.resize(g, (256, max(int(g.shape[0] * s), 8)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _classify(yaw: float) -> str | None:
    a = abs(yaw)
    side = "right" if yaw > 0 else "left"
    if a < 15:
        return "front"
    if 25 <= a <= 60:
        return f"{side}45"
    if a > 65:
        return f"{side}90"
    return None


# ---------------------------------------------------------------- fotoğraflar
def analyze(images: list[tuple[str, bytes]], video: tuple[str, bytes] | None = None) -> Preprocessed:
    lm = _get_landmarker()
    warnings: list[Warning_] = []
    cands: list[View] = []
    for name, data in images:
        try:
            arr = load_image(data)
        except Exception:
            warnings.append(Warning_("unreadable", "Bu dosya açılamadı; JPG ya da PNG yükleyin.", name))
            continue
        faces = _detect(lm, arr)
        if not faces:
            warnings.append(Warning_("no_face", "Bu fotoğrafta yüz bulunamadı.", name))
            continue
        if len(faces) > 1:
            warnings.append(Warning_("multiple_faces",
                                     "Fotoğrafta birden fazla yüz var; en büyük yüz kullanıldı.", name))
        f = faces[0]
        yaw, pitch = _angles(f)
        crop = _face_crop(arr, f["landmarks"])
        if _sharpness(crop) < BLUR_THRESHOLD:
            warnings.append(Warning_("blurry", "Fotoğraf bulanık görünüyor, daha net bir kare deneyin.", name))
        if float(crop.mean()) < LOW_LIGHT_THRESHOLD:
            warnings.append(Warning_("low_light", "Fotoğraf çok karanlık, daha aydınlık bir ortamda çekin.", name))
        cands.append(View(name=name, image=arr, landmarks=f["landmarks"], yaw=yaw, pitch=pitch,
                          pose=_classify(yaw)))

    # Aynı poz iddiası: ideale en yakın kalır (sıradan bağımsız; eşitlikte ada göre)
    views: list[View] = []
    by_pose: dict[str, list[View]] = {}
    for v in cands:
        if v.pose is None:
            warnings.append(Warning_("wrong_pose", "Baş açısı beklenen pozlara uymuyor; "
                                     "ön, 45° sağ ve 45° sol fotoğraflar gerekli.", v.name))
            views.append(v)
        else:
            by_pose.setdefault(v.pose, []).append(v)
    for pose, vs in by_pose.items():
        vs.sort(key=lambda v: (abs(v.yaw - _IDEAL[pose]), v.name))
        views.append(vs[0])
        for extra in vs[1:]:
            extra.pose = None
            views.append(extra)
            warnings.append(Warning_("wrong_pose",
                                     f"Bu fotoğraf başka bir fotoğrafla aynı açıda ({_POSE_NAMES_TR[pose]}); "
                                     "farklı bir açıdan çekin.", extra.name))
    order = {n: i for i, (n, _) in enumerate(images)}
    views.sort(key=lambda v: order.get(v.name, 0))

    for pose in ("front", "right45", "left45"):
        if not any(v.pose == pose for v in views):
            warnings.append(Warning_("missing_pose", f"Eksik fotoğraf: {_POSE_NAMES_TR[pose]} poz."))

    if video is not None:
        try:
            views.extend(_analyze_video(lm, video, warnings))
        except Exception as e:  # video bozuksa fotoğraflar yine de kullanılabilir
            warnings.append(Warning_("unreadable", f"Video işlenemedi ({type(e).__name__}).", video[0]))

    return Preprocessed(views=views, warnings=warnings)


# ---------------------------------------------------------------- video
def _analyze_video(lm, video: tuple[str, bytes], warnings: list[Warning_]) -> list[View]:
    vname, data = video
    ext = Path(vname).suffix.lower()
    suffix = ext if ext in {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"} else ".mp4"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0 or not cap.isOpened():
            cap.release()
            warnings.append(Warning_("unreadable", "Video açılamadı.", vname))
            return []
        targets = set(np.linspace(0, n - 1, min(VIDEO_MAX_FRAMES, n)).astype(int).tolist())
        # Bellek: en fazla VIDEO_MAX_FRAMES kare, her biri <= 960 px tutulur (~90 MB üst sınır).
        cands = []  # (yaw, pitch, sharp, idx, rgb, landmarks)
        i = 0
        last = min(max(targets), VIDEO_MAX_WALK)
        deadline = time.perf_counter() + VIDEO_TIME_BUDGET_S
        while i <= last and time.perf_counter() < deadline:
            if i in targets:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                s = VIDEO_MAX_SIDE / max(h, w)
                if s < 1:
                    rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                faces = _detect(lm, rgb)
                if faces:
                    fc = faces[0]
                    yaw, pitch = _angles(fc)
                    sharp = _sharpness(_face_crop(rgb, fc["landmarks"]))
                    cands.append((yaw, pitch, sharp, i, rgb, fc["landmarks"]))
            else:
                if not cap.grab():
                    break
            i += 1
        cap.release()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    if not cands:
        warnings.append(Warning_("no_face", "Videoda yüz bulunamadı.", vname))
        return []
    k = max(VIDEO_PICK_MIN, min(VIDEO_PICK_MAX, 12))
    k = min(k, len(cands))
    ys = np.array([c[0] for c in cands])
    lo, hi = float(ys.min()), float(ys.max())
    chosen: list[int] = []
    if hi - lo < 1e-3:
        chosen = sorted(range(len(cands)), key=lambda j: -cands[j][2])[:k]
    else:
        edges = np.linspace(lo, hi, k + 1)
        for b in range(k):
            idx = [j for j, c in enumerate(cands)
                   if edges[b] <= c[0] <= edges[b + 1] and j not in chosen]
            if idx:
                chosen.append(max(idx, key=lambda j: cands[j][2]))
        # boş kalan kutular varsa en keskin kalanlarla tamamla
        if len(chosen) < min(VIDEO_PICK_MIN, len(cands)):
            rest = sorted((j for j in range(len(cands)) if j not in chosen), key=lambda j: -cands[j][2])
            chosen += rest[:min(VIDEO_PICK_MIN, len(cands)) - len(chosen)]
    chosen.sort(key=lambda j: cands[j][0])
    out = []
    for n_, j in enumerate(chosen):
        yaw, pitch, _, _, rgb, lmk = cands[j]
        out.append(View(name=f"video#{n_:03d}", image=rgb, landmarks=lmk, yaw=yaw, pitch=pitch,
                        pose="video", from_video=True))
    return out
