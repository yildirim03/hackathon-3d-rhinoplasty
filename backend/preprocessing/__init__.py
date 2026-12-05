"""Fotoğraf/video okuma, yüz noktaları, poz sınıflama ve kalite uyarıları.

Sahibi: feature/backend
TODO (sırasıyla):
  1. MediaPipe FaceLandmarker ile 478 nokta + yaw/pitch (facial_transformation_matrix)
  2. yaw'a göre poz: |yaw|<15 front, 30-60 left45/right45, >70 left90/right90
  3. Uyarılar: no_face, blurry (Laplacian varyansı), wrong_pose, missing_pose, low_light
  4. Video: yaw'a göre eşit aralıklı 8-15 net kare -> View(from_video=True)
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

from app.types import Preprocessed, View, Warning_

Image.MAX_IMAGE_PIXELS = 60_000_000  # dekompresyon bombasına karşı

# MediaPipe gelene kadar: dosyalar ön, sağ, sol sırasıyla geldi varsayılır.
_FALLBACK_ORDER = ["front", "right45", "left45", "right90", "left90"]


def load_image(data: bytes) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1600, 1600))  # hız için; landmark ve doku için yeterli
    return np.asarray(img)


def analyze(images: list[tuple[str, bytes]], video: tuple[str, bytes] | None = None) -> Preprocessed:
    views: list[View] = []
    warnings: list[Warning_] = []
    for i, (name, data) in enumerate(images):
        try:
            arr = load_image(data)
        except Exception:
            warnings.append(Warning_("unreadable", "Bu dosya açılamadı; JPG ya da PNG yükleyin.", name))
            continue
        pose = _FALLBACK_ORDER[i] if i < len(_FALLBACK_ORDER) else None
        views.append(View(name=name, image=arr, pose=pose))

    for pose in ("front", "right45", "left45"):
        if not any(v.pose == pose for v in views):
            warnings.append(Warning_("missing_pose", f"Eksik fotoğraf: {pose}"))

    if video is not None:
        warnings.append(Warning_("video_ignored", "Video henüz işlenmiyor (v3).", video[0]))

    return Preprocessed(views=views, warnings=warnings)
