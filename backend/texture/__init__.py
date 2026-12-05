"""Kişinin fotoğraflarından UV dokusu.

Sahibi: feature/backend
TODO:
  1. Her görüntü için: vertex'leri kamera ile izdüşür, UV'de rasterize et (texel -> piksel)
  2. Ağırlık = max(0, cos(normal, bakış)) ** k × görünürlük (z-buffer)
  3. Renk/pozlama eşitleme, dikişsiz harmanlama (çok bantlı ya da Poisson)
  4. Görünmeyen yerler: ten medyanı; kafa üstü/arkası: saç rengi medyanı
  5. FLAME albedo (NC lisans) KULLANILMAZ; doku yalnız kişinin fotoğraflarından gelir.

Şu an: ön fotoğrafın orta bölgesinin ortalama rengiyle düz doku (yer tutucu).
"""
from __future__ import annotations

import numpy as np

from app.types import FitResult, Preprocessed


def bake(pre: Preprocessed, fit: FitResult, size: int = 1024) -> np.ndarray:
    front = pre.by_pose("front") or (pre.views[0] if pre.views else None)
    color = np.array([205, 170, 150], np.uint8)
    if front is not None:
        h, w, _ = front.image.shape
        crop = front.image[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
        color = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    return np.broadcast_to(color, (size, size, 3)).copy()
