"""Kişiye özgü kafa geometrisi.

Sahibi: feature/reconstruction (RTX 4070 makinesi)
Katmanlar (her biri bayrakla kapatılabilir, v0 HER ZAMAN çalışmalı):
  v0: yalnız ön foto landmark'larıyla FLAME shape β
  v1: 3 görüntü + görüntü başına kamera pozu, ortak reprojeksiyon kaybı
  v2: burun vertex ofsetleri + Laplacian düzgünlük + profil silüeti
  v3: video kareleri ek görüntü olarak
Ölçek: iris çapı 11,7 mm. Çıktı metre, Y yukarı, +Z ön.

Şu an: FLAME gelene kadar prosedürel yer tutucu kafa döner (placeholder=True),
böylece frontend ve deformation şimdiden uçtan uca çalışabilir.
"""
from __future__ import annotations

import numpy as np

from app.types import FitResult, Preprocessed


def fit(pre: Preprocessed, pipeline: str = "v0") -> FitResult:
    # TODO(reconstruction): FLAME uydurma burada.
    return placeholder_head()


def placeholder_head(n_lat: int = 96, n_lon: int = 128) -> FitResult:
    """Elipsoid kafa + Gauss burun. Gerçek model değildir, sadece entegrasyon içindir."""
    lat = np.linspace(0, np.pi, n_lat + 1)            # 0 = tepe
    lon = np.linspace(-np.pi, np.pi, n_lon + 1)       # 0 = ön (+Z)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    rx, ry, rz = 0.075, 0.115, 0.095
    x = rx * np.sin(la) * np.sin(lo)
    y = ry * np.cos(la)
    z = rz * np.sin(la) * np.cos(lo)

    # burun: ön orta hatta, göz altından dudak üstüne uzanan çıkıntı
    yn = (y + 0.005) / 0.035
    nose = 0.022 * np.exp(-(x / 0.012) ** 2 - yn**2) * (z > 0)
    nose += 0.008 * np.exp(-(x / 0.018) ** 2 - ((y + 0.03) / 0.012) ** 2) * (z > 0)  # uç/kanat
    z = z + nose

    verts = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([(lo + np.pi) / (2 * np.pi), 1 - la / np.pi], -1).reshape(-1, 2).astype(np.float32)

    faces = []
    w = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
            faces += [[a, c, b], [b, c, d]]
    return FitResult(vertices=verts, faces=np.asarray(faces, np.int32), uv=uv, placeholder=True)
