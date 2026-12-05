"""Pipeline modülleri arasında taşınan veri tipleri. Bkz. shared/CONTRACT.md."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Warning_:
    code: str
    message: str
    file: str | None = None

    def as_dict(self) -> dict:
        return {"code": self.code, "file": self.file, "message": self.message}


@dataclass
class View:
    """Tek bir girdi görüntüsü (fotoğraf ya da video karesi)."""
    name: str                      # dosya adı ya da "video#012"
    image: np.ndarray              # H×W×3 uint8, RGB
    landmarks: np.ndarray | None = None   # 478×3, normalize (MediaPipe)
    yaw: float | None = None       # derece; + = kişi kendi sağına dönmüş
    pitch: float | None = None
    pose: str | None = None        # front / left45 / right45 / left90 / right90 / video
    from_video: bool = False


@dataclass
class Preprocessed:
    views: list[View]
    warnings: list[Warning_] = field(default_factory=list)

    def by_pose(self, pose: str) -> View | None:
        return next((v for v in self.views if v.pose == pose), None)


@dataclass
class FitResult:
    vertices: np.ndarray           # N×3 float32, metre, Y yukarı, +Z ön
    faces: np.ndarray              # F×3 int32
    uv: np.ndarray                 # N×2 float32, [0,1]
    cameras: dict = field(default_factory=dict)   # view.name -> {"K":3×3, "R":3×3, "t":3}
    landmarks3d: np.ndarray | None = None
    placeholder: bool = False      # True = gerçek uydurma yok, şablon döndü
