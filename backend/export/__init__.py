"""Dokulu GLB ve yardımcı JSON çıktıları.

Sahibi: feature/backend
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from app.types import FitResult


def to_glb(fit: FitResult, texture: np.ndarray, path: Path) -> Path:
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture),
        metallicFactor=0.0,
        roughnessFactor=0.8,
    )
    visual = trimesh.visual.TextureVisuals(uv=fit.uv, material=material)
    mesh = trimesh.Trimesh(vertices=fit.vertices, faces=fit.faces, visual=visual, process=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path, file_type="glb")
    return path


def write_json(obj: dict, path: Path) -> Path:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
