"""İki sentetik burunda aynı üç görünümle sırt yüksekliğini karşılaştırır."""
import io
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import fit
from backend.config import V_NOSE_ROOT, V_NOSE_TIP
from backend.flame import load_masks
from backend.landmarks import analyze, segment
from scripts.synth_test import face_colors, render


def ridge(mesh, nose):
    points = mesh[nose] * 1000
    root, tip = mesh[[V_NOSE_ROOT, V_NOSE_TIP]] * 1000
    axis = tip - root
    u = (points - root) @ axis / (axis @ axis)
    normal = np.array([0., -axis[2], axis[1]])
    normal *= np.sign(normal[2]) / np.linalg.norm(normal)
    height = (points - root) @ normal
    width = np.abs(points[:, 0] - (root[0] + u * axis[0]))
    return u, height, width, normal


def smooth_ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def measure(label, mesh, faces, colors, nose):
    u, height, width, _ = ridge(mesh, nose)
    region = (width < 4) & (u > .20) & (u < .75)
    print(f"\n{label}: {region.sum()} nokta, hedef tepe {height[region].max():.3f} mm")
    views, targets = [], []
    for name, yaw in (("front", 0), ("right45", 45), ("left45", -45)):
        image = render(mesh, faces, colors, yaw)
        jpeg = io.BytesIO()
        Image.fromarray(image).save(jpeg, format="JPEG", quality=92)
        im, landmarks, _, _ = analyze(jpeg.getvalue(), name)
        if landmarks is None:
            raise RuntimeError(f"{label}/{name}: yüz noktaları bulunamadı")
        views.append(dict(W=im.shape[1], H=im.shape[0], name=name, lmk=landmarks))
        targets.append(fit.silhouette_targets(segment(im)))

    for mode in ("ilk oturtma", "silüet", "tam akış"):
        context = patch.object(fit, "_nose_overhang_corr", return_value=None) if mode == "silüet" else nullcontext()
        with context:
            fitted, *_ = fit.fit(views, sil_targets=None if mode == "ilk oturtma" else targets)
        _, estimate, _, _ = ridge(fitted, nose)
        error = np.linalg.norm(fitted[nose] - mesh[nose], axis=1).mean() * 1000
        print(f"{label}/{mode}: tepe {estimate[region].max():.3f} mm, burun 3B hata {error:.3f} mm")


def main():
    flame = fit.get_flame()
    shape = np.random.default_rng(0).normal(0, 1, 50)
    with torch.no_grad():
        target = flame(torch.tensor(shape, device=flame.device, dtype=torch.float32)).cpu().numpy()
    masks = load_masks()
    nose = masks["nose"]
    colors = face_colors(target, masks)
    u, height, width, normal = ridge(target, nose)
    weight = smooth_ramp((u - .06) / .12) * smooth_ramp((.94 - u) / .16) * smooth_ramp((12 - width) / 7)
    flat = target.copy()
    flat[nose] -= (np.maximum(height, 0) * weight / 1000)[:, None] * normal
    for label, mesh in (("Düzleştirilmiş", flat), ("Özgün", target)):
        measure(label, mesh, flame.faces, colors, nose)


if __name__ == "__main__":
    main()
