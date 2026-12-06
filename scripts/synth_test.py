"""Sentetik test: bilinen şekilli FLAME kafasını 3 açıdan render et, akışı çalıştır, hatayı ölç."""
import io
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.fit import Camera, get_flame  # noqa: E402
from backend.flame import load_masks, rodrigues, vertex_normals  # noqa: E402
from backend.raster import rasterize  # noqa: E402
from backend import pipeline  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "synth"
OUT.mkdir(parents=True, exist_ok=True)


def render(verts, faces, colors, yaw_deg, W=900, H=1200):
    f = 0.9 * max(W, H)
    Ry = rodrigues(torch.tensor([0.0, np.radians(yaw_deg), 0.0])).numpy().astype(np.float64)
    R = np.diag([1.0, -1.0, -1.0]) @ Ry
    t = np.array([0.0, 0.02, 0.55])
    cam = Camera(R, t, f, W / 2, H / 2, W, H)
    xy, z = cam.project(verts)
    fid, bary, _ = rasterize(xy, z, faces, H, W)
    n = vertex_normals(verts, faces)
    light = np.array([0.3, 0.4, 1.0]); light /= np.linalg.norm(light)
    shade = np.clip(n @ (Ry.T @ light), 0, 1) * 0.7 + 0.3
    vc = colors * shade[:, None]
    img = np.full((H, W, 3), 90.0)
    m = fid >= 0
    F = faces[fid[m]]
    img[m] = (vc[F] * bary[m][..., None]).sum(1)
    return np.clip(img, 0, 255).astype(np.uint8)


def face_colors(gt, masks):
    col = np.tile(np.array([214.0, 168.0, 146.0]), (len(gt), 1))
    col[masks["lips"]] = [170, 80, 80]
    for e in ("left_eyeball", "right_eyeball"):
        idx = masks[e]
        col[idx] = [240, 240, 240]
        zc = gt[idx, 2]
        col[idx[zc > zc.max() - 0.004]] = [40, 30, 25]
    # kaş: göz bölgesinin üst kısmı
    er = masks["eye_region"]
    top = er[gt[er, 1] > np.percentile(gt[er, 1], 80)]
    col[top] = [90, 60, 45]
    return col


def main():
    flame = get_flame()
    rng = np.random.default_rng(0)
    shape = torch.tensor(rng.normal(0, 1.0, 50), dtype=torch.float32, device=flame.device)
    with torch.no_grad():
        gt = flame(shape).cpu().numpy()
    faces = flame.faces
    masks = load_masks()
    col = face_colors(gt, masks)

    files = {}
    for name, yaw in (("front", 0), ("right45", 45), ("left45", -45)):
        img = render(gt, faces, col, yaw)
        Image.fromarray(img).save(OUT / f"{name}.jpg", quality=92)
        files[name] = (OUT / f"{name}.jpg").read_bytes()

    meta = pipeline.run(files, run_id="synth", progress=lambda s, f: print(f"  .. {s}"))
    print("görünümler:", meta["views"])
    print("uyarılar:", meta["warnings"])
    # Şekil hatası (hizalama sonrası; kanonik çerçeveler aynı)
    from trimesh import load
    import trimesh

    glb = trimesh.load(pipeline.RUNS / "synth" / "model.glb", force="mesh")
    vmap = np.array(meta["vmap"])
    rec = np.zeros_like(gt)
    rec[vmap] = glb.vertices[:len(vmap)]
    face = masks["face"]
    err = np.linalg.norm(rec[face] - gt[face], axis=1) * 1000
    nose = masks["nose"]
    errn = np.linalg.norm(rec[nose] - gt[nose], axis=1) * 1000
    base = np.linalg.norm(flame.v_template.cpu().numpy()[nose] - gt[nose], axis=1) * 1000
    print(f"yüz hata ort {err.mean():.2f} mm | burun hata ort {errn.mean():.2f} mm (şablon: {base.mean():.2f} mm)")


if __name__ == "__main__":
    main()
