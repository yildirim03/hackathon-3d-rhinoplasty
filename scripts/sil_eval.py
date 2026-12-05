"""Çalıştırmaların burun silüet hatasını ölçer.
Kullanım: python scripts/sil_eval.py <foto_klasörü> <run_id> [<run_id> ...]

Referans sınır SAM ten-arka plan kenarıdır (yoksa MediaPipe). Her görünümde modelin dış
silüetinin burun ucu çevresindeki (yüz yüksekliğinin %15'i) piksellerinin referansa uzaklığı (px)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import sam  # noqa: E402
from backend.config import RUNS  # noqa: E402
from backend.fit import Camera, silhouette_targets  # noqa: E402
from backend.landmarks import analyze, segment  # noqa: E402
from backend.raster import rasterize  # noqa: E402

src, ids = Path(sys.argv[1]), sys.argv[2:]
refs = {}
for p in sorted(src.glob("*.jpg")):
    img, lmk, _, _ = analyze(p.read_bytes(), p.stem)
    seg = segment(img)
    fg = sam.head_foreground(img, lmk, seg, log=lambda *a: None)
    r = 0.15 * (lmk[:, 1].max() - lmk[:, 1].min())
    refs[p.stem] = dict(sam=cKDTree(silhouette_targets(seg, fg)), mp=cKDTree(silhouette_targets(seg)),
                        tip=lmk[4, :2], r=r)

for rid in ids:
    meta = json.loads((RUNS / rid / "meta.json").read_text(encoding="utf-8"))
    mesh = trimesh.load(RUNS / rid / "model.glb", force="mesh", process=False)
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces)
    row = []
    for name, c in meta["cameras"].items():
        if name not in refs:
            continue
        cam = Camera(np.array(c["R"]), np.array(c["t"]), c["f"], c["cx"], c["cy"], c["W"], c["H"])
        xy, z = cam.project(V)
        fid, _, _ = rasterize(xy, z, F, cam.H, cam.W)
        m = (fid >= 0).astype(np.uint8)
        ys, xs = np.nonzero((m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0))
        pts = np.stack([xs, ys], 1) + 0.5
        R = refs[name]
        pts = pts[np.linalg.norm(pts - R["tip"], axis=1) < R["r"]]
        if len(pts) < 10:
            row.append(f"{name}: -")
            continue
        ds, _ = R["sam"].query(pts)
        dm, _ = R["mp"].query(pts)
        row.append(f"{name}: sam {np.median(ds):.1f}/{ds.mean():.1f}  mp {np.median(dm):.1f}/{dm.mean():.1f}")
    print(rid, " | ".join(row))
