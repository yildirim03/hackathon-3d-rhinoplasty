"""Pixel3DMM burun iç detayını görüyor mu? Aynı kafanın oluklu/oluksuz dokulu gündelik ışıklı çizimlerinde
Pixel3DMM normal tahmininin değişimini gerçek normal değişimiyle karşılaştırır (oluk bölgesi pikselleri).
Kullanım: python scripts/p3dmm_sees_detail.py runs/<id>"""
import io
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import p3dmm  # noqa: E402
from backend.config import V_NOSE_TIP  # noqa: E402
from backend.fit import Camera, get_flame, rodrigues  # noqa: E402
from backend.flame import load_masks  # noqa: E402
from backend.landmarks import analyze  # noqa: E402
from backend.raster import rasterize  # noqa: E402
from scripts.data_vs_mesh import render_soft, texture_colors  # noqa: E402
from scripts.mesh_capacity import load_run, ring, subdivide  # noqa: E402
from scripts.synth_test import face_colors  # noqa: E402

src = Path(sys.argv[1]); masks = load_masks(); f = get_flame().faces.astype(np.int64); v = load_run(src)
nose = np.array(masks["nose"]); region = ring(f, nose, 2); rf = np.nonzero(np.isin(f, region).all(1))[0]
other = np.setdiff1d(np.arange(len(f)), rf)
vf, ff = subdivide(v, f[rf], 2); vf, ff = np.asarray(vf), np.asarray(ff); F = np.concatenate([f[other], ff])
nf = trimesh.Trimesh(vf, F, process=False).vertex_normals
col = texture_colors(src, v, f, rf); eyes = np.r_[masks["left_eyeball"], masks["right_eyeball"]]
col[eyes] = face_colors(v, masks)[eyes]
tip = v[V_NOSE_TIP]; in_n = np.isin(f, nose); part = in_n.any(1) & ~in_n.all(1)
bnd = np.unique(f[part][np.isin(f[part], nose)]); root_y = v[nose][:, 1].max()
crease = bnd[(v[bnd, 1] < tip[1] + 0.35 * (root_y - tip[1])) & (np.abs(v[bnd, 0] - tip[0]) > 0.008)]
cp = []; tr = cKDTree(v[crease])
for p in v[crease]:
    for q in v[crease][tr.query(p, k=3)[1][1:]]:
        cp.append(p + np.linspace(0, 1, 12)[:, None] * (q - p))
d = cKDTree(np.concatenate(cp)).query(vf)[0]
for depth in (0.002, 0.004):
    g = vf + (-depth * np.exp(-0.5 * (d / (0.005 / 2.355)) ** 2))[:, None] * nf
    for yaw in (0, 40):
        W, H = 900, 1200
        Ry = rodrigues(torch.tensor([0.0, np.radians(yaw), 0.0])).numpy().astype(np.float64)
        cam = Camera(np.diag([1.0, -1, -1]) @ Ry, np.array([0.0, 0.02, 0.55]), 0.9 * 1200, W / 2, H / 2, W, H)
        res = {}
        for name, V in (("plain", vf), ("groove", g)):
            img = render_soft(V, F, col, yaw)
            buf = io.BytesIO(); Image.fromarray(img).save(buf, format="JPEG", quality=93)
            im, lmk, _, _ = analyze(buf.getvalue(), "front")
            if name == "plain":
                lmk0 = lmk
            pr = p3dmm.predict(im, lmk0, ("normals",))
            xy, z = cam.project(V); fid, bary, _ = rasterize(xy, z, F, H, W)
            vn = trimesh.Trimesh(V, F, process=False).vertex_normals
            gt = np.zeros((H, W, 3)); m = fid >= 0
            gt[m] = (vn[F[fid[m]]] * bary[m][..., None]).sum(1)
            gt_c = p3dmm._crop(gt.astype(np.float32), pr["box"])
            fid_c = p3dmm._crop((fid >= 0).astype(np.float32), pr["box"])
            # oluk bölgesi: oluk ağırlığı piksel maskesi
            wv = np.exp(-0.5 * (d / (0.005 / 2.355)) ** 2)
            wimg = np.zeros((H, W)); wimg[m] = (wv[F[fid[m]]] * bary[m]).sum(1)
            res[name] = (pr["normals"], gt_c, p3dmm._crop(wimg.astype(np.float32), pr["box"]))
        ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9), -1, 1)))
        sel = res["groove"][2] > 0.5
        true_chg = ang(res["plain"][1], res["groove"][1])[sel]
        pred_chg = ang(res["plain"][0], res["groove"][0])[sel]
        err_plain = ang(res["plain"][0], res["plain"][1])[sel]
        print(f"oluk {depth*1000:.0f} mm derin, yaw {yaw:2d}: {sel.sum():5d} px | gerçek normal değişimi medyan "
              f"{np.median(true_chg):5.1f}° | Pixel3DMM tahmin değişimi {np.median(pred_chg):5.1f}° | "
              f"Pixel3DMM'in oluksuz yüzdeki kendi hatası {np.median(err_plain):5.1f}°", flush=True)
