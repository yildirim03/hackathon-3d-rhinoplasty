"""data_vs_mesh.py çalıştırmalarını yüzeyden yüzeye ölçer: detay bölgesinde gerçek yüzeyin oturtulmuş yüzeye
uzaklığı, detaysız çalıştırmaya göre ne kadar azaldı (yakalanan oran). Ağ kapasitesi aynı ölçüyle verilir.
Kullanım: python scripts/data_vs_mesh_eval.py runs/<kaynak> dvm_plain dvm_A dvm_B dvm_C"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import pipeline  # noqa: E402
from backend.config import V_NOSE_TIP  # noqa: E402
from backend.fit import get_flame  # noqa: E402
from backend.flame import load_masks  # noqa: E402
from scripts.mesh_capacity import fit_oracle, load_run, ring, subdivide, surf_dist  # noqa: E402


def rigid_align(src, dst, idx):
    """Ölçekli katı hizalama (Umeyama): tek kameralı kurulumda kafanın genel boyu belirsizdir."""
    a, b = src[idx], dst[idx]
    ca, cb = a.mean(0), b.mean(0)
    A, B = a - ca, b - cb
    U, S, Vt = np.linalg.svd(A.T @ B)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ D @ Vt).T
    s = (S * np.diag(D)).sum() / (A ** 2).sum()
    return s * (src - ca) @ R.T + cb

src, plain, *cases_ids = sys.argv[1:]
flame = get_flame(); masks = load_masks(); f = flame.faces.astype(np.int64)
v = load_run(Path(src)); nose = np.array(masks["nose"])
region = ring(f, nose, 2); reg_faces = np.nonzero(np.isin(f, region).all(1))[0]
other = np.setdiff1d(np.arange(len(f)), reg_faces)
vf, ff = subdivide(v, f[reg_faces], 2); vf, ff = np.asarray(vf), np.asarray(ff)
nf = trimesh.Trimesh(vf, np.concatenate([f[other], ff]), process=False).vertex_normals
tip = v[V_NOSE_TIP]
in_n = np.isin(f, nose); part = in_n.any(1) & ~in_n.all(1)
bnd = np.unique(f[part][np.isin(f[part], nose)]); root_y = v[nose][:, 1].max()
crease = bnd[(v[bnd, 1] < tip[1] + 0.35 * (root_y - tip[1])) & (np.abs(v[bnd, 0] - tip[0]) > 0.008)]
cp = []; tr = cKDTree(v[crease])
for p in v[crease]:
    for q in v[crease][tr.query(p, k=3)[1][1:]]:
        cp.append(p + np.linspace(0, 1, 12)[:, None] * (q - p))
d_crease = cKDTree(np.concatenate(cp)).query(vf)[0]; d_tip = np.linalg.norm(vf - tip, axis=1)
sig = lambda w: w / 1000 / 2.355
cases = [("kanat oluğu 5 mm genişlik, 2 mm derin (iç detay)", (-0.002 * np.exp(-0.5 * (d_crease / sig(5)) ** 2))[:, None] * nf),
         ("uç çıkıntısı 6 mm, 2 mm (iç + silüet)", (0.002 * np.exp(-0.5 * (d_tip / sig(6)) ** 2))[:, None] * nf),
         ("sarkık uç 3 mm aşağı (silüet)", (0.003 * np.exp(-0.5 * (d_tip / 0.006) ** 2))[:, None] * np.array([0, -1.0, 0]))]
anchor = np.setdiff1d(np.nonzero(np.linalg.norm(v - tip, axis=1) > 0.04)[0], np.r_[masks["neck"], masks["scalp"]])
FF = f[reg_faces]; allf = np.arange(len(FF))
e0 = np.sort(np.concatenate([FF[:, [0, 1]], FF[:, [1, 2]], FF[:, [2, 0]]]), 1)
u0, c0 = np.unique(e0, axis=0, return_counts=True)
free = np.setdiff1d(np.unique(FF), np.unique(u0[c0 == 1]))
base = rigid_align(load_run(pipeline.RUNS / plain), v, anchor)
print("detaysız akış hatası (ölçekli hizalama): yüz medyan %.2f mm, burun medyan %.2f mm" % (
    np.median(np.linalg.norm(base[anchor] - v[anchor], axis=1)) * 1000,
    np.median(np.linalg.norm(base[nose] - v[nose], axis=1)) * 1000))
used = np.unique(ff)
for (name, disp), rid in zip(cases, cases_ids):
    tgt = vf + disp
    mag = np.linalg.norm(disp, axis=1)
    sel = np.intersect1d(np.nonzero(mag > 0.5 * mag.max())[0], used)
    P = tgt[sel]
    fit_v = rigid_align(load_run(pipeline.RUNS / rid), v, anchor)
    d_plain = np.median(surf_dist(P, base, FF, allf)); d_fit = np.median(surf_dist(P, fit_v, FF, allf))
    orc = fit_oracle(v, FF, free, tgt[used], normal_only=True)
    d0 = np.median(surf_dist(P, v, FF, allf)); d_orc = np.median(surf_dist(P, orc, FF, allf))
    print(f"{name:48s} | ağ kapasitesi: {d0*1000:.2f} -> {d_orc*1000:.2f} mm (%{100*(1-d_orc/d0):.0f} yakalanır) | "
          f"akış: {d_plain*1000:.2f} -> {d_fit*1000:.2f} mm (%{100*(1-d_fit/d_plain):.0f} yakalandı)", flush=True)
