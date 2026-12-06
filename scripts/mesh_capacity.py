"""Ağ kapasitesi deneyi: FLAME'in burun ağı (379 köşe, kenar ~3 mm) belli genişlikteki bir detayı (kanat oluğu,
keskin uç) fiziksel olarak taşıyabilir mi?

Fotoğraf kullanılmaz. Kişinin oturtulmuş modelinin burnu 16 kat sıklaştırılır, üzerine bilinen genişlik/derinlikte
detay oyulur (gerçek burun). Sonra FLAME burun köşeleri hiçbir düzgünleştirme olmadan doğrudan bu 3D hedefe
oturtulur (kahin oturtma = ağın tavanı). Aynısı bir kez alt bölünmüş (4 kat sık) FLAME burnu için de yapılır.

Ölçülen: detay bölgesinde hedef yüzeyle oturtulmuş yüzey arası uzaklık (mm) ve detay derinliğinin yakalanan oranı.
Kullanım: python scripts/mesh_capacity.py runs/<id>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import V_NOSE_TIP  # noqa: E402
from backend.fit import get_flame  # noqa: E402
from backend.flame import load_masks  # noqa: E402


def load_run(run):
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    g = trimesh.load(run / "model.glb", force="mesh")
    v = np.zeros((5023, 3))
    v[np.array(meta["vmap"])] = g.vertices[:len(meta["vmap"])]
    return v


def ring(faces, idx, n):
    s = set(idx.tolist())
    for _ in range(n):
        s |= set(faces[np.isin(faces, list(s)).any(1)].ravel().tolist())
    return np.array(sorted(s))


def subdivide(v, f, times):
    for _ in range(times):
        v, f = trimesh.remesh.subdivide(v, f)
    return v, f


def samples(v, f, n):
    """Her üçgende n*n düzenli barisentrik örnek."""
    a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    m = a + b <= 1
    bc = np.stack([1 - a[m] - b[m], a[m], b[m]], 1)
    return bc


def fit_oracle(v0, f, free, tgt_pts, iters=600, dev="cuda", normal_only=False):
    """free köşelerini düzgünleştirmesiz, hedef noktalara iki yönlü en yakın nokta uzaklığıyla oturt."""
    reg_f = f[np.isin(f, free).any(1)]
    bc = torch.tensor(samples(None, None, 7), dtype=torch.float32, device=dev)
    V = torch.tensor(v0, dtype=torch.float32, device=dev)
    fi = torch.tensor(free, device=dev)
    if normal_only:  # köşe yalnız kendi normali boyunca: yana kayıp oluğa toplanamaz
        nrm = torch.tensor(trimesh.Trimesh(v0, f, process=False).vertex_normals[free], dtype=torch.float32, device=dev)
        par = torch.zeros(len(free), 1, device=dev, requires_grad=True)
    else:
        par = torch.zeros(len(free), 3, device=dev, requires_grad=True)
    off_fn = (lambda: par * nrm) if normal_only else (lambda: par)
    F = torch.tensor(reg_f, device=dev)
    T = torch.tensor(tgt_pts, dtype=torch.float32, device=dev)
    tree_t = cKDTree(tgt_pts)
    opt = torch.optim.Adam([par], lr=2e-4)
    for it in range(iters):
        Vc = V.index_add(0, fi, off_fn())
        P = (Vc[F][:, None, :, :] * bc[None, :, :, None]).sum(2).reshape(-1, 3)
        if it % 20 == 0:
            Pn = P.detach().cpu().numpy()
            _, j1 = tree_t.query(Pn)
            _, j2 = cKDTree(Pn).query(tgt_pts)
            j1 = torch.tensor(j1, device=dev)
            j2 = torch.tensor(j2, device=dev)
        loss = ((P - T[j1]) ** 2).sum(1).mean() + ((P[j2] - T) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it == iters // 2:
            for g in opt.param_groups:
                g["lr"] = 5e-5
    return V.index_add(0, fi, off_fn()).detach().cpu().numpy()


def surf_dist(pts, v, f, faces_sel):
    """pts -> yüzey (faces_sel) uzaklığı, sık örnekleme ile (örnek aralığı < 0.15 mm)."""
    ff = f[faces_sel]
    e = np.linalg.norm(v[ff[:, 1]] - v[ff[:, 0]], axis=1).max()
    n = int(np.clip(np.ceil(e / 0.00015), 4, 60))
    bc = samples(None, None, n)
    S = (v[ff][:, None, :, :] * bc[None, :, :, None]).sum(2).reshape(-1, 3)
    return cKDTree(S).query(pts)[0]


def main():
    run = Path(sys.argv[1])
    flame = get_flame()
    masks = load_masks()
    f = flame.faces.astype(np.int64)
    v = load_run(run)
    nose = np.array(masks["nose"])
    free = ring(f, nose, 2)  # burun + 2 halka: oturtmada serbest köşeler
    reg_faces = np.nonzero(np.isin(f, free).all(1))[0]

    # sıklaştırılmış "gerçek" burun: bölge üçgenleri 2 kez alt bölünür (16 kat)
    vf, ff = subdivide(v, f[reg_faces], 2)
    vf, ff = np.asarray(vf), np.asarray(ff)
    nf = trimesh.Trimesh(vf, ff, process=False).vertex_normals

    # kanat oluğu eğrisi: burun maskesinin alt-yan sınırı (burun kanadının yanağa birleştiği yer)
    tip = v[V_NOSE_TIP]
    in_n = np.isin(f, nose)
    bnd = np.unique(f[in_n.any(1) & ~in_n.all(1)][np.isin(f[in_n.any(1) & ~in_n.all(1)], nose)])
    root_y = v[nose][:, 1].max()
    crease = bnd[(v[bnd, 1] < tip[1] + 0.35 * (root_y - tip[1])) & (np.abs(v[bnd, 0] - tip[0]) > 0.008)]
    crease_pts = v[crease]
    # eğriyi sıklaştır (komşu sınır köşeleri arası ara noktalar) -> çizgiye uzaklık için
    cp = []
    tr = cKDTree(crease_pts)
    for p in crease_pts:
        for q in crease_pts[tr.query(p, k=3)[1][1:]]:
            cp.append(p + np.linspace(0, 1, 12)[:, None] * (q - p))
    cp = np.concatenate(cp)
    d_crease = cKDTree(cp).query(vf)[0]
    d_tip = np.linalg.norm(vf - tip, axis=1)

    cases = []
    for w in (1.5, 3.0, 5.0, 8.0):
        s = w / 1000 / 2.355
        cases.append((f"kanat oluğu {w:g} mm genişlik, 1.5 mm derin", -0.0015 * np.exp(-0.5 * (d_crease / s) ** 2)))
    for w in (3.0, 6.0):
        s = w / 1000 / 2.355
        cases.append((f"keskin uç çıkıntısı {w:g} mm genişlik, 1.5 mm", 0.0015 * np.exp(-0.5 * (d_tip / s) ** 2)))

    # alt bölünmüş FLAME (öneri: burunda 4 kat sık ağ)
    vs, fs = subdivide(v, f[reg_faces], 1)
    vs, fs = np.asarray(vs), np.asarray(fs)
    free_s = np.arange(len(vs))[np.isin(np.arange(len(vs)), np.unique(fs))]
    # alt bölünmüş ağda dış kenardaki köşeleri sabit tut (bölge sınırı)
    edges = np.sort(np.concatenate([fs[:, [0, 1]], fs[:, [1, 2]], fs[:, [2, 0]]]), 1)
    u, c = np.unique(edges, axis=0, return_counts=True)
    border = np.unique(u[c == 1])
    free_s = np.setdiff1d(free_s, border)
    edges0 = np.sort(np.concatenate([f[reg_faces][:, [0, 1]], f[reg_faces][:, [1, 2]], f[reg_faces][:, [2, 0]]]), 1)
    u0, c0 = np.unique(edges0, axis=0, return_counts=True)
    free0 = np.setdiff1d(np.unique(f[reg_faces]), np.unique(u0[c0 == 1]))

    print(f"FLAME burun bölgesi: {len(free0)} serbest köşe, alt bölünmüş: {len(free_s)} serbest köşe, hedef: {len(vf)} köşe")
    rows = []
    for name, disp in cases:
        tgt = vf + disp[:, None] * nf
        depth = np.abs(disp).max()
        feat = np.abs(disp) > 0.5 * depth  # detayın kendisi (yarı derinlikten derin kısım)
        pts = tgt[np.isin(np.arange(len(vf)), np.unique(ff))]
        out = [name]
        for label, V0, FF, fr, no in (("FLAME (serbest)", v, f[reg_faces], free0, False),
                                      ("FLAME (yalnız dik)", v, f[reg_faces], free0, True),
                                      ("4x alt böl. (dik)", vs, fs, free_s, True)):
            fit_v = fit_oracle(V0, FF, fr, pts, normal_only=no)
            fsel = np.arange(len(FF))
            d_before = surf_dist(tgt[feat], V0, FF, fsel)
            d_after = surf_dist(tgt[feat], fit_v, FF, fsel)
            d_all = surf_dist(pts, fit_v, FF, fsel)
            captured = 1 - np.median(d_after) / max(np.median(d_before), 1e-9)
            out.append((label, np.median(d_before) * 1000, np.median(d_after) * 1000,
                        np.percentile(d_after, 95) * 1000, np.percentile(d_all, 95) * 1000, captured))
        rows.append(out)
        for r in out[1:]:
            print(f"{name:42s} | {r[0]:16s} | önce {r[1]:.2f} mm -> sonra {r[2]:.2f} mm (p95 {r[3]:.2f}), "
                  f"tüm burun p95 {r[4]:.2f} mm, yakalanan derinlik %{100 * r[5]:.0f}", flush=True)


if __name__ == "__main__":
    main()
