"""Veri mi, ağ mı? Bilinen bir burun detayını (kanat oluğu / uç çıkıntısı / sarkık uç) sıklaştırılmış gerçek kafaya
ekler, 5 açıdan sentetik fotoğraf çizer ve TAM akışı (MediaPipe + SAM + Pixel3DMM + oturtma) çalıştırır.

Aynı kafa detaysız da çalıştırılır; iki sonuç arasındaki fark, akışın o detaydan ne kadarını fotoğraflardan
çıkarabildiğidir (akış yanıtı). Bunu ağ kapasitesiyle (FLAME köşelerinin hedefe doğrudan oturtulması, fotoğrafsız)
karşılaştırırız:
  akış yanıtı << ağ kapasitesi  -> sınır VERİ/OTURTMA tarafında (ağ taşıyabiliyor, akış bulamıyor)
  akış yanıtı ~ ağ kapasitesi << %100 -> sınır AĞ tarafında

Kullanım: python scripts/data_vs_mesh.py runs/<id>
"""
import io
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import pipeline  # noqa: E402
from backend.config import V_NOSE_TIP  # noqa: E402
from backend.fit import get_flame  # noqa: E402
from backend.flame import load_masks  # noqa: E402
from scripts.mesh_capacity import fit_oracle, load_run, ring, subdivide  # noqa: E402
from scripts.nose_bench import rigid_align  # noqa: E402
from scripts.synth_test import face_colors, render  # noqa: E402


def glb_verts(run_id):
    return load_run(pipeline.RUNS / run_id)


def main():
    src = Path(sys.argv[1])
    flame = get_flame()
    masks = load_masks()
    f = flame.faces.astype(np.int64)
    v = load_run(src)
    nose = np.array(masks["nose"])
    region = ring(f, nose, 2)
    reg_faces = np.nonzero(np.isin(f, region).all(1))[0]
    other = np.setdiff1d(np.arange(len(f)), reg_faces)
    vf, ff = subdivide(v, f[reg_faces], 2)
    vf, ff = np.asarray(vf), np.asarray(ff)
    faces_hi = np.concatenate([f[other], ff])  # tüm kafa, burun 16 kat sık
    nf = trimesh.Trimesh(vf, faces_hi, process=False).vertex_normals
    col = np.tile(np.array([214.0, 168.0, 146.0]), (len(vf), 1))
    col[:5023] = face_colors(v, masks)

    tip = v[V_NOSE_TIP]
    in_n = np.isin(f, nose)
    part = in_n.any(1) & ~in_n.all(1)
    bnd = np.unique(f[part][np.isin(f[part], nose)])
    root_y = v[nose][:, 1].max()
    crease = bnd[(v[bnd, 1] < tip[1] + 0.35 * (root_y - tip[1])) & (np.abs(v[bnd, 0] - tip[0]) > 0.008)]
    cp = []
    tr = cKDTree(v[crease])
    for p in v[crease]:
        for q in v[crease][tr.query(p, k=3)[1][1:]]:
            cp.append(p + np.linspace(0, 1, 12)[:, None] * (q - p))
    d_crease = cKDTree(np.concatenate(cp)).query(vf)[0]
    d_tip = np.linalg.norm(vf - tip, axis=1)
    sig = lambda w: w / 1000 / 2.355  # noqa: E731
    down = np.array([0.0, -1.0, 0.0])
    cases = {
        "kanat oluğu 5 mm, 2 mm derin (iç detay)": (-0.002 * np.exp(-0.5 * (d_crease / sig(5)) ** 2))[:, None] * nf,
        "uç çıkıntısı 6 mm, 2 mm (iç + silüet)": (0.002 * np.exp(-0.5 * (d_tip / sig(6)) ** 2))[:, None] * nf,
        "sarkık uç 3 mm aşağı (silüet)": (0.003 * np.exp(-0.5 * (d_tip / 0.006) ** 2))[:, None] * down,
    }
    yaws = {"front": 0, "right45": 40, "left45": -40, "right90": 90, "left90": -90}

    def run(verts, rid):
        files = {}
        for n, y in yaws.items():
            buf = io.BytesIO()
            Image.fromarray(render(verts, faces_hi, col, y)).save(buf, format="JPEG", quality=93)
            files[n] = buf.getvalue()
        m = pipeline.run(files, run_id=rid, log=lambda *a: None)
        used = [x["name"] for x in m["views"] if x.get("used", True)]
        return glb_verts(rid), used

    anchor = np.setdiff1d(np.nonzero(np.linalg.norm(v - tip, axis=1) > 0.04)[0], np.r_[masks["neck"], masks["scalp"]])
    if (pipeline.RUNS / "dvm_plain" / "model.glb").exists():
        base_fit, used = glb_verts("dvm_plain"), "önceki"
    else:
        base_fit, used = run(vf, "dvm_plain")
    base_fit = rigid_align(base_fit, v, anchor)
    print(f"detaysız: kullanılan görünümler {used}", flush=True)
    nv = trimesh.Trimesh(v, f, process=False).vertex_normals
    for name, disp in cases.items():
        rid = "dvm_" + str(abs(hash(name)) % 10**6)
        fit_v, used = run(vf + disp, rid)
        fit_v = rigid_align(fit_v, v, anchor)
        d_true = disp[:5023]  # FLAME köşelerindeki gerçek detay hareketi
        mag = np.linalg.norm(d_true, axis=1)
        sel = mag > 0.5 * mag.max()
        dirs = d_true[sel] / mag[sel, None]
        resp = ((fit_v[sel] - base_fit[sel]) * dirs).sum(1) / mag[sel]  # akış yanıtı (detay yönünde)
        # ağ kapasitesi: FLAME burun köşeleri sıklaştırılmış hedefe doğrudan (fotoğrafsız) oturtulur
        pts = (vf + disp)[np.unique(ff)]
        e0 = np.sort(np.concatenate([f[reg_faces][:, [0, 1]], f[reg_faces][:, [1, 2]], f[reg_faces][:, [2, 0]]]), 1)
        u0, c0 = np.unique(e0, axis=0, return_counts=True)
        free = np.setdiff1d(np.unique(f[reg_faces]), np.unique(u0[c0 == 1]))
        orc = fit_oracle(v, f[reg_faces], free, pts, normal_only=True)
        cap = ((orc[sel] - v[sel]) * dirs).sum(1) / mag[sel]
        # silüete etkisi: en büyük detay hareketinin yüzü
        print(f"{name:40s} | ağ kapasitesi %{100 * np.median(cap):.0f} | akış yanıtı %{100 * np.median(resp):.0f} "
              f"(çeyrekler %{100 * np.percentile(resp, 25):.0f}-%{100 * np.percentile(resp, 75):.0f}) | "
              f"görünümler {used}", flush=True)


if __name__ == "__main__":
    main()
