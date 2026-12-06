"""Veri mi, ağ mı? Bilinen bir burun detayını (kanat oluğu / uç çıkıntısı / sarkık uç) sıklaştırılmış gerçek kafaya
ekler, 5 açıdan sentetik fotoğraf çizer ve TAM akışı (MediaPipe + SAM + Pixel3DMM + oturtma) çalıştırır.

Aynı kafa detaysız da çalıştırılır; iki sonuç arasındaki fark, akışın o detaydan ne kadarını fotoğraflardan
çıkarabildiğidir (akış yanıtı). Bunu ağ kapasitesiyle (FLAME köşelerinin hedefe doğrudan oturtulması, fotoğrafsız)
karşılaştırırız:
  akış yanıtı << ağ kapasitesi  -> sınır VERİ/OTURTMA tarafında (ağ taşıyabiliyor, akış bulamıyor)
  akış yanıtı ~ ağ kapasitesi << %100 -> sınır AĞ tarafında

Kullanım: python scripts/data_vs_mesh.py runs/<id> [--tag ad] [--texture] [--soft]
  --texture : kişinin gerçek cilt dokusu (runs/<id>/texture.jpg) sentetik kafaya giydirilir
  --soft    : gündelik ışık (geniş ortam + odaya sabit pencere ışığı + dolgu, gri duvar, hafif sensör gürültüsü)
Çalıştırma kimlikleri: dvm<tag>_plain, dvm<tag>_0.._2 -> scripts/data_vs_mesh_eval.py ile ölçülür.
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


def render_soft(verts, faces, colors, yaw_deg, W=900, H=1200, seed=0):
    """Gündelik ışık: ışık odaya sabit (kişi döndükçe yüzdeki gölge değişir), ortam ışığı geniş, duvar gri."""
    import torch

    from backend.fit import Camera, rodrigues
    from backend.raster import rasterize
    from scripts.synth_test import vertex_normals

    f = 0.9 * max(W, H)
    Ry = rodrigues(torch.tensor([0.0, np.radians(yaw_deg), 0.0])).numpy().astype(np.float64)
    R = np.diag([1.0, -1.0, -1.0]) @ Ry
    cam = Camera(R, np.array([0.0, 0.02, 0.55]), f, W / 2, H / 2, W, H)
    xy, z = cam.project(verts)
    fid, bary, _ = rasterize(xy, z, faces, H, W)
    n = vertex_normals(verts, faces)
    # kafa çerçevesinde ışık yönleri; kafa Ry ile döndüğünden odaya sabit ışık kafada Ry.T ile döner
    key = np.array([-0.45, 0.65, 0.6]); key /= np.linalg.norm(key)
    fill = np.array([0.7, 0.1, 0.7]); fill /= np.linalg.norm(fill)
    sky = 0.5 + 0.5 * n[:, 1]  # yarım küre ortam ışığı: yukarı bakan yüzey biraz daha aydınlık
    shade = 0.32 + 0.18 * sky + 0.42 * np.clip(n @ (Ry.T @ key), 0, 1) + 0.12 * np.clip(n @ (Ry.T @ fill), 0, 1)
    vc = colors * shade[:, None]
    img = np.empty((H, W, 3))
    img[:] = np.linspace(205, 180, H)[:, None, None] * np.array([1.0, 0.98, 0.94])
    m = fid >= 0
    F = faces[fid[m]]
    img[m] = (vc[F] * bary[m][..., None]).sum(1)
    img += np.random.default_rng(seed + int(yaw_deg) + 100).normal(0, 2.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def texture_colors(src, v, f, reg_faces):
    """Gerçek dokudan köşe renkleri; sıklaştırılmış burunda UV'ler de alt bölünür (doku ayrıntısı korunur)."""
    import json

    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    g = trimesh.load(src / "model.glb", force="mesh")
    uv_g = np.asarray(g.visual.uv)
    vm = np.array(meta["vmap"])
    uv = np.zeros((5023, 2))
    seen = np.zeros(5023, bool)
    for i in range(len(vm)):
        if not seen[vm[i]]:
            uv[vm[i]] = uv_g[i]
            seen[vm[i]] = True
    uv3, _ = subdivide(np.c_[uv, np.zeros(5023)], f[reg_faces], 2)
    uv_hi = np.asarray(uv3)[:, :2]
    tex = np.asarray(Image.open(src / "texture.jpg").convert("RGB"), dtype=np.float64)
    Ht, Wt = tex.shape[:2]
    x = np.clip(uv_hi[:, 0] * (Wt - 1), 0, Wt - 1).astype(int)
    y = np.clip((1 - uv_hi[:, 1]) * (Ht - 1), 0, Ht - 1).astype(int)
    return tex[y, x]


def main():
    src = Path(sys.argv[1])
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    use_tex, soft = "--texture" in sys.argv, "--soft" in sys.argv
    # --set AD=DEĞER : backend.fit sabitini bu deney için değiştir (ör. --set P3D_NORMAL_W=1.0)
    from backend import fit as _fit
    for i, a in enumerate(sys.argv):
        if a == "--set":
            k, val = sys.argv[i + 1].split("=")
            setattr(_fit, k, type(getattr(_fit, k))(val))
            print(f"{k} = {getattr(_fit, k)}", flush=True)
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
    if use_tex:
        col = texture_colors(src, v, f, reg_faces)
        # göz küreleri dokuda yoksa sentetik renkleri koru
        eyes = np.r_[masks["left_eyeball"], masks["right_eyeball"]]
        col[eyes] = face_colors(v, masks)[eyes]
    rnd = render_soft if soft else render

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
            Image.fromarray(rnd(verts, faces_hi, col, y)).save(buf, format="JPEG", quality=93)
            files[n] = buf.getvalue()
        m = pipeline.run(files, run_id=rid, log=lambda *a: None)
        used = [x["name"] for x in m["views"] if x.get("used", True)]
        return glb_verts(rid), used

    anchor = np.setdiff1d(np.nonzero(np.linalg.norm(v - tip, axis=1) > 0.04)[0], np.r_[masks["neck"], masks["scalp"]])
    if "--preview" in sys.argv:
        for n_, y_ in yaws.items():
            Image.fromarray(rnd(vf, faces_hi, col, y_)).save(f"dvm{tag}_{n_}.jpg", quality=93)
        return
    if (pipeline.RUNS / f"dvm{tag}_plain" / "model.glb").exists():
        base_fit, used = glb_verts(f"dvm{tag}_plain"), "önceki"
    else:
        base_fit, used = run(vf, f"dvm{tag}_plain")
    base_fit = rigid_align(base_fit, v, anchor)
    print(f"detaysız: kullanılan görünümler {used}", flush=True)
    nv = trimesh.Trimesh(v, f, process=False).vertex_normals
    for ci, (name, disp) in enumerate(cases.items()):
        rid = f"dvm{tag}_{ci}"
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
