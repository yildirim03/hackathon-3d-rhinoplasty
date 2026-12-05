"""Burun ayırt etme testi: bilinen kısa/normal/uzun burunlarla sentetik kafalar üretir, oturtmanın her aşamasında
burun ölçülerini gerçekle karşılaştırır. Eğim ~1: sistem burnu fotoğraftan okuyor; ~0: herkese aynı burnu veriyor.

Kullanım: python scripts/nose_bench.py [--seeds 3] [--yaw 45] [--profile]"""
import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import fit  # noqa: E402
from backend.config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE  # noqa: E402
from backend.flame import load_masks  # noqa: E402
from backend.landmarks import analyze, segment  # noqa: E402
from scripts.synth_test import face_colors, render  # noqa: E402

# (ad, uç öne çıkıklığı mm, kök->uç uzama mm)
VARIANTS = [("kisa", -5.0, -3.0), ("normal", 0.0, 0.0), ("uzun", 5.0, 3.0), ("cok_uzun", 9.0, 5.0)]


def _ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def nose_weight(base, masks):
    """Burunda 1, 8 mm'de 0'a inen; dudak/göze dokunmayan ağırlık."""
    d = cKDTree(base[masks["nose"]]).query(base)[0]
    prot = cKDTree(base[np.r_[masks["lips"], masks["eye_region"]]]).query(base)[0]
    return _ramp(1 - d / .008) * _ramp(prot / .006)


def make_nose(base, masks, proj_mm, len_mm):
    w = nose_weight(base, masks)
    root, tip = base[V_NOSE_ROOT], base[V_NOSE_TIP]
    axis = tip - root
    along = np.clip(((base - root) @ axis) / (axis @ axis), 0, 1.3)
    out = base.copy()
    d_tip = np.linalg.norm(base - tip, axis=1)
    out[:, 2] += .001 * proj_mm * np.exp(-.5 * (d_tip / .013) ** 2) * w
    out += (.001 * len_mm * _ramp(along / 1.0) * w)[:, None] * (axis / np.linalg.norm(axis))
    return out


def rigid_align(src, dst, idx):
    """src'yi idx köşelerinde dst'ye katı hizala (Kabsch)."""
    a, b = src[idx], dst[idx]
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ D @ Vt).T
    return (src - ca) @ R.T + cb


def metrics(m, ref_frame, anchor_idx):
    m = rigid_align(m, ref_frame, anchor_idx)
    tip, root, sub = m[V_NOSE_TIP], m[V_NOSE_ROOT], m[V_SUBNASALE]
    return dict(L=1000 * np.linalg.norm(tip - root), tipz=1000 * tip[2], tipy=1000 * tip[1],
                P=1000 * (tip[2] - sub[2])), m


def run_case(flame, masks, mesh, colors, yaw, use_sil=True, profile=False):
    views, targets = [], []
    for name, y in (("front", 0), ("right45", yaw), ("left45", -yaw)):
        img = render(mesh, flame.faces, colors, y)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=92)
        im, lmk, _, info = analyze(buf.getvalue(), name)
        if lmk is None:
            raise RuntimeError(f"{name}: yüz bulunamadı")
        views.append(dict(W=im.shape[1], H=im.shape[0], name=name, lmk=lmk, info=info))
        targets.append(fit.silhouette_targets(segment(im)))
    profiles = []
    if profile:
        from backend.head_contour import rear_skin_outline
        img = render(mesh, flame.faces, colors, 90)
        seg = segment(img)
        profiles.append(dict(name="right90", W=img.shape[1], H=img.shape[0], targets=fit.silhouette_targets(seg),
                             rear_targets=rear_skin_outline(seg, seg > 0), pair="right45"))
    stages = {}
    final, _, _, acc = fit.fit(views, sil_targets=targets if use_sil else None, profiles=profiles,
                               log=lambda *a: None, stages=stages)
    if profile and not acc:
        print("  profil kabul edilmedi")
    stages["final"] = final
    return stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--yaw", type=float, default=45)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    flame = fit.get_flame()
    masks = load_masks()
    template = flame.v_template.cpu().numpy()
    w = nose_weight(template, masks)
    face = masks["face"]
    anchor = face[w[face] < 1e-3]  # burun dışı yüz: hizalama için
    rows = []
    t0 = time.time()
    for seed in range(args.seeds):
        shape = np.random.default_rng(seed).normal(0, 1, 50)
        with torch.no_grad():
            base = flame(torch.tensor(shape, device=flame.device, dtype=torch.float32)).cpu().numpy()
        colors = face_colors(base, masks)
        for name, pm, lm in VARIANTS:
            gt = make_nose(base, masks, pm, lm)
            mt, _ = metrics(gt, gt, anchor)
            st = run_case(flame, masks, gt, colors, args.yaw, profile=args.profile)
            for stage, m in st.items():
                me, al = metrics(m, gt, anchor)
                err = 1000 * np.linalg.norm(al[masks["nose"]] - gt[masks["nose"]], axis=1).mean()
                rows.append(dict(seed=seed, var=name, stage=stage, err=err,
                                 **{k: me[k] for k in me}, **{"gt_" + k: mt[k] for k in mt}))
            fin = [r for r in rows if r["seed"] == seed and r["var"] == name and r["stage"] == "final"][0]
            print(f"seed{seed} {name:9s} gerçek L {mt['L']:.1f} P {mt['P']:.1f} | sonuç L {fin['L']:.1f} "
                  f"P {fin['P']:.1f} | burun hata {fin['err']:.2f} mm  ({time.time() - t0:.0f} sn)", flush=True)
    print("\nAşama başına: eğim (tahmin/gerçek, varyantlar arası, seed içinde merkezlenmiş), ort. burun hatası")
    for stage in ("landmark", "silhouette", "contour", "final"):
        sr = [r for r in rows if r["stage"] == stage]
        if not sr:
            continue
        out = [stage.ljust(11)]
        for k in ("L", "P", "tipz"):
            x, y = [], []
            for seed in range(args.seeds):
                s = [r for r in sr if r["seed"] == seed]
                gx = np.array([r["gt_" + k] for r in s]); ey = np.array([r[k] for r in s])
                x += list(gx - gx.mean()); y += list(ey - ey.mean())
            x, y = np.array(x), np.array(y)
            out.append(f"{k} eğim {np.dot(x, y) / np.dot(x, x):.2f}")
        out.append(f"hata {np.mean([r['err'] for r in sr]):.2f} mm")
        print("  ".join(out))


if __name__ == "__main__":
    main()
