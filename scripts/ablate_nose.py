"""Burun kişiselleşmesi ablasyonu: hangi girdi/ayar burnu ortalamaya çekiyor?

Sentetik FLAME kafaları (yer gerçeği biliniyor) için her deneyde tek bir parçayı yer gerçeğiyle
değiştirir ya da bir ayarı değiştirir:
  lmk : "mp" (MediaPipe) | "gt" (yer gerçeği 3B noktaların izdüşümü)
  sil : "none" | "seg" (MediaPipe segmentasyonu) | "gt" (yer gerçeği model silüeti)
  nose_w, lap, n_expr, focal, profile ...

Ölçütler (burun maskesi):
  hata    : kanonik çerçevede ortalama 3B hata (mm)
  hataH   : burun dışı yüze rijit hizalama sonrası burun hatası (mm) -> saf şekil hatası
  tepe    : sırt tepesi (mm), hedef düzde 0, özgünde ~1.5
  aktarım : (fit_özgün - fit_düz) · (gt_özgün - gt_düz) / |gt_özgün - gt_düz|²
            1 = iki burun arasındaki fark modele tam geçti, 0 = model farkı hiç görmüyor

Kullanım: python scripts/ablate_nose.py [deney_adı ...]   (boşsa hepsi)
"""
import io
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import depth_cue, fit  # noqa: E402
from backend.fit import Camera  # noqa: E402
from backend.flame import load_masks, rodrigues, vertex_normals  # noqa: E402
from backend.landmarks import analyze, segment  # noqa: E402
from backend.raster import model_silhouette, rasterize  # noqa: E402
from scripts.eval_nose_ridge import ridge, smooth_ramp  # noqa: E402
from scripts.synth_test import face_colors  # noqa: E402

W_IMG, H_IMG = 900, 1200

BASE = dict(lmk="mp", sil="seg", nose_w=3.0, nose_sil_w=2.0, bridge_sil_w=0.4, lap=1.0, n_expr=30,
            render_f=0.9, fit_f=0.9, profile=False, overhang=True, prof_accept=0.06, prof_w=0.9)
EXPERIMENTS = {
    "0_mevcut":            {},
    "1_lmk_gt":            dict(lmk="gt"),
    "2_sil_gt":            dict(sil="gt"),
    "3_lmk_gt_sil_gt":     dict(lmk="gt", sil="gt"),
    "4_sil_yok":           dict(sil="none"),
    "5_burun_lmk_w1":      dict(nose_w=1.0, nose_sil_w=1.0),
    "6_burun_lmk_w0":      dict(nose_w=0.0, nose_sil_w=0.0, bridge_sil_w=0.0),
    "7_lap_x0.1":          dict(lap=0.1),
    "8_lap_x0.01":         dict(lap=0.01),
    "9_expr_0":            dict(n_expr=0),
    "10_overhang_kapali":  dict(overhang=False),
    "11_profil_gt":        dict(profile=True),
    "12_focal_yanlis":     dict(render_f=0.7, fit_f=0.9),
    "13_focal_dogru":      dict(render_f=0.7, fit_f=0.7),
    "14_w0_lap0.1":        dict(nose_w=0.0, nose_sil_w=0.0, bridge_sil_w=0.0, lap=0.1),
    "15_w0_lap0.1_profil": dict(nose_w=0.0, nose_sil_w=0.0, bridge_sil_w=0.0, lap=0.1, profile=True),
    # profil kabul eşiği gevşek (profil sessizce atılmasın)
    "16_profil_kabul":     dict(profile=True, prof_accept=0.15),
    "17_profil_kabul_w3":  dict(profile=True, prof_accept=0.15, prof_w=3.0),
    "18_profil_w3_lap0.1": dict(profile=True, prof_accept=0.15, prof_w=3.0, lap=0.1),
    "19_profil_w3_lap0.1_w0": dict(profile=True, prof_accept=0.15, prof_w=3.0, lap=0.1,
                                   nose_w=0.0, nose_sil_w=0.0, bridge_sil_w=0.0),
    "20_profil_w3_lap0.3_w1": dict(profile=True, prof_accept=0.15, prof_w=3.0, lap=0.3,
                                   nose_w=1.0, nose_sil_w=1.0, bridge_sil_w=0.4),
    "21_lmkgt_profil_w3_lap0.1": dict(lmk="gt", profile=True, prof_accept=0.15, prof_w=3.0, lap=0.1),
    # Önce / Sonra tam 5 varyant karşılaştırması
    "baseline_3foto": dict(depth=False, profile=False),
    "new_3foto":      dict(depth=True,  profile=False),
    "baseline_5foto": dict(depth=False, profile=True, prof_accept=0.06, prof_w=0.9, lap_prof=1.0),
    "new_5foto":      dict(depth=True,  profile=True, prof_accept=0.14, prof_w=3.0, lap_prof=0.1),
}


def make_cam(yaw_deg, f_factor):
    f = f_factor * max(W_IMG, H_IMG)
    Ry = rodrigues(torch.tensor([0.0, np.radians(yaw_deg), 0.0])).numpy().astype(np.float64)
    R = np.diag([1.0, -1.0, -1.0]) @ Ry
    # odak değişince yüzün kadrajdaki boyutu sabit kalsın (gerçekte kişi telefonu yaklaştırır)
    t = np.array([0.0, 0.02, 0.55 * f_factor / 0.9])
    return Camera(R, t, f, W_IMG / 2, H_IMG / 2, W_IMG, H_IMG), Ry


def render(verts, faces, colors, yaw_deg, f_factor):
    cam, Ry = make_cam(yaw_deg, f_factor)
    xy, z = cam.project(verts)
    fid, bary, _ = rasterize(xy, z, faces, H_IMG, W_IMG)
    n = vertex_normals(verts, faces)
    light = np.array([0.3, 0.4, 1.0])
    light /= np.linalg.norm(light)
    shade = np.clip(n @ (Ry.T @ light), 0, 1) * 0.7 + 0.3
    vc = colors * shade[:, None]
    img = np.full((H_IMG, W_IMG, 3), 90.0)
    m = fid >= 0
    img[m] = (vc[faces[fid[m]]] * bary[m][..., None]).sum(1)
    return np.clip(img, 0, 255).astype(np.uint8), cam


def gt_silhouette(verts, faces, cam, S):
    f, b, _ = model_silhouette(verts, faces, cam, S["allowed_f"], S["nose_f"], raster_side=1200)
    px, _ = cam.project((verts[faces[f]] * b[..., None]).sum(1))
    return px


def rigid_align(src, dst):
    """src'yi dst'ye rijit (dönme+öteleme) hizalayan dönüşüm."""
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - ms).T @ (dst - md))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return lambda X: (X - ms) @ R + md


class Subject:
    def __init__(self, seed, flame, masks, S):
        shape = np.random.default_rng(seed).normal(0, 1, 50)
        with torch.no_grad():
            target = flame(torch.tensor(shape, device=flame.device, dtype=torch.float32)).cpu().numpy()
        nose = masks["nose"]
        self.nose = nose
        self.colors = face_colors(target, masks)
        u, height, width, normal = ridge(target, nose)
        w = smooth_ramp((u - .06) / .12) * smooth_ramp((.94 - u) / .16) * smooth_ramp((12 - width) / 7)
        flat = target.copy()
        flat[nose] -= (np.maximum(height, 0) * w / 1000)[:, None] * normal
        # belirgin kemer: özgün sırtı 2 kat abart
        hump = target.copy()
        hump[nose] += (np.maximum(height, 0) * w / 1000)[:, None] * normal
        # kalkık + çukur sırt (oyuk sırt + 3 mm yukarı/öne uç)
        scoop = target.copy()
        w_tip = smooth_ramp((u - 0.60) / 0.30) * smooth_ramp((12 - width) / 7)
        tip_dir = (normal * 0.7 + np.array([0.0, 0.7, 0.0]))
        tip_dir /= np.linalg.norm(tip_dir)
        scoop[nose] -= (2.0 * w / 1000)[:, None] * normal
        scoop[nose] += (3.0 * w_tip / 1000)[:, None] * tip_dir
        # geniş burun kanatları (±3.5 mm yanlara)
        wide = target.copy()
        w_alar = smooth_ramp((u - 0.55) / 0.35) * smooth_ramp((np.abs((target[nose, 0] - target[nose, 0].mean()) * 1000) - 4.0) / 6.0)
        wide[nose, 0] += np.sign(target[nose, 0]) * (3.5 * w_alar / 1000)
        self.meshes = dict(duz=flat, ozgun=target, kemerli=hump, kalkik=scoop, genis=wide)
        self.region = (width < 4) & (u > .20) & (u < .75)
        self.cache = {}

    def inputs(self, variant, render_f, flame, S):
        key = (variant, render_f)
        if key in self.cache:
            return self.cache[key]
        mesh = self.meshes[variant]
        faces = flame.faces
        L_gt = flame.landmarks(torch.tensor(mesh, dtype=torch.float32, device=flame.device)).cpu().numpy()
        views, segs, gts, dmaps, lmk_err = [], [], [], [], []
        for name, yaw in (("front", 0), ("right45", 45), ("left45", -45)):
            image, cam = render(mesh, faces, self.colors, yaw, render_f)
            jpeg = io.BytesIO()
            Image.fromarray(image).save(jpeg, format="JPEG", quality=92)
            im, lmk, _, _ = analyze(jpeg.getvalue(), name)
            if lmk is None:
                raise RuntimeError(f"{variant}/{name}: yüz noktası yok")
            gt2d, z = cam.project(L_gt)
            mp2d = lmk[flame.mp_indices, :2]
            px_per_mm = cam.f / z * 1e-3
            err_mm = np.linalg.norm(mp2d - gt2d, axis=1) / px_per_mm
            is_nose = np.isin(flame.mp_indices, list(fit.MP_NOSE))
            lmk_err.append((name, float(err_mm[is_nose].mean()), float(err_mm[~is_nose].mean())))
            views.append(dict(W=im.shape[1], H=im.shape[0], name=name, lmk=lmk, gt2d=gt2d))
            segs.append(fit.silhouette_targets(segment(im)))
            gts.append(gt_silhouette(mesh, faces, cam, S))
            dmaps.append(depth_cue.face_depth_map(im, lmk, log=lambda *_: None))
        profiles = []
        for name, yaw, pair in (("right90", 90, "right45"), ("left90", -90, "left45")):
            _, cam = render(mesh, faces, self.colors, yaw, render_f)
            profiles.append(dict(name=name, W=W_IMG, H=H_IMG, targets=gt_silhouette(mesh, faces, cam, S), pair=pair))
        self.cache[key] = (views, segs, gts, profiles, dmaps, lmk_err)
        return self.cache[key]


def run_fit(cfg, views, segs, gts, profiles, dmaps, flame):
    vs = []
    for v in views:
        lmk = v["lmk"].copy()
        if cfg["lmk"] == "gt":
            lmk[flame.mp_indices, :2] = v["gt2d"]
        vs.append(dict(W=v["W"], H=v["H"], name=v["name"], lmk=lmk))
    sil = None if cfg["sil"] == "none" else (gts if cfg["sil"] == "gt" else segs)

    def lw(i):
        if i in fit.MP_NOSE:
            return cfg["nose_w"]
        return 2.0 if i in fit.MP_INNER_LIP else 1.0

    def lw_sil(i):
        if i in fit.MP_NOSE_BRIDGE:
            return cfg["bridge_sil_w"]
        if i in fit.MP_NOSE:
            return cfg["nose_sil_w"]
        return 2.0 if i in fit.MP_INNER_LIP else 1.0

    def lw_over(i):
        return min(0.15, lw_sil(i)) if i in fit.MP_NOSE_PROFILE else lw_sil(i)

    with ExitStack() as st:
        st.enter_context(patch.object(fit, "_lmk_weight", lw))
        st.enter_context(patch.object(fit, "_lmk_sil_weight", lw_sil))
        st.enter_context(patch.object(fit, "_lmk_sil_overhang_weight", lw_over))
        st.enter_context(patch.object(fit, "LAP_W1", 60.0 * cfg["lap"]))
        st.enter_context(patch.object(fit, "LAP_W2", 600.0 * cfg["lap"]))
        lap_p = cfg.get("lap_prof", 0.1)
        st.enter_context(patch.object(fit, "LAP_W1_PROFILE", 60.0 * lap_p))
        st.enter_context(patch.object(fit, "LAP_W2_PROFILE", 600.0 * lap_p))
        st.enter_context(patch.object(fit, "PROFILE_WEIGHT", cfg.get("prof_w", fit.PROFILE_WEIGHT)))
        st.enter_context(patch.object(fit, "FOCAL_FACTOR", cfg["fit_f"]))
        st.enter_context(patch.object(fit, "PROFILE_ACCEPT", cfg["prof_accept"]))
        st.enter_context(patch.object(fit, "SIL_RASTER_SIDE", cfg.get("raster_side", fit.SIL_RASTER_SIDE)))
        # head_contour düzeltmesi burun dışı; ablasyonda kapalı (hız + yalıtım)
        st.enter_context(patch.object(fit, "refine_head", lambda v, *a, **k: (v, (0.0, 0.0, 0.0))))
        if not cfg["overhang"]:
            st.enter_context(patch.object(fit, "_nose_overhang_corr", return_value=None))
        verts, _, _, accepted = fit.fit(vs, n_expr=cfg["n_expr"],
                                        sil_targets=None if sil is None else list(sil),
                                        profiles=profiles if cfg["profile"] else None,
                                        depth_maps=dmaps if cfg.get("depth", False) else None,
                                        log=lambda *_: None)
    return verts, accepted


def metrics(sub, fitted, variant, masks):
    gt = sub.meshes[variant]
    nose = sub.nose
    err = np.linalg.norm(fitted[nose] - gt[nose], axis=1).mean() * 1000
    face = masks["face"]
    ref = np.setdiff1d(face, nose)
    T = rigid_align(fitted[ref], gt[ref])
    fa = T(fitted)
    err_al = np.linalg.norm(fa[nose] - gt[nose], axis=1).mean() * 1000
    _, h, _, _ = ridge(fitted, nose)
    _, hg, _, _ = ridge(gt, nose)
    return dict(hata=err, hataH=err_al, tepe=float(h[sub.region].max()), tepe_gt=float(hg[sub.region].max()),
                aligned=fa)


def main():
    args = sys.argv[1:]
    fast_mode = "--core" in args
    if fast_mode:
        args.remove("--core")
    names = args or list(EXPERIMENTS)
    flame = fit.get_flame()
    masks = load_masks()
    S = fit._sil_setup(flame)
    subjects = [Subject(s, flame, masks, S) for s in (0, 1)]
    out = Path(__file__).resolve().parents[1] / "data" / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    printed_lmk = set()
    variants = ("duz", "ozgun", "kemerli") if fast_mode else ("duz", "ozgun", "kemerli", "kalkik", "genis")
    pairs = (("duz", "ozgun"), ("duz", "kemerli")) if fast_mode else (("duz", "ozgun"), ("duz", "kemerli"), ("ozgun", "kalkik"), ("ozgun", "genis"))
    for name in names:
        cfg = {**BASE, **EXPERIMENTS[name]}
        rows = []
        t0 = time.time()
        for si, sub in enumerate(subjects):
            fits = {}
            for variant in variants:
                views, segs, gts, profiles, dmaps, lmk_err = sub.inputs(variant, cfg["render_f"], flame, S)
                key = (si, variant, cfg["render_f"])
                if key not in printed_lmk:
                    printed_lmk.add(key)
                    print(f"  [MP nokta hatası s{si}/{variant}/f{cfg['render_f']}] " + ", ".join(
                        f"{n}: burun {a:.2f} mm, diğer {b:.2f} mm" for n, a, b in lmk_err), flush=True)
                verts, acc = run_fit(cfg, views, segs, gts, profiles, dmaps, flame)
                m = metrics(sub, verts, variant, masks)
                m["profil"] = acc
                fits[variant] = m
            nose = sub.nose
            for a, b in pairs:
                dg = (sub.meshes[b] - sub.meshes[a])[nose]
                df = (fits[b]["aligned"] - fits[a]["aligned"])[nose]
                fits[f"aktarim_{a}_{b}"] = float((df * dg).sum() / max((dg * dg).sum(), 1e-12))
            rows.append(fits)
        def avg(k, v=None):
            vals = [r[v][k] if v else r[k] for r in rows]
            return float(np.mean(vals))
        res = dict(
            hata=np.mean([avg("hata", v) for v in variants]),
            hataH=np.mean([avg("hataH", v) for v in variants]),
            tepe={v: (avg("tepe", v), avg("tepe_gt", v)) for v in variants},
            aktarim=[avg(f"aktarim_{a}_{b}") for a, b in pairs],
            profil=rows[0]["ozgun"]["profil"],
        )
        results[name] = res
        tp = res["tepe"]
        kal_str = f" kal {tp['kalkik'][0]:.2f}/{tp['kalkik'][1]:.2f}" if "kalkik" in tp else ""
        print(f"{name:22s} hata {res['hata']:.2f} | hizalı {res['hataH']:.2f} mm | "
              f"tepe düz {tp['duz'][0]:.2f}/{tp['duz'][1]:.2f} öz {tp['ozgun'][0]:.2f}/{tp['ozgun'][1]:.2f} "
              f"kem {tp['kemerli'][0]:.2f}/{tp['kemerli'][1]:.2f}{kal_str} | "
              f"aktarım {'/'.join(f'{x:.2f}' for x in res['aktarim'])} | "
              f"profil {res['profil']} | {time.time() - t0:.0f} sn",
              flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
