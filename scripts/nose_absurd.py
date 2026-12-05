"""Abartılı burun şekilleri (kemer, genişlik, eğrilik, sarkık/kalkık uç) ile oturtmanın şekli ne kadar yakaladığını ölçer
ve gerçek | sonuç (profilsiz) | sonuç (profilli) gri görüntülerini kaydeder.
Kullanım: python scripts/nose_absurd.py [çıktı.jpg]"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import fit  # noqa: E402
from backend.config import V_NOSE_ROOT, V_NOSE_TIP  # noqa: E402
from backend.flame import load_masks  # noqa: E402
from scripts.nose_bench import nose_weight, rigid_align, run_case  # noqa: E402
from scripts.synth_test import face_colors, render  # noqa: E402


def shapes(base, masks):
    w = nose_weight(base, masks)
    root, tip = base[V_NOSE_ROOT], base[V_NOSE_TIP]
    axis = tip - root
    u = ((base - root) @ axis) / (axis @ axis)
    mid_x = base[:, 0] - root[0]
    nrm = np.array([0.0, -axis[2], axis[1]]); nrm *= np.sign(nrm[2]) / np.linalg.norm(nrm)
    d_tip = np.linalg.norm(base - tip, axis=1)
    g_tip = np.exp(-.5 * (d_tip / .012) ** 2) * w
    ridge = np.exp(-.5 * ((u - .45) / .14) ** 2) * np.exp(-.5 * (mid_x / .008) ** 2) * w
    out = {}
    out["dev_kemer"] = base + .006 * ridge[:, None] * nrm
    wide = base.copy(); wide[:, 0] += .45 * mid_x * w * np.clip(u / .5, 0, 1); out["cok_genis"] = wide
    crook = base.copy(); crook[:, 0] += .007 * np.clip(u, 0, 1.2) * w; out["egri"] = crook
    droop = base.copy(); droop[:, 1] -= .006 * g_tip; droop[:, 2] += .003 * g_tip; out["sarkik_uc"] = droop
    up = base.copy(); up[:, 1] += .005 * g_tip; up[:, 2] -= .002 * g_tip; out["kalkik_uc"] = up
    return out


def grey(mesh, faces, yaw):
    return render(mesh, faces, np.full((len(mesh), 3), 200.0), yaw)[300:900, 200:800]


def main():
    out_img = sys.argv[1] if len(sys.argv) > 1 else "nose_absurd.jpg"
    flame = fit.get_flame()
    masks = load_masks()
    tmpl = flame.v_template.cpu().numpy()
    face = masks["face"]
    anchor = face[nose_weight(tmpl, masks)[face] < 1e-3]
    with torch.no_grad():
        base = flame(torch.tensor(np.random.default_rng(1).normal(0, 1, 50), device=flame.device,
                                  dtype=torch.float32)).cpu().numpy()
    colors = face_colors(base, masks)
    rows = []
    for name, gt in shapes(base, masks).items():
        res = {}
        for prof in (False, True):
            m = run_case(flame, masks, gt, colors, 45, profile=prof)["final"]
            al = rigid_align(m, gt, anchor)
            res[prof] = al
            err = 1000 * np.linalg.norm(al[masks["nose"]] - gt[masks["nose"]], axis=1).mean()
            tmpl_err = 1000 * np.linalg.norm(rigid_align(base, gt, anchor)[masks["nose"]] - gt[masks["nose"]], axis=1).mean()
            print(f"{name:10s} {'profilli ' if prof else 'profilsiz'}: burun hata {err:.2f} mm "
                  f"(hiç düzeltmeseydi, kafanın normal burnu: {tmpl_err:.2f} mm)", flush=True)
        tiles = []
        for yaw in (45, 90, 0):
            tiles += [grey(gt, flame.faces, yaw), grey(res[False], flame.faces, yaw), grey(res[True], flame.faces, yaw)]
        rows.append(np.concatenate(tiles, 1))
    import cv2
    img = np.concatenate(rows, 0)
    cv2.imwrite(out_img, cv2.resize(img, None, fx=.33, fy=.33)[..., ::-1])


if __name__ == "__main__":
    main()
