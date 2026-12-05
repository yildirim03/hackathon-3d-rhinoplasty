"""Profil testi: bilinen dokulu bir modeli 0°, ±45°, ±90°'den "fotoğraf" olarak render et,
akışı 3 ve 5 fotoğrafla çalıştır, burun geometrisi hatasını (mm) karşılaştır.

Kullanım: python scripts/synth_profile.py <kaynak_run_id> [--render-only]
Kaynak çalıştırmanın modeli gerçek kişi yerine geçer (yer gerçeği). Çıktı: data/synth_prof/."""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import pipeline  # noqa: E402
from backend.config import RUNS  # noqa: E402
from backend.fit import Camera, get_flame  # noqa: E402
from backend.flame import load_masks, rodrigues  # noqa: E402
from backend.raster import rasterize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "synth_prof"


def load_model(rid, deform=None):
    """deform: {araç_id: değer} - yer gerçeğinin burnu araçlarla değiştirilir (3 fotoğrafın
    tek başına yakalayamayacağı bir burun farkı yaratmak için)."""
    meta = json.loads((RUNS / rid / "meta.json").read_text(encoding="utf-8"))
    mesh = trimesh.load(RUNS / rid / "model.glb", force="mesh", process=False)
    V = np.asarray(mesh.vertices, np.float64).copy()
    vmap = np.asarray(meta["vmap"])
    for t in meta["tools"]:
        v = (deform or {}).get(t["id"], 0)
        if not v or t["kind"] != "translate":
            continue
        wF = np.zeros(vmap.max() + 1)
        wF[t["idx"]] = t["w"]
        V += (wF[vmap] * v * 0.001)[:, None] * np.asarray(t["dir"])[None]
    flame_v = np.zeros((vmap.max() + 1, 3))
    flame_v[vmap] = V
    return mesh, V, np.asarray(mesh.faces), flame_v


def render(mesh, V, F, yaw_deg, W=1200, H=1600, seed=0):
    uv = np.asarray(mesh.visual.uv, np.float64)
    tex = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"), np.float64)
    th, tw = tex.shape[:2]
    f = 0.9 * max(W, H)
    Ry = rodrigues(torch.tensor([0.0, np.radians(yaw_deg), 0.0])).numpy().astype(np.float64)
    R = np.diag([1.0, -1.0, -1.0]) @ Ry
    cam = Camera(R, np.array([0.0, 0.03, 0.40]), f, W / 2, H / 2, W, H)
    xy, z = cam.project(V)
    fid, bary, _ = rasterize(xy, z, F, H, W)
    # arka plan: yumuşak gradyan + gürültü (oda duvarı gibi)
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, H)[:, None, None]
    img = (np.array([205, 200, 192]) * (1 - 0.25 * yy)) + rng.normal(0, 3, (H, W, 3))
    m = fid >= 0
    uvp = (uv[F[fid[m]]] * bary[m][..., None]).sum(1)
    tx = np.clip(uvp[:, 0] * (tw - 1), 0, tw - 1).astype(int)
    ty = np.clip((1 - uvp[:, 1]) * (th - 1), 0, th - 1).astype(int)
    img[m] = tex[ty, tx]
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.7)
    return img


def umeyama(A, B):
    """B ~ s R A + t."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / a.var(0).sum()
    return s, R, mb - s * R @ ma


def nose_error(gt, est):
    masks = load_masks()
    face = masks["face"]
    nose = masks["nose"]
    s, R, t = umeyama(est[face], gt[face])
    al = (s * (R @ est.T)).T + t
    d = np.linalg.norm(al[nose] - gt[nose], axis=1) * 1000
    return d.mean(), np.percentile(d, 90)


def main():
    rid = sys.argv[1]
    deform = {}
    for a in sys.argv[2:]:
        if a.startswith("--deform="):  # ör. --deform=uc_cikiklik:3,kemer:2
            deform = {k: float(v) for k, v in (x.split(":") for x in a[9:].split(","))}
    mesh, V, F, gt = load_model(rid, deform)
    OUT.mkdir(parents=True, exist_ok=True)
    from backend.landmarks import analyze

    yaws = {}
    for yaw in (0, 45, -45, 90, -90):
        img = render(mesh, V, F, yaw, seed=yaw + 100)
        _, lmk, _, info = analyze(cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes(), "x")
        yaws[yaw] = (info.get("yaw"), lmk is not None)
        cv2.imwrite(str(OUT / f"yaw{yaw}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("MediaPipe yaw:", yaws)
    # adları gerçek fotoğraflardaki işaretle eşle: right45 = MediaPipe yaw > 0
    sgn = 1 if (yaws[45][0] or 0) > 0 else -1
    names = {0: "front", 45 * sgn: "right45", -45 * sgn: "left45", 90 * sgn: "right90", -90 * sgn: "left90"}
    for yaw, n in names.items():
        shutil.copy(OUT / f"yaw{yaw}.jpg", OUT / f"{n}.jpg")
    if "--render-only" in sys.argv:
        return
    files = {n: (OUT / f"{n}.jpg").read_bytes() for n in names.values()}
    three = {k: v for k, v in files.items() if k in pipeline.REQUIRED}
    for label, fs in (("3 foto", three), ("5 foto", files)):
        m = pipeline.run(fs, run_id=f"synthprof_{len(fs)}", progress=lambda a, b: None, log=print)
        _, _, _, est = load_model(m["id"])
        e, e90 = nose_error(gt, est)
        print(f"{label}: burun hatası ort {e:.2f} mm, %90 {e90:.2f} mm | görünümler {m['views']} | "
              f"uyarılar {m['warnings']} | süre {m['timings']['total']} sn")


if __name__ == "__main__":
    main()
