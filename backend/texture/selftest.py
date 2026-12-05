"""Sentetik test: bilinen doku -> 3 kameradan render -> bake -> karşılaştır -> GLB.
Çalıştır: backend/.venv/Scripts/python backend/texture/selftest.py  (cwd = backend)"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import texture  # noqa: E402
from app.types import Preprocessed, View  # noqa: E402
from reconstruction import placeholder_head  # noqa: E402

OUT = Path("C:/Users/eren8/AppData/Local/Temp/claude/s/383126526079/scratchpad/texture_test")
OUT.mkdir(parents=True, exist_ok=True)
S = 1024


def gt_texture(n=S):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    img = np.stack([200 + 40 * xx - 20 * yy, 160 + 30 * yy, 140 + 30 * xx], -1)
    chk = (((xx * 24).astype(int) + (yy * 24).astype(int)) % 2)[..., None]
    img = img * (0.88 + 0.12 * chk)
    img = np.ascontiguousarray(img, np.uint8)
    # belirgin işaretler: "gözler", "kaşlar", "dudak" (ön orta bölge: u~0.5, v~0.5-0.6) ve yanlarda
    def disk(cx, cy, r, c):
        cv2.circle(img, (int(cx * n), int(cy * n)), int(r * n), c, -1, cv2.LINE_AA)
    disk(0.46, 0.45, 0.012, (30, 60, 140)); disk(0.54, 0.45, 0.012, (30, 60, 140))
    cv2.line(img, (int(.43 * n), int(.42 * n)), (int(.49 * n), int(.42 * n)), (40, 25, 15), 4, cv2.LINE_AA)
    cv2.line(img, (int(.51 * n), int(.42 * n)), (int(.57 * n), int(.42 * n)), (40, 25, 15), 4, cv2.LINE_AA)
    cv2.ellipse(img, (int(.5 * n), int(.58 * n)), (int(.03 * n), int(.01 * n)), 0, 0, 360, (170, 50, 70), -1, cv2.LINE_AA)
    disk(0.38, 0.5, 0.015, (20, 120, 30)); disk(0.62, 0.5, 0.015, (120, 20, 120))   # yanaklar
    cv2.putText(img, "L45", (int(.30 * n), int(.60 * n)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.putText(img, "R45", (int(.66 * n), int(.60 * n)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return img


def make_cam(theta_deg, dist=0.6, W=1200, H=1600):
    th = np.deg2rad(theta_deg)
    C = dist * np.array([np.sin(th), 0, np.cos(th)])
    f = -C / np.linalg.norm(C)
    right = np.cross(f, [0, 1, 0]); right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    t = -R @ C
    K = np.array([[1.2 * W, 0, W / 2], [0, 1.2 * W, H / 2], [0, 0, 1]])
    return {"K": K, "R": R, "t": t}, (H, W)


def render(fit, tex, cam, hw):
    K, R, t = (np.asarray(cam[k], float) for k in ("K", "R", "t"))
    ids, _ = texture.render_id_buffer(fit.vertices, fit.faces, K, R, t, hw)
    H, W = hw
    vs, us = np.nonzero(ids >= 0)
    fid = ids[vs, us]
    Xc = fit.vertices.astype(float) @ R.T + t
    P = Xc @ K.T
    sc = P[:, :2] / P[:, 2:3]
    F = fit.faces[fid]
    A, B, Cc = (sc[F[:, i]] for i in range(3))
    p = np.stack([us, vs], -1).astype(float)
    v0, v1, v2 = B - A, Cc - A, p - A
    d = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / d
    b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / d
    b = np.stack([1 - b1 - b2, b1, b2], -1).clip(0, 1)
    iz = 1.0 / Xc[F, 2]
    bp = b * iz; bp /= bp.sum(1, keepdims=True)           # perspektif düzeltmeli
    uv = (fit.uv[F] * bp[..., None]).sum(1)
    n = tex.shape[0]
    N = len(uv); w = 1000; h = -(-N // w)
    mx = np.zeros(h * w, np.float32); my = np.zeros(h * w, np.float32)
    mx[:N] = uv[:, 0] * n - 0.5; my[:N] = (1 - uv[:, 1]) * n - 0.5
    col = cv2.remap(tex, mx.reshape(h, w), my.reshape(h, w), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:N]
    img = np.full((H, W, 3), (235, 235, 235), np.uint8)    # nötr arka plan
    img[vs, us] = col
    return img


def main():
    fit = placeholder_head()
    gt = gt_texture()
    fit.placeholder = False
    views, exposure = [], {"front": 1.0, "right45": 0.8, "left45": 1.2}
    for name, th in (("front", 0), ("right45", -45), ("left45", 45)):   # kamera yaw yönü fark etmez
        cam, hw = make_cam(th)
        img = render(fit, gt, cam, hw)
        img = np.clip(img.astype(np.float32) * exposure[name], 0, 255).astype(np.uint8)
        fit.cameras[name + ".jpg"] = cam
        views.append(View(name=name + ".jpg", image=img, yaw=-th if th else 0.0,
                          pose="front" if th == 0 else ("right45" if th < 0 else "left45")))
        cv2.imwrite(str(OUT / f"render_{name}.png"), img[..., ::-1])
    pre = Preprocessed(views=views)

    t0 = time.time(); tex = texture.bake(pre, fit, S); t_cold = time.time() - t0
    ts = []
    for _ in range(3):
        t0 = time.time(); tex = texture.bake(pre, fit, S); ts.append(time.time() - t0)
    print(f"faces={len(fit.faces)} cold={t_cold:.2f}s warm={np.mean(ts):.2f}s (min {min(ts):.2f})")

    dbg = texture.debug_layers(pre, fit, S)
    conf, cov = dbg["conf"], dbg["covered"]
    m = (conf > 0.95) & cov
    err = np.abs(tex.astype(float) - gt.astype(float)).mean(2)
    print(f"seen texels {m.sum()/cov.sum():.1%}: MAE={err[m].mean():.2f}  p95={np.percentile(err[m],95):.1f}")
    # yüz bölgesi (ön orta)
    fm = m.copy(); fm[:, :int(.3 * S)] = 0; fm[:, int(.7 * S):] = 0; fm[:int(.3 * S)] = 0; fm[int(.7 * S):] = 0
    print(f"face-region MAE={err[fm].mean():.2f}  (exposure 1.0/0.8/1.2 applied to sides)")
    # dikiş: ön/yan geçişte gradyan
    gx = np.abs(np.diff(tex.astype(float), axis=1)).mean(2)
    print(f"mean |dx| tex={gx.mean():.2f} gt={np.abs(np.diff(gt.astype(float),axis=1)).mean():.2f}")
    print("unseen texels (conf<0.5):", f"{((conf<0.5)&cov).sum()/cov.sum():.1%}")
    side = np.concatenate([gt, tex, np.clip(err * 4, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)], 1)
    cv2.imwrite(str(OUT / "gt_baked_err.png"), side[..., ::-1])
    cv2.imwrite(str(OUT / "baked.png"), tex[..., ::-1])
    cv2.imwrite(str(OUT / "conf.png"), (conf * 255).astype(np.uint8))

    # GLB uçtan uca
    from export import to_glb
    import trimesh
    p = to_glb(fit, tex, OUT / "head.glb")
    sc = trimesh.load(p)
    mesh = list(sc.geometry.values())[0]
    img = np.asarray(mesh.visual.material.baseColorTexture)
    print("GLB loaded: verts", len(mesh.vertices), "tex", img.shape, "equal to baked:", np.array_equal(img[..., :3], tex))
    print("uv roundtrip max diff:", float(np.abs(mesh.visual.uv - fit.uv).max()))
    import json, struct
    raw = Path(p).read_bytes()
    jl = struct.unpack("<I", raw[12:16])[0]
    js = json.loads(raw[20:20 + jl])
    print("glTF TEXCOORD accessor present:", "TEXCOORD_0" in js["meshes"][0]["primitives"][0]["attributes"])
    # raw uv in GLB: v_gltf = 1 - v  (glTF origin top-left) -> row = v_gltf*H = (1-v)*H  == our bake convention
    bv = js["bufferViews"]; acc = js["accessors"][js["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]]
    b = bv[acc["bufferView"]]; off = b.get("byteOffset", 0) + acc.get("byteOffset", 0)
    binoff = 20 + jl + 8
    raw_uv = np.frombuffer(raw[binoff + off: binoff + off + acc["count"] * 8], np.float32).reshape(-1, 2)
    print("raw GLB v == 1 - fit.v :", np.allclose(raw_uv[:, 1], 1 - fit.uv[:, 1], atol=1e-5))


if __name__ == "__main__":
    main()
