"""Burun araçlarının birim doğrulaması: kaydırıcı değeri modelde gerçekten o kadar mm / derece mi uygular?

Üretilmiş bir modelin meta.json'undaki araç ağırlıklarını, tarayıcının (frontend/src/viewer.js apply) uyguladığı
formülle FLAME köşelerine uygular ve ölçer:
  ölçülen    : translate -> ağırlığı en büyük köşenin yön boyunca hareketi (mm)
               lateral   -> sağ ve sol kanat arasındaki toplam genişlik değişimi (mm)
               rotate    -> ağırlığı en büyük köşenin pivot etrafındaki dönüşü (derece)
  korunan    : göz küresi, göz kapağı (küreye 4 mm'den yakın) ve dudak köşelerinin en büyük hareketi (mm), 0 olmalı
  geçiş      : komşu köşeler arası hareket farkı / kenar uzunluğu (en büyük); 1'in altı = basamaksız geçiş
  simetri    : lateral araçlarda sol/sağ hareket oranı (1 = simetrik)

Kullanım: python scripts/check_tools_mm.py runs/<id> [runs/<id> ...] [--md çıktı.md]
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.fit import get_flame  # noqa: E402
from backend.flame import load_masks  # noqa: E402


def load_verts(run: Path):
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    g = trimesh.load(run / "model.glb", force="mesh")
    v = np.zeros((5023, 3))
    v[np.array(meta["vmap"])] = g.vertices[:len(meta["vmap"])]
    return v, meta


def apply(v, t, val):
    """frontend/src/viewer.js apply() ile aynı formül (metre)."""
    p = v.copy()
    idx, w = np.array(t["idx"], dtype=np.int64), np.array(t["w"], dtype=np.float64)
    m = val * 0.001
    if t["kind"] == "translate":
        p[idx] += (w * m)[:, None] * np.array(t["dir"])
    elif t["kind"] == "lateral":
        p[idx, 0] += np.sign(v[idx, 0] - t["mid_x"]) * w * m * 0.5
    else:
        a = -np.radians(val) * w
        py, pz = t["pivot"][1], t["pivot"][2]
        y, z = p[idx, 1] - py, p[idx, 2] - pz
        p[idx, 1] = py + y * np.cos(a) - z * np.sin(a)
        p[idx, 2] = pz + y * np.sin(a) + z * np.cos(a)
    return p


def measure(v, t, val, edges, prot):
    p = apply(v, t, val)
    d = p - v
    idx, w = np.array(t["idx"], dtype=np.int64), np.array(t["w"], dtype=np.float64)
    k = idx[np.argmax(w)]
    if t["kind"] == "translate":
        got = float(d[k] @ np.array(t["dir"])) * 1000 / w.max()  # % aracında w = mm / %
    elif t["kind"] == "lateral":
        side = np.sign(v[idx, 0] - t["mid_x"])
        kr = idx[side > 0][np.argmax(w[side > 0])]
        kl = idx[side < 0][np.argmax(w[side < 0])]
        got = float(d[kr, 0] - d[kl, 0]) * 1000  # iki yandaki en ağırlıklı köşe arası genişlik değişimi
    else:
        py, pz = t["pivot"][1], t["pivot"][2]
        a0 = np.arctan2(v[k, 2] - pz, v[k, 1] - py)
        a1 = np.arctan2(p[k, 2] - pz, p[k, 1] - py)
        got = float(-np.degrees(a1 - a0))
    mag = np.linalg.norm(d, axis=1) * 1000
    elen = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1) * 1000
    grad = float((np.abs(mag[edges[:, 0]] - mag[edges[:, 1]]) / np.maximum(elen, 1e-6)).max())
    sym = None
    if t["kind"] == "lateral":
        s = np.sign(v[idx, 0] - t["mid_x"])
        r, l = mag[idx][s > 0].sum(), mag[idx][s < 0].sum()
        sym = float(min(r, l) / max(r, l)) if max(r, l) > 0 else 1.0
    return got, float(mag[prot].max()), grad, sym


def main():
    args = sys.argv[1:]
    md = None
    if "--md" in args:
        i = args.index("--md")
        md = Path(args[i + 1])
        args = args[:i] + args[i + 2:]
    flame = get_flame()
    masks = load_masks()
    f = flame.faces
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    from scipy.spatial import cKDTree
    eyes = np.r_[masks["left_eyeball"], masks["right_eyeball"]]
    rows = []
    for run in map(Path, args):
        v, meta = load_verts(run)
        lid = np.nonzero(cKDTree(v[eyes]).query(v)[0] < 0.004)[0]
        prot = np.unique(np.r_[eyes, lid, masks["lips"]])
        for t in meta["tools"]:
            for val in (t["min"], t["max"]):
                if val == 0 or not t["idx"]:  # boş araç (ör. eğrilik: burun zaten düz)
                    continue
                got, pm, grad, sym = measure(v, t, val, edges, prot)
                rows.append((run.name, t["name"], t["kind"], t["unit"], val, got, pm, grad, sym))
    lines = ["| Model | Araç | Tür | Kaydırıcı | Ölçülen | Fark | Korunan bölge (mm) | Geçiş eğimi | Simetri |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    worst = 0.0
    for run, name, kind, unit, val, got, pm, grad, sym in rows:
        err = got - val
        worst = max(worst, abs(err))
        lines.append(f"| {run} | {name} | {kind} | {val:+g} {unit} | {got:+.2f} {unit} | {err:+.3f} | {pm:.3f} | "
                     f"{grad:.2f} | {'' if sym is None else f'{sym:.2f}'} |")
    out = "\n".join(lines)
    print(out)
    print(f"\nen büyük birim hatası: {worst:.4f} ({len(rows)} ölçüm)")
    if md:
        md.write_text(out + f"\n\nEn büyük birim hatası: {worst:.4f} ({len(rows)} ölçüm).\n", encoding="utf-8")


if __name__ == "__main__":
    main()
