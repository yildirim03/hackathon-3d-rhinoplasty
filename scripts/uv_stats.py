"""UV atlasının kalite ölçümleri: ada sayısı, dikişteki burun/yüz köşeleri, bölgelerin texel payı,
boşluk bulanıklığının (gutter) bölgelere sızma oranı.
Kullanım: python scripts/uv_stats.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.flame import load_masks  # noqa: E402
from backend.texture import gutter_alpha  # noqa: E402
from backend.uvmap import load_uv_atlas  # noqa: E402


def main():
    uv = load_uv_atlas()
    vmap, F = uv["vmap"], uv["faces"]
    nA = len(vmap)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nA, nA))
    n_comp, _ = connected_components(g, directed=False)
    # dikiş: birden fazla atlas köşesine bölünmüş FLAME köşesi
    cnt = np.bincount(vmap)
    seam = cnt > 1
    m = load_masks()
    nose, face = m["nose"], m["face"]
    print(f"UV adası: {n_comp} | atlas köşesi {nA}")
    print(f"dikişteki burun köşesi: {seam[nose].sum()}/{len(nose)} ({seam[nose].mean():.0%}), "
          f"yüz: {seam[face].sum()}/{len(face)} ({seam[face].mean():.0%})")
    fid = uv["tex_fid"]
    valid = fid >= 0
    fv = vmap[F[fid[valid], 0]]
    tot = valid.sum()
    for k in ("nose", "face", "scalp", "neck", "left_ear", "right_ear", "left_eyeball", "right_eyeball"):
        lab = np.zeros(vmap.max() + 1, bool)
        lab[m[k]] = True
        print(f"  texel payı {k:14s}: {lab[fv].mean():.1%}")
    # boşluk bulanıklığı sızıntısı: tam görünür (wt=1) olsa bile a < 0.99 olan texel oranı
    wt = valid.astype(np.float32)
    a_old = np.clip(cv2.GaussianBlur(wt, (0, 0), 6) * 1.5, 0, 1)
    a = gutter_alpha(wt, valid)
    for k in ("nose", "lips", "left_eyeball", "face"):
        lab = np.zeros(vmap.max() + 1, bool)
        lab[m[k]] = True
        sel = np.zeros_like(valid)
        sel[valid] = lab[fv]
        print(f"  boşluk sızıntısı (a<0.99) {k:13s}: eski {(a_old[sel] < 0.99).mean():.1%} "
              f"-> yeni {(a[sel] < 0.99).mean():.1%}")


if __name__ == "__main__":
    main()
