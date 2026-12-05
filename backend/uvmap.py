"""FLAME topolojisi için bir kez hesaplanan UV atlası ve texel -> (üçgen, barisentrik) haritası.

FLAME paketinde UV gelmediği için atlası xatlas ile kendimiz üretiyoruz. Yüz bölgesine daha
fazla doku çözünürlüğü düşsün diye parametrelemeden önce yüz noktaları büyütülür.
"""
import numpy as np

from .config import CACHE, TEX_SIZE
from .flame import FLAME, load_masks
from .raster import rasterize

UV_CACHE = CACHE / "uv_atlas.npz"
FACE_SCALE = 2.2  # yüz bölgesinin dokuda kapladığı alanı artırır


def build_uv_atlas():
    import xatlas

    flame = FLAME()
    v = flame.v_template.numpy().astype(np.float64)
    f = flame.faces.astype(np.uint32)
    masks = load_masks()
    face_idx = masks["face"]
    vv = v.copy()
    c = v[face_idx].mean(0)
    # yüz noktalarını merkezden büyüt, geçiş bölgesini yumuşat
    from scipy.spatial import cKDTree
    d, _ = cKDTree(v[face_idx]).query(v)
    s = 1 + (FACE_SCALE - 1) * np.clip(1 - d / 0.02, 0, 1)
    vv = c + (v - c) * s[:, None]

    atlas = xatlas.Atlas()
    atlas.add_mesh(vv.astype(np.float32), f)
    po = xatlas.PackOptions()
    po.resolution = TEX_SIZE
    po.padding = 4
    po.bilinear = True
    atlas.generate(pack_options=po)
    vmap, indices, uvs = atlas[0]
    np.savez(UV_CACHE, vmap=vmap.astype(np.int64), faces=indices.astype(np.int64), uvs=uvs.astype(np.float32))
    return load_uv_atlas()


_cached = None


def load_uv_atlas():
    """vmap: atlas köşesi -> FLAME köşesi, faces: atlas üçgenleri, uvs: (A,2) [0,1] (v yukarı)."""
    global _cached
    if _cached is not None:
        return _cached
    if not UV_CACHE.exists():
        return build_uv_atlas()
    d = np.load(UV_CACHE)
    uv = {k: d[k] for k in d.files}
    # Doku uzayı rasteri: her texel hangi atlas üçgeninde, hangi ağırlıklarla
    rcache = CACHE / f"uv_raster_{TEX_SIZE}.npz"
    if rcache.exists():
        r = np.load(rcache)
        uv["tex_fid"], uv["tex_bary"] = r["fid"], r["bary"]
    else:
        xy = np.stack([uv["uvs"][:, 0] * TEX_SIZE, (1 - uv["uvs"][:, 1]) * TEX_SIZE], 1)
        fid, bary, _ = rasterize(xy, np.zeros(len(xy)), uv["faces"], TEX_SIZE, TEX_SIZE)
        np.savez(rcache, fid=fid, bary=bary)
        uv["tex_fid"], uv["tex_bary"] = fid, bary
    _cached = uv
    return uv


if __name__ == "__main__":
    import time

    t = time.time()
    if UV_CACHE.exists():
        UV_CACHE.unlink()
    uv = build_uv_atlas()
    cov = (uv["tex_fid"] >= 0).mean()
    print(f"atlas köşe={len(uv['vmap'])} üçgen={len(uv['faces'])} doluluk={cov:.2%} süre={time.time()-t:.1f}s")
