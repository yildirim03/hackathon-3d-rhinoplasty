"""Vektörize numpy üçgen rasterleştirici (z-buffer + barisentrik)."""
import numpy as np


def rasterize(xy: np.ndarray, z: np.ndarray, faces: np.ndarray, H: int, W: int, chunk: int = 4_000_000):
    """xy: (N,2) piksel koordinatı (x sağa, y aşağı), z: (N,) derinlik (küçük = yakın).

    Döndürür: face_id (H,W) int32 (-1 boş), bary (H,W,3) float32, zbuf (H,W) float32.
    """
    tri = xy[faces].astype(np.float64)  # (F,3,2)
    tz = z[faces].astype(np.float64)
    x0 = np.clip(np.floor(tri[:, :, 0].min(1) - 0.5).astype(np.int64) + 1, 0, W)
    x1 = np.clip(np.floor(tri[:, :, 0].max(1) - 0.5).astype(np.int64), -1, W - 1)
    y0 = np.clip(np.floor(tri[:, :, 1].min(1) - 0.5).astype(np.int64) + 1, 0, H)
    y1 = np.clip(np.floor(tri[:, :, 1].max(1) - 0.5).astype(np.int64), -1, H - 1)
    w = np.maximum(x1 - x0 + 1, 0)
    h = np.maximum(y1 - y0 + 1, 0)
    counts = w * h
    zbuf = np.full(H * W, np.inf)
    fid = np.full(H * W, -1, dtype=np.int64)
    bary = np.zeros((H * W, 3))

    # Bellek için üçgenleri parçalar hâlinde işle
    order = np.arange(len(faces))
    csum = np.cumsum(counts)
    start = 0
    while start < len(order):
        base = csum[start - 1] if start > 0 else 0
        end = int(np.searchsorted(csum, base + chunk, side="right"))
        end = max(end, start + 1)
        sel = order[start:end]
        c = counts[sel]
        total = int(c.sum())
        start = end
        if total == 0:
            continue
        t = np.repeat(sel, c)
        local = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
        px = x0[t] + local % w[t]
        py = y0[t] + local // w[t]
        cx, cy = px + 0.5, py + 0.5
        a, b, d = tri[t, 0], tri[t, 1], tri[t, 2]
        den = (b[:, 1] - d[:, 1]) * (a[:, 0] - d[:, 0]) + (d[:, 0] - b[:, 0]) * (a[:, 1] - d[:, 1])
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        l0 = ((b[:, 1] - d[:, 1]) * (cx - d[:, 0]) + (d[:, 0] - b[:, 0]) * (cy - d[:, 1])) / den
        l1 = ((d[:, 1] - a[:, 1]) * (cx - d[:, 0]) + (a[:, 0] - d[:, 0]) * (cy - d[:, 1])) / den
        l2 = 1 - l0 - l1
        eps = -1e-6
        inside = ok & (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        if not inside.any():
            continue
        t, px, py = t[inside], px[inside], py[inside]
        L = np.stack([l0[inside], l1[inside], l2[inside]], 1)
        zz = (L * tz[t]).sum(1)
        pix = py * W + px
        # Parça içinde piksel başına en yakını seç
        o = np.lexsort((zz, pix))
        pix, zz, t, L = pix[o], zz[o], t[o], L[o]
        first = np.ones(len(pix), bool)
        first[1:] = pix[1:] != pix[:-1]
        pix, zz, t, L = pix[first], zz[first], t[first], L[first]
        better = zz < zbuf[pix]
        pix = pix[better]
        zbuf[pix] = zz[better]
        fid[pix] = t[better]
        bary[pix] = L[better]

    return (fid.reshape(H, W).astype(np.int32), bary.reshape(H, W, 3).astype(np.float32),
            zbuf.reshape(H, W).astype(np.float32))


def model_silhouette(verts_np, faces, cam, allowed_f, face_w, raster_side=640):
    """Modelin dış silüet pikselleri: (üçgen, barisentrik, ağırlık)."""
    import cv2

    s = raster_side / max(cam.W, cam.H)
    H, W = round(cam.H * s), round(cam.W * s)
    xy, z = cam.project(verts_np)
    fid, bary, _ = rasterize(xy * s, z, faces, H, W)
    m = (fid >= 0).astype(np.uint8)
    edge = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
    ys, xs = np.nonzero(edge)
    f = fid[ys, xs]
    ok = allowed_f[f]
    f, b = f[ok], bary[ys[ok], xs[ok]]
    w = face_w[f]
    return f, b, w
