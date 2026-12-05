"""SAM ve MediaPipe kafa sınırlarını bir klasördeki fotoğraflarda karşılaştırır.
Kullanım: python scripts/sam_check.py <klasör> <çıktı_klasörü>
Çıktı: <ad>_sam.jpg (kırmızı: MediaPipe sınırı, yeşil: SAM sınırı; burun çevresi büyütülmüş)."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import sam  # noqa: E402
from backend.landmarks import analyze, segment  # noqa: E402


def edge(m):
    m = m.astype(np.uint8)
    return (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)


src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
sam.get_predictor()
for p in sorted(src.glob("*.jpg")):
    img, lmk, _, _ = analyze(p.read_bytes(), p.stem)
    seg = segment(img)
    t = time.time()
    out = sam.head_foreground(img, lmk, seg)
    print(p.stem, f"{time.time() - t:.2f} sn")
    if out is None:
        continue
    fg = out[0]
    vis = img.copy()
    vis[edge(seg != 0)] = (255, 40, 40)
    vis[edge(fg)] = (40, 255, 40)
    x, y = lmk[4, :2].astype(int)
    r = int(0.12 * (lmk[:, 1].max() - lmk[:, 1].min()))
    zoom = vis[max(0, y - r):y + r, max(0, x - r):x + r]
    zoom = cv2.resize(zoom, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(dst / f"{p.stem}_sam.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(dst / f"{p.stem}_sam_nose.jpg"), cv2.cvtColor(zoom, cv2.COLOR_RGB2BGR))
