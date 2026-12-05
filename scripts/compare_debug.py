"""İki çalıştırmanın silüet bindirmelerini yüz bölgesinde kırpıp yan yana koyar."""
import sys, cv2, numpy as np
a, b, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
for n in ("front", "right45", "left45"):
    ia = cv2.imread(f"runs/{a}/debug_sil_{n}.jpg"); ib = cv2.imread(f"runs/{b}/debug_sil_{n}.jpg")
    H, W = ia.shape[:2]
    crop = lambda im: cv2.resize(im[int(H*0.38):int(H*0.68), int(W*0.1):int(W*0.75)], (520, 320))
    rows.append(np.hstack([crop(ia), np.full((320, 8, 3), 255, np.uint8), crop(ib)]))
cv2.imwrite(out, np.vstack(rows))
