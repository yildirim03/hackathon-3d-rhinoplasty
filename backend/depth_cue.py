"""Depth Anything V2 Small (Apache-2.0) ile sıkı yüz kırpıntısından derinlik ve 45° iç burun kenarı.

Çapraz (45°) fotoğraflarda burun sırtı çoğu kişide arka plana taşmaz; karşı yanağın üzerinde kalır.
Kafa-arka plan silüeti bu iç sınırı göremediği için burada sıkı yüz kırpıntısı üzerinde göreceli
derinlik çıkarılır ve iki sinyal üretilir:
  1. Çapraz görünümlerde burundan karşı yanağa düşüş çizgisi (iç burun kenarı eşleşmesi),
  2. Ön ve çapraz görünümlerde burun maskesi üzerinde ölçek-kaydırma bağımsız yoğun derinlik kaybı.
"""
import time

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.signal import find_peaks

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

_cache = None  # (processor, model, device) veya False (yüklenemedi)


def available() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def get_model():
    """Depth Anything V2 Small modelini tembel yükler; hata/ağ yoksa None döndürür."""
    global _cache
    if _cache is False:
        return None
    if _cache is not None:
        return _cache
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        proc = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(dev).eval()
        _cache = (proc, model, dev)
        return _cache
    except Exception:
        _cache = False
        return None


def _face_crop_box(lmk: np.ndarray, W: int, H: int, mult: float = 1.35):
    x0, y0 = lmk[:, 0].min(), lmk[:, 1].min()
    x1, y1 = lmk[:, 0].max(), lmk[:, 1].max()
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0) * mult
    bx0 = max(0, int(round(cx - side / 2)))
    by0 = max(0, int(round(cy - side / 2)))
    bx1 = min(W, int(round(cx + side / 2)))
    by1 = min(H, int(round(cy + side / 2)))
    return bx0, by0, bx1, by1


def face_depth_map(img_rgb: np.ndarray, lmk: np.ndarray, log=print):
    """Tek bir fotoğrafın sıkı yüz kırpıntısında göreceli derinlik haritası hesaplar.

    Döndürür: {'depth': (ch,cw) f32, 'drop_r': (ch,cw) f32, 'drop_l': (ch,cw) f32,
               'box': (bx0,by0,bx1,by1), 'lmk_crop': (478,2)} veya None.
    """
    if lmk is None or not available():
        return None
    loaded = get_model()
    if loaded is None:
        return None
    proc, model, dev = loaded
    t0 = time.time()
    H, W = img_rgb.shape[:2]
    bx0, by0, bx1, by1 = _face_crop_box(lmk, W, H, mult=1.35)
    if bx1 - bx0 < 32 or by1 - by0 < 32:
        return None
    crop = np.ascontiguousarray(img_rgb[by0:by1, bx0:bx1])
    inputs = {k: v.to(dev) for k, v in proc(images=Image.fromarray(crop), return_tensors="pt").items()}
    with torch.inference_mode():
        pred = model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=crop.shape[:2], mode="bicubic", align_corners=False
        ).squeeze()
    d = pred.float().cpu().numpy()
    ds = cv2.GaussianBlur(d, (0, 0), 1.2)
    gx = cv2.Sobel(ds, cv2.CV_32F, 1, 0, ksize=3)
    log(f"derinlik ({crop.shape[1]}x{crop.shape[0]}): {time.time() - t0:.2f} sn")
    return dict(
        depth=d.astype(np.float32),
        drop_r=(-gx).astype(np.float32),  # sağa dönük burun (dirx=+1): sağa doğru derinlik düşüşü
        drop_l=gx.astype(np.float32),     # sola dönük burun (dirx=-1): sola doğru derinlik düşüşü
        box=(bx0, by0, bx1, by1),
        lmk_crop=(lmk[:, :2] - np.array([bx0, by0])).astype(np.float32),
    )


def extract_oblique_nose_contour(depth_info: dict, vnp: np.ndarray, faces: np.ndarray, nose_f_strict: np.ndarray,
                                 cam, scale: float, ctr3d: np.ndarray, raster_side: int = 960):
    """Derinlik düşüşünden çapraz görünümdeki burun ön kenarını (yanak üstü dahil) çıkarır
    ve modelin burun üçgenlerinin profil kenarına eşler.

    Dönüş biçimi `_nose_overhang_corr` ile aynıdır:
    (fi_n, bi_n, ti_n, wi_n, y_min, y_max, dirx, ctr_x) veya None.
    """
    from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
    from .raster import rasterize

    if depth_info is None:
        return None
    tip_px, _ = cam.project(vnp[[V_NOSE_TIP]])
    root_px, _ = cam.project(vnp[[V_NOSE_ROOT]])
    sub_px, _ = cam.project(vnp[[V_SUBNASALE]])
    ctr_px, _ = cam.project(ctr3d[None])
    dx_turn = float(tip_px[0, 0] - ctr_px[0, 0])
    if abs(dx_turn) < 0.06 * scale:
        return None
    dirx = 1.0 if dx_turn > 0 else -1.0

    bx0, by0, bx1, by1 = depth_info["box"]
    drop = depth_info["drop_r"] if dirx > 0 else depth_info["drop_l"]
    ch, cw = drop.shape

    s = raster_side / max(cam.W, cam.H)
    H_r, W_r = round(cam.H * s), round(cam.W * s)
    xy, z = cam.project(vnp)
    nose_idx = np.nonzero(nose_f_strict)[0]
    fid_n, bary_n, _ = rasterize(xy * s, z, faces[nose_idx], H_r, W_r)
    yn, _ = np.nonzero(fid_n >= 0)
    if len(yn) == 0:
        return None

    y_lo = float(root_px[0, 1]) + 0.08 * (float(tip_px[0, 1]) - float(root_px[0, 1]))
    y_hi = float(tip_px[0, 1]) + 1.5

    # Gürültü tabanı: burun-yanak bandındaki pozitif düşüşlerin %98'inci yüzdeliği
    yc_lo = max(0, min(ch - 1, int(round(y_lo - by0))))
    yc_hi = max(yc_lo + 1, min(ch, int(round(y_hi - by0)) + 1))
    noise_floor = max(1e-4, 0.04 * float(np.percentile(np.clip(drop[yc_lo:yc_hi], 0, None), 98)))

    # MediaPipe burun orta hattı (taramayı burun içinden başlatıp dışa doğru yürümek için)
    lmk_c = depth_info["lmk_crop"]
    mp_root_x, mp_root_y = float(lmk_c[6, 0]), float(lmk_c[6, 1])
    mp_tip_x, mp_tip_y = float(lmk_c[4, 0]), float(lmk_c[4, 1])

    cand_rows = []
    for y_r in range(int(yn.min()), int(yn.max()) + 1):
        y_img = (y_r + 0.5) / s
        if y_img < y_lo or y_img > y_hi:
            continue
        yc = int(round(y_img - by0))
        if yc < 1 or yc >= ch - 1:
            continue
        xs_n = np.nonzero(fid_n[y_r] >= 0)[0]
        if len(xs_n) == 0:
            continue
        x_n = int(xs_n.max() if dirx > 0 else xs_n.min())
        x_n_img = (x_n + 0.5) / s
        x_n_crop = x_n_img - bx0

        # Tarama bandını modelin mevcut burun kenarı ve MP orta hattı etrafında tut
        t_mp = (yc - mp_root_y) / max(mp_tip_y - mp_root_y, 1.0)
        x_mid_crop = mp_root_x + np.clip(t_mp, 0.0, 1.05) * (mp_tip_x - mp_root_x)
        x_center = 0.5 * (x_n_crop + x_mid_crop)
        lo_off = -0.025 * cw
        hi_off = 0.050 * cw
        if dirx > 0:
            c0 = max(1, int(round(min(x_n_crop, x_center) + lo_off)))
            c1 = min(cw - 2, int(round(max(x_n_crop, x_center) + hi_off)))
            if c1 <= c0 + 3:
                continue
            seg = drop[yc, c0:c1 + 1]
            xs_seg = np.arange(c0, c1 + 1, dtype=np.float64)
        else:
            c0 = max(1, int(round(min(x_n_crop, x_center) - hi_off)))
            c1 = min(cw - 2, int(round(max(x_n_crop, x_center) - lo_off)))
            if c1 <= c0 + 3:
                continue
            seg = drop[yc, c0:c1 + 1][::-1]
            xs_seg = np.arange(c0, c1 + 1, dtype=np.float64)[::-1]

        pks, _ = find_peaks(seg, height=noise_floor, prominence=0.4 * noise_floor, distance=3)
        if len(pks) > 0:
            max_pk = float(seg[pks].max())
            idx = int(pks[0])
            # İçeriden (burundan) dışa yürürken anlamlı ilk tepe burun kenarıdır;
            # arkadaki yanak-duvar kenarı daha parlak olsa bile ikinci sırada kalır.
            for p in pks:
                if seg[p] >= 0.08 * max_pk:
                    idx = int(p)
                    break
        else:
            idx = int(np.argmax(seg))
            if seg[idx] <= noise_floor:
                continue

        px_crop = float(xs_seg[idx])
        if 0 < idx < len(seg) - 1:
            a, b, c = float(seg[idx - 1]), float(seg[idx]), float(seg[idx + 1])
            den = 2.0 * (a - 2.0 * b + c)
            if abs(den) > 1e-6:
                px_crop += float(np.clip((a - c) / den, -0.5, 0.5)) * dirx

        px_img = px_crop + bx0
        if abs(px_img - x_n_img) < 0.22 * scale:
            cand_rows.append((y_r, x_n, px_img, y_img))

    if len(cand_rows) < 10:
        return None

    # Süreklilik filtresi: yürüyen medyandan 3.5 px'ten fazla sapan satırları ele
    pxs = np.array([r[2] for r in cand_rows], dtype=np.float64)
    med = np.array([np.median(pxs[max(0, i - 4):min(len(pxs), i + 5)]) for i in range(len(pxs))])
    keep = np.abs(pxs - med) <= 3.5
    cand_rows = [r for r, k in zip(cand_rows, keep) if k]
    cand_rows.sort(key=lambda r: r[3])
    if len(cand_rows) < 10:
        return None

    fi_n = [int(nose_idx[fid_n[r[0], r[1]]]) for r in cand_rows]
    bi_n = [bary_n[r[0], r[1]] for r in cand_rows]
    ti_n = [[r[2], r[3]] for r in cand_rows]
    rows_y = [r[3] for r in cand_rows]
    return (np.array(fi_n, dtype=np.int64), np.array(bi_n, dtype=np.float32),
            np.array(ti_n, dtype=np.float64), np.full(len(fi_n), 3.5, dtype=np.float32),
            float(min(rows_y)), float(max(rows_y)), dirx, float(ctr_px[0, 0]))
