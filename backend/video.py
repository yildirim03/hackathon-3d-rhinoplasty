"""Video girdisi (+5 bonus): videodan her açı için en iyi kareyi seçer.

Hız: telefon videoları (4K HEVC) tüm kareler çözülünce 20-60 sn sürüyor. Yalnız anahtar kareler
(telefonlarda ~1 sn arayla) çözülür: 10 sn'lik 4K video ~0,7 sn. Anahtar kare azsa (kısa video, uzun
GOP) OpenCV ile eşit aralıklı taramaya düşülür. Süre, paket ve kare sayısı her adımda sınırlıdır.

Çıktı: eksik yuvalar için JPEG baytları; pipeline bunları fotoğraf gibi işler. Özellikle profil (±90°)
kareleri burun profilini netleştirir; video tek başına da (fotoğrafsız) yeterli olabilir.
"""
import os
import tempfile
import time

import cv2
import numpy as np

from .autopose import classify
from .landmarks import detect, segment

MAX_SIDE = 1280         # seçilen karelerin uzun kenarı (fotoğraflar 2048'e küçültülüyor)
MAX_KEYFRAMES = 40
MAX_PACKETS = 20000     # ~5 dk @ 60 fps
MAX_SEQ_FRAMES = 40
MAX_WALK = 9000
TIME_BUDGET_S = 12.0     # çözme + ara kare
ANALYZE_BUDGET_S = 8.0   # yüz noktası/bölütleme için ek süre
MIN_CANDIDATES = 6
SUFFIXES = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}

# yuva -> (hedef yaw, kabul aralığı); profiller ayrıca yüz bulunamayan karelerden seçilir
TARGETS = {
    "front": (0.0, (-12.0, 12.0)),
    "right45": (-40.0, (-60.0, -22.0)),
    "left45": (40.0, (22.0, 60.0)),
    "right90": (-90.0, (-180.0, -60.0)),
    "left90": (90.0, (60.0, 180.0)),
}


def _resize(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def _sharpness(rgb: np.ndarray, box=None) -> float:
    if box is not None:
        x0, y0, x1, y1 = box
        rgb = rgb[max(y0, 0):y1, max(x0, 0):x1]
    if rgb.size == 0:
        return 0.0
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (256, max(1, round(256 * g.shape[0] / g.shape[1]))))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _keyframes(path: str, deadline: float) -> list:
    try:
        import av
    except ImportError:
        return []
    out = []
    try:
        with av.open(path) as c:
            s = c.streams.video[0]
            s.codec_context.skip_frame = "NONKEY"
            for n_pkt, packet in enumerate(c.demux(s)):
                if n_pkt >= MAX_PACKETS or len(out) >= MAX_KEYFRAMES or time.perf_counter() > deadline:
                    break
                if not packet.is_keyframe or packet.size == 0:
                    continue
                for f in packet.decode():
                    if len(out) >= MAX_KEYFRAMES or time.perf_counter() > deadline:
                        break
                    sc = min(1.0, MAX_SIDE / max(f.width, f.height))
                    rgb = f.to_ndarray(format="rgb24", width=int(f.width * sc) // 2 * 2,
                                       height=int(f.height * sc) // 2 * 2)
                    out.append((float(f.time or 0.0), _rotate(rgb, f)))
    except Exception:  # noqa: BLE001 - bozuk video akışı durdurmasın
        return out
    return out


def _rotate(rgb, f) -> np.ndarray:
    k = int(getattr(f, "rotation", 0) or 0) // 90
    return np.ascontiguousarray(np.rot90(rgb, k=k) if k else rgb)


def _frame_at(path: str, t: float, deadline: float):
    """t saniyesindeki kare: önceki anahtar kareye atlar, oradan ileri çözer (en fazla bir GOP)."""
    import av

    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(t / s.time_base), stream=s, backward=True, any_frame=False)
        for n, f in enumerate(c.decode(s)):
            if n > 400 or time.perf_counter() > deadline:
                return None
            if f.time is not None and f.time >= t:
                sc = min(1.0, MAX_SIDE / max(f.width, f.height))
                rgb = f.to_ndarray(format="rgb24", width=int(f.width * sc) // 2 * 2,
                                   height=int(f.height * sc) // 2 * 2)
                return float(f.time), _rotate(rgb, f)
    return None


def _sequential(path: str, deadline: float, n_max: int) -> list:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0 or not cap.isOpened():
        cap.release()
        return []
    targets = set(np.linspace(0, n - 1, max(1, min(n_max, n))).astype(int).tolist())
    out, i, last = [], 0, min(max(targets), MAX_WALK)
    while i <= last and len(out) < n_max and time.perf_counter() < deadline:
        if i in targets:
            ok, bgr = cap.read()
            if not ok:
                break
            out.append((None, _resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        elif not cap.grab():
            break
        i += 1
    cap.release()
    return out


def analyze_frames(frames: list, deadline: float | None = None) -> list:
    """frames: [(zaman|None, rgb)]. Her kare: {'i','t','img','pose','yaw','sharp','by'}"""
    out = []
    for i, (t, img) in enumerate(frames):
        if deadline is not None and time.perf_counter() > deadline:
            break
        lmk, M = detect(img)
        if lmk is not None:
            x0, y0 = lmk[:, :2].min(0).astype(int)
            x1, y1 = lmk[:, :2].max(0).astype(int)
            c = classify(img, lmk, M)
            out.append(dict(i=i, t=t, img=img, sharp=_sharpness(img, (x0, y0, x1, y1)), **c))
        else:
            seg = segment(img)
            c = classify(img, None, None, seg=seg)
            if c["pose"]:
                out.append(dict(i=i, t=t, img=img, sharp=_sharpness(img), **c))
    return out


def pick(cands: list, slots) -> dict:
    """slot -> aday. Önce hedef açıya yakınlık, sonra netlik."""
    chosen = {}
    for slot in slots:
        target, (lo, hi) = TARGETS[slot]
        pool = [c for c in cands if c["yaw"] is not None and lo <= c["yaw"] <= hi]
        if slot.endswith("90"):
            # yüz noktası bulunamayan, silüetten yönü belli kareler gerçek profile daha yakındır
            sil = [c for c in cands if c["yaw"] is None and c["pose"] == slot]
            if sil:
                chosen[slot] = max(sil, key=lambda c: c["sharp"])
                continue
        if pool:
            best = min(abs(c["yaw"] - target) for c in pool)
            near = [c for c in pool if abs(c["yaw"] - target) <= best + 6]
            chosen[slot] = max(near, key=lambda c: c["sharp"])
    return chosen


def _refine(path: str, cands: list, missing, deadline: float) -> list:
    """Eksik açı iki anahtar karenin arasında kaldıysa (hızlı dönüş), aradaki kareleri çöz."""
    timed = sorted((c for c in cands if c["t"] is not None and c["yaw"] is not None), key=lambda c: c["t"])
    extra = []
    for slot in missing:
        target, _ = TARGETS[slot]
        if slot.endswith("90"):
            continue  # profil için ara kare değil, silüet kareleri kullanılır
        for a, b in zip(timed, timed[1:]):
            if (a["yaw"] - target) * (b["yaw"] - target) < 0 and time.perf_counter() < deadline:
                # açı zamanla yaklaşık doğrusal: hedefe denk gelen anı ara değerle bul
                w = (target - a["yaw"]) / (b["yaw"] - a["yaw"])
                for tt in (a["t"] + (b["t"] - a["t"]) * w,):
                    got = _frame_at(path, tt, deadline)
                    if got:
                        extra += analyze_frames([got], deadline)
                break
    return extra


def looks_like_video(data: bytes) -> bool:
    """Kapsayıcı imzası: MP4/MOV (ftyp), WebM/MKV (EBML), AVI (RIFF....AVI)."""
    head = data[:16]
    return (head[4:8] == b"ftyp" or head[:4] == bytes.fromhex("1a45dfa3")
            or (head[:4] == b"RIFF" and head[8:11] == b"AVI"))


def frames_for_slots(data: bytes, have, name: str = "video.mp4", log=print) -> tuple[dict, dict]:
    """Eksik yuvalar için JPEG baytları ve özet bilgi döndürür."""
    if not looks_like_video(data):
        raise ValueError("Video biçimi tanınmadı (MP4, MOV, WebM, MKV ya da AVI olmalı).")
    t0 = time.perf_counter()
    deadline = t0 + TIME_BUDGET_S
    ext = os.path.splitext(name)[1].lower()
    fd, path = tempfile.mkstemp(suffix=ext if ext in SUFFIXES else ".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        frames = _keyframes(path, deadline)
        if len(frames) < MIN_CANDIDATES and time.perf_counter() < deadline:
            frames += _sequential(path, deadline, MAX_SEQ_FRAMES - len(frames))
        cands = analyze_frames(frames, deadline + ANALYZE_BUDGET_S)
        missing = [s for s in TARGETS if s not in have]
        chosen = pick(cands, missing)
        still = [s for s in missing if s not in chosen]
        n_extra = 0
        if still:
            try:
                extra = _refine(path, cands, still, deadline + ANALYZE_BUDGET_S)
            except Exception:  # noqa: BLE001
                extra = []
            n_extra = len(extra)
            chosen.update(pick(cands + extra, still))
            cands += extra
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    out = {}
    for slot, c in chosen.items():
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(c["img"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            out[slot] = buf.tobytes()
    yaws = [c["yaw"] for c in cands if c["yaw"] is not None]
    info = dict(frames=len(frames) + n_extra, faces=len(cands), used=sorted(out),
                yaw_range=[round(min(yaws), 1), round(max(yaws), 1)] if yaws else None,
                seconds=round(time.perf_counter() - t0, 2))
    log(f"video: {info}")
    return out, info
