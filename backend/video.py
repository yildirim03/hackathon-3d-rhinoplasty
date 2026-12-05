"""Kısa baş çevirme videosundan (5–10 sn, sağdan sola) profil karelerini çıkarır.

Video fotoğraflarla birlikte kullanılır: profil fotoğrafı yüklenmemişse videonun ±90° kareleri profil
yerine geçer ve burun silüetiyle geometriye katılır (fotoğraf yüklenmişse fotoğraf önceliklidir).

Akış:
  1. Video GPU'da (NVDEC) çözülür; saniyede ~SAMPLE_HZ kare küçük boyutta MediaPipe'a verilip baş
     açısı (yaw) ölçülür. GPU yoksa yalnız anahtar kareler çözülür (telefonlarda ~1 sn arayla).
  2. Her taraf için profil anı seçilir: MediaPipe tam profilde yüzü bulamaz ve ~60°'de doyar; bu
     yüzden o taraftaki "yüz bulunamadı" dizisinin ortası, yoksa en büyük açılı kare alınır.
  3. Yalnız seçilen kareler tam çözünürlükte yeniden çözülür.
Kişi önce bir yana dönüp öne gelip sonra öbür yana dönse de (iki ayrı sapma) çalışır.
Başlangıçta Batuhan Yıldırım'ın anahtar kare yaklaşımından (PyAV, döndürme bilgisi) uyarlanmıştır."""
import io
import time

import numpy as np

from .landmarks import MAX_SIDE, detect, estimate_yaw

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".3gp")
SAMPLE_HZ = 15          # yaw ölçümü için örnekleme sıklığı
DETECT_SIDE = 640       # yaw ölçümünde karenin uzun kenarı (px)
MAX_SECONDS = 30.0      # daha uzun videonun yalnız başı taranır
TIME_BUDGET = 25.0      # sn; tarama bu süreyi aşarsa eldeki örneklerle devam edilir
SIDE_MIN_YAW = 45.0     # bu açının üstü "o tarafa dönük" sayılır
PROFILE_MIN_MEASURED = 50.0  # yüz hep bulunduysa profil adayı en az bu açıda olmalı (MediaPipe ~60'ta doyar)
MIN_LOST_RUN = 3        # tek tük yüz kaybı profil sayılmaz; en az bu kadar ardışık örnek
PLATEAU_DEG = 3.0       # açı doyduğunda tepeye bu kadar yakın örneklerin ortası profil anı sayılır


def _hwaccel():
    try:
        from av.codec.hwaccel import HWAccel, hwdevices_available

        if "cuda" in hwdevices_available():
            return HWAccel(device_type="cuda", allow_software_fallback=True)
    except Exception:
        pass
    return None


def _open(data: bytes, hw):
    import av

    return av.open(io.BytesIO(data), hwaccel=hw) if hw is not None else av.open(io.BytesIO(data))


def _to_rgb(frame, side: int) -> np.ndarray:
    h, w = frame.height, frame.width
    sc = min(1.0, side / max(h, w))
    rgb = frame.to_ndarray(format="rgb24", width=int(w * sc) // 2 * 2, height=int(h * sc) // 2 * 2)
    k = int(getattr(frame, "rotation", 0) or 0) // 90  # telefon dikey çekimi: kareyi döndür
    return np.ascontiguousarray(np.rot90(rgb, k=k) if k else rgb)


def _scan(data: bytes, hw, log):
    """[(zaman, yaw ya da None)] — None: yüz bulunamadı."""
    samples = []
    t0 = time.time()
    with _open(data, hw) as c:
        s = c.streams.video[0]
        if hw is None:
            s.codec_context.skip_frame = "NONKEY"  # CPU'da 4K HEVC'nin tamamını çözmek çok yavaş
        # thread_type="AUTO" (kare düzeyinde iş parçacığı) kullanılmaz: döngüden erken çıkılıp kap
        # kapatılırken torch/MediaPipe yüklü süreçte kilitleniyor (sunucuda görüldü)
        nxt = 0.0
        for f in c.decode(s):
            t = float(f.time or 0.0)
            if t > MAX_SECONDS or time.time() - t0 > TIME_BUDGET:
                log(f"video: tarama {t:.1f}. saniyede kesildi (süre/uzunluk sınırı)")
                break
            if hw is not None and t < nxt:
                continue
            nxt = t + 1.0 / SAMPLE_HZ
            lmk, M = detect(_to_rgb(f, DETECT_SIDE))
            samples.append((t, None if lmk is None else estimate_yaw(M)))
    return samples


def _pick(samples, dense=True):
    """Her taraf (+1: sağ profil, -1: sol profil) için profil zamanı. dense=False: yalnız anahtar kareler
    (~1 sn arayla) örneklendi; tek bir "yüz yok" örneği de profil sayılır."""
    min_run = MIN_LOST_RUN if dense else 1
    ts = np.array([t for t, _ in samples])
    ys = [y for _, y in samples]
    out = {}
    for sgn, name in ((1, "right90"), (-1, "left90")):
        # yüzü bulunamayan örnek, en yakın belirgin dönük komşusu bu taraftaysa bu tarafa aittir
        side = []
        for i, y in enumerate(ys):
            if y is not None:
                side.append(y * sgn >= SIDE_MIN_YAW)
                continue
            near = [(abs(ts[j] - ts[i]), ys[j]) for j in range(len(ys))
                    if ys[j] is not None and abs(ys[j]) >= 30]
            side.append(bool(near) and min(near)[1] * sgn > 0)
        # bu taraftaki en uzun "yüz yok" dizisi: ortası tam profile en yakın an
        best, run = None, []
        for i in range(len(ys) + 1):
            if i < len(ys) and side[i] and ys[i] is None:
                run.append(i)
                continue
            if run and (best is None or len(run) > len(best)):
                best = run
            run = []
        if best and len(best) >= min_run:
            out[name] = (float(ts[best[len(best) // 2]] + ts[best[(len(best) - 1) // 2]]) / 2, None)
            continue
        cand = [(y * sgn, i) for i, y in enumerate(ys) if y is not None and side[i]]
        if cand:
            yv, _ = max(cand)
            if yv >= PROFILE_MIN_MEASURED:
                top = sorted(i for v, i in cand if v >= yv - PLATEAU_DEG)
                i = top[len(top) // 2]
                out[name] = (float(ts[i]), float(ys[i]))
    return out


def _grab(data: bytes, hw, t: float) -> np.ndarray | None:
    """t anındaki kareyi tam çözünürlükte (uzun kenar <= MAX_SIDE) döndürür."""
    with _open(data, hw) as c:
        s = c.streams.video[0]
        c.seek(int(max(t - 0.05, 0) / s.time_base), stream=s, backward=True)
        last = None
        for f in c.decode(s):
            last = f
            if float(f.time or 0.0) >= t - 0.5 / SAMPLE_HZ:
                break
        return None if last is None else _to_rgb(last, MAX_SIDE)


def profiles_from_video(data: bytes, log=print):
    """Döndürür: ({"right90": rgb, "left90": rgb} (bulunanlar), bilgi sözlüğü)."""
    t0 = time.time()
    hw = _hwaccel()
    try:
        samples = _scan(data, hw, log)
    except Exception as e:
        if hw is None:
            raise
        log(f"video: GPU ile çözülemedi ({type(e).__name__}), CPU'ya geçiliyor")
        hw = None
        samples = _scan(data, hw, log)
    info = dict(samples=len(samples), gpu=hw is not None,
                yaw_range=[round(min((y for _, y in samples if y is not None), default=0), 1),
                           round(max((y for _, y in samples if y is not None), default=0), 1)])
    picks = _pick(samples, dense=hw is not None) if samples else {}
    frames, used = {}, {}
    for name, (t, yaw) in picks.items():
        img = _grab(data, hw, t)
        if img is not None:
            frames[name] = img
            used[name] = dict(t=round(t, 2), yaw=None if yaw is None else round(yaw, 1))
    info.update(frames=used, seconds=round(time.time() - t0, 2))
    log(f"video: {len(samples)} örnek, yaw {info['yaw_range']}, seçilen {used}, {info['seconds']} sn "
        f"({'GPU' if info['gpu'] else 'CPU, yalnız anahtar kareler'})")
    return frames, info
