"""Kullanım (backend/ klasöründen): python -m preprocessing.cli <klasör>

Klasördeki görselleri (ve varsa .mp4/.mov/.webm videoyu) analiz eder; poz, yaw, pitch,
uyarı ve süreleri yazar."""
from __future__ import annotations

import sys
import time
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VID = {".mp4", ".mov", ".webm", ".avi", ".mkv"}


def main() -> int:
    if len(sys.argv) < 2:
        print("Kullanım: python -m preprocessing.cli <klasör>")
        return 1
    import preprocessing
    folder = Path(sys.argv[1])
    files = sorted(folder.iterdir())
    images = [(p.name, p.read_bytes()) for p in files if p.suffix.lower() in IMG]
    vids = [(p.name, p.read_bytes()) for p in files if p.suffix.lower() in VID]
    t = time.perf_counter()
    preprocessing.warmup()
    print(f"Model yükleme: {time.perf_counter() - t:.2f} s")
    t = time.perf_counter()
    pre = preprocessing.analyze(images, vids[0] if vids else None)
    dt = time.perf_counter() - t
    photos = [v for v in pre.views if not v.from_video]
    for v in photos:
        print(f"{v.name:30s} poz={v.pose!s:8s} yaw={v.yaw:7.1f} pitch={v.pitch:6.1f}")
    vf = [v for v in pre.views if v.from_video]
    if vf:
        print(f"Video: {len(vf)} kare, yaw aralığı {min(v.yaw for v in vf):.1f}..{max(v.yaw for v in vf):.1f}")
    for w in pre.warnings:
        print(f"UYARI [{w.code}] {w.file or '-'}: {w.message}")
    print(f"Toplam süre: {dt:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
