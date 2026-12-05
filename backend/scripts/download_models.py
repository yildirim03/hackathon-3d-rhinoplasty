"""MediaPipe FaceLandmarker modelini backend/assets/ altına indirir."""
from __future__ import annotations

import urllib.request
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/latest/face_landmarker.task")
DEST = Path(__file__).resolve().parents[1] / "assets" / "face_landmarker.task"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 1_000_000:
        print(f"Model zaten var: {DEST}")
        return
    print(f"İndiriliyor: {URL}")
    urllib.request.urlretrieve(URL, DEST)
    print(f"Tamam: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
