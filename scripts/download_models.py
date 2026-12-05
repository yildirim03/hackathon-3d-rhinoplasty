"""Gerekli model dosyalarını indirir ve UV atlasını önceden hesaplar.

Kullanım:  .venv\\Scripts\\python scripts/download_models.py

FLAME 2023 Open (flame2023_Open.pkl) kayıt gerektirdiği için otomatik indirilmez:
https://flame.is.tue.mpg.de -> Downloads -> "FLAME 2023 Open" zip dosyasını indirip
içindeki flame2023_Open.pkl'yi assets/flame/ altına koyun.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLAME = ROOT / "assets" / "flame"
MODELS = ROOT / "assets" / "models"

FILES = [
    ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
     MODELS / "face_landmarker.task", False),
    ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
     MODELS / "selfie_multiclass_256x256.tflite", False),
    ("https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
     MODELS / "sam2.1_hiera_small.pt", False),
    ("https://files.is.tue.mpg.de/tbolkart/FLAME/FLAME_masks.zip", FLAME / "FLAME_masks.pkl", True),
    ("https://files.is.tue.mpg.de/tbolkart/FLAME/mediapipe_landmark_embedding.zip",
     FLAME / "mediapipe_landmark_embedding.npz", True),
]


def main():
    FLAME.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    for url, dest, is_zip in FILES:
        if dest.exists():
            print(f"var: {dest.relative_to(ROOT)}")
            continue
        print(f"indiriliyor: {url}")
        data = urllib.request.urlopen(url, timeout=120).read()
        if is_zip:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                name = next(n for n in z.namelist() if n.endswith(dest.name))
                dest.write_bytes(z.read(name))
        else:
            dest.write_bytes(data)
    if not (FLAME / "flame2023_Open.pkl").exists():
        print("\nEKSİK: assets/flame/flame2023_Open.pkl")
        print("https://flame.is.tue.mpg.de adresinden 'FLAME 2023 Open' paketini indirip buraya koyun.")
        sys.exit(1)
    sys.path.insert(0, str(ROOT))
    from backend.uvmap import load_uv_atlas

    load_uv_atlas()
    print("UV atlası hazır. Kurulum tamam.")


if __name__ == "__main__":
    main()
