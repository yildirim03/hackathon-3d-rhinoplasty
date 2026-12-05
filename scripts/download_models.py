"""Gerekli model dosyalarını indirir ve UV atlasını önceden hesaplar.

Kullanım:  .venv\\Scripts\\python scripts/download_models.py

FLAME 2023 Open (flame2023_Open.pkl, CC-BY-4.0) repoda assets/flame/ altında gelir; yoksa
https://flame.is.tue.mpg.de -> Downloads -> "FLAME 2023 Open" paketinden alınır.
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
        data = urllib.request.urlopen(url, timeout=600).read()
        if is_zip:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                name = next(n for n in z.namelist() if n.endswith(dest.name))
                dest.write_bytes(z.read(name))
        else:
            dest.write_bytes(data)
    pkl = FLAME / "flame2023_Open.pkl"
    if not pkl.exists() or pkl.stat().st_size < 1_000_000:
        print("\nEKSİK: assets/flame/flame2023_Open.pkl (repoda gelir: git pull yapın).")
        print("Yoksa https://flame.is.tue.mpg.de adresinden 'FLAME 2023 Open' paketini indirip buraya koyun.")
        sys.exit(1)
    for _, dest, _ in FILES:
        if dest.stat().st_size < 1000:
            print(f"\nBOZUK: {dest.relative_to(ROOT)} ({dest.stat().st_size} bayt). Silip yeniden çalıştırın.")
            sys.exit(1)
    sys.path.insert(0, str(ROOT))
    from backend.uvmap import load_uv_atlas

    load_uv_atlas()
    try:
        from backend import depth_cue

        if depth_cue.available():
            print("Depth Anything V2 Small (Apache-2.0) indiriliyor / doğrulanıyor...")
            depth_cue.get_model()
    except Exception as e:  # noqa: BLE001
        print(f"Uyarı: Depth Anything V2 önbelleğe alınamadı (isteğe bağlı): {e}")
    print("UV atlası hazır. Kurulum tamam.")


if __name__ == "__main__":
    main()
