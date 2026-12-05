"""Gerekli model dosyalarını indirir ve UV atlasını önceden hesaplar.

Kullanım:  .venv\\Scripts\\python scripts/download_models.py

FLAME 2023 Open (flame2023_Open.pkl, CC-BY-4.0) repoda assets/flame/ altında gelir; yoksa
https://flame.is.tue.mpg.de -> Downloads -> "FLAME 2023 Open" paketinden alınır.

Pixel3DMM (CC BY-NC 4.0, yalnız ticari olmayan kullanım): kaynak kodu (8 MB) ve normal + UV ağırlıkları
(3,7 GB) indirilir. İsteğe bağlıdır: inmezse akış bu adım olmadan çalışır. Atlamak için --no-pixel3dmm.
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


# Pixel3DMM: kaynak sabit bir commit'ten, ağırlıklar yazarların Google Drive bağlantılarından
P3D_COMMIT = "fcd1fa973c7715b02a8948dfc679dff53cf85924"
P3D_SRC = ROOT / "assets" / "pixel3dmm_src" / "repo"
P3D_WEIGHTS = [  # (Drive kimliği, hedef, bayt)
    ("1KYYlpN-KGrYMVcAOT22NkVQC0UAfycMD", MODELS / "pixel3dmm" / "normals.ckpt", 1_469_022_184),
    ("1SDV_8_qWTe__rX_8e4Fi-BE3aES0YzJY", MODELS / "pixel3dmm" / "uv.ckpt", 2_246_794_577),
]


def _stream(url, dest, size=None):
    """Büyük dosyayı belleğe almadan .part dosyasına indirir; boyut tutarsa yerine taşır."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=600) as r, open(part, "wb") as f:
        done, step = 0, 0
        while chunk := r.read(8 << 20):
            f.write(chunk)
            done += len(chunk)
            if size and done * 10 // size > step:
                step = done * 10 // size
                print(f"  %{step * 10}", flush=True)
    if size and part.stat().st_size != size:
        got = part.stat().st_size
        part.unlink()
        raise RuntimeError(f"{dest.name}: beklenen {size} bayt, gelen {got} (Drive kotası dolmuş olabilir)")
    part.replace(dest)


def pixel3dmm():
    if not (P3D_SRC / "src" / "pixel3dmm").exists():
        url = f"https://github.com/SimonGiebenhain/pixel3dmm/archive/{P3D_COMMIT}.zip"
        print(f"indiriliyor: Pixel3DMM kaynak kodu ({P3D_COMMIT[:7]})")
        data = urllib.request.urlopen(url, timeout=600).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():
                rel = n.split("/", 1)[1] if "/" in n else ""
                if not rel or n.endswith("/") or not (rel.startswith(("src/", "assets/", "configs/")) or rel == "LICENSE"):
                    continue
                out = (P3D_SRC / rel).resolve()
                if P3D_SRC.resolve() not in out.parents:  # arşiv dışına yazma
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(n))
    else:
        print("var: Pixel3DMM kaynak kodu")
    for fid, dest, size in P3D_WEIGHTS:
        if dest.exists() and dest.stat().st_size == size:
            print(f"var: {dest.relative_to(ROOT)}")
            continue
        print(f"indiriliyor: {dest.relative_to(ROOT)} ({size / 2**30:.1f} GB)")
        _stream(f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t", dest, size)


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
    print("UV atlası hazır.")
    try:
        from backend import depth_cue

        if depth_cue.available():
            print("Depth Anything V2 Small (Apache-2.0) indiriliyor / doğrulanıyor...")
            depth_cue.get_model()
    except Exception as e:  # noqa: BLE001
        print(f"Uyarı: Depth Anything V2 önbelleğe alınamadı (isteğe bağlı): {e}")
    if "--no-pixel3dmm" not in sys.argv:
        try:
            pixel3dmm()
        except Exception as e:  # noqa: BLE001 - isteğe bağlı model; akış onsuz da çalışır
            print(f"\nUYARI: Pixel3DMM indirilemedi ({e}). Model bu adım olmadan üretilir; "
                  "daha sonra bu betiği yeniden çalıştırabilirsiniz.")
    print("Kurulum tamam.")


if __name__ == "__main__":
    main()
