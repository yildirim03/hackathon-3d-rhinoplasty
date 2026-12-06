from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FLAME_DIR = ASSETS / "flame"
FLAME_PKL = FLAME_DIR / "flame2023_Open.pkl"
FLAME_MASKS = FLAME_DIR / "FLAME_masks.pkl"
MP_EMBEDDING = FLAME_DIR / "mediapipe_landmark_embedding.npz"
MP_MODEL = ASSETS / "models" / "face_landmarker.task"
MP_SEG_MODEL = ASSETS / "models" / "selfie_multiclass_256x256.tflite"
SAM_CKPT = ASSETS / "models" / "sam2.1_hiera_small.pt"
NOSE_CHECKPOINT = ASSETS / "learned_nose" / "nose-v2.pt"
SAM_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
CACHE = ASSETS / "cache"
RUNS = ROOT / "runs"
FRONTEND_DIST = ROOT / "frontend" / "dist"

TEX_SIZE = 2048
N_SHAPE = 300
N_EXPR = 100

# Önemli FLAME nokta indeksleri (şablon üzerinde belirlendi)
V_NOSE_TIP = 3564
V_NOSE_ROOT = 3560
V_SUBNASALE = 3551

CACHE.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
