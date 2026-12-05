import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.landmarks import analyze
for p in sorted(Path(sys.argv[1]).glob("*.jp*g")):
    img, lmk, warns, info = analyze(p.read_bytes(), "front")
    print(p.name, img.shape, {k: round(v, 2) for k, v in info.items()}, warns)
