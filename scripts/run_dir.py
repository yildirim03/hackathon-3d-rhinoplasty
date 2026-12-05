"""Bir klasördeki front/right45/left45(.jpg) fotoğraflarıyla (ve varsa video.* dosyasıyla) akışı çalıştırır.
Kullanım: python scripts/run_dir.py <klasör> [run_id] [--nosil] [--nosam] [--novideo] [--debug]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import pipeline
args = [a for a in sys.argv[1:] if not a.startswith("--")]
d = Path(args[0]); rid = args[1] if len(args) > 1 else None
files = {p.stem: p.read_bytes() for p in d.glob("*.jpg") if p.stem in pipeline.REQUIRED + pipeline.OPTIONAL}
vids = [p for p in d.glob("video.*")] if "--novideo" not in sys.argv else []
if vids:
    files[pipeline.VIDEO] = vids[0].read_bytes()
m = pipeline.run(files, run_id=rid, progress=lambda s, f: None,
                 use_silhouette="--nosil" not in sys.argv, use_sam="--nosam" not in sys.argv, debug="--debug" in sys.argv)
print("id:", m["id"]); print("görünümler:", m["views"]); print("uyarılar:", m["warnings"]); print("süreler:", m["timings"], "kapsama:", m["texture_coverage"])
