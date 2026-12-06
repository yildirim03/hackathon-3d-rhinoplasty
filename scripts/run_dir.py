"""Run the pipeline using the photos (and optional video) in a directory."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--nosil", action="store_true")
    parser.add_argument("--nosam", action="store_true")
    parser.add_argument("--novideo", action="store_true")
    parser.add_argument("--debug", action="store_true")
    nose = parser.add_mutually_exclusive_group()
    nose.add_argument("--nose-checkpoint", type=Path, help="Use an alternative learned nose checkpoint")
    nose.add_argument("--no-learned-nose", action="store_true", help="Skip learned nose correction for comparison")
    args = parser.parse_args()
    files = {p.stem: p.read_bytes() for p in args.folder.glob("*.jpg")
             if p.stem in pipeline.REQUIRED + pipeline.OPTIONAL}
    video = next(args.folder.glob("video.*"), None) if not args.novideo else None
    if video is not None:
        files[pipeline.VIDEO] = video.read_bytes()
    meta = pipeline.run(files, run_id=args.run_id, use_silhouette=not args.nosil,
                        use_sam=not args.nosam, debug=args.debug, nose_checkpoint=args.nose_checkpoint,
                        use_learned_nose=not args.no_learned_nose)
    print("id:", meta["id"])
    print("görünümler:", meta["views"])
    print("uyarılar:", meta["warnings"])
    print("süreler:", meta["timings"], "kapsama:", meta["texture_coverage"])
    if "nose_refinement" in meta:
        print("burun modeli:", meta["nose_refinement"])


if __name__ == "__main__":
    main()
