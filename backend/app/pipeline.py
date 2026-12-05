"""Uçtan uca akış: preprocessing -> reconstruction -> texture -> export. Süreleri ölçer."""
from __future__ import annotations

import time
from pathlib import Path

import export
import preprocessing
import reconstruction
import texture


def run(images: list[tuple[str, bytes]], video: tuple[str, bytes] | None, out_dir: Path,
        pipeline: str = "v0") -> dict:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    def lap(key: str, start: float) -> float:
        now = time.perf_counter()
        timings[key] = round(now - start, 3)
        return now

    t = t0
    pre = preprocessing.analyze(images, video)
    t = lap("preprocess", t)
    fit = reconstruction.fit(pre, pipeline=pipeline)
    t = lap("fit", t)
    tex = texture.bake(pre, fit)
    t = lap("texture", t)
    export.to_glb(fit, tex, out_dir / "head.glb")
    landmarks = {v.name: (v.landmarks.tolist() if v.landmarks is not None else None) for v in pre.views}
    export.write_json({"poses": {v.name: v.pose for v in pre.views}, "landmarks": landmarks},
                      out_dir / "landmarks.json")
    lap("export", t)
    timings["total"] = round(time.perf_counter() - t0, 3)

    return {
        "timings": timings,
        "poses": {v.pose: v.name for v in pre.views if v.pose and not v.from_video},
        "used_video_frames": sum(v.from_video for v in pre.views),
        "pipeline": pipeline,
        "placeholder": fit.placeholder,
        "similarity": {},
        "warnings": [w.as_dict() for w in pre.warnings],
    }
