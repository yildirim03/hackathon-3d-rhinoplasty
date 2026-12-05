"""FastAPI girişi. Çalıştırma (backend/ klasöründen):
    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import pipeline

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"      # git'e girmez
SHARED = ROOT / "shared"
OUTPUTS.mkdir(exist_ok=True)

app = FastAPI(title="3D Rhinoplasty API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
app.mount("/shared", StaticFiles(directory=SHARED), name="shared")


def _gpu_name() -> str | None:
    try:
        import torch  # noqa: PLC0415  (opsiyonel bağımlılık)
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "gpu": _gpu_name(), "pipeline": "v0"}


@app.get("/api/template")
def template() -> dict:
    """Fotoğrafsız şablon kafa (K3 ve K4 geliştirme için). FLAME gelince FLAME şablonu döner."""
    import numpy as np  # noqa: PLC0415

    import export  # noqa: PLC0415
    import reconstruction  # noqa: PLC0415

    path = OUTPUTS / "_template" / "head.glb"
    if not path.exists():
        fit = reconstruction.placeholder_head()
        export.to_glb(fit, np.full((256, 256, 3), (205, 170, 150), np.uint8), path)
    return {"model_url": "/outputs/_template/head.glb", "placeholder": True}


@app.post("/api/reconstruct")
async def reconstruct(
    images: list[UploadFile] = File(...),
    video: UploadFile | None = File(None),
    person: str = Form("p1"),
    pipeline_version: str = Form("v0", alias="pipeline"),
) -> dict:
    if len(images) < 3:
        raise HTTPException(422, [{"code": "missing_pose", "file": None,
                                   "message": "Ön, sağ çapraz ve sol çapraz olmak üzere en az 3 fotoğraf yükleyin."}])
    safe_person = "".join(c for c in person if c.isalnum() or c in "-_") or "p"
    job_id = f"{safe_person}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    out_dir = OUTPUTS / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = [(f.filename or f"img{i}", await f.read()) for i, f in enumerate(images)]
    vid = (video.filename or "video", await video.read()) if video is not None else None

    result = pipeline.run(imgs, vid, out_dir, pipeline=pipeline_version)
    result.update({
        "job_id": job_id,
        "model_url": f"/outputs/{job_id}/head.glb",
        "landmarks_url": f"/outputs/{job_id}/landmarks.json",
        "regions_url": "/shared/nose_regions.json",
    })
    (out_dir / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
