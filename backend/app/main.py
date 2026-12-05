"""FastAPI girişi. Çalıştırma (backend/ klasöründen):
    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import datetime as dt
import json
import os
import secrets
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
# Frontend Vite proxy üzerinden geldiği için CORS normalde gerekmez; gerekirse ALLOWED_ORIGINS ile aç.
ORIGINS = os.environ.get("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])

MAX_IMAGES = 12
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
app.mount("/shared", StaticFiles(directory=SHARED), name="shared")


@app.on_event("startup")
def _warmup() -> None:
    """Modelleri açılışta yükle: gizli testte ilk istek soğuk başlangıç süresi yemesin."""
    import preprocessing  # noqa: PLC0415
    try:
        preprocessing.warmup()
    except Exception as exc:  # model dosyası yoksa sunucu yine açılsın, uyarı versin
        print(f"[warmup] atlandı: {exc}")


def _gpu_name() -> str | None:
    try:
        import torch  # noqa: PLC0415  (opsiyonel bağımlılık)
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


async def _read_capped(f: UploadFile, limit: int) -> bytes:
    data = await f.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, [{"code": "too_large", "file": f.filename,
                                   "message": f"Dosya çok büyük (en fazla {limit // (1024 * 1024)} MB)."}])
    return data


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
    if len(images) > MAX_IMAGES:
        raise HTTPException(422, [{"code": "too_many", "file": None,
                                   "message": f"En fazla {MAX_IMAGES} fotoğraf yükleyin."}])
    if len(images) < 3:
        raise HTTPException(422, [{"code": "missing_pose", "file": None,
                                   "message": "Ön, sağ çapraz ve sol çapraz olmak üzere en az 3 fotoğraf yükleyin."}])
    safe_person = "".join(c for c in person if c.isalnum() or c in "-_") or "p"
    # tahmin edilemez kimlik: aynı ağdaki biri /outputs altındaki yüz modellerini sırayla deneyemesin
    job_id = f"{safe_person}-{dt.datetime.now():%Y%m%d-%H%M%S}-{secrets.token_urlsafe(9)}"
    out_dir = OUTPUTS / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = [(f.filename or f"img{i}", await _read_capped(f, MAX_IMAGE_BYTES)) for i, f in enumerate(images)]
    vid = (video.filename or "video", await _read_capped(video, MAX_VIDEO_BYTES)) if video is not None else None

    result = pipeline.run(imgs, vid, out_dir, pipeline=pipeline_version)
    result.update({
        "job_id": job_id,
        "model_url": f"/outputs/{job_id}/head.glb",
        "landmarks_url": f"/outputs/{job_id}/landmarks.json",
        "regions_url": "/shared/nose_regions.json",
    })
    (out_dir / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
