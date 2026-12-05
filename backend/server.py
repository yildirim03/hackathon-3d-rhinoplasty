"""FastAPI sunucusu. Çalıştırma: .venv\\Scripts\\python -m uvicorn backend.server:app --port 8000"""
import shutil
import threading
from contextlib import asynccontextmanager
import time
import traceback
import uuid

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import pipeline
from .config import FRONTEND_DIST, RUNS
from .landmarks import analyze

JOBS: dict = {}
MAX_VIDEO_BYTES = 300 * 1024 * 1024  # 4K telefon videosu ~5 MB/sn
GPU_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_app):
    # modelleri arka planda ısıt; ilk iş GPU_LOCK'ta ısınmanın bitmesini bekler
    def run():
        try:
            with GPU_LOCK:
                pipeline.warmup()
        except Exception:
            traceback.print_exc()

    threading.Thread(target=run, daemon=True).start()
    yield


app = FastAPI(title="Burun Simülasyonu", lifespan=lifespan)


@app.post("/api/check")
async def check(kind: str, file: UploadFile = File(...)):
    data = await file.read()
    try:
        img, lmk, warns, info = analyze(data, kind)
    except Exception:
        return {"ok": False, "warnings": ["Fotoğraf açılamadı. JPG ya da PNG yükleyin."]}
    return {"ok": lmk is not None, "warnings": warns, "info": info}


@app.post("/api/jobs")
async def create_job(request: Request):
    form = await request.form()
    files = {}
    for k, v in form.items():
        if hasattr(v, "read") and k in pipeline.REQUIRED + pipeline.OPTIONAL + [pipeline.VIDEO]:
            files[k] = await v.read()
    if len(files.get(pipeline.VIDEO, b"")) > MAX_VIDEO_BYTES:
        raise HTTPException(400, "Video çok büyük. 5–10 saniyelik kısa bir video yükleyin.")
    missing = [pipeline.LABELS[k] for k in pipeline.REQUIRED if k not in files]
    if missing:
        raise HTTPException(400, f"Eksik fotoğraf: {', '.join(missing)}")
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = dict(stage="Sırada", frac=0.0, done=False, error=None, started=time.time())

    def work():
        job = JOBS[jid]
        try:
            with GPU_LOCK:
                job["started"] = time.time()
                pipeline.run(files, run_id=jid, progress=lambda s, f: job.update(stage=s, frac=f))
            job["done"] = True
        except ValueError as e:
            job["error"] = str(e)
        except Exception:
            traceback.print_exc()
            job["error"] = "Model üretilirken beklenmeyen bir hata oluştu."
        job["elapsed"] = time.time() - job["started"]

    threading.Thread(target=work, daemon=True).start()
    return {"id": jid}


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "İş bulunamadı")
    j = dict(JOBS[jid])
    j["elapsed"] = j.get("elapsed", time.time() - j["started"])
    return j


@app.get("/api/runs/{rid}/{name}")
def run_file(rid: str, name: str):
    if name not in ("model.glb", "meta.json", "texture.jpg") or not rid.isalnum():
        raise HTTPException(404)
    p = RUNS / rid / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.delete("/api/runs/{rid}")
def delete_run(rid: str):
    """Kişisel veriyi sil (fotoğraflardan üretilen model ve doku)."""
    if not rid.isalnum():
        raise HTTPException(400)
    shutil.rmtree(RUNS / rid, ignore_errors=True)
    JOBS.pop(rid, None)
    return JSONResponse({"deleted": rid})


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
