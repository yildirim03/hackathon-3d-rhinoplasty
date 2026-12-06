"""FastAPI sunucusu. Çalıştırma: .venv\\Scripts\\python -m uvicorn backend.server:app --port 8000"""
import re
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
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
MAX_ACTIVE_JOBS = 3  # GPU tek iş yürütür; kuyruk şişip bellek dolmasın
STALE_JOB_S = 300    # bundan eski bitmemiş iş takılmış sayılır, yer kaplamaz
_uploading = 0       # gövdesi okunmakta olan istekler (tek olay döngüsünde, kilit gerekmez)


def _active_jobs() -> int:
    now = time.time()
    return sum(1 for j in JOBS.values()
               if not j["done"] and not j["error"] and now - j["started"] < STALE_JOB_S)


async def _read_capped(f, limit: int) -> bytes:
    """Dosyayı parça parça okur; sınırı aşarsa 413 (bellek taşmasın)."""
    buf = bytearray()
    while chunk := await f.read(1 << 20):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(413, f"Dosya çok büyük (en fazla {limit // (1024 * 1024)} MB).")
    return bytes(buf)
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
    """kind=auto: fotoğrafın açısı otomatik bulunur (info.pose), uyarılar o açıya göre verilir."""
    data = await _read_capped(file, MAX_IMAGE_BYTES)

    def work():
        # CPU yoğun: olay döngüsünü bloklamasın (toplu yüklemede iş durumu/statik yanıtlar bekliyordu)
        if kind == "auto":
            from .autopose import classify
            from .landmarks import detect, last_blendshapes, load_image, quality

            img = load_image(data)
            lmk, M = detect(img)
            blend = last_blendshapes()  # aynı iş parçacığında, bu fotoğrafın ifade katsayıları
            pose = classify(img, lmk, M)
            warns, info = quality(img, lmk, pose["pose"] or "front", M, blend=blend)
            info.update(pose=pose["pose"], by=pose["by"])
            return lmk, warns, info
        _, lmk, warns, info = analyze(data, kind)
        return lmk, warns, info

    try:
        from starlette.concurrency import run_in_threadpool

        lmk, warns, info = await run_in_threadpool(work)
    except Exception:
        return {"ok": False, "warnings": ["Fotoğraf açılamadı. JPG ya da PNG yükleyin."]}
    return {"ok": lmk is not None or info.get("pose") in ("right90", "left90"), "warnings": warns, "info": info,
            "blocked": bool(info.get("blocked"))}


@app.post("/api/jobs")
async def create_job(request: Request):
    global _uploading
    # yer, gövde okunmadan önce ayrılır: aynı anda gelen yüklemeler sınırı aşamaz
    if _active_jobs() + _uploading >= MAX_ACTIVE_JOBS:
        raise HTTPException(429, "Sunucu meşgul, önceki model bitince tekrar deneyin.")
    _uploading += 1
    try:
        files = await _read_job_files(request)
    finally:
        _uploading -= 1
    return _start_job(files)


async def _read_job_files(request: Request) -> dict:
    form = await request.form()
    files = {}
    for k, v in form.items():
        if hasattr(v, "read") and k in pipeline.REQUIRED + pipeline.OPTIONAL:
            files[k] = await _read_capped(v, MAX_IMAGE_BYTES)
        elif hasattr(v, "read") and k.startswith("extra_") and len(k) <= 12                 and sum(x.startswith("extra_") for x in files) < pipeline.MAX_EXTRA_VIEWS:
            files[k] = await _read_capped(v, MAX_IMAGE_BYTES)  # fazladan fotoğraf: destekleyici görünüm
        elif hasattr(v, "read") and k == "video":
            files[k] = await _read_capped(v, MAX_VIDEO_BYTES)
            from .video import looks_like_video

            if not looks_like_video(files[k]):
                raise HTTPException(415, "Video biçimi tanınmadı. MP4, MOV, WebM, MKV ya da AVI yükleyin.")
            files["video_name"] = (getattr(v, "filename", None) or "video.mp4")[-40:]
    missing = [pipeline.LABELS[k] for k in pipeline.REQUIRED if k not in files]
    if missing and "video" not in files:  # video varsa eksikler videodan tamamlanır
        raise HTTPException(400, f"Eksik fotoğraf: {', '.join(missing)}")
    return files


def _start_job(files: dict) -> dict:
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


_VALID_RID = re.compile(r"^[A-Za-z0-9_-]+$")


@app.get("/api/runs/{rid}/{name}")
def run_file(rid: str, name: str):
    if name not in ("model.glb", "meta.json", "texture.jpg") or not _VALID_RID.fullmatch(rid):
        raise HTTPException(404)
    p = RUNS / rid / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/assets/region-pbr.png")
def region_pbr_asset():
    from .uvmap import get_region_pbr_path

    return FileResponse(get_region_pbr_path(), media_type="image/png")


@app.delete("/api/runs/{rid}")
def delete_run(rid: str):
    """Kişisel veriyi sil (fotoğraflardan üretilen model ve doku)."""
    if not _VALID_RID.fullmatch(rid):
        raise HTTPException(400)
    shutil.rmtree(RUNS / rid, ignore_errors=True)
    JOBS.pop(rid, None)
    return JSONResponse({"deleted": rid})


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
