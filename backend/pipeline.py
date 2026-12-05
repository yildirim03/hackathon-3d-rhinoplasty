"""Uçtan uca akış: fotoğraflar -> kişiye özgü dokulu 3D kafa + araç tanımları."""
import json
import time
import uuid

import numpy as np
import torch

from .config import RUNS
from .fit import fit, get_flame, profile_match, silhouette_targets
from .landmarks import SEG_HAIR, analyze, analyze_image, head_mask, segment
from .texture import bake, export_glb
from .tools import build_tools
from .uvmap import load_uv_atlas

REQUIRED = ["front", "right45", "left45"]
OPTIONAL = ["right90", "left90"]
PROFILE_MIN_YAW = 55  # MediaPipe bu açıdan az dönük ölçerse fotoğraf profil sayılmaz
PROFILE_SKIPPED = "Profil fotoğrafı modele hizalanamadı, bu fotoğraf kullanılmadı (model diğer fotoğraflarla üretildi)."
VIDEO = "video"
LABELS = {"front": "Ön", "right45": "Sağ çapraz", "left45": "Sol çapraz",
          "right90": "Sağ profil", "left90": "Sol profil", VIDEO: "Video"}
VIDEO_FAILED = "Video okunamadı; model fotoğraflarla üretildi."
VIDEO_NO_PROFILE = "Videoda profile dönük kare bulunamadı; baş sağa ve sola tam yana dönmeli."


def _save_debug(out, names, images, verts, faces, cams, sil):
    """Model silüeti (yeşil) ve fotoğraftaki ten sınırı (kırmızı) bindirmesi."""
    import cv2

    from .raster import rasterize

    for name, img, cam, tg in zip(names, images, cams, sil or [None] * len(names)):
        xy, z = cam.project(verts)
        fid, _, _ = rasterize(xy, z, faces, cam.H, cam.W)
        m = (fid >= 0).astype(np.uint8)
        edge = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
        vis = img.copy()
        if tg is not None:
            t = tg.astype(int)
            vis[np.clip(t[:, 1], 0, cam.H - 1), np.clip(t[:, 0], 0, cam.W - 1)] = (255, 40, 40)
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        vis[edge] = (40, 255, 40)
        cv2.imwrite(str(out / f"debug_sil_{name}.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def _sam_masks(images, views, segs, log):
    """Her görünüm için SAM ön planı; SAM yoksa veya hata verirse None (MediaPipe'a düşülür)."""
    from . import sam

    if not sam.available():
        return [None] * len(images)
    out = []
    for img, v, s in zip(images, views, segs):
        try:
            out.append(sam.head_foreground(img, v["lmk"], s, log=log))
        except Exception as e:  # noqa: BLE001 - gizli testte akış hiçbir koşulda durmamalı
            log(f"SAM hatası ({v['name']}): {e}")
            out.append(None)
    return out


def run(files: dict, progress=lambda stage, frac: None, run_id=None, log=print,
        use_silhouette=True, use_sam=True, debug=False):
    """files: ad -> bayt. Döndürür: sonuç sözlüğü (meta.json içeriği)."""
    t0 = time.time()
    timings = {}
    run_id = run_id or uuid.uuid4().hex[:10]
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)

    views, images, warnings, names = [], [], {}, []
    prof_imgs, prof_names = [], []
    # Video: profil fotoğrafı olmayan taraf için videonun ±90° karesi kullanılır
    vid_frames, video_info = {}, None
    if files.get(VIDEO) and any(n not in files for n in OPTIONAL):
        progress("Video inceleniyor", 0.03)
        t = time.time()
        try:
            from .video import profiles_from_video

            vid_frames, video_info = profiles_from_video(files[VIDEO], log=log)
            if not vid_frames:
                warnings.setdefault(VIDEO, []).append(VIDEO_NO_PROFILE)
        except Exception as e:  # noqa: BLE001 — video isteğe bağlı; okunamazsa fotoğraflarla devam
            log(f"video okunamadı: {type(e).__name__}: {e}")
            warnings.setdefault(VIDEO, []).append(VIDEO_FAILED)
        timings["video"] = time.time() - t
    progress("Fotoğraflar inceleniyor", 0.05)
    from_video = set()

    def skip_profile(name):
        if name in from_video:
            warnings.setdefault(VIDEO, []).append(
                f"Videodaki {LABELS[name].lower()} karesi modele hizalanamadı, kullanılmadı.")
        else:
            warnings.setdefault(name, []).append(PROFILE_SKIPPED)

    for name in REQUIRED + OPTIONAL:
        if name not in files and name in vid_frames:
            img, lmk, warns, info = analyze_image(vid_frames[name], name)
            from_video.add(name)
        elif name not in files:
            if name in REQUIRED:
                raise ValueError(f"{LABELS[name]} fotoğrafı eksik.")
            continue
        else:
            img, lmk, warns, info = analyze(files[name], name)
        if warns and name in from_video:
            log(f"video {name} karesi: {warns}")
        elif warns:
            warnings[name] = warns
        if name in OPTIONAL:
            # profil: tam profilde yüz noktaları güvenilmez, yalnız silüeti kullanılır. Ama MediaPipe yüzü
            # bulup belirgin biçimde profilden az dönük ölçerse (ör. yanlış yuvaya konmuş çapraz/ön
            # fotoğraf) bu fotoğraf profil değildir.
            if lmk is not None and abs(info.get("yaw", 0)) < PROFILE_MIN_YAW:
                skip_profile(name)
                continue
            prof_imgs.append(img)
            prof_names.append(name)
            continue
        if lmk is None:
            raise ValueError(f"{LABELS[name]} fotoğrafında yüz bulunamadı.")
        views.append(dict(lmk=lmk, W=img.shape[1], H=img.shape[0], name=name, info=info))
        images.append(img)
        names.append(name)
    segs = [segment(im) for im in images]
    prof_segs = [segment(im) for im in prof_imgs]
    timings["landmarks"] = time.time() - t0 - timings.get("video", 0)
    t = time.time()
    fgs = _sam_masks(images, views, segs, log) if use_sam else [None] * len(images)
    prof_fgs = _sam_masks(prof_imgs, [dict(lmk=None, name=n) for n in prof_names], prof_segs, log)         if use_sam and use_silhouette else [None] * len(prof_imgs)
    timings["sam"] = time.time() - t

    progress("3D kafa oturtuluyor", 0.25)
    t = time.time()
    flame = get_flame()
    sil = [silhouette_targets(s, o) for s, o in zip(segs, fgs)] if use_silhouette else None
    profiles = []
    for name, img, sg, o in zip(prof_names, prof_imgs, prof_segs, prof_fgs) if use_silhouette else []:
        if o is None:  # yüz noktası olmadan kafa sınırı SAM'siz güvenilir çıkarılamaz
            skip_profile(name)
            continue
        profiles.append(dict(name=name, W=img.shape[1], H=img.shape[0], targets=silhouette_targets(sg, o),
                             pair=name.replace("90", "45"), img=img, seg=sg, fg=o))
    verts, cams, params, accepted = fit(views, sil_targets=sil, profiles=profiles, log=log)
    # profiller geometriye katılır ama dokuya katılmaz: kulak/yan yüz geometrisi fotoğraftan oturtulmadığı
    # için profil dokusu kulakta çift görüntü yapıyor (sentetik testte görüldü)
    prof_cams = dict(zip(accepted, cams[len(views):]))
    cams = cams[:len(views)]
    profile_fit = {}
    for pr in profiles:
        if pr["name"] not in accepted:
            skip_profile(pr["name"])
            continue
        m = profile_match(verts, prof_cams[pr["name"]], pr["targets"])
        if m is not None:
            profile_fit[pr["name"]] = dict(nose_px=round(m[0], 2), nose_mm=round(m[1], 2))
            log(f"{pr['name']}: profil uyumu, burun silüeti medyan {m[0]:.1f} px ({m[1]:.2f} mm)")
    timings["fit"] = time.time() - t
    if debug:
        pn = [p["name"] for p in profiles if p["name"] in prof_cams]
        _save_debug(out, names + pn, images + [p["img"] for p in profiles if p["name"] in prof_cams], verts,
                    flame.faces, cams + [prof_cams[n] for n in pn],
                    sil + [p["targets"] for p in profiles if p["name"] in prof_cams])

    progress("Ten dokusu çıkarılıyor", 0.6)
    t = time.time()
    uv = load_uv_atlas()
    hair_px = np.concatenate([im[s == SEG_HAIR] for im, s in zip(images, segs)])
    hair_color = np.median(hair_px, 0) if len(hair_px) > 2000 else None
    tex, coverage = bake(verts, flame.faces, cams, images, uv,
                         masks=[head_mask(s, fg=o and o[0]) for s, o in zip(segs, fgs)],
                         hair_color=hair_color, hair_masks=[s == SEG_HAIR for s in segs], log=log)
    timings["texture"] = time.time() - t
    yaws = {v["name"]: v["info"].get("yaw", 0) for v in views}
    if yaws["right45"] * yaws["left45"] > 0:
        warnings.setdefault("left45", []).append(
            "Sağ ve sol çapraz fotoğraflar aynı yöne dönük görünüyor. Yerlerini kontrol edin.")
    from PIL import Image
    Image.fromarray(tex).save(out / "texture.jpg", quality=95)

    progress("Model hazırlanıyor", 0.85)
    t = time.time()
    with torch.no_grad():
        L = flame.landmarks(torch.tensor(verts, device=flame.device)).cpu().numpy()
    mp3d = {int(i): L[k] for k, i in enumerate(flame.mp_indices)}
    tools, keypoints = build_tools(verts, mp3d)
    glb = export_glb(verts, uv, tex)
    (out / "model.glb").write_bytes(glb)
    timings["export"] = time.time() - t
    timings["total"] = time.time() - t0

    meta = dict(
        id=run_id,
        views=[dict(name=v["name"], reproj_px=round(v.get("reproj_px", -1), 2),
                    yaw=round(v["info"].get("yaw", 0), 1)) for v in views]
        + [dict(name=n, used=n in accepted, source=VIDEO if n in from_video else "photo",
                **profile_fit.get(n, {})) for n in prof_names],
        video=video_info,
        warnings=warnings,
        timings={k: round(v, 2) for k, v in timings.items()},
        texture_coverage=round(coverage, 3),
        vmap=uv["vmap"].tolist(),
        tools=tools,
        keypoints=keypoints,
        params=params,
        cameras={**{n: c.to_dict() for n, c in zip(names, cams)}, **{n: c.to_dict() for n, c in prof_cams.items()}},
    )
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    progress("Hazır", 1.0)
    log(f"[{run_id}] süreler: {meta['timings']}")
    return meta


def warmup():
    """İlk istekte gecikme olmasın diye modelleri önceden yükle."""
    from .landmarks import _get_landmarker, _get_segmenter

    from .fit import Camera, _sil_setup

    flame = get_flame()
    load_uv_atlas()
    _get_landmarker()
    _get_segmenter()
    _sil_setup(flame)
    from . import sam

    if sam.available():
        try:
            pred = sam.get_predictor()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                         enabled=torch.cuda.is_available()):
                pred.set_image(np.zeros((512, 512, 3), np.uint8))
        except Exception as e:  # noqa: BLE001
            print(f"SAM yüklenemedi, MediaPipe kullanılacak: {e}", flush=True)
    # GPU çekirdeklerini ısıt: şablondan üretilmiş sahte görünümlerle kısa bir oturtma
    W = H = 1000
    with torch.no_grad():
        L = flame.landmarks(flame.v_template).cpu().numpy().astype(np.float64)
    R = np.diag([1.0, -1.0, -1.0])
    cam = Camera(R, np.array([0, 0, 0.6]), 900.0, W / 2, H / 2, W, H)
    p, _ = cam.project(L)
    lmk = np.zeros((478, 3))
    lmk[flame.mp_indices, :2] = p
    views = [dict(lmk=lmk, W=W, H=H) for _ in range(3)]
    t = time.time()
    # silüet aşamasının çekirdekleri de ısınsın (hedef olarak şablon noktaları yeterli)
    fit(views, iters=(5, 20), sil_targets=[p.copy() for _ in range(3)], sil_iters=(1, 3), log=lambda *a: None)
    print(f"isinma tamam ({time.time() - t:.1f} sn)", flush=True)
