"""Uçtan uca akış: fotoğraflar -> kişiye özgü dokulu 3D kafa + araç tanımları."""
import json
import time
import uuid

import numpy as np
import torch

from .config import NOSE_CHECKPOINT, RUNS
from .head_contour import rear_skin_outline
from .fit import fit, get_flame, profile_match, silhouette_targets
from .landmarks import PROFILE_MIN_YAW, SEG_HAIR, analyze, head_mask, segment
from .texture import bake, export_glb
from .tools import build_tools
from .uvmap import load_uv_atlas

REQUIRED = ["front", "right45", "left45"]
OPTIONAL = ["right90", "left90"]
PROFILE_SKIPPED = "Profil fotoğrafı modele hizalanamadı, bu fotoğraf kullanılmadı (model diğer fotoğraflarla üretildi)."
VIDEO = "video"
LABELS = {"front": "Ön", "right45": "Sağ çapraz", "left45": "Sol çapraz",
          "right90": "Sağ profil", "left90": "Sol profil", VIDEO: "Video"}
VIDEO_FAILED = "Video okunamadı; model fotoğraflarla üretildi."


VIEW_PITCH_MAX = 15.0
# profil fotoğraflarındaki burun dış hattına son ince oturtma: sırt kamburu / uç üstü çukuru (backend/profile_carve.py)
PROFILE_CARVE = True
# alt yüz (dudak/çene) profil hattı oturtması; ön fotoğrafın dudak/çene noktaları korunur
LOWER_CARVE = True
NOSE_SMOOTH = True  # oymalardan sonra burun yüzeyindeki köşe köşe yumruları yumuşat (profil korumalı)
MP_LOWER_FACE = [0, 17, 37, 267, 39, 269, 61, 291, 84, 314, 181, 405, 152, 148, 377, 176, 400, 199, 175]
# Model âdem elmasının biraz altından kesilir: çene ucunun (yüz maskesinin orta hattaki en alt noktası)
# bu kadar altı. Âdem elması çenenin ~5-6 cm altında; FLAME boynu ~9,5 cm aşağı, köprücük kemiğine iniyordu.
NECK_CUT_BELOW_CHIN = 0.055  # m; None: kesme


def _neck_cut_y(verts):
    if NECK_CUT_BELOW_CHIN is None:
        return None
    from .flame import load_masks

    face = load_masks()["face"]
    P = verts[face]
    mid = np.abs(P[:, 0] - np.median(P[:, 0])) < 0.01
    return float(P[mid, 1].min() - NECK_CUT_BELOW_CHIN)


# Kulak herkeste şablon FLAME kulağı: profil kulağına ölçek+kaydırma oturtması (backend/ear_fit.py) kulak kökünde
# kafa derisinden taşan ince kanat bırakabiliyordu (ahmet: kulak üstünde yay); kulak dokusu da artık fotoğraftan değil.
EAR_FIT = False
# Şablon kulak görüntüleyicide genelde geride duruyor (kullanıcı geri bildirimi): kulak ileri (+z) kaydırılır,
# kulak çevresindeki kafa derisi EAR_SHIFT_FALL_MM içinde yumuşakça eşlik eder (yırtık/basamak olmaz).
EAR_SHIFT_MM = 2.5
EAR_SHIFT_FALL_MM = 14.0


def _shift_ears(verts, mm=EAR_SHIFT_MM, fall=EAR_SHIFT_FALL_MM):
    from scipy.spatial import cKDTree

    from .flame import load_masks

    m = load_masks()
    ear = np.zeros(len(verts), bool)
    ear[m["left_ear"]] = True
    ear[m["right_ear"]] = True
    d = cKDTree(verts[ear] * 1000.0).query(verts * 1000.0)[0]
    u = np.clip(1.0 - d / fall, 0.0, 1.0)
    w = np.where(ear, 1.0, u * u * (3 - 2 * u))
    out = verts.copy()
    out[:, 2] += (w * mm / 1000.0).astype(verts.dtype)
    return out


def _photo_pitch(cams) -> float:
    """Fotoğraflardaki baş duruşu: FLAME ileri ekseninin kamera yatayına göre eğimi (derece, + yukarı), kameralar
    arası medyan. Görüntüleyici modeli bu duruşla gösterir; FLAME'in kendi ekseniyle gösterince kişi fotoğrafa göre
    çenesini kaldırmış görünüyor, burun ucu olduğundan yukarıda sanılıyordu (laz: tüm kameralarda -2..-6°)."""
    el = []
    for c in cams:
        fw = np.asarray(c.R) @ np.array([0.0, 0.0, 1.0])
        el.append(float(np.degrees(np.arcsin(np.clip(-fw[1], -1.0, 1.0)))))
    if not el:
        return 0.0
    return round(float(np.clip(np.median(el), -VIEW_PITCH_MAX, VIEW_PITCH_MAX)), 2)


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


def _depth_maps(images, views, log):
    """Her görünüm için sıkı yüz derinlik haritası; depth_cue yoksa/başarısızsa None."""
    from . import depth_cue

    if not depth_cue.available():
        return None
    out = []
    for img, v in zip(images, views):
        try:
            out.append(depth_cue.face_depth_map(img, v["lmk"], log=log))
        except Exception as e:  # noqa: BLE001 - derinlik ipucu isteğe bağlı, akışı durdurmaz
            log(f"derinlik hatası ({v['name']}): {e}")
            out.append(None)
    return out


# Pixel3DMM normal + UV tahmini (backend/p3dmm.py, CC BY-NC). Ağırlıklar yoksa ya da hata verirse atlanır.
USE_P3D = True


def _p3d_predict(images, views, segs, log):
    from . import p3dmm
    from .landmarks import SEG_FACE

    kinds = p3dmm.wanted_kinds()
    if not kinds:
        return
    for img, v, sg in zip(images, views, segs):
        try:
            out = p3dmm.predict(img, v["lmk"], kinds)
            out["mask"] = p3dmm.crop_mask(sg == SEG_FACE, out["box"])
            v["p3d"] = out
        except Exception as e:  # noqa: BLE001 - isteğe bağlı adım akışı durdurmamalı
            log(f"Pixel3DMM hatası ({v['name']}): {e}")


def _profile_p3d_uv(img, seg, log, name):
    """Yüz noktası bulunamayan (tam) profilde Pixel3DMM UV eşleşmeleri: kırpma kutusu yüz teni maskesinden.
    Döndürür (FLAME üçgeni, barisentrik, piksel) ya da None."""
    from . import p3dmm
    from .fit import _p3d_uv_corr
    from .landmarks import SEG_FACE

    if "uv_map" not in p3dmm.wanted_kinds():
        return None
    try:
        face = seg == SEG_FACE
        ys, xs = np.nonzero(face)
        if len(xs) < 500:
            return None
        out = p3dmm.predict(img, np.array([[xs.min(), ys.min()], [xs.max(), ys.max()]], np.float64), ("uv_map",))
        out["mask"] = p3dmm.crop_mask(face, out["box"])
        f, b, px = _p3d_uv_corr(out, get_flame())
        return (f, b, px) if len(f) >= 300 else None
    except Exception as e:  # noqa: BLE001 - isteğe bağlı adım akışı durdurmamalı
        log(f"{name}: Pixel3DMM profil eşleşmesi hatası: {e}")
        return None


def _orient_video_profiles(files, views, from_video, log):
    """Videodan gelen profiller autopose kuralıyla adlandırılır (sağa dönüş yaw < 0). Çapraz fotoğraflar
    elle ters kuralla yüklenmişse (sağ çapraz yaw > 0), profil kendi çaprazıyla aynı yöne bakmalı:
    video profillerinin yuvaları değiştirilir. Pipeline profili çaprazına göre hizaladığı için önemli."""
    yaw = {v["name"]: v["info"].get("yaw", 0) for v in views if v["name"] not in from_video}
    r, l = yaw.get("right45"), yaw.get("left45")
    flipped = (r is not None and r > 15) or (r is None and l is not None and l < -15)
    vids = [n for n in OPTIONAL if n in from_video]
    if not flipped or not vids:
        return
    a, b = OPTIONAL
    if len(vids) == 2:
        files[a], files[b] = files[b], files[a]
    else:
        src = vids[0]
        dst = b if src == a else a
        if dst in files:  # karşı yuvada fotoğraf var: yanlış yöndeki video karesi kullanılmaz
            files.pop(src)
            from_video.discard(src)
            return
        files[dst] = files.pop(src)
        from_video.discard(src)
        from_video.add(dst)
    log("video: çapraz fotoğraflar ters yön kuralıyla yüklenmiş, video profillerinin yuvaları değiştirildi")


MAX_EXTRA_VIEWS = 6  # ek fotoğraf + video destek karesi üst sınırı (süre: her biri ~2-4 sn)


def _slot_of(name: str) -> str:
    """'right90_v' / 'right45_2' -> 'right90' / 'right45' (ek görünümün ait olduğu açı)."""
    return name.split("_")[0]


def _add_extra_views(files, from_video, views, images, names, prof_imgs, prof_names, prof_lmks, log):
    """Zorunlu/isteğe bağlı yuvaların dışındaki görünümler: kullanıcının fazladan yüklediği fotoğraflar
    ('extra_*', açısı otomatik bulunur) ve videonun destek kareleri ('<yuva>_v'). 45°/ön açılar yüz noktalı
    görünüm, profiller profil görünümü olarak oturtmaya katılır; yuvadaki fotoğrafın yerine geçmezler."""
    from .autopose import classify
    from .landmarks import detect, load_image, quality

    keys = sorted(k for k in files if k not in REQUIRED + OPTIONAL and k not in ("video", "video_name"))
    count = {}
    for k in keys[:MAX_EXTRA_VIEWS]:
        try:
            img = load_image(files[k])
            lmk, M = detect(img)
            if k.endswith("_v"):
                pose = _slot_of(k)
            else:
                pose = classify(img, lmk, M)["pose"]
            if pose is None:
                log(f"ek görünüm {k}: açı bulunamadı, kullanılmadı")
                continue
            warns, info = quality(img, lmk, pose, M)
            if info.get("blocked"):
                log(f"ek görünüm {k}: burun/ağız önü kapalı, kullanılmadı")
                continue
            count[pose] = count.get(pose, 0) + 1
            name = k if k.endswith("_v") else f"{pose}_{count[pose] + 1}"
            if k.endswith("_v"):
                from_video.add(name)
            if pose in OPTIONAL:
                if lmk is not None and abs(info.get("yaw", 0)) < PROFILE_MIN_YAW:
                    log(f"ek görünüm {k}: profil değil (yaw {info.get('yaw')}), kullanılmadı")
                    continue
                prof_imgs.append(img)
                prof_names.append(name)
                prof_lmks.append(lmk)
            elif lmk is not None:
                views.append(dict(lmk=lmk, W=img.shape[1], H=img.shape[0], name=name, info=info))
                images.append(img)
                names.append(name)
            else:
                continue
            log(f"ek görünüm {k} -> {name}")
        except Exception as e:  # noqa: BLE001 - ek görünüm isteğe bağlı; bozuksa atlanır
            log(f"ek görünüm {k} atlandı: {e}")
    if len(keys) > MAX_EXTRA_VIEWS:
        log(f"ek görünüm sınırı: {len(keys) - MAX_EXTRA_VIEWS} görünüm kullanılmadı")


def run(files: dict, progress=lambda stage, frac: None, run_id=None, log=print,
        use_silhouette=True, use_sam=True, debug=False, nose_checkpoint=None, use_learned_nose=True):
    """files: ad -> bayt. Döndürür: sonuç sözlüğü (meta.json içeriği)."""
    t0 = time.time()
    timings = {}
    nose_model = None
    if use_learned_nose and use_silhouette:
        checkpoint = nose_checkpoint
        if checkpoint is None and NOSE_CHECKPOINT.is_file():
            checkpoint = NOSE_CHECKPOINT
        if checkpoint is not None:
            from .learned_nose import load_checkpoint

            nose_model = load_checkpoint(checkpoint)
    run_id = run_id or uuid.uuid4().hex[:10]
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)

    video_info, from_video = None, set()
    if "video" in files:
        progress("Video inceleniyor", 0.03)
        t = time.time()
        files = dict(files)
        vdata, vname = files.pop("video"), files.pop("video_name", "video.mp4")
        try:
            from .video import frames_for_slots

            got, video_info = frames_for_slots(vdata, have=[k for k in files], name=vname, log=log)
            files.update(got)
            from_video = set(got)
        except Exception as e:  # noqa: BLE001 - video bonus; bozuksa fotoğraflarla devam
            log(f"video hatası: {e}")
            video_info = dict(error="Video okunamadı, yalnız fotoğraflar kullanıldı.")
        timings["video"] = time.time() - t
    files.pop("video_name", None)

    progress("Fotoğraflar inceleniyor", 0.05)
    t_land = time.time()
    views, images, warnings, names = [], [], {}, []
    prof_imgs, prof_names, prof_lmks = [], [], []
    if video_info and video_info.get("error"):
        warnings[VIDEO] = [VIDEO_FAILED]

    def skip_profile(name):
        if name in from_video:
            warnings.setdefault(VIDEO, []).append(
                f"Videodaki {LABELS.get(_slot_of(name), name).lower()} karesi modele hizalanamadı, kullanılmadı.")
        elif name in OPTIONAL:
            warnings.setdefault(name, []).append(PROFILE_SKIPPED)
        else:  # ek (destekleyici) fotoğraf: uyarı yerine günlük
            log(f"ek görünüm {name} hizalanamadı, kullanılmadı")

    for name in REQUIRED + OPTIONAL:
        if name == OPTIONAL[0]:
            _orient_video_profiles(files, views, from_video, log)
        if name not in files:
            if name in REQUIRED:
                raise ValueError(f"{LABELS[name]} fotoğrafı eksik" + (" ve videoda bu açı bulunamadı." if video_info else "."))
            continue
        img, lmk, warns, info = analyze(files[name], name)
        if warns and name in from_video:
            log(f"video {name} karesi: {warns}")
        elif warns:
            warnings[name] = warns
        if info.get("blocked"):
            # burun/ağız önünde el veya cisim: zorunlu fotoğrafta model kişiye benzemez, üretme.
            # Profil isteğe bağlı olduğu için yalnız atlanır; video karesi otomatik seçildiğinden ve
            # hatalı ret 10 dk'lık testi boşa çıkaracağından video karelerinde yalnız günlüğe yazılır.
            if name in OPTIONAL:
                warnings.setdefault(name, []).append("Bu profil fotoğrafı kullanılmadı.")
                continue
            if name not in from_video:
                raise ValueError(f"{LABELS[name]} fotoğrafında burun veya ağız önünde el ya da bir cisim var. "
                                 "Yüzünüz açıkta olacak şekilde tekrar çekin.")
            log(f"video {name} karesinde burun/ağız önü kapalı görünüyor (oran {info.get('occlusion')})")
        if name in OPTIONAL:
            # profil: tam profilde yüz noktaları güvenilmez, yalnız silüeti kullanılır. Ama MediaPipe yüzü
            # bulup belirgin biçimde profilden az dönük ölçerse (ör. yanlış yuvaya konmuş çapraz/ön
            # fotoğraf) bu fotoğraf profil değildir.
            if lmk is not None and abs(info.get("yaw", 0)) < PROFILE_MIN_YAW:
                skip_profile(name)
                continue
            prof_imgs.append(img)
            prof_names.append(name)
            prof_lmks.append(lmk)
            continue
        if lmk is None:
            raise ValueError(f"{LABELS[name]} fotoğrafında yüz bulunamadı.")
        views.append(dict(lmk=lmk, W=img.shape[1], H=img.shape[0], name=name, info=info))
        images.append(img)
        names.append(name)
    _add_extra_views(files, from_video, views, images, names, prof_imgs, prof_names, prof_lmks, log)
    segs = [segment(im) for im in images]
    prof_segs = [segment(im) for im in prof_imgs]
    timings["landmarks"] = time.time() - t_land
    t = time.time()
    fgs = _sam_masks(images, views, segs, log) if use_sam else [None] * len(images)
    prof_fgs = _sam_masks(prof_imgs, [dict(lmk=None, name=n) for n in prof_names], prof_segs, log)         if use_sam and use_silhouette else [None] * len(prof_imgs)
    timings["sam"] = time.time() - t
    if USE_P3D and use_silhouette:
        t = time.time()
        _p3d_predict(images, views, segs, log)
        timings["p3dmm"] = time.time() - t

    t = time.time()
    from . import fit as fit_mod

    depth_maps = _depth_maps(images, views, log) if fit_mod.DEPTH_CUE and use_silhouette else None
    timings["depth"] = time.time() - t

    progress("3D kafa oturtuluyor", 0.25)
    t = time.time()
    flame = get_flame()
    sil = [silhouette_targets(s, o) for s, o in zip(segs, fgs)] if use_silhouette else None
    profiles = []
    for name, img, sg, o, pl in zip(prof_names, prof_imgs, prof_segs, prof_fgs, prof_lmks) if use_silhouette else []:
        tg = silhouette_targets(sg, o)
        if tg is None or len(tg) < 80:
            skip_profile(name)
            continue
        rear_tg = rear_skin_outline(sg, o[0]) if o is not None else None
        p3d_uv = _profile_p3d_uv(img, sg, log, name) if pl is None and USE_P3D else None
        profiles.append(dict(name=name, W=img.shape[1], H=img.shape[0], targets=tg,
                             rear_targets=rear_tg, pair=_slot_of(name).replace("90", "45"), img=img, seg=sg, fg=o, lmk=pl,
                             p3d_uv=p3d_uv))
    verts, cams, params, accepted = fit(views, sil_targets=sil, profiles=profiles, depth_maps=depth_maps, log=log)
    # profiller geometriye katılır ama dokuya katılmaz: kulak/yan yüz geometrisi fotoğraftan oturtulmadığı
    # için profil dokusu kulakta çift görüntü yapıyor (sentetik testte görüldü)
    prof_cams = dict(zip(accepted, cams[len(views):]))
    cams = cams[:len(views)]
    nose_refinement = None
    if nose_model is not None:
        from .flame import load_masks
        from .learned_nose import predict_nose
        from .nose_validation import select_nose_correction

        masks = load_masks()
        angle_images = {**dict(zip(names, images)), **dict(zip(prof_names, prof_imgs))}
        angle_cams = {**dict(zip(names, cams)), **prof_cams}
        outlines = dict(zip(names, sil)) if sil is not None else {}
        outlines.update({pr["name"]: pr["targets"] for pr in profiles if pr["name"] in prof_cams})

        def accepted_profile_errors(mesh):
            scores = {}
            for name, cam in prof_cams.items():
                match = profile_match(mesh, cam, outlines[name])
                if match is not None:
                    scores[name] = match[1]
            return scores

        candidate = predict_nose(nose_model, verts, flame.faces, masks, angle_images, angle_cams)
        verts, nose_refinement = select_nose_correction(
            verts, candidate, flame, masks, views, angle_cams, outlines, accepted_profile_errors,
            allow_coronal_prior=getattr(nose_model, "version", 1) >= 2)
        if nose_refinement["applied"]:
            with torch.no_grad():
                landmarks = flame.landmarks(torch.as_tensor(verts, device=flame.device)).cpu().numpy()
            for view, cam in zip(views, cams):
                expected = view["lmk"][flame.mp_indices, :2]
                view["reproj_px"] = float(np.linalg.norm(cam.project(landmarks)[0] - expected, axis=1).mean())
        log(f"Eğitilmiş burun düzeltmesi: {nose_refinement}")
    profile_carve = None
    lower_carve = None
    nose_smooth = None
    prof_t = [(pr["name"], prof_cams[pr["name"]], pr["targets"]) for pr in profiles if pr["name"] in prof_cams]
    front_check = None
    if "front" in names:
        from .fit import MP_NOSE

        fi = names.index("front")
        sel = np.isin(flame.mp_indices, list(MP_NOSE))
        tgt = views[fi]["lmk"][flame.mp_indices[sel], :2]

        def front_check(V, cam=cams[fi]):
            """Ön fotoğraftaki burun noktalarına ortalama uzaklık (mm)."""
            with torch.no_grad():
                L = flame.landmarks(torch.as_tensor(V, dtype=torch.float32, device=flame.device)).cpu().numpy()
            px, z = cam.project(L[sel].astype(np.float64))
            return float(np.mean(np.linalg.norm(px - tgt, axis=1) * z / cam.f * 1000))
    if PROFILE_CARVE and prof_cams:
        from .profile_carve import carve_profile_nose

        guard = list(zip(names, cams, sil)) if sil is not None else []
        verts, profile_carve = carve_profile_nose(verts, flame, prof_t, guard, profile_match, log=log,
                                                  front_check=front_check)
        if LOWER_CARVE:
            front_low = None
            if "front" in names:
                fi = names.index("front")
                sel_l = np.isin(flame.mp_indices, MP_LOWER_FACE)
                tgt_l = views[fi]["lmk"][flame.mp_indices[sel_l], :2]

                def front_low(V, cam=cams[fi]):
                    """Ön fotoğraftaki dudak/çene noktalarına ortalama uzaklık (mm)."""
                    with torch.no_grad():
                        L = flame.landmarks(torch.as_tensor(V, dtype=torch.float32, device=flame.device)).cpu().numpy()
                    px, z = cam.project(L[sel_l].astype(np.float64))
                    return float(np.mean(np.linalg.norm(px - tgt_l, axis=1) * z / cam.f * 1000))
            verts, lower_carve = carve_profile_nose(verts, flame, prof_t, guard, profile_match, log=log,
                                                    front_check=front_low, region="lower")
    # yumuşatma profilsiz (yalnız ön + çapraz) yüklemede de çalışır: yumruları yapan serbest ofsetler ve öğrenilmiş
    # burun orada da var; profil yoksa yalnız ön fotoğraf burun noktaları korunur
    if NOSE_SMOOTH and use_silhouette:
        from .profile_carve import smooth_nose

        verts, nose_smooth = smooth_nose(verts, flame, prof_t, profile_match, log=log, front_check=front_check)
    profile_fit = {}
    for pr in profiles:
        if pr["name"] not in accepted:
            skip_profile(pr["name"])
            continue
        m = profile_match(verts, prof_cams[pr["name"]], pr["targets"])
        if m is not None:
            profile_fit[pr["name"]] = dict(nose_px=round(m[0], 2), nose_mm=round(m[1], 2))
            log(f"{pr['name']}: profil uyumu, burun silüeti medyan {m[0]:.1f} px ({m[1]:.2f} mm)")
    ear_fit = None
    if EAR_FIT and prof_cams:
        from .ear_fit import fit_ears
        from .flame import load_masks
        from .config import V_NOSE_TIP

        try:
            verts, ear_fit = fit_ears(verts, flame.faces, load_masks(), prof_cams,
                                      {pr["name"]: pr["seg"] for pr in profiles}, V_NOSE_TIP, log=log,
                                      check_cams=dict(zip(names, cams)), check_segs=dict(zip(names, segs)))
        except Exception as e:  # kulak oturtması isteğe bağlı: hata modeli bozmasın
            log(f"kulak oturtması atlandı: {e}")
    if EAR_SHIFT_MM:
        verts = _shift_ears(verts)
    timings["fit"] = time.time() - t
    if debug:
        pn = [p["name"] for p in profiles if p["name"] in prof_cams]
        _save_debug(out, names + pn, images + [p["img"] for p in profiles if p["name"] in prof_cams], verts,
                    flame.faces, cams + [prof_cams[n] for n in pn],
                    sil + [p["targets"] for p in profiles if p["name"] in prof_cams])

    progress("Ten dokusu çıkarılıyor", 0.6)
    t = time.time()
    uv = load_uv_atlas()
    import cv2

    hair_chunks = []
    erode_k = np.ones((5, 5), np.uint8)
    for im, s in zip(images, segs):
        hm = s == SEG_HAIR
        er = cv2.erode(hm.astype(np.uint8), erode_k) > 0
        sel = er if er.sum() >= 500 else hm
        if sel.any():
            hair_chunks.append(im[sel])
    hair_px = np.concatenate(hair_chunks) if hair_chunks else np.empty((0, 3), np.uint8)
    hair_palette = np.percentile(hair_px, [20, 42, 60], axis=0) if len(hair_px) > 1000 else None
    hair_color = hair_palette[1] if hair_palette is not None else None
    tex_cams, tex_imgs = list(cams), list(images)
    tex_masks = [head_mask(s, fg=o and o[0]) for s, o in zip(segs, fgs)]
    tex_hair = [s == SEG_HAIR for s in segs]
    # hizalanmış profiller burun dokusuna ve yana bakan yüzeye (yanak yanı, şakak, oturtulmuşsa kulak) katılır
    for pr in profiles:
        if pr["name"] in prof_cams:
            tex_cams.append(prof_cams[pr["name"]])
            tex_imgs.append(pr["img"])
            tex_masks.append(head_mask(pr["seg"], erode_px=6, fg=pr["fg"] and pr["fg"][0]))
            tex_hair.append(pr["seg"] == SEG_HAIR)
    tex, coverage = bake(verts, flame.faces, tex_cams, tex_imgs, uv, masks=tex_masks,
                         hair_color=hair_color, hair_palette=hair_palette, hair_masks=tex_hair,
                         nose_only=[False] * len(cams) + [True] * (len(tex_cams) - len(cams)),
                         log=log)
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
    tools, keypoints = build_tools(verts, mp3d, flame.faces)
    glb = export_glb(verts, uv, tex, cut_y=_neck_cut_y(verts))
    (out / "model.glb").write_bytes(glb)
    timings["export"] = time.time() - t
    timings["total"] = time.time() - t0

    meta = dict(
        id=run_id,
        views=[dict(name=v["name"], reproj_px=round(v.get("reproj_px", -1), 2),
                    yaw=round(v["info"].get("yaw", 0), 1), source=VIDEO if v["name"] in from_video else "photo")
               for v in views]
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
        view_pitch=_photo_pitch(list(cams) + list(prof_cams.values())),
    )
    if nose_refinement is not None:
        meta["nose_refinement"] = nose_refinement
    if profile_carve is not None:
        meta["profile_carve"] = profile_carve
    if lower_carve is not None:
        meta["lower_carve"] = lower_carve
    if nose_smooth is not None:
        meta["nose_smooth"] = nose_smooth
    if ear_fit is not None:
        meta["ear_fit"] = ear_fit
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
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
    from . import depth_cue, sam

    from . import fit as fit_mod

    if fit_mod.DEPTH_CUE and depth_cue.available():
        try:
            depth_cue.get_model()
        except Exception as e:  # noqa: BLE001
            print(f"Derinlik modeli yüklenemedi, atlanıyor: {e}", flush=True)

    if sam.available():
        try:
            pred = sam.get_predictor()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                         enabled=torch.cuda.is_available()):
                pred.set_image(np.zeros((512, 512, 3), np.uint8))
        except Exception as e:  # noqa: BLE001
            print(f"SAM yüklenemedi, MediaPipe kullanılacak: {e}", flush=True)
    if USE_P3D:
        from . import p3dmm

        try:
            p3dmm.warmup(log=lambda s: print(s, flush=True))
        except Exception as e:  # noqa: BLE001
            print(f"Pixel3DMM yüklenemedi, bu adım atlanacak: {e}", flush=True)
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
