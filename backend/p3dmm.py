"""Pixel3DMM (Giebenhain ve ark., ICLR 2026; CC BY-NC 4.0, ticari olmayan kullanım) ile piksel başına
yüzey normali ve FLAME UV koordinatı tahmini.

Normaller FLAME (baş) koordinatlarındadır: modelin köşe normalleriyle doğrudan karşılaştırılır (kamera
dönüşü gerekmez). UV tahmini Pixel3DMM'in köşe başına FLAME UV'sine (assets/flame_uv_coords.npy) göredir;
her yüz pikseli için modelde karşılık gelen yüzey noktası bulunur (burun dahil yoğun eşleşme).

Kaynak kod assets/pixel3dmm_src/repo altında, ağırlıklar assets/models/pixel3dmm/ altındadır; yoksa
available() False döner ve akış bu adım olmadan çalışır.
"""
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import ASSETS

SRC = ASSETS / "pixel3dmm_src" / "repo"
CKPT = {"normals": ASSETS / "models" / "pixel3dmm" / "normals.ckpt",
        "uv_map": ASSETS / "models" / "pixel3dmm" / "uv.ckpt"}
SIZE = 512
CROP_SCALE = 1.42  # Pixel3DMM ön işlemesi: yüz kutusu kare yapılıp 1.42 ile büyütülür

_models = {}
_failed = set()  # yüklenemeyen model her istekte yeniden denenmesin


def available(kind="normals") -> bool:
    return (kind not in _failed and (SRC / "src" / "pixel3dmm").exists() and CKPT[kind].exists()
            and torch.cuda.is_available())


def _import():
    src = str(SRC / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    if "pixel3dmm.env_paths" not in sys.modules:  # özgün modül ortam değişkeni/.env ister
        m = types.ModuleType("pixel3dmm.env_paths")
        m.CODE_BASE = str(SRC)
        m.PREPROCESSED_DATA = m.TRACKING_OUTPUT = str(SRC)
        for k, v in dict(head_template="head_template.obj", head_template_color="head_template_color.obj",
                         VALID_VERTICES_WIDE_REGION="uv_valid_verty_noEyes_debug.npy",
                         VALID_VERTS_UV_MESH="uv_valid_verty.npy", VERTEX_WEIGHT_MASK="flame_vertex_weights.npy",
                         EYE_MASK="uv_mask_eyes.png", FLAME_UV_COORDS="flame_uv_coords.npy",
                         VALID_VERTS_NARROW="uv_valid_verty_noEyes.npy",
                         VALID_VERTS="uv_valid_verty_noEyes_noEyeRegion_debug_wEars.npy").items():
            setattr(m, k, str(SRC / "assets" / v))
        m.CKPT_UV_PRED, m.CKPT_N_PRED = str(CKPT["uv_map"]), str(CKPT["normals"])
        sys.modules["pixel3dmm.env_paths"] = m
    try:  # _build_dino yalnız ProxyError yakalamak için içe aktarır; ağ isteği yapılmaz
        import requests  # noqa: F401
    except ImportError:
        r = types.ModuleType("requests")
        r.exceptions = types.SimpleNamespace(ProxyError=type("ProxyError", (Exception,), {}))
        sys.modules["requests"] = r
    from pixel3dmm.lightning.p3dmm_system import system
    return system


def _model(kind):
    try:
        return _load(kind)
    except Exception:
        _failed.add(kind)
        raise


def _load(kind):
    if kind not in _models:
        import timm

        system = _import()
        orig = timm.create_model

        def create_no_download(name, pretrained=False, **kw):  # omurga ağırlıkları kontrol noktasında
            return orig(name, pretrained=False, **kw)

        # weights_only=True: yalnız tensörler ve omegaconf yapılandırması okunur (pickle kod çalıştırmaz)
        import collections
        import typing
        from omegaconf import DictConfig, ListConfig
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode, BooleanNode, FloatNode, IntegerNode, StringNode

        safe = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, StringNode, IntegerNode, FloatNode,
                BooleanNode, typing.Any, dict, list, int, float, str, collections.defaultdict]
        with torch.serialization.safe_globals(safe):
            ck = torch.load(str(CKPT[kind]), map_location="cpu", weights_only=True, mmap=True)
        timm.create_model = create_no_download
        try:
            sysm = system(ck["hyper_parameters"]["cfg"])
        finally:
            timm.create_model = orig
        sd = {k[4:]: v for k, v in ck["state_dict"].items() if k.startswith("net.")}
        missing, unexpected = sysm.net.load_state_dict(sd, strict=False)
        # dir_norm_uv / uv_enc_mlp yalnız bakış yönü girdili başka bir forward yolunda kullanılır
        missing = [k for k in missing if not k.startswith(("dir_norm_uv.", "uv_enc_mlp."))]
        if missing:
            raise RuntimeError(f"Pixel3DMM {kind}: eksik ağırlıklar {missing[:5]}")
        _models[kind] = sysm.net.eval().cuda()
        del ck, sd
    return _models[kind]


def crop_box(lmk, W, H):
    """MediaPipe yüz noktalarından Pixel3DMM kırpmasına benzer kare kutu: (x0, y0, kenar)."""
    x0, y0 = lmk[:, 0].min(), lmk[:, 1].min()
    x1, y1 = lmk[:, 0].max(), lmk[:, 1].max()
    side = max(x1 - x0, y1 - y0) * CROP_SCALE
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, side


def _crop(img, box):
    x0, y0, side = box
    s = SIZE / side
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def crop_mask(mask, box):
    """Görüntü boyutundaki ikili maskeyi 512 kırpmaya taşır."""
    x0, y0, side = box
    s = SIZE / side
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(mask.astype(np.uint8), M, (SIZE, SIZE), flags=cv2.INTER_NEAREST) > 0


@torch.no_grad()
def predict(img: np.ndarray, lmk: np.ndarray, kinds=("normals", "uv_map")):
    """img RGB uint8, lmk (478,>=2) piksel. Döndürür: {'box': (x0,y0,kenar), 'normals': (512,512,3) FLAME
    çerçevesinde birim normal, 'uv_map': (512,512,2) [0,1]}."""
    H, W = img.shape[:2]
    box = crop_box(lmk, W, H)
    crop = _crop(img, box).astype(np.float32) / 255.0
    x = torch.from_numpy(crop)[None, None].cuda()
    out = {"box": box}
    for kind in kinds:
        net = _model(kind)
        o, _ = net({"tar_rgb": x})
        om, _ = net({"tar_rgb": torch.flip(x, dims=[3])})
        p = o[kind][0, 0].float()
        pm = torch.flip(om[kind][0, 0].float(), dims=[2])
        pm[0] *= -1
        if kind == "uv_map":
            pm[0] += 2 * 0.0075
            p = (p + pm) / 2
            uv = (p[:2] + 1) / 2
            # flame_uv_coords.npy ile v ekseni ters (oturtulmuş modelle doğrulandı: medyan fark 0.42 -> 0.011)
            out[kind] = torch.stack([uv[0], 1 - uv[1]], -1).cpu().numpy()
        else:
            p = (p + pm) / 2
            p = p / p.norm(dim=0, keepdim=True).clamp_min(1e-6)
            # Pixel3DMM saklama düzeni -> FLAME çerçevesi (tracker'daki çözme ile aynı): (n0, -n2, -n1)
            out[kind] = torch.stack([p[0], -p[2], -p[1]], -1).cpu().numpy()
    return out


def wanted_kinds():
    """Kayıp ağırlığı sıfır olan tahmin modeli yüklenmez (UV modeli 2,2 GB)."""
    from . import fit

    w = {"normals": fit.P3D_NORMAL_W, "uv_map": fit.P3D_UV_W}
    return tuple(k for k in CKPT if w[k] > 0 and available(k))


def warmup(log=print):
    t = time.time()
    for k in wanted_kinds():
        _model(k)
    log(f"Pixel3DMM yüklendi: {time.time() - t:.1f} sn")
