"""Optional local nose model. Inputs pair each nose crop with the fitted mesh.

Supports both version 1 (5 views, 64x64, 7 fields: nose-v2) and
version 2 (6 views incl. optional calibrated bottom, 96x96 9-ch, 15 fields: nose-v3).
"""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import vertex_normals
from .raster import rasterize

# --- v1 (nose-v2, preserved for backward compatibility and A/B) ---
VIEWS = ("front", "right45", "left45", "right90", "left90")
SIZE = 64
N_FIELDS = 7
WEIGHT_VERSION = 1

# --- v2 (nose-v3: high-res 9-channel registered anatomical CNN + 15 fields) ---
VIEWS_V3 = ("front", "right45", "left45", "right90", "left90", "bottom")
SIZE_V3 = 96
N_FIELDS_V3 = 15
WEIGHT_VERSION_V3 = 2
MAX_DISP_V3_MM = 6.0


def _ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def nose_fields(verts, masks):
    """Three dorsal offsets, tip depth/height, and left/right alar offsets, in mm (v1)."""
    root, tip = verts[[V_NOSE_ROOT, V_NOSE_TIP]] * 1000
    coords = verts * 1000
    axis = tip - root
    along = (coords - root) @ axis / (axis @ axis)
    mid = coords[:, 0] - (root[0] + np.clip(along, 0, 1) * axis[0])
    normal = np.array([0, -axis[2], axis[1]])
    normal *= np.sign(normal[2]) / np.linalg.norm(normal)
    distance = cKDTree(coords[masks["nose"]]).query(coords)[0]
    protected = np.r_[masks["lips"], masks["eye_region"], V_NOSE_ROOT]
    clear = cKDTree(coords[protected]).query(coords)[0]
    fade = np.minimum(np.clip(1 - distance / 6, 0, 1), np.clip(clear / 6, 0, 1))
    fade = fade**2 * (3 - 2 * fade)
    gauss = lambda x, s: np.exp(-.5 * (x / s)**2)
    fields = [(gauss(along - position, .14) * gauss(mid, 8))[:, None] * normal
              for position in (.28, .49, .70)]
    tip_w = gauss(np.linalg.norm(coords - tip, axis=1), 8)
    fields += [tip_w[:, None] * direction for direction in ([0, 0, 1], [0, 1, 0])]
    for side in (-1, 1):
        alar = gauss(along - .88, .23) * gauss(mid - side * 14, 5)
        fields.append(alar[:, None] * [side, 0, 0])
    return np.asarray(fields) * fade[None, :, None]


def nose_fields_v3(verts, masks):
    """15-field anatomical nose basis in mm: 4 dorsal, length, tip(z/y/x), columella, L/R alar, groove, rim."""
    coords = verts * 1000.0
    root, tip, sub = coords[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]]
    axis = tip - root
    L = max(float(np.linalg.norm(axis)), 1e-6)
    a = axis / L
    along = ((coords - root) @ axis) / (L * L)
    mid = coords[:, 0] - (root[0] + np.clip(along, 0.0, 1.0) * axis[0])
    normal = np.array([0.0, -a[2], a[1]])
    normal *= np.sign(normal[2]) / max(float(np.linalg.norm(normal)), 1e-6)

    d_nose = cKDTree(coords[masks["nose"]]).query(coords)[0]
    protected = np.r_[masks["lips"], masks["eye_region"]]
    d_prot = cKDTree(coords[protected]).query(coords)[0]
    d_eye = cKDTree(coords[np.r_[masks["left_eyeball"], masks["right_eyeball"]]]).query(coords)[0]
    fade = np.minimum(_ss(7.0, 0.0, d_nose), _ss(0.0, 6.0, d_prot)) * _ss(3.0, 10.0, d_eye)

    gauss = lambda x, s: np.exp(-0.5 * (x / s) ** 2)
    fields = []
    # 0..3: 4 dorsal curve stations (upper radix to supratip)
    for pos in (0.16, 0.36, 0.56, 0.74):
        fields.append((gauss(along - pos, 0.12) * gauss(mid, 7.5))[:, None] * normal)
    # 4: coherent axial nasal length along root -> tip
    fields.append((_ss(0.12, 0.88, along) * gauss(mid, 13.0))[:, None] * a)
    # 5..7: tip projection (+z), vertical droop/upturn (+y), lateral tip centering (+x)
    d_tip = np.linalg.norm(coords - tip, axis=1)
    fields.append(gauss(d_tip, 8.5)[:, None] * np.array([0.0, 0.0, 1.0]))
    fields.append(gauss(d_tip, 7.5)[:, None] * np.array([0.0, 1.0, 0.0]))
    fields.append(gauss(d_tip, 9.5)[:, None] * np.array([1.0, 0.0, 0.0]))
    # 8: columella / subnasale support
    d_sub = np.linalg.norm(coords - sub, axis=1)
    fields.append(gauss(d_sub, 6.5)[:, None] * np.array([0.0, 0.5, 0.866]))
    # 9..10: left (-1) and right (+1) alar lateral flare
    for side in (-1.0, 1.0):
        fields.append((gauss(along - 0.88, 0.20) * gauss(mid - side * 13.5, 5.0))[:, None] * np.array([side, 0.0, 0.0]))
    # 11..12: left and right alar-facial groove depth
    for side in (-1.0, 1.0):
        fields.append((gauss(along - 0.80, 0.16) * gauss(mid - side * 11.0, 3.5))[:, None]
                      * np.array([-0.55 * side, 0.0, -0.835]))
    # 13..14: left and right visible lower nostril rim margin
    for side in (-1.0, 1.0):
        rim = gauss(along - 0.95, 0.12) * gauss(mid - side * 7.5, 3.5) * _ss(tip[1] + 2.0, tip[1] - 3.0, coords[:, 1])
        fields.append(rim[:, None] * np.array([0.35 * side, 0.937, 0.0]))
    return (np.asarray(fields) * fade[None, :, None]).astype(np.float32)


def nose_anatomy_maps(verts, masks):
    """Per-vertex normalized along-nose u, lateral v, and boolean vertex nose mask."""
    coords = verts * 1000.0
    root, tip = coords[[V_NOSE_ROOT, V_NOSE_TIP]]
    axis = tip - root
    L = max(float(axis @ axis), 1e-6)
    u = np.clip(((coords - root) @ axis) / L, -0.25, 1.35)
    mid_x = root[0] + np.clip(u, 0.0, 1.0) * axis[0]
    v = np.clip((coords[:, 0] - mid_x) / 20.0, -1.25, 1.25)
    nose_v = np.zeros(len(verts), dtype=bool)
    nose_v[masks["nose"]] = True
    return u.astype(np.float32), v.astype(np.float32), nose_v


def nose_crop(verts, cam):
    anchors = verts[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]]
    xy, z = cam.project(anchors)
    center = xy.mean(axis=0)
    width = .086 * cam.f / z.mean()
    scale = SIZE / width
    return center - width / 2, scale


def nose_crop_v3(verts, cam):
    anchors = verts[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]]
    xy, z = cam.project(anchors)
    center = xy.mean(axis=0)
    width = 0.092 * cam.f / max(float(z.mean()), 1e-4)
    scale = SIZE_V3 / max(float(width), 1e-4)
    return center - width / 2, scale


def crop_surface(verts, faces, normals, cam, corner, scale):
    xy, z = cam.project(verts)
    ids, bary, _ = rasterize((xy - corner) * scale, z, faces, SIZE, SIZE)
    valid = ids >= 0
    result = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    n = (normals[faces[ids[valid]]] * bary[valid, :, None]).sum(axis=1)
    result[valid] = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)) @ cam.R.T
    return result, valid


def crop_surface_v3(verts, faces, normals, nose_faces, u_vert, v_vert, cam, corner, scale):
    """Rasterize 96x96 camera-space normals, visible nose mask, and anatomical (u, v)."""
    xy, z = cam.project(verts)
    ids, bary, _ = rasterize((xy - corner) * scale, z, faces, SIZE_V3, SIZE_V3)
    valid = ids >= 0
    surf = np.zeros((SIZE_V3, SIZE_V3, 3), dtype=np.float32)
    nose_vis = np.zeros((SIZE_V3, SIZE_V3), dtype=np.float32)
    u_map = np.zeros((SIZE_V3, SIZE_V3), dtype=np.float32)
    v_map = np.zeros((SIZE_V3, SIZE_V3), dtype=np.float32)
    if valid.any():
        f_idx = faces[ids[valid]]
        w = bary[valid]
        n = (normals[f_idx] * w[:, :, None]).sum(axis=1)
        surf[valid] = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)) @ cam.R.T
        n_mask = nose_faces[ids[valid]]
        nose_vis[valid] = n_mask.astype(np.float32)
        u_vals = (u_vert[f_idx] * w).sum(axis=1) * n_mask
        v_vals = (v_vert[f_idx] * w).sum(axis=1) * n_mask
        u_map[valid] = u_vals
        v_map[valid] = v_vals
    return surf, valid, nose_vis, u_map, v_map


def encode_view(image, normals, valid):
    """Contrast-normalized luminance plus the baseline camera-space normals and mask."""
    gray = image.astype(np.float32)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    gray = np.clip((gray - gray.mean()) / max(gray.std(), 5), -3.0, 3.0) / 3
    return np.concatenate((gray[..., None], normals, valid[..., None]), axis=2).transpose(2, 0, 1)


def encode_view_v3(image, normals, valid, nose_vis, u_map, v_map):
    """9-channel v3 input: [lum, gx, gy, nx, ny, nz, nose_vis, u_map, v_map]."""
    gray = image.astype(np.float32)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    fg = gray[valid] if valid.sum() >= 64 else gray
    lum = np.clip((gray - fg.mean()) / max(float(fg.std()), 5.0), -3.0, 3.0) / 3.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    g_scale = max(float(np.std(gx[valid]) + np.std(gy[valid])) * 0.5, 15.0) * 3.0
    gx = np.clip(gx / g_scale, -1.0, 1.0)
    gy = np.clip(gy / g_scale, -1.0, 1.0)
    mask_ch = 0.5 * valid.astype(np.float32) + 0.5 * nose_vis
    stacked = np.stack((lum, gx, gy, normals[..., 0], normals[..., 1], normals[..., 2],
                        mask_ch, u_map, v_map), axis=0)
    return stacked.astype(np.float32)


def input_views(verts, faces, images, cameras):
    normals = vertex_normals(verts, faces)
    crops = np.zeros((len(VIEWS), 5, SIZE, SIZE), dtype=np.float32)
    poses = np.zeros((len(VIEWS), 4), dtype=np.float32)
    for i, name in enumerate(VIEWS):
        if name not in images or name not in cameras:
            continue
        cam = cameras[name]
        corner, scale = nose_crop(verts, cam)
        transform = np.column_stack((np.eye(2) * scale, -corner * scale))
        rgb = cv2.warpAffine(images[name], transform, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
        surface, valid = crop_surface(verts, faces, normals, cam, corner, scale)
        crops[i] = encode_view(rgb, surface, valid)
        poses[i] = [*cam.R[2], 1]
    return crops, poses


def input_views_v3(verts, faces, masks, images, cameras):
    normals = vertex_normals(verts, faces)
    u_vert, v_vert, nose_v = nose_anatomy_maps(verts, masks)
    nose_faces = nose_v[faces].all(axis=1)
    crops = np.zeros((len(VIEWS_V3), 9, SIZE_V3, SIZE_V3), dtype=np.float32)
    poses = np.zeros((len(VIEWS_V3), 5), dtype=np.float32)
    for i, name in enumerate(VIEWS_V3):
        if name not in images or name not in cameras:
            continue
        cam = cameras[name]
        corner, scale = nose_crop_v3(verts, cam)
        transform = np.column_stack((np.eye(2) * scale, -corner * scale))
        rgb = cv2.warpAffine(images[name], transform, (SIZE_V3, SIZE_V3), borderMode=cv2.BORDER_REPLICATE)
        surf, valid, nose_vis, u_map, v_map = crop_surface_v3(
            verts, faces, normals, nose_faces, u_vert, v_vert, cam, corner, scale
        )
        crops[i] = encode_view_v3(rgb, surf, valid, nose_vis, u_map, v_map)
        poses[i] = [*cam.R[2], float(cam.R[1, 2]), 1.0]
    return crops, poses


class NoseRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 12, 5, stride=2, padding=2), nn.GroupNorm(3, 12), nn.SiLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(512, 36), nn.SiLU(),
        )
        self.fuse = nn.Sequential(nn.Linear(40 * len(VIEWS), 96), nn.LayerNorm(96), nn.SiLU(),
                                  nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, N_FIELDS))

    def forward(self, images, poses):
        batch = images.shape[0]
        features = self.encoder(images.flatten(0, 1)).reshape(batch, len(VIEWS), -1)
        features = features * poses[..., -1:]
        return self.fuse(torch.cat((features, poses), dim=-1).flatten(1))


class _ResBlock(nn.Module):
    def __init__(self, ch, groups):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.GroupNorm(groups, ch), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.GroupNorm(groups, ch),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class NoseRegressorV3(nn.Module):
    """Registered anatomical multi-cue nose CNN predicting 15 local shape coefficients."""

    # (u_center, v_center, u_sigma, v_sigma) in normalized anatomical coordinates
    REGIONS = (
        (0.22, 0.00, 0.14, 0.40),   # upper radix / bridge
        (0.50, 0.00, 0.14, 0.40),   # mid dorsum
        (0.80, 0.00, 0.15, 0.40),   # supratip / tip
        (1.00, 0.00, 0.14, 0.35),   # columella / subnasale
        (0.85, -0.65, 0.18, 0.28),  # right alar wing & crease
        (0.85, 0.65, 0.18, 0.28),   # left alar wing & crease
        (0.96, -0.38, 0.14, 0.22),  # right nostril rim arch
        (0.96, 0.38, 0.14, 0.22),   # left nostril rim arch
    )

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(9, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.SiLU(),
            _ResBlock(48, 6),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            _ResBlock(64, 8),
        )
        self.proj = nn.Sequential(nn.Conv2d(64, 32, 1), nn.GroupNorm(4, 32), nn.SiLU())
        self.view_head = nn.Sequential(nn.Linear((len(self.REGIONS) + 9) * 32, 80), nn.LayerNorm(80), nn.SiLU())
        self.fuse = nn.Sequential(
            nn.Linear(85 * len(VIEWS_V3), 160), nn.LayerNorm(160), nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(160, 96), nn.SiLU(),
            nn.Linear(96, N_FIELDS_V3),
        )
        self.register_buffer("reg_params", torch.tensor(self.REGIONS, dtype=torch.float32), persistent=False)

    def forward(self, images, poses):
        batch, n_views = images.shape[:2]
        x = images.flatten(0, 1)
        feat = self.proj(self.stem(x))  # (BV, 32, 12, 12)
        nose_only = (x[:, 6:7] > 0.75).float()
        vis = F.avg_pool2d(nose_only, kernel_size=8, stride=8)
        uv = F.avg_pool2d(x[:, 7:9] * nose_only, kernel_size=8, stride=8)
        u = uv[:, 0:1] / vis.clamp(min=1e-4)
        v = uv[:, 1:2] / vis.clamp(min=1e-4)
        p = self.reg_params
        du = (u - p[:, 0][None, :, None, None]) / p[:, 2][None, :, None, None]
        dv = (v - p[:, 1][None, :, None, None]) / p[:, 3][None, :, None, None]
        w = vis * torch.exp(-0.5 * (du * du + dv * dv))  # (BV, K, 12, 12)
        w = w / (w.sum(dim=(-2, -1), keepdim=True) + 1e-4)
        reg = torch.einsum("bkij,bcij->bkc", w, feat).reshape(batch * n_views, -1)
        ctx = F.adaptive_avg_pool2d(feat, (3, 3)).flatten(1)
        view_feat = self.view_head(torch.cat((reg, ctx), dim=1)).reshape(batch, n_views, -1)
        view_feat = view_feat * poses[..., -1:]
        return self.fuse(torch.cat((view_feat, poses), dim=-1).flatten(1))


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = int(checkpoint["version"])
    if version == WEIGHT_VERSION:
        model = NoseRegressor()
    elif version == WEIGHT_VERSION_V3:
        model = NoseRegressorV3()
    else:
        raise ValueError(f"Unsupported nose checkpoint version: {version}")
    model.load_state_dict(checkpoint["state_dict"])
    model.version = version
    return model.eval()


@torch.inference_mode()
def predict_nose(model, verts, faces, masks, images, cameras):
    version = getattr(model, "version", WEIGHT_VERSION)
    if version == WEIGHT_VERSION:
        inputs, poses = input_views(verts, faces, images, cameras)
        coeff = model(torch.from_numpy(inputs[None]), torch.from_numpy(poses[None]))[0]
        displacement = np.einsum("k,kvd->vd", coeff.numpy(), nose_fields(verts, masks))
        limit = 5.0 / max(5.0, float(np.linalg.norm(displacement, axis=1).max()))
    elif version == WEIGHT_VERSION_V3:
        inputs, poses = input_views_v3(verts, faces, masks, images, cameras)
        coeff = model(torch.from_numpy(inputs[None]), torch.from_numpy(poses[None]))[0]
        displacement = np.einsum("k,kvd->vd", coeff.numpy(), nose_fields_v3(verts, masks))
        limit = MAX_DISP_V3_MM / max(MAX_DISP_V3_MM, float(np.linalg.norm(displacement, axis=1).max()))
    else:
        raise ValueError(f"Unsupported loaded model version: {version}")
    return verts + (displacement * (0.001 * limit)).astype(verts.dtype)
