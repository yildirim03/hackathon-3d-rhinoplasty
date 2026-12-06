"""Optional local nose model. Inputs pair each nose crop with the fitted mesh."""
import cv2
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import vertex_normals
from .raster import rasterize

VIEWS = ("front", "right45", "left45", "right90", "left90")
SIZE = 64
N_FIELDS = 7
WEIGHT_VERSION = 1


def nose_fields(verts, masks):
    """Three dorsal offsets, tip depth/height, and left/right alar offsets, in mm."""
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


def nose_crop(verts, cam):
    anchors = verts[[V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE]]
    xy, z = cam.project(anchors)
    center = xy.mean(axis=0)
    width = .086 * cam.f / z.mean()
    scale = SIZE / width
    return center - width / 2, scale


def crop_surface(verts, faces, normals, cam, corner, scale):
    xy, z = cam.project(verts)
    ids, bary, _ = rasterize((xy - corner) * scale, z, faces, SIZE, SIZE)
    valid = ids >= 0
    result = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    n = (normals[faces[ids[valid]]] * bary[valid, :, None]).sum(axis=1)
    result[valid] = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)) @ cam.R.T
    return result, valid


def encode_view(image, normals, valid):
    """Contrast-normalized luminance plus the baseline camera-space normals and mask."""
    gray = image.astype(np.float32)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    gray = np.clip((gray - gray.mean()) / max(gray.std(), 5), -3.0, 3.0) / 3
    return np.concatenate((gray[..., None], normals, valid[..., None]), axis=2).transpose(2, 0, 1)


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


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != WEIGHT_VERSION:
        raise ValueError("Unsupported nose checkpoint version")
    model = NoseRegressor()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


@torch.inference_mode()
def predict_nose(model, verts, faces, masks, images, cameras):
    inputs, poses = input_views(verts, faces, images, cameras)
    coeff = model(torch.from_numpy(inputs[None]), torch.from_numpy(poses[None]))[0]
    displacement = np.einsum("k,kvd->vd", coeff.numpy(), nose_fields(verts, masks))
    limit = 5.0 / max(5.0, float(np.linalg.norm(displacement, axis=1).max()))
    return verts + (displacement * (.001 * limit)).astype(verts.dtype)
