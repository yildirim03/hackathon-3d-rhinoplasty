"""FLAME 2023 Open modelinin PyTorch katmanı (doğrusal şekil/ifade + LBS)."""
import pickle
import warnings

import numpy as np
import torch

from .config import FLAME_PKL, FLAME_MASKS, MP_EMBEDDING, N_SHAPE, N_EXPR


def _load_pickle(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(path, "rb") as f:
            return pickle.load(f, encoding="latin1")


def load_masks():
    return {k: np.asarray(v, dtype=np.int64) for k, v in _load_pickle(FLAME_MASKS).items()}


def rodrigues(rvec: torch.Tensor) -> torch.Tensor:
    """(..., 3) eksen-açı -> (..., 3, 3) dönme matrisi."""
    angle = torch.linalg.norm(rvec + 1e-8, dim=-1, keepdim=True)
    axis = rvec / angle
    c, s = torch.cos(angle)[..., None], torch.sin(angle)[..., None]
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*rvec.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=rvec.dtype, device=rvec.device).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


class FLAME(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        m = _load_pickle(FLAME_PKL)
        f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.faces = np.asarray(m["f"], dtype=np.int64)
        self.register_buffer("v_template", f32(m["v_template"]))
        sd = np.asarray(m["shapedirs"])
        self.register_buffer("shapedirs", f32(sd[:, :, :N_SHAPE]))
        self.register_buffer("exprdirs", f32(sd[:, :, N_SHAPE:N_SHAPE + N_EXPR]))
        pd = np.asarray(m["posedirs"])  # (V,3,36)
        self.register_buffer("posedirs", f32(pd.reshape(-1, pd.shape[-1]).T))  # (36, V*3)
        self.register_buffer("J_regressor", f32(m["J_regressor"].toarray()))
        self.register_buffer("lbs_weights", f32(m["weights"]))
        parents = np.asarray(m["kintree_table"])[0].astype(np.int64)
        parents[0] = -1
        self.parents = parents.tolist()
        emb = np.load(MP_EMBEDDING)
        self.register_buffer("lmk_faces", torch.tensor(self.faces[emb["lmk_face_idx"].astype(np.int64)]))
        self.register_buffer("lmk_bary", f32(emb["lmk_b_coords"]))
        self.mp_indices = emb["landmark_indices"].astype(np.int64)
        self.to(device)

    @property
    def device(self):
        return self.v_template.device

    def forward(self, shape=None, expr=None, jaw=None, neck=None):
        """Kanonik (FLAME) çerçevede köşe noktaları döndürür: (V,3). Toplu işlem yok."""
        v = self.v_template
        if shape is not None:
            v = v + torch.einsum("vck,k->vc", self.shapedirs[:, :, : shape.shape[0]], shape)
        if expr is not None:
            v = v + torch.einsum("vck,k->vc", self.exprdirs[:, :, : expr.shape[0]], expr)
        zeros = torch.zeros(3, device=self.device)
        pose = torch.stack([zeros, neck if neck is not None else zeros,
                            jaw if jaw is not None else zeros, zeros, zeros])
        if jaw is None and neck is None:
            return v
        J = self.J_regressor @ v
        R = rodrigues(pose)  # (5,3,3)
        eye = torch.eye(3, device=self.device)
        pose_feat = (R[1:] - eye).reshape(-1)
        v = v + (pose_feat @ self.posedirs).reshape(-1, 3)
        # kinematik zincir
        G = []
        bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=self.device)
        for i, p in enumerate(self.parents):
            tr = (J[i] - J[p] if p >= 0 else J[i])[:, None]
            T = torch.cat([torch.cat([R[i], tr], 1), bottom], 0)
            G.append(T if p < 0 else G[p] @ T)
        G = torch.stack(G)
        Jh = torch.cat([J, torch.zeros(J.shape[0], 1, device=self.device)], 1)
        corr = torch.einsum("jab,jb->ja", G, Jh)
        G = torch.cat([G[:, :, :3], (G[:, :, 3] - corr)[..., None]], 2)
        T = torch.einsum("vj,jab->vab", self.lbs_weights, G)
        vh = torch.cat([v, torch.ones(v.shape[0], 1, device=self.device)], 1)
        return torch.einsum("vab,vb->va", T, vh)[:, :3]

    def landmarks(self, verts):
        """MediaPipe gömmesindeki 105 noktanın 3B konumu."""
        tri = verts[self.lmk_faces]  # (L,3,3)
        return (tri * self.lmk_bary[..., None]).sum(1)


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
