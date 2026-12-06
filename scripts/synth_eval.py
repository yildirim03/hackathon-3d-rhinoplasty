import sys, json, numpy as np, torch, trimesh
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.fit import get_flame
from backend.flame import load_masks
from backend.landmarks import load_image, detect
flame = get_flame(); masks = load_masks()
rng = np.random.default_rng(0)
shape = torch.tensor(rng.normal(0, 1.0, 50), dtype=torch.float32, device=flame.device)
gt = flame(shape).detach().cpu().numpy()
meta = json.load(open("runs/synth/meta.json"))
g = trimesh.load("runs/synth/model.glb", force="mesh"); rec = np.zeros_like(gt); rec[np.array(meta["vmap"])] = g.vertices[:len(meta["vmap"])]
def sim_align(A, B):  # A'yı B'ye benzerlik dönüşümüyle hizala
    ma, mb = A.mean(0), B.mean(0); a, b = A-ma, B-mb
    U,S,Vt = np.linalg.svd(a.T@b); d = np.sign(np.linalg.det(U@Vt)); D=np.diag([1,1,d])
    R = U@D@Vt; s = (S*np.diag(D)).sum()/ (a**2).sum()
    return lambda X: s*(X-ma)@R + mb, s
face = masks["face"]; nose = masks["nose"]; tmpl = flame.v_template.cpu().numpy()
for nm, X in (("fit", rec), ("şablon", tmpl)):
    f, s = sim_align(X[face], gt[face]); e = np.linalg.norm(f(X[face]) - gt[face], axis=1)*1000
    fn, sn = sim_align(X[nose], gt[nose]); en = np.linalg.norm(fn(X[nose]) - gt[nose], axis=1)*1000
    print(f"{nm}: ölçek {s:.3f} | hizalı yüz {e.mean():.2f} mm | burun-hizalı burun {en.mean():.2f} mm")
for n in ("front","right45","left45"):
    l, M = detect(load_image(open(f"data/synth/{n}.jpg","rb").read()))
    R = M[:3,:3]; print(n, "M yaw:", round(np.degrees(np.arctan2(R[0,2], R[2,2])),1), "pitch", round(np.degrees(np.arcsin(-R[1,2])),1))
