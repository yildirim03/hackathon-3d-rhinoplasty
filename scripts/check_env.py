import pickle, time, numpy as np, torch, cv2, mediapipe, scipy, trimesh, fastapi
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("numpy", np.__version__, "opencv", cv2.__version__, "mediapipe", mediapipe.__version__, "scipy", scipy.__version__)
x = torch.randn(4096, 4096, device="cuda"); torch.cuda.synchronize(); t=time.time(); (x@x).sum().item(); print("matmul ms", round((time.time()-t)*1000,1))
m = pickle.load(open("assets/flame/flame2023_Open.pkl","rb"), encoding="latin1")
for k,v in m.items():
    print(" ", k, type(v).__name__, getattr(v, "shape", "") )
masks = pickle.load(open("assets/flame/FLAME_masks.pkl","rb"), encoding="latin1")
print("masks:", {k: len(v) for k,v in masks.items()})
e = np.load("assets/flame/mediapipe_landmark_embedding.npz")
print("mp embed:", {k: e[k].shape for k in e.files})
