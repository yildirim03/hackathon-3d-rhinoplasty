"""Check that opposite tip projections can be recovered with the same fitter."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import V_NOSE_TIP
from backend.fit import Camera, MP_NOSE, get_flame
from backend.flame import load_masks
from backend.nose_fit import refine_nose


def main():
    flame = get_flame()
    base = flame.v_template.cpu().numpy()
    faces = flame.lmk_faces.cpu().numpy()
    bary = flame.lmk_bary.cpu().numpy()
    cams = []
    for yaw in (0, 45, -45):
        rotation = cv2.Rodrigues(np.array([0., np.radians(yaw), 0.]))[0]
        cams.append(Camera(np.diag([1., -1., -1.]) @ rotation, np.array([0., .02, .5]),
                           900, 400, 500, 800, 1000))
    tip_distance = np.linalg.norm(base - base[V_NOSE_TIP], axis=1)
    masks = load_masks()
    protected = np.r_[masks["lips"], masks["eye_region"]]
    for mm in (4, 0, -4):
        goal = base.copy()
        goal[:, 2] += .001 * mm * np.exp(-.5 * (tip_distance / .012)**2)
        landmarks = (goal[faces] * bary[..., None]).sum(axis=1)
        views = []
        for cam in cams:
            pixels = np.zeros((478, 2))
            pixels[flame.mp_indices] = cam.project(landmarks)[0]
            views.append(dict(lmk=pixels))
        result = refine_nose(base, flame, cams, views, MP_NOSE, [None]*3)
        actual = (result[V_NOSE_TIP, 2] - base[V_NOSE_TIP, 2]) * 1000
        print(f"Hedef {mm:+} mm, sonuç {actual:+.2f} mm")
        assert abs(actual - mm) < .8
        np.testing.assert_array_equal(result[protected], base[protected])
        np.testing.assert_array_equal(refine_nose(base, flame, [cams[0]]*3, views, MP_NOSE, [None]*3), base)


if __name__ == "__main__":
    main()
