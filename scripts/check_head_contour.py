"""Fotoğrafsız regresyon: gerçek FLAME topolojisinde bilinen konturu geri kazan."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.fit import Camera, get_flame
from backend.flame import load_masks
from backend.head_contour import rear_skin_outline, refine_head
from backend.raster import rasterize


def outline(mesh, faces, cam):
    xy, z = cam.project(mesh)
    ids, _, _ = rasterize(xy, z, faces, cam.H, cam.W)
    mask = (ids >= 0).astype(np.uint8)
    y, x = np.nonzero(mask - cv2.erode(mask, np.ones((3, 3), np.uint8)))
    return np.column_stack((x, y)) + .5


def main():
    flame = get_flame()
    base = flame.v_template.cpu().numpy()
    faces, masks = flame.faces, load_masks()
    cams = []
    for yaw in (0, 45, -45, 90):
        turn = cv2.Rodrigues(np.array([0., np.radians(yaw), 0.]))[0]
        cams.append(Camera(np.diag([1., -1., -1.]) @ turn, np.array([0., .025, .38]),
                           1200, 384, 512, 768, 1024))

    # Bağımsız hedef: alt yüze eliptik genişleme, baş arkasına derinlik.
    x, y, z = base.T
    chin_y = base[masks["face"], 1].min()
    lower = np.exp(-((y - chin_y - .035) / .044)**2) * np.clip((z + .01) / .05, 0, 1)
    for label, sign in (("geniş", 1), ("dar", -1)):
        goal = base.copy()
        goal[:, 0] += sign * .08 * x * lower
        goal[:, 1] -= sign * .003 * lower
        ear_z = np.median(base[masks["left_ear"], 2])
        goal[:, 2] -= .006 * np.clip((ear_z - z) / .064, 0, 1)**2
        targets = [outline(goal, faces, cam) for cam in cams]
        result, step = refine_head(base, base, faces, masks, zip(cams, targets),
                                   [(cams[-1], targets[-1])])
        for angle, cam, target in zip((0, 45, -45, 90), cams, targets):
            ref = cKDTree(target)
            before, after = [np.mean(ref.query(outline(v, faces, cam))[0]) for v in (base, result)]
            print(f"{label}, {angle:+}° ortalama silüet mesafesi: {before:.2f} -> {after:.2f} px")
            assert after < before, angle
        assert sign * step[0] > 0 and step[2] > 0
        for key in ("nose", "lips", "eye_region"):
            np.testing.assert_array_equal(result[masks[key]], base[masks[key]])
    flat = base.copy()
    flat[:, 2] += .008 * np.clip((ear_z - z) / .06, 0, 1)
    recovered, correction = refine_head(flat, base, faces, masks, [], [])
    assert 0 < correction[2] <= 7
    assert recovered[:, 2].min() < flat[:, 2].min()
    unchanged, _ = refine_head(base, base, faces, masks, [], [])
    np.testing.assert_array_equal(unchanged, base)
    seg = np.zeros((100, 100), np.uint8)
    seg[:, :50] = 1  # Saç kenarı bilgi sağlamaz.
    assert not len(rear_skin_outline(seg, seg > 0))
    seg[:, :50] = 3
    assert len(rear_skin_outline(seg, seg > 0))
    print("Korunan bölgeler ve profilsiz tamamlama geçti.")


if __name__ == "__main__":
    main()
