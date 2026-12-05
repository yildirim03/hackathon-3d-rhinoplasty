"""Burun düzenleme araçlarının ağırlık alanları (FLAME köşe uzayında, kişiye uyarlanmış).

Her araç: köşe başına ağırlık w (0..1) ve bir hareket türü. Tarayıcı, kaydırıcı değeri v için:
  translate : p += w * v * dir           (v mm)
  lateral   : p.x += sign(x) * w * v / 2   (v mm, toplam genişlik değişimi)
  rotate    : p = pivot + Rx(-v°·w) (p - pivot)
Ağırlıklar burun maskesinin kenarına doğru yumuşakça sıfıra iner (yırtılma/basamak olmaz).
"""
import numpy as np
from scipy.spatial import cKDTree

from .config import V_NOSE_ROOT, V_NOSE_TIP, V_SUBNASALE
from .flame import load_masks


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def gauss(d, s):
    return np.exp(-0.5 * (d / s) ** 2)


def window(t, c, h):
    """t'de merkezi c, yarı genişliği h olan cos² penceresi."""
    x = np.clip((t - c) / h, -1, 1)
    return np.cos(x * np.pi / 2) ** 2


def build_tools(verts: np.ndarray, mp_lmk3d: dict):
    """verts: (V,3) metre. mp_lmk3d: MediaPipe indeksi -> 3B konum (FLAME çerçevesi, m)."""
    P = verts * 1000.0  # mm
    masks = load_masks()
    nose = masks["nose"]
    is_nose = np.zeros(len(P), bool)
    is_nose[nose] = True
    # burun kenarına uzaklık -> yumuşak sınır
    d_in, _ = cKDTree(P[~is_nose]).query(P)
    b = np.where(is_nose, smoothstep(0.0, 6.0, d_in), 0.0)

    T, Rt, S = P[V_NOSE_TIP], P[V_NOSE_ROOT], P[V_SUBNASALE]
    axis = T - Rt
    L = np.linalg.norm(axis)
    t = ((P - Rt) @ axis) / (L * L)  # 0 kök, 1 uç
    x = P[:, 0] - T[0]
    ax = np.abs(x)
    dT = np.linalg.norm(P - T, axis=1)

    # sırt dışa normali (sagital düzlemde, eksene dik, öne doğru)
    a = axis / L
    nd = np.array([0.0, -a[2], a[1]])
    if nd[2] < 0:
        nd = -nd

    face = np.zeros(len(P), bool)
    face[masks["face"]] = True
    face[nose] = True

    alar = {}
    for side, idx in (("R", 129), ("L", 358)):
        if idx in mp_lmk3d:
            alar[side] = np.asarray(mp_lmk3d[idx]) * 1000.0
    tools = []

    def add(tid, name, unit, lo, hi, view, kind, w, level="temel", **kw):
        w = np.asarray(w, dtype=np.float64)
        sel = np.nonzero(w > 1e-3)[0]
        tools.append(dict(id=tid, name=name, unit=unit, min=lo, max=hi, view=view, kind=kind, level=level,
                          idx=sel.tolist(), w=np.round(w[sel], 4).tolist(), **kw))

    # 1) Burun sırtı kemeri
    w = b * window(t, 0.45, 0.42) * gauss(x, 7.0)
    add("kemer", "Burun sırtı kemeri", "mm", -4, 2, "profil", "translate", w, dir=nd.tolist())

    # 2) Uç çıkıklığı
    w = b * gauss(dT, 8.0)
    add("uc_cikiklik", "Burun ucu çıkıklığı", "mm", -4, 4, "profil", "translate", w, dir=[0.0, 0.0, 1.0])

    # 3) Uç kalkıklığı (dönme)
    pivot = np.array([T[0], S[1] + 4.0, S[2] - 6.0])
    w = b * gauss(dT, 10.0) * smoothstep(0.35, 0.7, t)
    add("uc_kalkiklik", "Burun ucu kalkıklığı", "°", -15, 15, "profil", "rotate", w,
        pivot=(pivot / 1000).tolist(), axis=[1.0, 0.0, 0.0])

    # 4) Uç genişliği
    w = b * gauss(dT, 7.5) * smoothstep(0.5, 4.0, ax)
    add("uc_genislik", "Burun ucu genişliği", "mm", -3, 1, "on", "lateral", w)

    # 5) Kanat tabanı genişliği (yüze birleşim bölgesi de hareket eder)
    w = np.zeros(len(P))
    for side, c in alar.items():
        sgn_c = np.sign(c[0] - T[0])
        s = np.sign(x) == sgn_c
        w = np.maximum(w, face * s * gauss(np.linalg.norm(P - c, axis=1), 5.5))
    w = w * smoothstep(1.0, 5.0, ax)
    add("kanat_tabani", "Kanat tabanı genişliği", "mm", -4, 2, "alt", "lateral", w)

    # 6) Burun sırtı genişliği
    w = b * window(t, 0.5, 0.4) * smoothstep(0.5, 3.5, ax) * gauss(x, 9.0)
    add("sirt_genislik", "Burun sırtı genişliği", "mm", -2, 2, "on", "lateral", w)

    keypoints = dict(tip=(T / 1000).tolist(), root=(Rt / 1000).tolist(), subnasale=(S / 1000).tolist())
    return tools, keypoints
