# -*- coding: utf-8 -*-
"""切片加载到统一工作画布 (以组织质心为中心)."""
from pathlib import Path

import numpy as np
import cv2

from vreg.imio import imread

WORK = 1536   # 工作画布边长


def load_section(sec_dir, sec, work=WORK):
    """返回 dict: img(BGR uint8 work×work), gray, tissue(0/255), hole(0/255), scale, native_shape."""
    sec_dir = Path(sec_dir)
    img = imread(sec_dir / f"sec_{sec:04d}.png")
    if img is None:
        return None
    h, w = img.shape[:2]
    s = work / max(h, w)
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    z = np.load(str(sec_dir / f"sec_{sec:04d}_masks.npz"))
    t = cv2.resize(z["tissue"], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    ho = cv2.resize(z["hole"], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)

    ys, xs = np.nonzero(t)
    if len(ys) == 0:
        c = (h * s / 2, w * s / 2)
    else:
        c = (ys.mean(), xs.mean())
    off = (int(work / 2 - c[1]), int(work / 2 - c[0]))   # (x, y)

    def place(a, fill):
        out = np.full((work, work) + a.shape[2:], fill, dtype=a.dtype)
        x0, y0 = off
        x1, y1 = x0 + a.shape[1], y0 + a.shape[0]
        if x1 <= 0 or y1 <= 0 or x0 >= work or y0 >= work:
            return out
        out[max(0, y0):min(y1, work), max(0, x0):min(x1, work)] = \
            a[max(0, -y0):min(a.shape[0], work - y0), max(0, -x0):min(a.shape[1], work - x0)]
        return out

    im2 = place(im, 255)
    t2 = place(t, 0)
    ho2 = place(ho, 0)
    gray = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
    return {"img": im2, "gray": gray, "tissue": t2, "hole": ho2,
            "scale": s, "native_shape": (h, w), "offset": off}
