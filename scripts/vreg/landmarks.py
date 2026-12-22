# -*- coding: utf-8 -*-
"""blob 候选特征 (血管主导的暗斑/亮斑), 供跨层匹配使用."""
import numpy as np
import cv2


def blob_landmarks(gray, valid, dark_levels=(150, 170, 190), pale_dog=14,
                   min_area=15, max_area=1200, max_bbox=120):
    """多阈值暗斑 + DoG 亮斑 → (N,3) [cx, cy, area] 工作画布坐标."""
    pts = []
    dark_all = None
    for th in dark_levels:
        m = ((gray < th) & valid).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        dark_all = m if dark_all is None else (dark_all | m)
    g1 = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.int16)
    g2 = cv2.GaussianBlur(gray, (0, 0), 6).astype(np.int16)
    pale = ((g1 - g2) > pale_dog) & valid
    for m in (dark_all.astype(bool), pale):
        n, l, st, c = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        for i in range(1, n):
            a = int(st[i, 4])
            if min_area <= a <= max_area and st[i, 2] < max_bbox and st[i, 3] < max_bbox:
                pts.append((c[i][0], c[i][1], float(a)))
    return np.array(pts, np.float64) if pts else np.zeros((0, 3))
