# -*- coding: utf-8 -*-
"""
血管截面检测 (H&E, 低倍 ~1-3µm/px).
信号:
  A. RBC/深色血管腔: 红-橙色相门控 或 深色暗斑, 组织内, 圆/椭圆 blob
  B. 细长血管: Frangi 管状滤波 (可选)
输出: 每个血管实例 (cx, cy, area, major, minor, angle, ecc, kind)
"""
import numpy as np
import cv2
from dataclasses import dataclass, asdict
from typing import List


@dataclass
class Vessel:
    cx: float; cy: float
    area: float          # px^2 (工作分辨率)
    major: float         # 长轴 px
    minor: float         # 短轴 px
    angle: float         # 长轴方向 rad
    ecc: float           # 离心率
    kind: str            # rbc / dark / pale / frangi
    mean_rgb: tuple


def _blob_components(mask):
    """连通域 → [(comp_mask, stats, centroid)]"""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        out.append((labels == i, stats[i], cents[i]))
    return out


def _fit_ellipse(comp):
    ys, xs = np.nonzero(comp)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    if len(pts) < 5:
        return None
    e = cv2.fitEllipse(pts)
    (cx, cy), (MA, ma), ang = e
    return cx, cy, MA, ma, np.deg2rad(ang)


def detect_vessels(bgr, tissue, hole=None,
                   min_area=30, max_area=6000,
                   min_solidity=0.55, min_extent=0.30,
                   max_ecc_elong=0.985,
                   do_frangi=False):
    """在工作分辨率上检测血管截面. tissue: 0/255 uint8 (排除背景; hole 内也排除)."""
    valid = (tissue > 0)
    if hole is not None:
        valid &= ~(hole > 0)
    valid_u8 = (valid.astype(np.uint8) * 255)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    Hh = hsv[..., 0].astype(np.int16)   # 0..179
    S = hsv[..., 1].astype(np.int16)
    V = hsv[..., 2].astype(np.int16)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # A1: 红/橙色高饱和 (RBC 内容物)
    rbc = (((Hh < 14) | (Hh > 163)) & (S > 70) & (V > 30) & (V < 215)).astype(np.uint8)
    # A2: 深色暗斑 (大动脉/血栓, 近黑紫)
    dark = ((V < 95) & (S > 25)).astype(np.uint8)
    # A3: 苍白腔 + 外周结构 (空血管): 组织内高亮 blob — 用 DoG 找
    pale = np.zeros_like(rbc)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand = (rbc | dark).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k5)          # 去噪点
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k5, iterations=2)  # 填内部孔
    cand &= valid_u8

    # 苍白腔: 组织内显著亮于邻域的圆形区域 (DoG 正响应)
    g1 = cv2.GaussianBlur(gray, (0, 0), 4).astype(np.int16)
    g2 = cv2.GaussianBlur(gray, (0, 0), 12).astype(np.int16)
    dog = (g1 - g2)
    pale_c = ((dog > 18) & valid).astype(np.uint8) * 255
    pale_c = cv2.morphologyEx(pale_c, cv2.MORPH_OPEN, k5)
    # 限制在组织内部且不与 rbc/dark 重叠
    pale_c &= ~cand
    pale = pale_c

    vessels: List[Vessel] = []
    for kind, m in (("rbc", cand), ("pale", pale)):
        if m.sum() == 0:
            continue
        for comp, st, cent in _blob_components(m):
            area = st[4]
            if not (min_area <= area <= max_area):
                continue
            w, h = st[2], st[3]
            bbox_area = max(w * h, 1)
            extent = area / bbox_area
            if extent < min_extent:
                continue
            filled = cv2.moments(comp.astype(np.uint8), binaryImage=True)
            hull_idx = cv2.convexHull(np.column_stack(np.nonzero(comp))[:, ::-1].astype(np.int32))
            hull_area = cv2.contourArea(hull_idx) if len(hull_idx) >= 3 else area
            solidity = area / max(hull_area, 1)
            if solidity < min_solidity:
                continue
            fit = _fit_ellipse(comp)
            if fit is None:
                continue
            cx, cy, MA, ma, ang = fit
            MA, ma = min(MA, ma), max(MA, ma)
            ecc = np.sqrt(1 - (MA / max(ma, 1e-6)) ** 2)
            if ecc > max_ecc_elong:
                continue  # 过度细长的多为褶皱/刀痕
            mean_rgb = tuple(int(bgr[..., c][comp].mean()) for c in (2, 1, 0))
            vessels.append(Vessel(cx, cy, float(area), ma, MA, ang, float(ecc), kind, mean_rgb))

    if do_frangi:
        from skimage.filters import frangi
        dark01 = (255 - gray).astype(np.float32) / 255.0
        fr = frangi(dark01, sigmas=range(2, 8), black_ridges=False)
        frm = ((fr > np.percentile(fr[valid], 97)) & valid).astype(np.uint8) * 255
        for comp, st, cent in _blob_components(frm):
            if not (min_area <= st[4] <= max_area):
                continue
            fit = _fit_ellipse(comp)
            if fit is None:
                continue
            cx, cy, MA, ma, ang = fit
            MA, ma = min(MA, ma), max(MA, ma)
            mean_rgb = tuple(int(bgr[..., c][comp].mean()) for c in (2, 1, 0))
            vessels.append(Vessel(cx, cy, float(st[4]), ma, MA, ang,
                                  float(np.sqrt(1 - (MA / max(ma, 1e-6))**2)), "frangi", mean_rgb))
    return vessels


def draw_vessels(bgr, vessels, scale=1.0, color=(0, 255, 0)):
    out = bgr.copy()
    for v in vessels:
        c = (int(round(v.cx * scale)), int(round(v.cy * scale)))
        r = max(3, int(round(v.minor * scale / 2)) + 2)
        col = color if v.kind != "pale" else (255, 180, 0)
        cv2.circle(out, c, r, col, 1)
        cv2.drawMarker(out, c, col, cv2.MARKER_CROSS, 3, 1)
    return out
