# -*- coding: utf-8 -*-
"""QC: 融合条带 / 矢状重切 / Jacobian 折叠检查 / 血管轨迹平滑度."""
from pathlib import Path

import numpy as np
import cv2

from vreg.imio import imwrite


def fuse_strip(vol, n=8):
    """逐层融合条带: 绿=第 k 层, 红=第 k+1 层, 黄=重合."""
    N = vol.shape[0]
    idx = np.linspace(0, N - 2, n).astype(int)
    tiles = []
    for k in idx:
        a = vol[k].astype(np.int16)
        b = vol[k + 1].astype(np.int16)
        rgb = np.zeros(a.shape + (3,), np.uint8)
        rgb[..., 1] = np.clip(a, 0, 255)
        rgb[..., 2] = np.clip(b, 0, 255)
        tiles.append(rgb)
    return np.concatenate(tiles, axis=1)


def sagittal_reslice(vol, cols, out_png=None, step=1):
    """矢状重切 (固定 x 列): 行=y, 列=z(层). 血管应为连续横线."""
    strips = [vol[::step, :, c].T for c in cols]
    img = np.concatenate(strips, axis=1)
    if out_png:
        imwrite(out_png, img)
    return img


def axial_reslice(vol, rows, out_png=None):
    strips = [vol[:, r, :] for r in rows]
    img = np.concatenate(strips, axis=0)
    if out_png:
        imwrite(out_png, img)
    return img


def jacobian_stats(u, tissue=None):
    """位移场 Jacobian 行列式; 返回 (min, p1, median, fold_frac). tissue 给定时只在组织内统计.
    cv2.Sobel ksize=3 的核权和是 8, 必须除回去 —— 不归一时导数放大 8 倍, 90° 旋转的纯仿射场
    都会算出 det<0 (旧版 jac_fold_pairs 71/91 就是这么来的, 不是真折叠)."""
    k = 1.0 / 8.0
    dudx = cv2.Sobel(u[..., 0], cv2.CV_32F, 1, 0, ksize=3, scale=k)
    dudy = cv2.Sobel(u[..., 0], cv2.CV_32F, 0, 1, ksize=3, scale=k)
    dvdx = cv2.Sobel(u[..., 1], cv2.CV_32F, 1, 0, ksize=3, scale=k)
    dvdy = cv2.Sobel(u[..., 1], cv2.CV_32F, 0, 1, ksize=3, scale=k)
    det = (1 + dudx) * (1 + dvdy) - dudy * dvdx
    if tissue is not None:
        det = det[tissue > 0]
    return (float(det.min()), float(np.percentile(det, 1)),
            float(np.median(det)), float((det <= 0).mean()))


def vessel_track_smoothness(vol, max_gap=1, dist_gate=14.0, min_track=8):
    """在栈上检测暗斑并跨层链接, 统计轨迹平滑度 (二阶差分模长均值).
    对齐良好时血管轨迹接近直线 → jerk 小."""
    from vreg.landmarks import blob_landmarks
    N, H, W = vol.shape
    all_pts = []
    for k in range(N):
        g = vol[k]
        valid = (g < 232) & (g > 25)      # 排除背景白与纯黑
        p = blob_landmarks(g, valid, dark_levels=(140, 160, 180), pale_dog=10,
                           min_area=6, max_area=900)
        all_pts.append(p[:, :2] if len(p) else np.zeros((0, 2)))

    # 贪心互近邻链接 (允许跳过 1 层缺口)
    links = {}
    for k in range(N):
        for gap in range(1, max_gap + 2):
            k2 = k + gap
            if k2 >= N:
                break
            pa, pb = all_pts[k], all_pts[k2]
            if len(pa) == 0 or len(pb) == 0:
                continue
            D = np.linalg.norm(pa[:, None] - pb[None], axis=2)
            ib = D.argmin(1)
            for i in range(len(pa)):
                if D[i, ib[i]] < dist_gate and links.get((k, i)) is None:
                    links[(k, i)] = (k2, int(ib[i]))

    scores = []
    starts = 0
    for k0 in range(N):
        if len(all_pts[k0]) == 0:
            continue
        step = max(1, len(all_pts[k0]) // 30)
        for i0 in range(0, len(all_pts[k0]), step):
            starts += 1
            tr = []
            k, i = k0, i0
            while True:
                tr.append((k, i))
                nxt = links.get((k, i))
                if nxt is None:
                    break
                k, i = nxt
            if len(tr) >= min_track:
                pts = np.array([all_pts[k][i] for k, i in tr])
                d2 = np.diff(pts, 2, axis=0)
                if len(d2):
                    scores.append(np.linalg.norm(d2, axis=1).mean())
    scores = np.array(scores)
    return {"n_tracks": len(scores),
            "jerk_med": float(np.median(scores)) if len(scores) else -1,
            "jerk_p90": float(np.percentile(scores, 90)) if len(scores) else -1}, all_pts
