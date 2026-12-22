# -*- coding: utf-8 -*-
"""原生 (2×) 分辨率的几何约定: 把 1536 工作画布上的采样网格/摆位精确放大到 3072 画布, 切片按原生分辨率重采.

为什么是 2×: run_pairs / run_pose / run_refine 都在 1536 画布上工作 (切片长边 2800-5100 px → 缩到 1536, 约 6 µm/px),
细胞级纹理被平均掉 (1536 上 48px 图块的 NCC 峰值中位只有 0.15). 3072 画布对多数切片就是原生分辨率.
摆位约定与 run_stack.load_gray 完全一致: s = work/max(h,w), 组织质心放在画布中心, off = int(work/2 - c).
2× 画布上取 s2 = 2s, off2 = 2·off (都是精确的 2 倍, 没有取整误差) → 两套画布之间是严格的相似变换:
    x_1536 = x_3072 / 2
网格约定不变: grid(x) = 切片工作画布 (对应分辨率) 上的采样位置; 1536 网格放大: G2(x) = 2·G(x/2).
"""
import numpy as np
import cv2

from vreg.imio import imread


def placement(gray, tissue, work=1536):
    """与 run_stack.load_gray 相同的摆位: 返回 (s, off=(x0,y0), 原生尺寸 (h, w))."""
    h, w = gray.shape[:2]
    s = work / max(h, w)
    t = cv2.resize(tissue, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(t)
    c = (ys.mean(), xs.mean()) if len(ys) else (h * s / 2, w * s / 2)
    return s, (int(work / 2 - c[1]), int(work / 2 - c[0])), (h, w)


def load_x2(data, sec, work=1536):
    """切片在 2×work 画布上的原生分辨率重采 (灰度 uint8, 背景 240; tissue mask uint8 0/255; hole 同).
    缩放比 s2 = 2s ≥ 1 时是放大 (INTER_AREA 退化成双线性), < 1 时是面积平均降采样."""
    data = str(data)
    gray = imread(f"{data}/sec_{sec:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
    tis = imread(f"{data}/sec_{sec:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    if tis is None or tis.shape != gray.shape[:2]:
        tis = np.full(gray.shape[:2], 255, np.uint8)
    ho = imread(f"{data}/sec_{sec:04d}_hole.png", cv2.IMREAD_GRAYSCALE)
    if ho is None or ho.shape != gray.shape[:2]:
        ho = np.zeros_like(gray)
    s, off, _ = placement(gray, tis, work)
    W = 2 * work
    s2 = 2.0 * s
    g = cv2.resize(gray, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA)
    t = cv2.resize(tis, None, fx=s2, fy=s2, interpolation=cv2.INTER_NEAREST)
    h = cv2.resize(ho, None, fx=s2, fy=s2, interpolation=cv2.INTER_NEAREST)

    def place(arr, fill):
        canvas = np.full((W, W), fill, np.uint8)
        x0, y0 = 2 * off[0], 2 * off[1]
        x1, y1 = x0 + arr.shape[1], y0 + arr.shape[0]
        canvas[max(0, y0):min(y1, W), max(0, x0):min(x1, W)] = \
            arr[max(0, -y0):min(arr.shape[0], W - y0), max(0, -x0):min(arr.shape[1], W - x0)]
        return canvas

    return {"gray": place(g, 240), "tissue": place(t, 0), "hole": place(h, 0),
            "s2": s2, "off2": (2 * off[0], 2 * off[1])}


def grid_x2(grid):
    """1536 画布的采样网格 → 3072 画布: G2(x) = 2·G(x/2) (旧约定, 保留兼容)."""
    H = grid.shape[0] * 2
    g2 = cv2.resize(grid.astype(np.float32), (H, H), interpolation=cv2.INTER_LINEAR)
    return g2 * 2.0


def grid_1536_to_3072(grid):
    """精确像素中心映射: 1536 画布采样网格 → 3072 画布采样网格 (与 load_x2 / export_stack 严格互逆).
    像素中心关系: x_3072 = 2 * x_1536 + 0.5."""
    h15, w15 = grid.shape[:2]
    h30, w30 = h15 * 2, w15 * 2
    ux = (np.arange(w30, dtype=np.float32) + 0.5) * 0.5 - 0.5
    uy = (np.arange(h30, dtype=np.float32) + 0.5) * 0.5 - 0.5
    mx, my = np.meshgrid(ux, uy)
    gx = cv2.remap(grid[..., 0].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * 2.0 + 0.5
    gy = cv2.remap(grid[..., 1].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * 2.0 + 0.5
    return np.stack([gx, gy], axis=-1).astype(np.float32)


def grid_3072_to_1536(grid2):
    """grid_1536_to_3072 的严格逆映射: 3072 画布采样网格 → 1536 画布采样网格 (供 export_stack.py 使用)."""
    h30, w30 = grid2.shape[:2]
    h15, w15 = h30 // 2, w30 // 2
    vx = np.arange(w15, dtype=np.float32) * 2.0 + 0.5
    vy = np.arange(h15, dtype=np.float32) * 2.0 + 0.5
    mx, my = np.meshgrid(vx, vy)
    gx = (cv2.remap(grid2[..., 0].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - 0.5) * 0.5
    gy = (cv2.remap(grid2[..., 1].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - 0.5) * 0.5
    return np.stack([gx, gy], axis=-1).astype(np.float32)


def warp_x2(img, grid, border=240, interp=cv2.INTER_LINEAR):
    return cv2.remap(img, grid[..., 0], grid[..., 1], interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def ncc_masked(a, b, m, blur):
    if m.sum() < 5000:
        return float("nan")
    x = cv2.GaussianBlur(a.astype(np.float32), (0, 0), blur)[m]
    y = cv2.GaussianBlur(b.astype(np.float32), (0, 0), blur)[m]
    x = x - x.mean(); y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else 0.0


def blockmatch_stats(A, nb_imgs, centers, patch, radius, excl, blur):
    """只做匹配统计 (不建场): 每个图块在各邻居处的 NCC 峰值 / 位移. 返回 peaks (K,N), disps (K,N,2), margins (K,N)."""
    from vreg import blockmatch as BM
    disps, peaks, margins = [], [], []
    for T in nb_imgs:
        d, p, m = BM.match_neighbor(A, T, centers, patch, radius, excl, blur)
        disps.append(d); peaks.append(p); margins.append(m)
    return np.stack(disps), np.stack(peaks), np.stack(margins)
