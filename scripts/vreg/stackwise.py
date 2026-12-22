# -*- coding: utf-8 -*-
"""栈合成: 各片位移场从参考片向两侧顺序复合, 输出对齐栈 + 验证指标.

约定 (与 run_pairs / elastic 一致): pair (i, i+1) 的 u 把 frame_i 坐标映射到 frame_{i+1}:
  F(x) = x + u(x). 总变换 F = F_1 ∘ F_aff, 仿射部分 F_aff(x) = M⁻¹x (M: B帧→A帧, 由 coarse 给出),
  BSpline 残差 F_1(w) = F(Mw) = Mw + u(Mw).

采样注意: EL.warp_by_disp(img, u) 的语义是 img(X + u) (u 是位移场), 不能拿它对绝对坐标 grid 采样
—— 旧版这么用导致实际采的是 u(X + grid) ≈ u(2X), 大部分越界为 0, 对齐栈只在左上象限乱 warp.
这里统一用 _sample(field, grid) = field(grid)."""
from pathlib import Path

import numpy as np
import cv2


def load_pairs(pairs_dir, secs=None):
    """{(i,j): {M, u, ...}} 所有存在的对 (含跨接 j=i+2)."""
    pairs = {}
    pdir = Path(pairs_dir)
    for f in pdir.glob("pair_*.npz"):
        try:
            i, j = [int(x) for x in f.stem.split("_")[1:3]]
        except Exception:
            continue
        z = np.load(str(f))
        pairs[(i, j)] = {"M": z["M"], "u": z["u"],
                         "dice": float(z["dice"]), "n_inlier": int(z["n_inlier"]),
                         "lowconf": int(z["lowconf"]) if "lowconf" in z else 0,
                         "span": int(z["span"]) if "span" in z else 1}
    return pairs


def _sample(field, grid, interp=cv2.INTER_LINEAR, border=0):
    """field(grid): 在绝对坐标 grid 处采样 field (H,W,C)."""
    return cv2.remap(field, grid[..., 0], grid[..., 1], interp,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _affine_apply(M, grid):
    """grid (H,W,2) → M·[grid;1]."""
    return grid @ M[:, :2].astype(np.float32).T + M[:, 2].astype(np.float32)


def invert_step(y, M, u, lowconf=False, iters=8, tol=0.05):
    """F⁻¹(y) = M · F_1⁻¹(y).  F_1 的 Jacobian 小 (BSpline 残差), 不动点 z ← y - u_1(z)
    几步收敛; 仿射部分精确 (LOWCONF 纯仿射对: F_1 ≡ 恒等, 直接 M·y).
    Mz 越界的点残差无定义 (u 在画布外为 0) → 视为 0, 这些是背景点."""
    if lowconf:
        return _affine_apply(M, y)
    h, w = u.shape[:2]
    z = y.copy()
    for _ in range(iters):
        Mz = _affine_apply(M, z)
        inside = (Mz[..., 0] >= 0) & (Mz[..., 0] < w - 1) & (Mz[..., 1] >= 0) & (Mz[..., 1] < h - 1)
        u1 = np.where(inside[..., None], Mz + _sample(u, Mz) - z, 0.0)
        dz = y - z - u1
        z += dz
        if not inside.any() or np.abs(dz[inside]).max() < tol:
            break
    return _affine_apply(M, z)


def _next_key(pairs, pos, step):
    """沿 step 方向找下一条边: 先 (pos, pos±1), 再跨接 (pos, pos±2). 返回 (下一个位置, pair) 或 None."""
    for st in (1, 2):
        key = (pos, pos + st) if step > 0 else (pos - st, pos)
        if key in pairs:
            return (key[1] if step > 0 else key[0]), pairs[key]
    return None


def _to3(M):
    return np.vstack([M.astype(np.float64), [0, 0, 1]])


def compose_all(ref, secs, pairs, shape, smooth_sigma=40.0, max_dev=100.0, poses=None):
    """生成器: 逐片产出 (sec, grid, A), grid 是绝对坐标采样网格 (ref 帧位置 → sec 帧位置),
    A 是对应的 3x3 仿射 (ref → sec): 给了 poses ({sec: 2x3, run_pose.py 的位姿图解}) 时用位姿图,
    否则用链乘积的复合仿射.
    从 ref 向两侧顺序复合, 每片只走一步 (O(N)); 断链之后的片不产出.

    漂移保护: 链乘积的仿射部分 A_s 精确复合 (可靠); 弹性偏差 D_s = grid − A_s·x 每步做 Gaussian 平滑
    (smooth_sigma) 并限幅 (max_dev). 逐对 MI 弹性场在重复纹理上会过拟合 (单对 NCC 升高但不是
    真实形变), 独立误差顺序复合 √N 累积, 深度 >20 片即成漩涡 (pancreas/brainA 均实测).
    平滑抑制高频累积, 限幅防失控; 低频一致的部分保留.

    仿射漂移 (逐对旋转/平移噪声的随机游走, 1.8°·√N) 靠平滑压不住: 那是位姿图 (posegraph) 的活.
    这里把链的非仿射残差 D_s 叠到位姿图仿射 P_s·x 上: grid = P_s·x + D_s."""
    h, w = shape
    X = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    I3 = np.eye(3)

    def regularize(grid_full, A):
        grid_aff = _affine_apply(A[:2].astype(np.float32), X)
        D = grid_full - grid_aff
        if smooth_sigma > 0:
            D = cv2.GaussianBlur(D, (0, 0), smooth_sigma, borderType=cv2.BORDER_REFLECT)
        mag = np.linalg.norm(D, axis=-1, keepdims=True)
        D = D * np.minimum(1.0, max_dev / np.maximum(mag, 1e-6))
        P = poses.get(pos) if poses else None
        base = _affine_apply(P.astype(np.float32), X) if P is not None else grid_aff
        return base + D

    lo, hi = min(secs), max(secs)
    A = I3.copy()
    yield ref, X, A
    grid, pos = X, ref                          # 前向: F_aff(x) = M⁻¹x
    while pos < hi:
        nxt = _next_key(pairs, pos, +1)
        if nxt is None:
            break
        j, p = nxt
        grid_full = grid + _sample(p["u"], grid)
        A = np.linalg.inv(_to3(p["M"])) @ A
        pos = j
        grid = regularize(grid_full, A)
        A = _to3(poses[j]) if poses and j in poses else A
        yield j, grid, A.copy()
    A = I3.copy()
    grid, pos = X, ref                          # 逆向: F_aff⁻¹(y) = M y
    while pos > lo:
        prv = _next_key(pairs, pos, -1)
        if prv is None:
            break
        i, p = prv
        grid_full = invert_step(grid, p["M"], p["u"], lowconf=bool(p["lowconf"]))
        A = _to3(p["M"]) @ A
        pos = i
        grid = regularize(grid_full, A)
        A = _to3(poses[i]) if poses and i in poses else A
        yield i, grid, A.copy()


def warp_section(gray, grid, shape, border=240):
    return cv2.remap(gray, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def build_aligned_stack(pairs_dir, secs, ref, shape, out_npy=None, gray_dir=None,
                        gray_pattern="sec_{:04d}_gray.png"):
    """返回 (N,H,W) uint8 对齐栈 (断链片填 240) + {sec: grid}."""
    from vreg.imio import imread
    pairs = load_pairs(pairs_dir, secs)
    H, W = shape
    vol = np.full((len(secs), H, W), 240, np.uint8)
    grids = {}
    for s, g in compose_all(ref, secs, pairs, shape):
        grids[s] = g
        gray = None
        if gray_dir is not None:
            gray = imread(Path(gray_dir) / gray_pattern.format(s), cv2.IMREAD_GRAYSCALE)
        vol[secs.index(s)] = warp_section(gray, g, shape) if gray is not None else 240
    if out_npy:
        np.save(str(out_npy), vol)
    return vol, grids


def build_grids(ref, secs, pairs, shape, smooth_sigma=40.0, max_dev=100.0, anchor_sigma=5.0,
                anchor_max=400.0, poses=None):
    """返回 {sec: grid} (断链片不在 dict 中). 在 compose_all 之上做平移再锚定 (anchor_sigma=0 关闭):
    用仿射预测各片在 ref 帧的组织质心 (原始片已质心居中 → c_s = A_s⁻¹·中心, 不受画布裁切影响),
    沿 z 高斯平滑 (anchor_sigma 片) 得目标轨迹, 残差 (= 逐对平移估计噪声的随机游走, 真实质心轨迹
    是平滑的) 作为平移修正加到 grid 上.
    注意这只适合没有位姿图的情况: 缺了大片组织的切片其 mask 质心天生偏离轨迹, 锚定会把它拉偏;
    用了位姿图 (poses) 时平移已有长程约束, 调用方应传 anchor_sigma=0."""
    h, w = shape
    c0 = np.array([w / 2, h / 2, 1.0])
    items = list(compose_all(ref, secs, pairs, shape, smooth_sigma, max_dev, poses))
    # 按 z 序排列 (items 从 ref 向两侧交替产出), 用 sec 序号排序
    items.sort(key=lambda t: t[0])
    ss = np.array([t[0] for t in items], np.float64)
    cen = np.array([np.linalg.inv(t[2]) @ c0 for t in items])[:, :2]     # (N,2) 预测质心 (ref 帧)
    if len(ss) >= 5 and anchor_sigma > 0:
        # 在等距 z 网格上平滑 (断链处用插值)
        zg = np.arange(ss[0], ss[-1] + 1)
        cg = np.stack([np.interp(zg, ss, cen[:, k]) for k in range(2)], 1)
        k = int(4 * anchor_sigma) | 1
        pad = k // 2
        # 核长必须是奇数 k (两侧各 pad): 旧写法 np.arange(-k//2, k//2+1) 对奇数 k 多出一项 (k+1),
        # 'valid' 卷积后比 zg 短 1 → 越界 (锚定代码 2026-12-09 写成后其实没跑通过)
        g = np.exp(-0.5 * (np.arange(-pad, pad + 1) / anchor_sigma) ** 2); g /= g.sum()
        sm = np.stack([np.convolve(np.pad(cg[:, c], pad, mode="edge"), g, mode="valid") for c in range(2)], 1)
        delta = sm[np.searchsorted(zg, ss)] - cen                       # 目标 − 预测 (ref 帧)
        mag = np.linalg.norm(delta, axis=1, keepdims=True)
        delta = delta * np.minimum(1.0, anchor_max / np.maximum(mag, 1e-6))
    else:
        delta = np.zeros_like(cen)
    out = {}
    for (s, grid, A), d in zip(items, delta):
        if np.linalg.norm(d) > 1e-3:
            # 在 ref 帧把组织平移 d ⇔ 采样网格平移 −A_lin·d
            grid = grid - (A[:2, :2].astype(np.float32) @ d.astype(np.float32))
        out[s] = grid
    return out
