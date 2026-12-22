# -*- coding: utf-8 -*-
"""块匹配对应 (TrakEM2 式) 的 groupwise 弹性增量.

MI BSpline (控制点间距 64px) 只能表达 ~64px 以上的形变; 血管级 (10-30px) 的错位靠它抹不平.
这里给每片在已对齐栈 (ref 帧) 上找稠密对应: 本片的每个图块到前后各 K 片邻居的已对齐图里做 NCC 块匹配
(搜索半径 radius), 多个邻居给出的位移彼此一致 (≥ min_support 个, 相差 < agree_tol) 的才算对应 ——
单个邻居的匹配会被周期性纹理/撕裂带偏, 多邻居一致才是真对应 (groupwise 的好处).
对应位移 → 核加权平滑 (sigma) 得增量场, 迭代剔除残差过大的对应, 无对应处增量为 0.

约定与 run_refine 一致: 增量 u 定义在 ref 帧, A'(x) = A(x + u(x)). 图块中心 x 的特征在邻居的 x+d 处 →
u(x+d) = −d."""
import numpy as np
import cv2


def _subpix(res, iy, ix):
    """抛物线亚像素峰值偏移 (dx, dy). 峰在边界上时该方向偏移取 0."""
    def one(lo, c, hi):
        denom = lo - 2 * c + hi
        return float(np.clip(0.5 * (lo - hi) / denom, -0.5, 0.5)) if abs(denom) > 1e-6 else 0.0
    dx = one(res[iy, ix - 1], res[iy, ix], res[iy, ix + 1]) if 0 < ix < res.shape[1] - 1 else 0.0
    dy = one(res[iy - 1, ix], res[iy, ix], res[iy + 1, ix]) if 0 < iy < res.shape[0] - 1 else 0.0
    return dx, dy


def match_neighbor(A, T, centers, patch, radius, excl, blur=0.0):
    """每个图块中心 (x,y) 在 T 的 ±radius 窗口里找 NCC 最大的位置.
    blur > 0: 先对两图做 Gaussian 平滑 (带通的高频端) —— 细胞级纹理片间本来就不同, 只在更大的结构上匹配.
    返回 disp (N,2) (= 匹配位置 − 中心), peak (N,), margin (N,) (= 主峰 − 附近次峰)."""
    r = patch // 2
    N = len(centers)
    disp = np.zeros((N, 2), np.float32)
    peak = np.full(N, -1.0, np.float32)
    margin = np.zeros(N, np.float32)
    Af = A.astype(np.float32)
    Tf = T.astype(np.float32)
    if blur > 0:
        Af = cv2.GaussianBlur(Af, (0, 0), blur)
        Tf = cv2.GaussianBlur(Tf, (0, 0), blur)
    H, W = A.shape
    for n, (x, y) in enumerate(centers):
        if x - r - radius < 0 or y - r - radius < 0 or x + r + radius > W or y + r + radius > H:
            continue
        tpl = Af[y - r:y + r, x - r:x + r]
        if tpl.std() < 1.0:
            continue
        win = Tf[y - r - radius:y + r + radius, x - r - radius:x + r + radius]
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        if res.size == 0:
            continue
        iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
        p = float(res[iy, ix])
        if not np.isfinite(p):
            continue
        dx, dy = _subpix(res, int(iy), int(ix))
        res[max(0, iy - excl):iy + excl + 1, max(0, ix - excl):ix + excl + 1] = -2.0     # 主峰邻域外的次峰
        p2 = float(res.max())
        disp[n] = (ix - radius + dx, iy - radius + dy)
        peak[n] = p
        margin[n] = p - p2
    return disp, peak, margin


def consensus(disps, peaks, margins, min_peak=0.45, min_margin=0.05, agree_tol=4.0, min_support=2):
    """多邻居一致: 每个图块, 取 "彼此相差 < agree_tol 的最多邻居" 那一簇, 簇大小 ≥ min_support 才算对应.
    返回 keep (N,), dmed (N,2), support (N,)."""
    D = np.stack(disps)                     # (K,N,2)
    ok = (np.stack(peaks) >= min_peak) & (np.stack(margins) >= min_margin)     # (K,N)
    K, N, _ = D.shape
    keep = np.zeros(N, bool)
    dmed = np.zeros((N, 2), np.float32)
    support = np.zeros(N, int)
    big = 1e6
    for n in range(N):
        okn = ok[:, n]
        if not okn.any():
            continue
        d = np.where(okn[:, None], D[:, n], big)
        dist = ((d[:, None, :] - d[None, :, :]) ** 2).sum(-1)
        within = (dist <= agree_tol * agree_tol) & okn[None, :]
        cnt = within.sum(1)
        b = int(cnt.argmax())
        if cnt[b] >= min_support:
            sel = d[within[b]]
            dmed[n] = np.median(sel, 0)
            support[n] = len(sel)
            keep[n] = True
    return keep, dmed, support


def smooth_field(pos, d, w, shape, sigma=16.0, reject=4.0, iters=3, min_frac=0.05):
    """核加权平滑 (Nadaraya-Watson, Gaussian sigma) + 迭代剔野. pos/d: (N,2) 采样位置 (ref 帧) 与位移.
    min_frac: 有效密度门限, 相对于 "单个平均权重样本的核峰密度" w̄/(2πσ²) —— 离最近样本超过 ~2.4σ 处增量为 0.
    返回 u (H,W,2) float32, inlier (N,)."""
    H, W = shape
    keep = w > 0
    inl = keep.copy()
    u = np.zeros((H, W, 2), np.float32)
    min_den = min_frac * float(np.median(w[keep])) / (2 * np.pi * sigma * sigma) if keep.any() else 1.0
    for _ in range(iters):
        num = np.zeros((H, W, 2), np.float64)
        den = np.zeros((H, W), np.float64)
        np.add.at(num, (pos[inl, 1], pos[inl, 0]), (d[inl] * w[inl, None]))
        np.add.at(den, (pos[inl, 1], pos[inl, 0]), w[inl])
        num = cv2.GaussianBlur(num, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        den = cv2.GaussianBlur(den, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        m = den > min_den
        u = np.where(m[..., None], num / np.maximum(den, 1e-9)[..., None], 0.0).astype(np.float32)
        res = np.linalg.norm(d - u[pos[:, 1], pos[:, 0]], axis=1)
        mad = np.median(res[keep]) if keep.any() else 0.0
        thr = max(reject, 3.0 * 1.4826 * mad)
        inl = keep & (res <= thr)
    return u, inl


def blockmatch_increment(A, nb_imgs, valid, step=24, patch=48, radius=24, excl=5, min_valid=0.85,
                         min_peak=0.45, min_margin=0.05, agree_tol=4.0, min_support=2, sigma=16.0,
                         reject=4.0, max_u=20.0, blur=0.0):
    """一片的增量: A (ref 帧本片图), nb_imgs (邻居 ref 帧图列表), valid (本片有效组织 mask).
    返回 dict(u, n_patch, n_corr, n_inl, resid_med, support_mean)."""
    H, W = A.shape
    r = patch // 2
    ys = np.arange(r, H - r, step)
    xs = np.arange(r, W - r, step)
    XX, YY = np.meshgrid(xs, ys)
    centers = np.column_stack([XX.ravel(), YY.ravel()])
    vf = cv2.boxFilter(valid.astype(np.float32), -1, (patch, patch), normalize=True)
    okpos = vf[centers[:, 1], centers[:, 0]] >= min_valid
    centers = centers[okpos]
    disps, peaks, margins = [], [], []
    for T in nb_imgs:
        d, p, m = match_neighbor(A, T, centers, patch, radius, excl, blur)
        disps.append(d); peaks.append(p); margins.append(m)
    keep, dmed, support = consensus(disps, peaks, margins, min_peak, min_margin, agree_tol, min_support)
    pos = centers[keep].astype(np.int64)
    d = dmed[keep]
    w = support[keep].astype(np.float64)
    stats = dict(n_patch=int(len(centers)), n_corr=int(keep.sum()), n_nb=len(nb_imgs))
    if len(pos) < 20:
        return dict(u=np.zeros((H, W, 2), np.float32), n_inl=0, resid_med=0.0, support_mean=0.0, **stats)
    # u(x+d) = −d
    tgt = np.clip(pos + np.round(d).astype(int), 0, None)
    tgt[:, 0] = np.minimum(tgt[:, 0], W - 1)
    tgt[:, 1] = np.minimum(tgt[:, 1], H - 1)
    u, inl = smooth_field(tgt, -d, w, (H, W), sigma=sigma, reject=reject)
    mag = np.linalg.norm(u, axis=-1)
    over = mag > max_u
    if over.any():
        u = u * (max_u / np.maximum(mag, 1e-6))[..., None]
    res = np.linalg.norm(-d - u[tgt[:, 1], tgt[:, 0]], axis=1)
    return dict(u=u.astype(np.float32), n_inl=int(inl.sum()),
                resid_med=float(np.median(res[inl])) if inl.any() else 0.0,
                support_mean=float(w.mean()) if len(w) else 0.0, **stats)
