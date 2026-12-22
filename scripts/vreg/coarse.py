# -*- coding: utf-8 -*-
"""粗对齐: PCA 质心 → 360° 旋转扫描 (tissue IoU) → 灰度 NCC 消歧 → blob RANSAC 精化. M: B帧→A帧.

旋转判据的取舍 (brainA 实测):
  - tissue IoU 在真实角度 ±30° 内敏锐 (0° 0.89 vs 15° 0.81 vs 30° 0.74), 但对 180° 歧义不敏感;
  - blob 互近邻 + RANSAC 内点数不可靠: 灌注脑片无血管内 RBC, 暗斑对应多为机会匹配
    (错误旋转 27° 反而比 0° 内点更多), 三个数据集的内点/匹配比也无差别;
  - 组织内模糊灰度 NCC 能分辨 180° (背腹结构不同) 和大角度.
故: IoU 扫描选候选 (含局部极大) → NCC 挑最优 → RANSAC 只在与所选 M 接近时接受."""
import numpy as np
import cv2

from vreg.landmarks import blob_landmarks


def _pca_params(mask):
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    ang = np.arctan2(vt[0, 1], vt[0, 0])
    return c, ang


def _rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _iou_of(tA, tB, M):
    h, w = tA.shape
    warped = cv2.warpAffine((tB > 0).astype(np.uint8) * 255, M, (w, h))
    inter = np.logical_and(warped > 0, tA > 0).sum()
    union = np.logical_or(warped > 0, tA > 0).sum()
    return inter / max(union, 1)


def _phase_refine(tA, tB, M):
    """tissue mask 相位相关精化平移 (只在 IoU 改善时接受; 近圆形 mask 的相位相关会锁错).
    返回 (M', iou)."""
    h, w = tA.shape
    s0 = _iou_of(tA, tB, M)
    Wm = cv2.warpAffine((tB > 0).astype(np.float32), M, (w, h))
    A_f = (tA > 0).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(A_f, Wm)
    M2 = M.copy()
    if np.isfinite(dx) and np.isfinite(dy) and abs(dx) < w * 0.4 and abs(dy) < h * 0.4:
        M2[0, 2] += dx
        M2[1, 2] += dy
        s1 = _iou_of(tA, tB, M2)
        if s1 > s0:
            return M2, s1
    return M, s0


def ncc_warped(gA, gB, tA, tB, M, blur=8.0, gA_blur=None):
    """B 经 M 对到 A 帧后, 在组织重叠区内比较模糊灰度的 NCC (大结构: 脑室/皮层/髓质).
    gA_blur: A 的模糊图 (扫描多个 M 时复用, 省一半模糊)."""
    h, w = gA.shape
    wb = cv2.warpAffine(gB.astype(np.float32), M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    mb = cv2.warpAffine((tB > 0).astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
    valid = mb & (tA > 0)
    if valid.sum() < 2000:
        return -1.0
    a = (gA_blur if gA_blur is not None else cv2.GaussianBlur(gA.astype(np.float32), (0, 0), blur))[valid]
    b = cv2.GaussianBlur(wb, (0, 0), blur)[valid]
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else -1.0


def _ncc_peaks_enabled():
    """粗对齐候选峰是否并入 NCC 峰 (见 rotation_candidates). 默认开; VREG_NCC_PEAKS=0 关闭
    (退回 12-09 的纯 IoU 峰行为). 用环境变量是为了调度器的子进程继承同一设置."""
    import os
    return os.environ.get("VREG_NCC_PEAKS", "1") != "0"


def rotation_candidates(tA, tB, gA, gB, step_deg=15, fine_deg=2.0, iou_tol=0.03):
    """360° 每 step_deg 扫 IoU (相位相关定平移) → 取局部极大 → ±step_deg 细扫 → 保留 IoU ≥ max-tol
    的候选, 用 NCC 消歧. 返回 [(M, iou, ncc)] 按 ncc 降序.

    VREG_NCC_PEAKS=1: 同一组 24 个角度上再算一遍组织内 NCC, 候选峰取 IoU 峰 ∪ NCC 峰 (各前 4 个局部极大),
    NCC 峰按 NCC 细扫, 候选保留条件放宽到 IoU ≥ max − 0.08.
    原因 (brainA 实测): 近圆脑片 ±60° 内 IoU 只变 0.01-0.03, "IoU 局部极大"基本是噪声, 真实角度不在
    前 4 个 IoU 峰 ±15° 内就永远选不到 —— 相邻对粗旋转能错 20° (51-52), 是长栈漂移的主要来源之一;
    而模糊灰度 NCC 在同样范围上是干净的单峰 (0.54 vs 错角度 0.38)."""
    cA, aA = _pca_params(tA)
    cB, aB = _pca_params(tB)

    def M_of(th):
        R = _rot(th)
        return np.hstack([R, (cB - R @ cA).reshape(2, 1)])

    coarse = []
    for k in range(360 // step_deg):
        th = aB - aA + np.deg2rad(k * step_deg)
        M, iou = _phase_refine(tA, tB, M_of(th))
        coarse.append((th, M, iou))
    n = len(coarse)
    ious = np.array([c[2] for c in coarse])
    local_max = [i for i in range(n) if ious[i] >= ious[i - 1] and ious[i] >= ious[(i + 1) % n]]
    pk_iou = sorted(local_max, key=lambda i: -ious[i])[:4]
    ncc_coarse = None
    gAb = None
    if _ncc_peaks_enabled():
        gAb = cv2.GaussianBlur(gA.astype(np.float32), (0, 0), 8.0)
        ncc_coarse = np.array([ncc_warped(gA, gB, tA, tB, M, gA_blur=gAb) for _, M, _ in coarse])
        lm_n = [i for i in range(n) if ncc_coarse[i] >= ncc_coarse[i - 1] and ncc_coarse[i] >= ncc_coarse[(i + 1) % n]]
        pk_ncc = sorted(lm_n, key=lambda i: -ncc_coarse[i])[:4]
    else:
        pk_ncc = []
    cands = []
    # 细扫: 绕质心旋转 (平移沿用粗扫结果), 最后再精化一次平移. IoU 峰按 IoU 细扫, NCC 峰按 NCC 细扫
    # (同一角度既是 IoU 峰又是 NCC 峰时两种各出一个候选, 最后统一按 NCC 择优)
    for by_ncc, pks in ((False, pk_iou), (True, pk_ncc)):
        for i in pks:
            th0, M0, iou0 = coarse[i]
            best = (M0, iou0, th0, ncc_coarse[i] if ncc_coarse is not None else -1.0)
            for d in np.deg2rad(np.arange(-step_deg, step_deg + 0.1, fine_deg)):
                M2 = M_of(th0 + d)
                if by_ncc:
                    v = ncc_warped(gA, gB, tA, tB, M2, gA_blur=gAb)
                    if v > best[3]:
                        best = (M2, _iou_of(tA, tB, M2), th0 + d, v)
                else:
                    iou2 = _iou_of(tA, tB, M2)
                    if iou2 > best[1]:
                        best = (M2, iou2, th0 + d, best[3])
            M3, iou3 = _phase_refine(tA, tB, best[0])
            if by_ncc:
                # 近圆 mask 的相位相关平移会锁错: 只在 NCC 不降时接受
                v3 = ncc_warped(gA, gB, tA, tB, M3, gA_blur=gAb)
                if v3 >= best[3] - 0.005:
                    best = (M3, iou3, best[2], v3)
            elif iou3 > best[1]:
                best = (M3, iou3, best[2], best[3])
            cands.append(best[:3])
    iou_max = max(c[1] for c in cands)
    tol = 0.08 if pk_ncc else iou_tol
    out = []
    for M, iou, th in cands:
        if iou >= iou_max - tol:
            out.append((M, iou, ncc_warped(gA, gB, tA, tB, M, gA_blur=gAb)))
    # 强制加入最小旋转候选 (≈0°): 碎片片 IoU 处处低且可能在大角度处取最大, 让 NCC 有机会否决
    k0 = int(np.round((-np.degrees(aB - aA)) % 360 / step_deg)) % (360 // step_deg)
    M0, iou0 = _phase_refine(tA, tB, M_of(coarse[k0][0]))
    if all(abs(np.degrees(np.arctan2(m[1, 0], m[0, 0]))) > step_deg for m, _, _ in out):
        out.append((M0, iou0, ncc_warped(gA, gB, tA, tB, M0, gA_blur=gAb)))
    # 轻微旋转先验 (≤0.02): NCC 有区分时 (差 ≥0.05) 可忽略, 无区分时 (碎片片 dice/NCC 都低) 偏向小角度
    def key(c):
        rot = abs(np.degrees(np.arctan2(c[0][1, 0], c[0][0, 0])))
        return c[2] + 0.02 * (1 - rot / 180.0)
    out.sort(key=key, reverse=True)
    return out


def coarse_affine(tA, tB):
    """仅 tissue 形状的粗对齐 (IoU 判据; 供不需要灰度的场合). 返回 (M, iou)."""
    cA, aA = _pca_params(tA)
    cB, aB = _pca_params(tB)
    best, best_score = None, -1
    for dth in np.deg2rad(np.arange(0, 360, 15)):
        R = _rot(aB - aA + dth)
        M = np.hstack([R, (cB - R @ cA).reshape(2, 1)])
        M2, s = _phase_refine(tA, tB, M)
        if s > best_score:
            best_score, best = s, M2
    return best, best_score


def match_blobs(pA, pB, M, dist_gate=40, area_ratio=3.0):
    """门控+互近邻匹配. pA/pB: (N,3)[cx,cy,area]. 返回 ia, ib, d."""
    if len(pA) == 0 or len(pB) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    pB_w = (M[:, :2] @ pB[:, :2].T + M[:, 2:3]).T
    D = np.linalg.norm(pA[:, None, :2] - pB_w[None, :, :2], axis=2)
    ar = np.maximum(pA[:, None, 2] / np.maximum(pB[None, :, 2], 1e-9),
                    pB[None, :, 2] / np.maximum(pA[:, None, 2], 1e-9))
    D = np.where(ar < area_ratio, D, 1e9)
    ia = np.arange(len(pA))
    ib = D.argmin(1)
    d = D[ia, ib]
    keep = d < dist_gate
    jb = D.argmin(0)
    mutual = np.array([jb[ib[i]] == i for i in range(len(pA))])
    keep &= mutual
    return ia[keep], ib[keep], d[keep]


def ransac_affine(pA, pB, ia, ib, ransac_th=8.0, min_inliers=20):
    """匹配对 → RANSAC 仿射 (B→A). 返回 (M, inlier_mask) 或 (None, None)."""
    if len(ia) < min_inliers:
        return None, None
    src = pB[ib][:, :2].astype(np.float32)
    dst = pA[ia][:, :2].astype(np.float32)
    Mr, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                   ransacReprojThreshold=ransac_th, maxIters=5000)
    if Mr is None:
        return None, None
    return Mr, inl.ravel() > 0


def _close(M1, M2, rot_tol_deg=6.0, scale_tol=0.12, trans_tol=40.0):
    """两个仿射是否接近 (旋转/尺度/平移)."""
    def decompose(M):
        th = np.arctan2(M[1, 0], M[0, 0])
        s = np.sqrt(abs(np.linalg.det(M[:, :2])))
        return th, s, M[:, 2]
    th1, s1, t1 = decompose(M1)
    th2, s2, t2 = decompose(M2)
    dth = np.degrees(abs((th1 - th2 + np.pi) % (2 * np.pi) - np.pi))
    return dth <= rot_tol_deg and abs(s1 - s2) <= scale_tol and np.linalg.norm(t1 - t2) <= trans_tol


def coarse_pair(secA, secB, M_override=None):
    """完整粗对齐一步到位. 返回 dict(M, dice, ncc, rot_trusted, n_match, n_inlier, resid_med,
    ransac_used, ptsA, ptsB, pA, pB).
    M_override: 给定仿射 (posegraph.refine_edge 的精化结果) 时跳过旋转候选搜索, 直接用它做
    blob 匹配 + RANSAC 内点筛选; 此时不再让 RANSAC 仿射覆盖 M (内容优化过的相似变换更准)."""
    tA, tB = secA["tissue"], secB["tissue"]
    gA, gB = secA["gray"], secB["gray"]
    vA = (tA > 0) & (secA["hole"] == 0)
    vB = (tB > 0) & (secB["hole"] == 0)
    pA = blob_landmarks(gA, vA)
    pB = blob_landmarks(gB, vB)
    if M_override is None:
        cands = rotation_candidates(tA, tB, gA, gB)
        M, dice, ncc = cands[0]
        rot = abs(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        rot_trusted = ncc >= (0.2 if rot <= 45 else 0.4)      # 大角度需要更强的内容证据
        if not rot_trusted and rot > 45:                       # 退回最小旋转候选 (平移仍由 IoU 精化)
            M, dice, ncc = min(cands, key=lambda c: abs(np.degrees(np.arctan2(c[0][1, 0], c[0][0, 0]))))
    else:
        M = np.asarray(M_override, np.float64)
        dice = _iou_of(tA, tB, M)
        ncc = ncc_warped(gA, gB, tA, tB, M)
        rot = abs(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        rot_trusted = ncc >= (0.2 if rot <= 45 else 0.4)
    ia, ib, _ = match_blobs(pA, pB, M)
    Mr, inl = ransac_affine(pA, pB, ia, ib)
    ransac_used = Mr is not None and _close(Mr, M)
    if ransac_used and M_override is None:
        M = Mr
        dice = _iou_of(tA, tB, M)
    ptsA = ptsB = np.zeros((0, 2))
    resid_med = 99.0
    if inl is not None and inl.sum() > 0:
        src = pB[ib][inl][:, :2]
        dst = pA[ia][inl][:, :2]
        r = np.linalg.norm(dst - (M[:, :2] @ src.T + M[:, 2:3]).T, axis=1)
        resid_med = float(np.median(r))
        ptsA, ptsB = dst, src
    return {"M": M, "dice": dice, "ncc": ncc, "n_match": len(ia), "rot_trusted": int(rot_trusted),
            "n_inlier": int(inl.sum()) if inl is not None else 0,
            "resid_med": resid_med, "ransac_used": int(ransac_used),
            "ptsA": ptsA, "ptsB": ptsB, "pA": pA, "pB": pB}
