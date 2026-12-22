# -*- coding: utf-8 -*-
"""高分辨率 (2048) 血管截面检测、3D 跨层轨迹追踪与血管连续性定量评估.

核心设计 (针对 H&E 连续切片, 兼容灌注脑片无 RBC 场景与含管腔/暗斑的胰腺癌):
  1) 血管截面检测 (detect_vessels_gray):
     - 主信号 'lumen' (封闭亮腔): 仅在组织实体的封闭内部 (排除与外背景连通的裂口/大脑室),
       检测局部显著亮于周围组织实质、高实心度 (solidity>=0.70)、合理长宽比 (aspect<=4.5)、
       且四面被真实染色组织完整包围 (rim_frac>=0.75) 的圆形/椭圆形管腔截面.
     - 辅信号 'dark' (可选, 深色血栓/深染管腔): 局部显著暗于周围组织、高凸性圆形暗斑.
  2) 3D 跨层血管追踪 (track_vessels_3d):
     - 阻尼线性速度预测 + 同类/面积比/空间距离门控 + Hungarian 全局最优二分匹配
       (scipy.optimize.linear_sum_assignment), 支持跨 1-2 层短缺口桥接.
  3) 血管连续性定量评测 (evaluate_vessel_continuity):
     - 无参数相邻/跨 2 层血管掩码 Dice (完全不依赖追踪超参);
     - 3D 轨迹数 (L>=5 / >=10 / >=20)、总追踪层数、最长/中位/p90 长度、连续率;
     - 轨迹横向抖动 (二阶差分等效标准差 sigma_lat = ||p_{k+1}-2p_k+p_{k-1}||/sqrt(6) 与平滑样条残差).
"""
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Sequence

import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment


@dataclass
class VesselDet:
    z: int                  # 切片索引 (0..N-1)
    sec: int                # 原始切片号
    cx: float
    cy: float
    area: float             # px^2
    equiv_r: float          # 等效半径 sqrt(area/pi)
    aspect: float           # 长短轴比 >= 1
    solidity: float
    contrast: float         # 腔与环形壁的灰度差 (正值)
    kind: str               # 'lumen' or 'dark'


@dataclass
class VesselTrack:
    tid: int
    kind: str
    dets: List[VesselDet] = field(default_factory=list)
    last_z: int = -1
    vx: float = 0.0
    vy: float = 0.0

    @property
    def length(self) -> int:
        return len(self.dets)

    @property
    def z_span(self) -> int:
        return (self.dets[-1].z - self.dets[0].z + 1) if self.dets else 0

    def predict(self, z: int, max_speed: float = 6.0) -> Tuple[float, float]:
        dz = z - self.last_z
        vx = float(np.clip(self.vx, -max_speed, max_speed))
        vy = float(np.clip(self.vy, -max_speed, max_speed))
        last = self.dets[-1]
        return last.cx + vx * dz, last.cy + vy * dz

    def append(self, det: VesselDet):
        if self.dets:
            prev = self.dets[-1]
            dz = max(1, det.z - prev.z)
            inst_vx = (det.cx - prev.cx) / dz
            inst_vy = (det.cy - prev.cy) / dz
            if len(self.dets) == 1:
                self.vx, self.vy = 0.5 * inst_vx, 0.5 * inst_vy
            else:
                # 指数滑动平均估计局部倾角速度, 防单层抖动放大预测偏差
                self.vx = 0.65 * self.vx + 0.35 * inst_vx
                self.vy = 0.65 * self.vy + 0.35 * inst_vy
        self.dets.append(det)
        self.last_z = det.z


def _interior_tissue_mask(gray: np.ndarray, tissue: Optional[np.ndarray],
                          stain_thresh: int = 224, close_r: int = 14,
                          erode_r: int = 14) -> Tuple[np.ndarray, np.ndarray, float]:
    """构造真正染色组织的封闭内部掩码:
    - 排除画布背景 (240) 与扫描框白底 (229-239);
    - 用较小半径形态学闭运算只闭合中等以下血管腔 (直径 <= 2*close_r), 绝不把边缘切口裂隙闭合进来;
    - 返回 (inner_mask bool, stain_mask bool, stain_median_gray).
    """
    H, W = gray.shape
    base = (tissue > 0) if tissue is not None else np.ones((H, W), bool)
    stain = base & (gray < stain_thresh)
    if stain.sum() < 2000:
        return np.zeros((H, W), bool), stain, 200.0
    stain_med = float(np.median(gray[stain]))

    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    closed = cv2.morphologyEx(stain.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_cl)

    # 去掉与图像四周连通的外部背景 (同时去除所有与外缘连通的开口裂隙与切皱)
    inv = (closed == 0).astype(np.uint8)
    pad = np.pad(inv, 1, mode="constant", constant_values=1)
    cv2.floodFill(pad, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 2)
    ext_bg = pad[1:-1, 1:-1] == 2
    filled_entity = (~ext_bg).astype(np.uint8) * 255

    # 向内腐蚀, 远离组织最外轮廓防止把外皮凹凸褶皱误检为管腔
    if erode_r > 0:
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
        inner = cv2.erode(filled_entity, k_er) > 0
    else:
        inner = filled_entity > 0
    return inner, stain, stain_med


def detect_vessels_gray(
    gray: np.ndarray,
    tissue: Optional[np.ndarray] = None,
    z: int = 0,
    sec: int = 0,
    min_area: int = 16,
    max_area: int = 4500,
    min_solidity: float = 0.72,
    max_aspect: float = 4.0,
    min_rim_frac: float = 0.75,
    min_contrast: float = 11.0,
    min_abs_lumen: float = 220.0,
    stain_thresh: int = 224,
    detect_dark: bool = False,
    dark_contrast: float = 32.0,
    return_mask: bool = False,
):
    """在 2048 灰度切片上检测封闭血管/导管亮腔 (lumen).
    三数据集目检确认: 胰腺癌与灌注小鼠脑A/B 的跨层稳定 3D 管状结构均为高亮度封闭管腔;
    暗斑模式会误检褶皱(pancreas)与小脑颗粒层(brainB), 默认关闭 (detect_dark=False).
    绝对亮度门限 abs_floor = max(min_abs_lumen, stain_med + 10) 有效过滤深染颗粒层内的灰白间质缝隙.
    """
    H, W = gray.shape
    inner, stain, stain_med = _interior_tissue_mask(gray, tissue, stain_thresh=stain_thresh)
    if inner.sum() < 5000:
        if return_mask:
            z0 = np.zeros((H, W), np.uint8)
            return [], z0, z0
        return []

    g_f = gray.astype(np.float32)
    # 局部组织基线 (只用染色组织像素估计局部亮度, 防止大亮腔自身拉高局部基线)
    st_f = stain.astype(np.float32)
    sig_bg = 18.0
    num_bg = cv2.GaussianBlur(g_f * st_f, (0, 0), sig_bg)
    den_bg = cv2.GaussianBlur(st_f, (0, 0), sig_bg)
    loc_bg = np.where(den_bg > 0.15, num_bg / np.maximum(den_bg, 1e-4), stain_med)

    # ---- A. 封闭亮腔 (灌注血管/导管截面) ----
    # 必须既显著亮于周围组织, 又达到真正的空腔绝对亮度 (排除小脑颗粒层等深染区里的中灰缝隙)
    abs_floor = max(float(min_abs_lumen), stain_med + 10.0)
    cand_l = inner & ((g_f - loc_bg) > min_contrast) & (g_f >= abs_floor)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand_l_u8 = cv2.morphologyEx(cand_l.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
    cand_l_u8 = cv2.morphologyEx(cand_l_u8, cv2.MORPH_CLOSE, k3)

    # ---- B. 局部显著暗斑 (默认关闭) ----
    cand_d_u8 = np.zeros((H, W), np.uint8)
    if detect_dark:
        cand_d = inner & stain & ((loc_bg - g_f) > dark_contrast) & (g_f < stain_med - dark_contrast)
        cand_d_u8 = cv2.morphologyEx(cand_d.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
        cand_d_u8 = cv2.morphologyEx(cand_d_u8, cv2.MORPH_CLOSE, k3)

    dets: List[VesselDet] = []
    lumen_keep = np.zeros((H, W), np.uint8) if return_mask else None
    dark_keep = np.zeros((H, W), np.uint8) if return_mask else None

    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # 4px 环形组织壁

    def _filter_comps(cand_u8: np.ndarray, kind: str, keep_buf: Optional[np.ndarray],
                      c_min: float, max_a: int):
        n, labels, stats, cents = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if not (min_area <= area <= max_a):
                continue
            x0, y0, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
            pad = 6
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(W, x0 + w + pad), min(H, y0 + h + pad)
            comp = (labels[ry0:ry1, rx0:rx1] == i)
            comp_u8 = comp.astype(np.uint8)

            cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / max(hull_area, 1.0)
            if solidity < min_solidity:
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            lo_ax, hi_ax = min(rw, rh), max(rw, rh)
            aspect = hi_ax / max(lo_ax, 1.0)
            if aspect > max_aspect:
                continue

            rim = (cv2.dilate(comp_u8, k_rim) > 0) & (~comp)
            if rim.sum() < 8:
                continue
            st_roi = stain[ry0:ry1, rx0:rx1]
            g_roi = g_f[ry0:ry1, rx0:rx1]
            rim_frac = float(st_roi[rim].mean())
            if rim_frac < min_rim_frac:
                continue
            wall_px = g_roi[rim & st_roi]
            if len(wall_px) < 5:
                continue
            wall_val = float(np.median(wall_px))
            in_px = g_roi[comp]
            in_val = float(np.mean(in_px))
            if kind == "lumen" and in_val < abs_floor:
                continue
            contrast = (in_val - wall_val) if kind == "lumen" else (wall_val - in_val)
            if contrast < c_min:
                continue

            cx, cy = float(cents[i, 0]), float(cents[i, 1])
            dets.append(VesselDet(
                z=z, sec=sec, cx=cx, cy=cy, area=float(area),
                equiv_r=float(np.sqrt(area / np.pi)),
                aspect=float(aspect), solidity=float(solidity),
                contrast=float(contrast), kind=kind,
            ))
            if keep_buf is not None:
                keep_buf[ry0:ry1, rx0:rx1][comp] = 255

    _filter_comps(cand_l_u8, "lumen", lumen_keep, min_contrast, max_area)
    if detect_dark:
        _filter_comps(cand_d_u8, "dark", dark_keep, dark_contrast, min(max_area, 2500))

    if return_mask:
        return dets, lumen_keep, dark_keep
    return dets


def track_vessels_3d(
    dets_by_z: Sequence[List[VesselDet]],
    max_gap: int = 2,
    base_dist_gate: float = 16.0,
    max_area_ratio: float = 2.8,
    max_speed: float = 6.0,
) -> List[VesselTrack]:
    """多层 3D 血管轨迹追踪 (阻尼线性预测 + Hungarian 全局最优二分匹配, 按 kind 分组)."""
    all_tracks: List[VesselTrack] = []
    next_tid = 0

    for kind in ("lumen", "dark"):
        active: List[VesselTrack] = []
        finished: List[VesselTrack] = []

        for z, dets_all in enumerate(dets_by_z):
            dets = [d for d in dets_all if d.kind == kind]
            # 将超过 max_gap 未更新的轨迹归档
            still_active = []
            for tr in active:
                if z - tr.last_z <= max_gap:
                    still_active.append(tr)
                else:
                    finished.append(tr)
            active = still_active

            if not dets:
                continue
            if not active:
                for d in dets:
                    tr = VesselTrack(tid=next_tid, kind=kind)
                    next_tid += 1
                    tr.append(d)
                    active.append(tr)
                continue

            M, K = len(active), len(dets)
            BIG = 1e6
            cost = np.full((M, K), BIG, dtype=np.float64)
            for i, tr in enumerate(active):
                px, py = tr.predict(z, max_speed=max_speed)
                last = tr.dets[-1]
                dz = z - tr.last_z
                # 大血管允许稍宽的质心偏移门限; 跨层 gap 适当放宽
                gate = max(base_dist_gate, 1.15 * last.equiv_r) * (1.0 + 0.35 * (dz - 1))
                for j, d in enumerate(dets):
                    dist = float(np.hypot(d.cx - px, d.cy - py))
                    if dist > gate:
                        continue
                    ar = max(d.area / max(last.area, 1.0), last.area / max(d.area, 1.0))
                    if ar > max_area_ratio:
                        continue
                    cost[i, j] = dist + 4.0 * abs(np.log(d.area / max(last.area, 1.0))) + 2.5 * (dz - 1)

            row_ind, col_ind = linear_sum_assignment(cost)
            matched_dets = set()
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] < BIG * 0.5:
                    active[i].append(dets[j])
                    matched_dets.add(j)

            for j, d in enumerate(dets):
                if j not in matched_dets:
                    tr = VesselTrack(tid=next_tid, kind=kind)
                    next_tid += 1
                    tr.append(d)
                    active.append(tr)

        all_tracks.extend(finished)
        all_tracks.extend(active)

    all_tracks.sort(key=lambda t: (-t.length, t.tid))
    return all_tracks


def track_smoothness_metrics(tr: VesselTrack) -> Dict[str, float]:
    """单条轨迹的横向抖动指标:
      - sigma_lat: 沿 z 的二阶差分等效横向噪声 std = mean(||p_{k+1}-2p_k+p_{k-1}||) / sqrt(6)
        (对连续 z 步长归一; 对独立横向高斯噪声 sigma, 二阶差分 RMS 精确为 sqrt(6)*sigma)
      - smooth_res: 相对 5 点高斯平滑中心线的横向残差中位数 (px)
    """
    pts = np.array([[d.cx, d.cy] for d in tr.dets], dtype=np.float64)
    zs = np.array([d.z for d in tr.dets], dtype=np.float64)
    if len(pts) < 3:
        return {"sigma_lat": float("nan"), "smooth_res": float("nan")}

    # 考虑非均匀 z 步长 (跨缺口时) 的二阶导数近似: 在节点 k 处用两侧线性插值中点偏差
    # e_k = p_k - [(z_{k+1}-z_k)*p_{k-1} + (z_k-z_{k-1})*p_{k+1}] / (z_{k+1}-z_{k-1})
    # 等间距 (dz=1) 时 e_k = -0.5 * (p_{k+1} - 2p_k + p_{k-1}); 独立噪声 std=sigma 时 E[|e_k|^2] = 1.5 * 2 * sigma^2?
    # 校验: e_x = x_k - 0.5*(x_{k-1}+x_{k+1}), Var(e_x) = (1 + 0.25 + 0.25) sigma^2 = 1.5 sigma^2
    # 2D 位移模长 |e|^2 = e_x^2 + e_y^2, E[|e|^2] = 1.5 * E[r^2] => rms(|e|) / sqrt(1.5) = rms(r)
    errs = []
    for k in range(1, len(pts) - 1):
        dz1 = zs[k] - zs[k - 1]
        dz2 = zs[k + 1] - zs[k]
        w_prev = dz2 / (dz1 + dz2)
        w_next = dz1 / (dz1 + dz2)
        pred = w_prev * pts[k - 1] + w_next * pts[k + 1]
        errs.append(float(np.linalg.norm(pts[k] - pred)))
    errs = np.array(errs, dtype=np.float64)
    sigma_lat = float(np.sqrt(np.mean(errs ** 2) / 1.5))

    # 高斯平滑中心线残差 (z 方向 sigma=1.5 层, 仅在长度 >= 5 的轨迹上)
    if len(pts) >= 5:
        z_grid = np.arange(int(zs[0]), int(zs[-1]) + 1)
        px_g = np.interp(z_grid, zs, pts[:, 0])
        py_g = np.interp(z_grid, zs, pts[:, 1])
        kern = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
        kern /= kern.sum()
        sx = np.convolve(np.pad(px_g, 4, mode="edge"), kern, mode="valid")
        sy = np.convolve(np.pad(py_g, 4, mode="edge"), kern, mode="valid")
        idx = (zs - zs[0]).astype(int)
        res = np.hypot(pts[:, 0] - sx[idx], pts[:, 1] - sy[idx])
        smooth_res = float(np.median(res))
    else:
        smooth_res = float("nan")
    return {"sigma_lat": sigma_lat, "smooth_res": smooth_res}


def smooth_track_targets(
    tracks: Sequence[VesselTrack],
    min_len: int = 8,
    z_sigma: float = 2.0,
    max_shift: float = 12.0,
) -> Dict[int, List[Tuple[float, float, float, float, float]]]:
    """从跨层 3D 血管轨迹生成每层的平滑中心线目标锚点 (供显式血管连续性约束使用).
    返回 {z: [(tx, ty, dx, dy, weight), ...]}:
      (tx, ty) = 该层平滑中心线目标位置;
      (dx, dy) = (cx - tx, cy - ty), 即 u(tx, ty) 应逼近 (dx, dy) 以使 A(tx+dx, ty+dy) = A(cx, cy) 拉回目标位!
      weight   = 按轨迹长度归一的置信权重.
    """
    per_z: Dict[int, List[Tuple[float, float, float, float, float]]] = {}
    rad = int(round(3.0 * z_sigma))
    kern = np.exp(-0.5 * (np.arange(-rad, rad + 1) / z_sigma) ** 2)
    kern /= kern.sum()

    for tr in tracks:
        if tr.length < min_len:
            continue
        pts = np.array([[d.cx, d.cy] for d in tr.dets], dtype=np.float64)
        zs = np.array([d.z for d in tr.dets], dtype=np.float64)
        z0, z1 = int(zs[0]), int(zs[-1])
        z_grid = np.arange(z0, z1 + 1)
        px_g = np.interp(z_grid, zs, pts[:, 0])
        py_g = np.interp(z_grid, zs, pts[:, 1])
        sx = np.convolve(np.pad(px_g, rad, mode="edge"), kern, mode="valid")
        sy = np.convolve(np.pad(py_g, rad, mode="edge"), kern, mode="valid")
        w_tr = min(1.0, tr.length / 20.0)
        for d in tr.dets:
            gi = d.z - z0
            tx, ty = float(sx[gi]), float(sy[gi])
            dx, dy = float(d.cx - tx), float(d.cy - ty)
            mag = float(np.hypot(dx, dy))
            if mag > max_shift:
                continue  # 异常跳变点丢弃, 不强拉
            per_z.setdefault(d.z, []).append((tx, ty, dx, dy, w_tr))
    return per_z


def mask_stack_dice(masks: Sequence[np.ndarray], step: int = 1) -> Tuple[float, float]:
    """无参数相邻/跨 step 层血管掩码 3D Dice (中位数, 均值)."""
    vals = []
    for k in range(len(masks) - step):
        a = masks[k] > 0
        b = masks[k + step] > 0
        sa, sb = int(a.sum()), int(b.sum())
        if sa + sb < 200:
            continue
        inter = int((a & b).sum())
        vals.append(2.0 * inter / (sa + sb))
    if not vals:
        return float("nan"), float("nan")
    return float(np.median(vals)), float(np.mean(vals))


def evaluate_vessel_continuity(
    dets_by_z: Sequence[List[VesselDet]],
    tracks: Sequence[VesselTrack],
    lumen_masks: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, float]:
    """汇总 3D 血管连续性与轨迹平滑度全套定量指标."""
    n_dets_tot = sum(len(d) for d in dets_by_z)
    n_lumen = sum(1 for ds in dets_by_z for d in ds if d.kind == "lumen")
    n_dark = sum(1 for ds in dets_by_z for d in ds if d.kind == "dark")

    tr5 = [t for t in tracks if t.length >= 5]
    tr10 = [t for t in tracks if t.length >= 10]
    tr20 = [t for t in tracks if t.length >= 20]

    dets_in_tr5 = sum(t.length for t in tr5)
    dets_in_tr10 = sum(t.length for t in tr10)
    lens5 = [t.length for t in tr5]

    m5 = [track_smoothness_metrics(t) for t in tr5]
    m10 = [track_smoothness_metrics(t) for t in tr10]
    sig5 = [x["sigma_lat"] for x in m5 if np.isfinite(x["sigma_lat"])]
    sig10 = [x["sigma_lat"] for x in m10 if np.isfinite(x["sigma_lat"])]
    res10 = [x["smooth_res"] for x in m10 if np.isfinite(x["smooth_res"])]

    out = {
        "n_slices": len(dets_by_z),
        "n_dets_total": n_dets_tot,
        "n_dets_per_slice": round(n_dets_tot / max(1, len(dets_by_z)), 1),
        "n_lumen": n_lumen,
        "n_dark": n_dark,
        "n_tracks_ge5": len(tr5),
        "n_tracks_ge10": len(tr10),
        "n_tracks_ge20": len(tr20),
        "vessel_layers_ge5": dets_in_tr5,
        "vessel_layers_ge10": dets_in_tr10,
        "continuity_rate_ge5": round(dets_in_tr5 / max(1, n_dets_tot), 4),
        "continuity_rate_ge10": round(dets_in_tr10 / max(1, n_dets_tot), 4),
        "track_len_max": int(max(lens5)) if lens5 else 0,
        "track_len_med_ge5": float(np.median(lens5)) if lens5 else 0.0,
        "track_len_p90_ge5": float(np.percentile(lens5, 90)) if lens5 else 0.0,
        "sigma_lat_med_ge5": round(float(np.median(sig5)), 3) if sig5 else float("nan"),
        "sigma_lat_med_ge10": round(float(np.median(sig10)), 3) if sig10 else float("nan"),
        "sigma_lat_p90_ge10": round(float(np.percentile(sig10, 90)), 3) if sig10 else float("nan"),
        "smooth_res_med_ge10": round(float(np.median(res10)), 3) if res10 else float("nan"),
    }
    if lumen_masks is not None:
        d1_med, d1_mean = mask_stack_dice(lumen_masks, step=1)
        d2_med, d2_mean = mask_stack_dice(lumen_masks, step=2)
        out.update({
            "lumen_dice_adj_med": round(d1_med, 4),
            "lumen_dice_adj_mean": round(d1_mean, 4),
            "lumen_dice_skip2_med": round(d2_med, 4),
        })
    return out


def template_vessel_salience(
    T_u8: np.ndarray,
    valid_T: np.ndarray,
    dilate_r: int = 12,
    blur_sig: float = 8.0,
) -> np.ndarray:
    """从多邻居共识模板 T (3072×3072) 生成光滑的血管/管壁显著性权重图 sal ∈ [0, 1].
    物理逻辑: 4 邻居平均模板中依然保持高亮度清晰轮廓的封闭管腔必为跨多层真实血管 (单层噪点已被平均压平);
    在管腔及周围管壁邻域提高 LNCC 权重, 不作直线/平滑假设、不碰质心噪声, 且完全固定于模板 T 零作弊空间."""
    H, W = T_u8.shape
    g20 = cv2.resize(T_u8, (2048, 2048), interpolation=cv2.INTER_AREA)
    t20 = cv2.resize((valid_T > 0).astype(np.uint8) * 255, (2048, 2048), interpolation=cv2.INTER_NEAREST)
    # 模板为多片平均, 对比度略低于单片, 用温和门限 (min_contrast=9, min_abs_lumen=218) 稳定召回真管腔
    _, lm, _ = detect_vessels_gray(
        g20, t20, detect_dark=False, min_contrast=9.0, min_abs_lumen=218.0, return_mask=True,
    )
    if lm.sum() == 0:
        return np.zeros((H, W), dtype=np.float32)
    if dilate_r > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
        lm = cv2.dilate(lm, k)
    sal = (lm > 0).astype(np.float32)
    if blur_sig > 0:
        sal = cv2.GaussianBlur(sal, (0, 0), blur_sig)
        mx = float(sal.max())
        if mx > 1e-6:
            sal = sal / mx
    return cv2.resize(sal, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
