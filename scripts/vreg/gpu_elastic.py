# -*- coding: utf-8 -*-
"""PyTorch GPU 细尺度微分同胚弹性配准 (3072 原生分辨率 groupwise 精化主力).

设计要点:
  1) 形变场参数化: 2D Uniform Cubic B-spline 控制网格 (C² 连续, 核全非负无振铃) →
     Stationary Velocity Field (SVF) + Scaling & Squaring 微分同胚积分 (天然保证 det(J) > 0, 无折叠).
  2) 多尺度级联: 粗→细逐级复合微分同胚 φ = φ_1 ∘ φ_2 ∘ ..., 每级只在原图上单次 warp (无二次模糊),
     最终位移场 u 满足与 vreg/elastic.py 完全一致的约定: warped(x) = img(x + u(x)).
  3) 相似性度量: 数值稳定、可分离高斯加权的 Masked LNCC (支持多窗口尺度, 对同模态 H&E 染色深浅不均
     和扫描条纹鲁棒, 局部噪声底限 eps 抑制平坦区过拟合) + 轻量轮廓一致性约束.
  4) 正则项: 控制网格上的无量纲二阶弯曲能 (Bending Energy, 对线性拉扯零惩罚, 专门抑制局部打褶)
     + 轻量一阶应变正则 + 显式 Jacobian 下界惩罚 (双保险 0% 折叠).
"""
import time
import threading
from dataclasses import dataclass
from typing import Sequence, Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn.functional as F


_CACHE_LOCK = threading.Lock()
_BSPLINE_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_GAUSS_CACHE: Dict[Tuple[int, float, str], torch.Tensor] = {}
_BASE_GRID_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _bspline_table_1d(length: int, stride: int, device: torch.device):
    """预计算 1D Uniform Cubic B-spline 的索引与 4 个基函数权重.
    控制点数 n_ctrl = (length - 1) // stride + 4, 保证所有像素 4 邻域均严格在 [0, n_ctrl-1]."""
    key = (length, stride, str(device))
    cached = _BSPLINE_CACHE.get(key)
    if cached is not None:
        return cached
    p = torch.arange(length, device=device, dtype=torch.float32)
    u = p / float(stride) + 1.0
    idx = torch.floor(u).long()
    t = u - idx.float()
    t2 = t * t
    t3 = t2 * t
    w0 = ((1.0 - t) ** 3) / 6.0
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    w3 = t3 / 6.0
    w = torch.stack([w0, w1, w2, w3], dim=0)  # (4, L)
    with _CACHE_LOCK:
        _BSPLINE_CACHE[key] = (idx, w)
    return idx, w


def bspline_grid_shape(hw: Tuple[int, int], stride: int) -> Tuple[int, int]:
    h, w = hw
    return (h - 1) // stride + 4, (w - 1) // stride + 4


def bspline_upsample_2d(ctrl: torch.Tensor, out_hw: Tuple[int, int], stride: int) -> torch.Tensor:
    """精确 2D 可分离 Uniform Cubic B-spline 上采样.
    ctrl: (B, C, gh, gw) → out: (B, C, H, W)."""
    H, W = out_hw
    dev = ctrl.device
    iy, wy = _bspline_table_1d(H, stride, dev)
    ix, wx = _bspline_table_1d(W, stride, dev)
    # 先沿 Y 上采样: (B, C, gh, gw) -> (B, C, H, gw)
    tmp = (ctrl[:, :, iy - 1, :] * wy[0].view(1, 1, H, 1)
           + ctrl[:, :, iy, :] * wy[1].view(1, 1, H, 1)
           + ctrl[:, :, iy + 1, :] * wy[2].view(1, 1, H, 1)
           + ctrl[:, :, iy + 2, :] * wy[3].view(1, 1, H, 1))
    # 再沿 X 上采样: (B, C, H, gw) -> (B, C, H, W)
    out = (tmp[:, :, :, ix - 1] * wx[0].view(1, 1, 1, W)
           + tmp[:, :, :, ix] * wx[1].view(1, 1, 1, W)
           + tmp[:, :, :, ix + 1] * wx[2].view(1, 1, 1, W)
           + tmp[:, :, :, ix + 2] * wx[3].view(1, 1, 1, W))
    return out


def _base_coords(H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """像素中心坐标网格 (1, H, W), 与 cv2.remap 完全一致: x in [0, W-1], y in [0, H-1]."""
    key = (H, W, str(device))
    cached = _BASE_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, H, 1).expand(1, H, W)
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, W).expand(1, H, W)
    with _CACHE_LOCK:
        _BASE_GRID_CACHE[key] = (xs, ys)
    return xs, ys


def _disp_to_norm_grid(u: torch.Tensor) -> torch.Tensor:
    """位移场 u (B, 2, H, W) [dx, dy in px] → grid_sample 规范化网格 (B, H, W, 2), align_corners=True."""
    _, _, H, W = u.shape
    xs, ys = _base_coords(H, W, u.device)
    sx = xs + u[:, 0]
    sy = ys + u[:, 1]
    gx = sx * (2.0 / (W - 1)) - 1.0
    gy = sy * (2.0 / (H - 1)) - 1.0
    return torch.stack([gx, gy], dim=-1)


def warp_tensor(img: torch.Tensor, u: torch.Tensor, mode: str = "bilinear",
                pad_val: float = 0.0, pad_mode: str = "constant") -> torch.Tensor:
    """warped(x) = img(x + u(x)).
    pad_mode='constant': 边界常值 pad_val (与 cv2.remap(BORDER_CONSTANT) 像素级等价).
    pad_mode='border': 边界复制外延 (适合位移场/速度场自复合, 避免画布边缘截断引发折叠).
    img: (B, C, H, W), u: (B, 2, H, W)."""
    grid = _disp_to_norm_grid(u)
    if pad_mode == "border":
        return F.grid_sample(img, grid, mode=mode, padding_mode="border", align_corners=True)
    if pad_val == 0.0:
        return F.grid_sample(img, grid, mode=mode, padding_mode="zeros", align_corners=True)
    return F.grid_sample(img - pad_val, grid, mode=mode, padding_mode="zeros", align_corners=True) + pad_val


def compose_disp(u_outer: torch.Tensor, u_inner: torch.Tensor) -> torch.Tensor:
    """复合位移场: 先应用 u_inner, 再应用 u_outer:
    (φ_outer ∘ φ_inner)(x) = x + u_inner(x) + u_outer(x + u_inner(x)).
    因此 A_new(x) = A_mid(x + u_inner(x)) = A(x + u_inner(x) + u_outer(x + u_inner(x)))."""
    return u_inner + warp_tensor(u_outer, u_inner, mode="bilinear", pad_mode="border")


def svf_integrate(v: torch.Tensor, n_steps: int = 6) -> torch.Tensor:
    """Scaling & Squaring 积分静态速度场 v → 微分同胚位移场 u = exp(v) - Id."""
    u = v * (1.0 / (1 << n_steps))
    for _ in range(n_steps):
        u = u + warp_tensor(u, u, mode="bilinear", pad_mode="border")
    return u


def _gauss_kernel_1d(win: int, sigma: Optional[float], device: torch.device) -> torch.Tensor:
    win = int(win) | 1
    sig = float(sigma) if sigma is not None else max(1.0, win / 4.5)
    key = (win, round(sig, 4), str(device))
    cached = _GAUSS_CACHE.get(key)
    if cached is not None:
        return cached
    r = win // 2
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sig) ** 2)
    k = k / k.sum()
    with _CACHE_LOCK:
        _GAUSS_CACHE[key] = k
    return k


def masked_lncc_loss(fixed: torch.Tensor, moving: torch.Tensor,
                     stat_mask: torch.Tensor, eval_mask: torch.Tensor,
                     wins: Sequence[int] = (19, 41), eps: float = 2.5e-4,
                     min_fill: float = 0.65,
                     pixel_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """多窗口高斯加权 Masked LNCC 损失 (返回 1 - weighted_mean(LNCC)).
    fixed, moving: (B, 1, H, W) float32 in [0, 1].
    stat_mask: (B, 1, H, W) float32 in {0, 1}, 固定模板组织域 (只在组织内统计均值/方差).
    eval_mask: (B, 1, H, W) float32 in {0, 1}, 固定评估域 (避免通过缩减有效区作弊).
    pixel_weight: 可选 (B, 1, H, W) float32 >= 1, 固定模板显著性加权 (如管腔/管壁邻域增强)."""
    m = stat_mask
    mI = m * fixed
    mJ = m * moving
    mI2 = mI * fixed
    mJ2 = mJ * moving
    mIJ = mI * moving
    # 6 通道打包一次做可分离 1D 分组卷积, A800 上 3072² < 1.5 ms
    stack = torch.cat([m, mI, mJ, mI2, mJ2, mIJ], dim=1)  # (B, 6, H, W)

    total_loss = fixed.new_zeros(())
    for win in wins:
        win_odd = int(win) | 1
        pad = win_odd // 2
        k1d = _gauss_kernel_1d(win_odd, None, fixed.device)
        kx = k1d.view(1, 1, 1, win_odd).expand(6, 1, 1, win_odd)
        ky = k1d.view(1, 1, win_odd, 1).expand(6, 1, win_odd, 1)
        s = F.conv2d(stack, kx, padding=(0, pad), groups=6)
        s = F.conv2d(s, ky, padding=(pad, 0), groups=6)
        N, sI, sJ, sI2, sJ2, sIJ = s.unbind(dim=1)  # each (B, H, W)
        invN = 1.0 / N.clamp(min=1e-4)
        muI = sI * invN
        muJ = sJ * invN
        varI = (sI2 * invN - muI * muI).clamp(min=0.0)
        varJ = (sJ2 * invN - muJ * muJ).clamp(min=0.0)
        cov = sIJ * invN - muI * muJ
        lncc = cov / torch.sqrt((varI + eps) * (varJ + eps))
        w = (N > min_fill).float() * eval_mask[:, 0]
        if pixel_weight is not None:
            w = w * pixel_weight[:, 0]
        w_sum = w.sum().clamp(min=1.0)
        total_loss = total_loss + (1.0 - (lncc * w).sum() / w_sum)
    return total_loss / float(len(wins))


def ctrl_regularization(ctrl: torch.Tensor, stride: float, ref_scale: float = 32.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """控制点网格上的无量纲二阶弯曲能 (bending)、一阶应变能 (grad) 和幅值阻尼 (disp).
    stride: 控制点在当前分辨率下的像素间距. ref_scale: 无量纲参考特征尺度 (当前分辨率 px)."""
    h = float(stride)
    # 一阶导数 (无量纲应变)
    dy = (ctrl[:, :, 1:, :] - ctrl[:, :, :-1, :]) / h
    dx = (ctrl[:, :, :, 1:] - ctrl[:, :, :, :-1]) / h
    grad_e = 0.5 * ((dy * dy).mean() + (dx * dx).mean())
    # 二阶导数 (薄板样条弯曲能: v_xx^2 + 2 v_xy^2 + v_yy^2)
    s2 = (ref_scale / (h * h))
    dyy = (ctrl[:, :, 2:, :] - 2.0 * ctrl[:, :, 1:-1, :] + ctrl[:, :, :-2, :]) * s2
    dxx = (ctrl[:, :, :, 2:] - 2.0 * ctrl[:, :, :, 1:-1] + ctrl[:, :, :, :-2]) * s2
    dxy = (ctrl[:, :, 1:, 1:] - ctrl[:, :, 1:, :-1] - ctrl[:, :, :-1, 1:] + ctrl[:, :, :-1, :-1]) * s2
    bend_e = (dxx * dxx).mean() + (dyy * dyy).mean() + 2.0 * (dxy * dxy).mean()
    # 幅值阻尼: 把无纹理空白区 (LNCC 梯度为 0) 的控制点自然收回 0, 防止无约束漂移
    disp_e = ((ctrl / ref_scale) ** 2).mean()
    return bend_e, grad_e, disp_e


def jacobian_det_torch(u: torch.Tensor) -> torch.Tensor:
    """位移场 u (B, 2, H, W) 的中心差分 Jacobian 行列式 det(I + ∇u), 返回 (B, H-2, W-2)."""
    dudx = 0.5 * (u[:, 0, 1:-1, 2:] - u[:, 0, 1:-1, :-2])
    dudy = 0.5 * (u[:, 0, 2:, 1:-1] - u[:, 0, :-2, 1:-1])
    dvdx = 0.5 * (u[:, 1, 1:-1, 2:] - u[:, 1, 1:-1, :-2])
    dvdy = 0.5 * (u[:, 1, 2:, 1:-1] - u[:, 1, :-2, 1:-1])
    return (1.0 + dudx) * (1.0 + dvdy) - dudy * dvdx


def jacobian_penalty(u: torch.Tensor, mask: torch.Tensor, j_min: float = 0.25) -> torch.Tensor:
    """显式折叠惩罚: 惩罚 det(J) < j_min 的像素."""
    det = jacobian_det_torch(u)
    m = mask[:, 0, 1:-1, 1:-1]
    pen = F.relu(j_min - det) ** 2
    return (pen * m).sum() / m.sum().clamp(min=1.0)


def ncc_masked_torch(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, blur: float = 1.5) -> float:
    """组织内全局去均值 NCC (用于验收与日志监控)."""
    if blur > 0:
        win = max(3, int(round(blur * 6)) | 1)
        k1d = _gauss_kernel_1d(win, blur, a.device)
        kx = k1d.view(1, 1, 1, win)
        ky = k1d.view(1, 1, win, 1)
        pad = win // 2
        a = F.conv2d(F.conv2d(a, kx, padding=(0, pad)), ky, padding=(pad, 0))
        b = F.conv2d(F.conv2d(b, kx, padding=(0, pad)), ky, padding=(pad, 0))
    m = mask > 0.5
    if int(m.sum().item()) < 5000:
        return float("nan")
    x = a[m]
    y = b[m]
    x = x - x.mean()
    y = y - y.mean()
    den = torch.sqrt((x * x).sum() * (y * y).sum())
    return float(((x * y).sum() / den).item()) if float(den.item()) > 0 else 0.0


@dataclass
class StageSpec:
    ds: int                       # 相对输入画布的下采样因子 (1=全分辨率3072, 2=1536)
    stride: int                   # 控制点间距 (全分辨率画布 px; 下采样层自动除 ds)
    iters: int                    # Adam 迭代步数
    wins: Tuple[int, ...]         # LNCC 窗口 (当前下采样分辨率 px)
    lr: float = 0.8               # Adam 学习率 (当前分辨率 px 量级)


DEFAULT_STAGES = (
    StageSpec(ds=2, stride=64, iters=60, wins=(25,), lr=1.0),
    StageSpec(ds=1, stride=48, iters=60, wins=(35,), lr=0.8),
    StageSpec(ds=1, stride=24, iters=60, wins=(19, 39), lr=0.5),
)


def parse_stages(spec_str: str) -> Tuple[StageSpec, ...]:
    """解析紧凑阶段串, 如 '2:64:60:25:1.0,1:48:60:35:0.8,1:24:60:19+39:0.5'."""
    stages = []
    for part in spec_str.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        ds = int(toks[0])
        stride = int(toks[1])
        iters = int(toks[2])
        wins = tuple(int(w) for w in toks[3].split("+")) if len(toks) > 3 else (25,)
        lr = float(toks[4]) if len(toks) > 4 else (1.0 if ds > 1 else 0.6)
        stages.append(StageSpec(ds=ds, stride=stride, iters=iters, wins=wins, lr=lr))
    return tuple(stages)


def _dilate_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return F.max_pool2d(mask, kernel_size=k, stride=1, padding=radius)


def _safe_quantile(t: torch.Tensor, q: float) -> float:
    """对超大 1D 张量做均匀下采样后再求分位, 避免 PyTorch quantile 超过 2^24 元素报错并提速."""
    flat = t.reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0.0
    step = max(1, n // 262144)
    return float(torch.quantile(flat[::step], q).item())


def vessel_anchor_loss(
    u: torch.Tensor,
    anchors: torch.Tensor,
    beta: float = 3.0,
) -> torch.Tensor:
    """显式 3D 血管连续性点约束损失 (Huber / SmoothL1):
    u: (1, 2, Hs, Ws) 当前分辨率下的位移场 (单位: 当前分辨率 px).
    anchors: (M, 5) float32 [tx, ty, dx, dy, weight] (单位: 当前分辨率 px),
             要求 u(tx, ty) 逼近 (dx, dy), 即把当前位于 (tx+dx, ty+dy) 的血管拉回光滑 3D 中心线 (tx, ty).
    返回加权 SmoothL1 标量损失 (px 量级)."""
    if anchors is None or anchors.numel() == 0:
        return u.new_zeros(())
    _, _, H, W = u.shape
    tx = anchors[:, 0]
    ty = anchors[:, 1]
    target = anchors[:, 2:4]       # (M, 2)
    w = anchors[:, 4].clamp(min=1e-4)

    gx = tx * (2.0 / (W - 1)) - 1.0
    gy = ty * (2.0 / (H - 1)) - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)  # (1, 1, M, 2)
    u_samp = F.grid_sample(u, grid, mode="bilinear", padding_mode="border", align_corners=True)
    u_pred = u_samp[0, :, 0, :].transpose(0, 1)              # (M, 2)

    diff = u_pred - target
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)      # 2D 欧氏残差 (各向同性, 旋转不变)
    # SmoothL1 (Huber): dist < beta 为 0.5*dist^2/beta, 否则 dist - 0.5*beta (防个别误连轨强拉)
    loss_each = torch.where(dist < beta, 0.5 * dist * dist / beta, dist - 0.5 * beta)
    return (loss_each * w).sum() / w.sum().clamp(min=1e-4)


def refine_slice_gpu(
    T_u8: np.ndarray,
    A_u8: np.ndarray,
    valid_T: np.ndarray,
    valid_A: np.ndarray,
    device: torch.device,
    stages: Sequence[StageSpec] = DEFAULT_STAGES,
    reg_bend: float = 0.25,
    reg_grad: float = 0.05,
    reg_disp: float = 0.002,
    reg_jac: float = 2.0,
    reg_mask: float = 0.0,
    lncc_eps: float = 2.5e-4,
    svf_steps: int = 6,
    max_inc: float = 48.0,
    bg_val: float = 240.0,
    vessel_anchors: Optional[np.ndarray] = None,
    reg_vessel: float = 0.0,
    vessel_beta: float = 3.0,
    salience_map: Optional[np.ndarray] = None,
    vessel_weight: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """在 GPU 上估计 A → T 的细尺度微分同胚位移场 u (H, W, 2) float32.
    满足 A_warped(x) = A(x + u(x)) ≈ T(x).

    参数说明:
      T_u8, A_u8: (H, W) uint8 灰度图 (背景 bg_val=240).
      valid_T, valid_A: (H, W) bool 或 uint8 组织掩码.
      stages: 多尺度级联阶段列表 (粗 → 细).
      reg_bend / reg_grad / reg_jac / reg_mask: 弯曲能 / 应变 / 折叠 / 轮廓损失权重.
      max_inc: 最终位移幅值硬限幅 (全分辨率 px).
    """
    t0 = time.time()
    H, W = T_u8.shape
    bg_norm = bg_val / 255.0

    T_full = torch.from_numpy(T_u8.astype(np.float32) * (1.0 / 255.0)).to(device).view(1, 1, H, W)
    A_full = torch.from_numpy(A_u8.astype(np.float32) * (1.0 / 255.0)).to(device).view(1, 1, H, W)
    mT_full = torch.from_numpy((valid_T > 0).astype(np.float32)).to(device).view(1, 1, H, W)
    mA_full = torch.from_numpy((valid_A > 0).astype(np.float32)).to(device).view(1, 1, H, W)

    # 评估域: mT 与膨胀后的 mA0 交集 (允许边界拉回 <= 24px, 同时屏蔽 A 自身大片缺失区避免乱扯)
    eval_full = mT_full * _dilate_mask(mA_full, radius=24)

    anchors_full = None
    if vessel_anchors is not None and len(vessel_anchors) > 0 and reg_vessel > 0:
        anchors_full = torch.from_numpy(np.asarray(vessel_anchors, dtype=np.float32)).to(device)

    pweight_full = None
    if salience_map is not None and vessel_weight > 0:
        sal_t = torch.from_numpy(np.asarray(salience_map, dtype=np.float32)).to(device).view(1, 1, H, W)
        pweight_full = 1.0 + float(vessel_weight) * sal_t.clamp(0.0, 1.0)

    with torch.no_grad():
        m_init = mT_full * mA_full
        ncc0_b15 = ncc_masked_torch(T_full, A_full, m_init, blur=1.5)
        ncc0_b40 = ncc_masked_torch(T_full, A_full, m_init, blur=4.0)

    u_acc: Optional[torch.Tensor] = None  # 全分辨率累计位移场 (1, 2, H, W), 单位=全分辨率 px

    for st in stages:
        ds = st.ds
        Hs, Ws = H // ds, W // ds
        stride_s = max(4, st.stride // ds)
        ref_s = 32.0 / float(ds)

        if ds > 1:
            T_s = F.avg_pool2d(T_full, kernel_size=ds, stride=ds)
            A_s = F.avg_pool2d(A_full, kernel_size=ds, stride=ds)
            mT_s = (F.avg_pool2d(mT_full, kernel_size=ds, stride=ds) > 0.5).float()
            mA_s = (F.avg_pool2d(mA_full, kernel_size=ds, stride=ds) > 0.5).float()
            eval_s = (F.avg_pool2d(eval_full, kernel_size=ds, stride=ds) > 0.5).float()
            if anchors_full is not None:
                # 坐标与位移按像素中心精确缩放到下采样层: x_s = (x_full + 0.5)/ds - 0.5, d_s = d_full/ds
                anc_s = anchors_full.clone()
                anc_s[:, 0:2] = (anc_s[:, 0:2] + 0.5) / float(ds) - 0.5
                anc_s[:, 2:4] = anc_s[:, 2:4] / float(ds)
            else:
                anc_s = None
            pw_s = F.avg_pool2d(pweight_full, kernel_size=ds, stride=ds) if pweight_full is not None else None
        else:
            T_s, A_s, mT_s, mA_s, eval_s = T_full, A_full, mT_full, mA_full, eval_full
            anc_s = anchors_full
            pw_s = pweight_full

        if u_acc is not None:
            if ds > 1:
                u_prev_s = F.interpolate(u_acc, size=(Hs, Ws), mode="bilinear", align_corners=True) / float(ds)
            else:
                u_prev_s = u_acc
            u_prev_s = u_prev_s.detach()
        else:
            u_prev_s = None

        gh, gw = bspline_grid_shape((Hs, Ws), stride_s)
        ctrl = torch.zeros((1, 2, gh, gw), device=device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([ctrl], lr=st.lr)
        # 余弦退火到 10% 学习率, 末期稳定收敛无震荡
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, st.iters), eta_min=st.lr * 0.1)

        # 速度场幅值软上限 (防止单步把点飞出画布)
        v_cap = max_inc / float(ds)

        for _ in range(st.iters):
            opt.zero_grad(set_to_none=True)
            v_s = bspline_upsample_2d(ctrl, (Hs, Ws), stride_s)
            # 软限幅: 仅在超限处平滑压制, 正常区域几乎线性
            v_s = v_cap * torch.tanh(v_s / v_cap)
            u_delta = svf_integrate(v_s, n_steps=svf_steps)
            u_tot = compose_disp(u_prev_s, u_delta) if u_prev_s is not None else u_delta

            A_w = warp_tensor(A_s, u_tot, mode="bilinear", pad_val=bg_norm)
            loss_sim = masked_lncc_loss(T_s, A_w, mT_s, eval_s, wins=st.wins, eps=lncc_eps, pixel_weight=pw_s)

            bend_e, grad_e, disp_e = ctrl_regularization(ctrl, stride_s, ref_scale=ref_s)
            loss = loss_sim + reg_bend * bend_e + reg_grad * grad_e + reg_disp * disp_e

            if reg_mask > 0:
                mA_w = warp_tensor(mA_s, u_tot, mode="bilinear", pad_val=0.0)
                loss = loss + reg_mask * ((mT_s - mA_w) ** 2).mean()

            if reg_jac > 0:
                loss = loss + reg_jac * jacobian_penalty(u_tot, mT_s, j_min=0.25)

            if anc_s is not None and reg_vessel > 0:
                # 按 ds 归一回全分辨率 px 尺度, 保持各阶段权重一致
                loss = loss + reg_vessel * float(ds) * vessel_anchor_loss(u_tot, anc_s, beta=vessel_beta / float(ds))

            loss.backward()
            opt.step()
            sched.step()

        # 固化本阶段位移并升回全分辨率 (保持光滑复合, 不损失精度)
        with torch.no_grad():
            v_s = bspline_upsample_2d(ctrl, (Hs, Ws), stride_s)
            v_s = v_cap * torch.tanh(v_s / v_cap)
            u_delta_s = svf_integrate(v_s, n_steps=svf_steps)
            if ds > 1:
                u_delta_full = F.interpolate(u_delta_s, size=(H, W), mode="bilinear", align_corners=True) * float(ds)
            else:
                u_delta_full = u_delta_s
            u_acc = compose_disp(u_acc, u_delta_full) if u_acc is not None else u_delta_full

    # 最终限幅 + 组织内诊断指标
    with torch.no_grad():
        mag = torch.sqrt((u_acc * u_acc).sum(dim=1, keepdim=True) + 1e-12)
        if max_inc > 0:
            scale = torch.clamp(max_inc / mag, max=1.0)
            u_acc = u_acc * scale
            mag = mag * scale

        A_fin = warp_tensor(A_full, u_acc, mode="bilinear", pad_val=bg_norm)
        mA_fin = (warp_tensor(mA_full, u_acc, mode="nearest", pad_val=0.0) > 0.5).float()
        m_fin = mT_full * mA_fin
        ncc1_b15 = ncc_masked_torch(T_full, A_fin, m_fin, blur=1.5)
        ncc1_b40 = ncc_masked_torch(T_full, A_fin, m_fin, blur=4.0)

        det = jacobian_det_torch(u_acc)
        m_det = mT_full[:, 0, 1:-1, 1:-1] > 0.5
        if int(m_det.sum().item()) > 100:
            det_tis = det[m_det]
            jac_min = float(det_tis.min().item())
            jac_p1 = _safe_quantile(det_tis, 0.01)
            fold_frac = float((det_tis <= 0.0).float().mean().item())
        else:
            jac_min, jac_p1, fold_frac = 1.0, 1.0, 0.0

        m_v = mA_full[:, 0] > 0.5
        if int(m_v.sum().item()) > 100:
            mag_tis = mag[:, 0][m_v]
            u_med = _safe_quantile(mag_tis, 0.50)
            u_p99 = _safe_quantile(mag_tis, 0.99)
        else:
            u_med, u_p99 = 0.0, 0.0

        u_np = u_acc[0].permute(1, 2, 0).contiguous().cpu().numpy().astype(np.float32)

    info = {
        "ncc0_b15": ncc0_b15,
        "ncc1_b15": ncc1_b15,
        "ncc0_b40": ncc0_b40,
        "ncc1_b40": ncc1_b40,
        "u_med": u_med,
        "u_p99": u_p99,
        "jac_min": jac_min,
        "jac_p1": jac_p1,
        "fold_frac": fold_frac,
        "elapsed": time.time() - t0,
    }
    return u_np, info
