# -*- coding: utf-8 -*-
"""CODA (Kiemen et al., Nat. Methods 2022) 配准核心的 Python 复现 (论文基线用).

逐函数对照 github.com/ashleylk/CODA 的维护版 "update 12-13-2023" (本地副本 public_data/_coda_src/):
  calculate_image_registration / calculate_global_reg / group_of_reg / reg_ims_com / calculate_transform /
  xcorrf2 / bpassW / reg_ims_ELS / calculate_elastic_registration / make_final_grids / preprocessing /
  find_tissue_area / register_global_im / apply_image_registration.

算法 (H&E, 默认参数):
  全局  每个动片对 "前 1 / 2 / 3 片" (A/B/C) 各试一次, 取组织重叠率 R 最高者 (R>=0.945 时不再试 B/C):
        x6 降采样 + 高斯 sigma=2 -> group_of_reg: 29 个初始角度 (0/90/180/270 四族 +- 小扰动) 各做
        2 轮 "Radon 正弦图互相关估旋转 (0.5 度) + FFT 互相关估平移", 取 R 最高; R<0.8 再试上下翻转;
        再 3 轮精化. 从中间参考片先向下再向上顺序链.
  弹性  251 px 图块 (间隔 100, 缓冲 200), 组织占比 <0.15 的块丢弃, 每块只估平移 (x2 降采样后双向互相关平均),
        邻域均值/标准差剔除离群块, 迭代填洞, 网格高斯 sigma=1, 张量积样条插成位移场 D (图 >2000 px 时先在 /5 网格算),
        D 沿链逐对相加 (D = D_ref + D_mv), nearest 重采样两次 (全局一次, 弹性一次).

约定: 图像 float32; 组织亮 (反相灰度) 背景 0; 位移场 backward: out(x) = in(x + D(x)); 角度为 cv2/MATLAB imrotate
      约定 (正值 = 逆时针, 绕图像中心); 平移 t = 对动片内容施加的平移 (全分辨率像素).

与 MATLAB 原码的有意差异 (均在论文中声明):
  1. group_of_reg 里原码 `amv(ab)=0` 是未定义变量的空操作 (MATLAB 静默建全零数组), 本意是把动片背景重新置零 -> 按本意实现.
  2. 29 个初始角度并行评估, 但按原码的顺序/早停规则 (第 17 个之后 R>0.9 才停) 选取 -> 结果与顺序执行一致.
  3. 降采样用 cv2.INTER_AREA 代替 imresize 的 bicubic 抗混叠 (无过冲, 背景保持精确 0).
  4. 互相关峰值亚像素精化用 3x3 抛物线拟合 (原码 gcnt 为高斯对数拟合).
  5. 灰度输入无法做 "黑色划痕" (RGB 通道 std<5 且暗) 剔除 -> 跳过.
  6. 图块网格的随机偏移用固定种子 (原码 randi).
  7. 全局变换按小图上的 imrotate+imtranslate 语义 (绕中心旋转, 再平移) 精确作用到全分辨率, 而不是照搬 affine2d 的
     矩阵写法 (其平移位置在两帧之间不自洽, 无法在没有 MATLAB 的情况下核实).
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RectBivariateSpline
from scipy.signal import fftconvolve

THETAS = np.arange(-90.0, 90.0001, 0.5)          # reg_ims_com 默认 theta=-90:0.5:90, thetaout=2
INIT_ANGLES = [-2, 177, 87, 268, -1, 88, 269, 178, -7, -5, -3, -1, 1, 3, 5, 7,
               179, 180, 181, 182, 183, 89, 90, 91, 92, 93, 270, 271, 272]   # group_of_reg 的 T


# ----------------------------------------------------------------------------- MATLAB 基本操作
def mode_val(a):
    v, c = np.unique(a, return_counts=True)
    return v[np.argmax(c)]


def imgaussfilt(img, sigma):
    """imgaussfilt: MATLAB 用 'symmetric' (半样本对称) 边界 -> cv2.BORDER_REFLECT."""
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    return cv2.GaussianBlur(img, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)


def imclose(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0


def imdilate(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_DILATE, k) > 0


def imrotate(img, deg, interp=cv2.INTER_NEAREST, border=0.0):
    """imrotate(A, deg, 'crop'): 绕中心 ((W-1)/2, (H-1)/2) 逆时针旋转, 同尺寸, 默认 nearest."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), float(deg), 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def imtranslate(img, txy, interp=cv2.INTER_NEAREST, border=0.0):
    """imtranslate(A, [tx ty]): 内容平移 (tx, ty) 像素, 'OutputView','same'."""
    M = np.array([[1.0, 0.0, float(txy[0])], [0.0, 1.0, float(txy[1])]], np.float64)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def resize_scale(img, s):
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)


def bandpass(arr, lnoise, lobject):
    """bpassW: max(gauss(sigma=lnoise*sqrt2, 核 2w+1) - box(2w+1), 0), w=round(lobject)."""
    w = int(round(lobject))
    N = 2 * w + 1
    a = arr.astype(np.float32)
    g = cv2.GaussianBlur(a, (N, N), float(lnoise) * math.sqrt(2.0), borderType=cv2.BORDER_REFLECT)
    b = cv2.blur(a, (N, N), borderType=cv2.BORDER_REFLECT)
    return np.maximum(g - b, 0.0)


def sinogram(img, thetas=THETAS):
    """Radon 正弦图, 采用与 MATLAB radon 相同的 theta 方向: 图像逆时针转 δ 后, calc_transform(S_ref, S_rot).dx/2 = -δ
    (这样 reg_ims_com 里 rsf = dx/2 可直接 imrotate 动片抵消旋转). 旋转方向由 a diagnostic script 实测确定."""
    out = np.empty((img.shape[1], len(thetas)), np.float32)
    for k, th in enumerate(thetas):
        out[:, k] = imrotate(img, -th).sum(axis=0)
    return out


def _parabolic(c, iy, ix):
    """3x3 分离抛物线亚像素峰值, 位移限制在 +-0.5."""
    dy = dx = 0.0
    if 0 < iy < c.shape[0] - 1:
        a, b, d = c[iy - 1, ix], c[iy, ix], c[iy + 1, ix]
        den = a - 2 * b + d
        if den < 0:
            dy = float(np.clip(0.5 * (a - d) / den, -0.5, 0.5))
    if 0 < ix < c.shape[1] - 1:
        a, b, d = c[iy, ix - 1], c[iy, ix], c[iy, ix + 1]
        den = a - 2 * b + d
        if den < 0:
            dx = float(np.clip(0.5 * (a - d) / den, -0.5, 0.5))
    return dy, dx


def calc_transform(A, B, subpix=True):
    """calculate_transform(A, B) -> (dx, dy): 把 B 内容平移 (dx, dy) 后与 A 对齐.

    中心 95% 裁剪 -> 零均值单位方差 -> 全互相关 (xcorrf2 = correlate2d) -> 圆形掩膜 (半径 (max(H,W)-1)/2) -> 峰值 (+亚像素).
    """
    hy = min(A.shape[0], B.shape[0])
    wx = min(A.shape[1], B.shape[1])
    A = A[:hy, :wx].astype(np.float64)
    B = B[:hy, :wx].astype(np.float64)
    y0, x0 = (hy - 1) // 2, (wx - 1) // 2
    rmy = int(round(((hy - 1) // 2) * 0.95))
    rmx = int(round(((wx - 1) // 2) * 0.95))
    P = A[y0 - rmy:y0 + rmy + 1, x0 - rmx:x0 + rmx + 1]
    G = B[y0 - rmy:y0 + rmy + 1, x0 - rmx:x0 + rmx + 1]
    P = (P - P.mean()) / (P.std() + 1e-12)
    G = (G - G.mean()) / (G.std() + 1e-12)
    c = fftconvolve(P, G[::-1, ::-1], mode="full")
    Hc, Wc = c.shape
    rr = (max(hy, wx) - 1) / 2.0
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    c = c * (((xx - (Wc - 1) / 2.0) ** 2 + (yy - (Hc - 1) / 2.0) ** 2) <= rr * rr)
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    dy = dx = 0.0
    if subpix:
        dy, dx = _parabolic(c, iy, ix)
    hp, wp = P.shape
    return (ix - (wp - 1) + dx), (iy - (hp - 1) + dy)


def corr2(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def overlap_R(arf, amv):
    """R = |rf>0 & mv>0| / |rf>0 | mv>0| (小图, 组织亮)."""
    a = arf > 0
    b = amv > 0
    u = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / u if u else 0.0


def _rot2(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]], np.float64)


def _median_pos(mask):
    """bpassW 阈值后按 cumsum 找中位行列 (MATLAB find(cx>cx(end)/2,1))."""
    cx = np.cumsum(mask.sum(axis=0))
    cy = np.cumsum(mask.sum(axis=1))
    x = int(np.nonzero(cx > cx[-1] / 2.0)[0][0])
    y = int(np.nonzero(cy > cy[-1] / 2.0)[0][0])
    return np.array([x, y], np.float64)


# ----------------------------------------------------------------------------- 全局配准
def reg_ims_com(amv0, arf, count, rf, deg0=0.0, xy0=(0.0, 0.0), r=False, sino_ref=None):
    """返回 dict(angle=累计旋转 deg, t=平移 (全分辨率像素, 施加于旋转后的动片内容), R=组织内相关)."""
    mm = float(mode_val(amv0))
    rsft = [float(deg0)]
    amvr = imrotate(amv0, rsft[0])
    if float(amvr.sum()) == 0.0:
        return dict(angle=rsft[0], t=np.zeros(2), R=0.0, amv=amv0)
    xyt = np.zeros(2)
    if r:
        xy = _median_pos(bandpass(arf, 2, 50) > 0) - _median_pos(bandpass(amvr, 2, 50) > 0)
        xyt = xy * rf
    xyt = xyt + np.asarray(xy0, np.float64)
    amv = imtranslate(amvr, xyt / rf)
    a = arf > 0
    RR0 = corr2(amv[a], arf[a])
    RR = RR0
    R0s = sinogram(arf) if sino_ref is None else sino_ref
    bR0 = bandpass(R0s, 1, 3)
    for kk in range(count):
        Rn = bandpass(sinogram(amv), 1, 3)
        try:
            rsf = calc_transform(bR0, Rn)[0] / 2.0          # rsf1(1)/thetaout, thetaout=2
        except Exception:
            rsf = 0.0
        bmvr = imrotate(amv, rsf)
        bmvr[bmvr == 0] = mm
        try:
            xy1 = calc_transform(arf, bmvr)
        except Exception:
            xy1 = (0.0, 0.0)
        try:
            xy2 = calc_transform(bmvr, arf)
        except Exception:
            xy2 = (0.0, 0.0)
        xy = 0.5 * (np.asarray(xy1) - np.asarray(xy2))
        rsft0, xyt0 = list(rsft), xyt.copy()
        rsft.append(float(rsf))
        xyt = _rot2(rsf) @ xyt + xy * rf
        amv = imtranslate(imrotate(amv0, sum(rsft)), xyt / rf)
        amv[amv == 0] = mm
        RR = corr2(amv[a], arf[a])
        if RR + 0.02 < RR0 and count > 2:
            rsft, xyt = rsft0, xyt0
            amv = imtranslate(imrotate(amv0, sum(rsft)), xyt / rf)
            amv[amv == 0] = mm
            RR = corr2(amv[a], arf[a])
            break
        h, w = amv.shape
        x1, y1 = int(round(w / 2.0)), int(round(h / 2.0))
        cs, sn = math.cos(math.radians(rsf)), math.sin(math.radians(rsf))
        x2 = x1 * cs - y1 * sn + xy[1] - x1          # 原码如此 (x2 用 xy 的 y 分量), 只影响早停判据
        y2 = x1 * sn + y1 * cs + xy[0] - y1
        if math.hypot(x2, y2) < 0.75 or RR > 0.9:
            break
    return dict(angle=float(sum(rsft)), t=xyt.copy(), R=float(RR), amv=amv)


def group_of_reg(amv0, arf, iternum0, rf, bb=0.9, pool: ThreadPoolExecutor | None = None):
    """29 个初始角度各做 iternum0 轮, 按原码顺序规则取组织重叠率 R 最高者. 返回 (R, rs, xy(全分辨率平移), amv)."""
    aa = arf == 0
    ab = amv0 == 0
    sd = float(amv0.std()) + 1e-12
    arf_n = (arf - arf.mean()) / sd
    amv_n = (amv0 - amv0.mean()) / sd
    arf_n = arf_n - arf_n.min()
    arf_n[aa] = 0
    amv_n = amv_n - amv_n.min()
    amv_n[ab] = 0                                   # 原码笔误处的本意
    sino_ref = sinogram(arf_n)

    def _one(Tk):
        try:
            res = reg_ims_com(amv_n, arf_n, iternum0, rf, Tk, (0.0, 0.0), True, sino_ref=sino_ref)
            RR = res["R"]
            if RR != 0:
                RR = overlap_R(arf_n, res["amv"])
            return res, RR
        except Exception:
            return None, 0.0

    if pool is None:
        outs = [_one(Tk) for Tk in INIT_ANGLES]
    else:
        outs = list(pool.map(_one, INIT_ANGLES))
    R, rs, xy, amv = 0.2, 0.0, np.zeros(2), amv_n
    for kp, (res, RR) in enumerate(outs):           # 1-based kp = kp+1; 早停规则: R>bb 且 kp>16
        if res is not None and RR > R:
            R, rs, xy, amv = RR, res["angle"], res["t"], res["amv"]
        if R > bb and kp + 1 > 16:
            break
    return R, rs, xy, amv


def calculate_global_reg(imrf, immv, rf=6, iternum=5, pool=None):
    """全局配准一对 (亮组织 float32, 已 padding). 返回 dict(angle, t, flip, R, aligned=全分辨率已对齐动片)."""
    amv = imgaussfilt(resize_scale(immv, 1.0 / rf), 2)
    arf = imgaussfilt(resize_scale(imrf, 1.0 / rf), 2)
    R, rs, xy, amv1 = group_of_reg(amv, arf, 2, rf, 0.9, pool)
    f = 0
    if R < 0.8:                                     # 翻转测试
        R2, rs2, xy2, amv1b = group_of_reg(amv[::-1].copy(), arf, 2, rf, 0.9, pool)
        if R2 > R:
            R, rs, xy, f, amv, amv1 = R2, rs2, xy2, 1, amv[::-1].copy(), amv1b
    res = reg_ims_com(amv, arf, iternum - 2, rf, rs, xy, False)
    Rout = overlap_R(arf, res["amv"])
    return dict(angle=res["angle"], t=res["t"].copy(), flip=f, R=Rout, R_group=R,
                aligned=apply_affine(immv, res["angle"], res["t"], f))


# ----------------------------------------------------------------------------- 组织与预处理
def _keep_large(mask, frac):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.nonzero(sizes >= sizes.max() * frac)[0] + 1
    return np.isin(lab, keep)


def find_tissue_area(gray, fill=None):
    """find_tissue_area (H&E 分支, 灰度输入): |I - 背景| > 10 -> 闭运算 disk(2) -> 保留 >= 最大连通域 1/20 的块;
    组织占比 <5% 时改用更暗的阈值 (fix_TA).
    背景估计: 原码取非 {0,255} 像素的众数 (假设纯白只是扫描饱和点); 本管线的 PNG 背景恰是精确 255, 且组织可能占满画布
    (Kartasalo 肝), 此时众数会落到组织灰度上使掩膜反转 —— 所以整体众数占比 >= 20% 时直接当背景."""
    g = gray.astype(np.int16)
    if fill is None:
        v, c = np.unique(g, return_counts=True)
        i = int(np.argmax(c))
        if c[i] >= 0.20 * g.size:
            fill = int(v[i])
        else:
            v2 = g[(g != 0) & (g != 255)]
            fill = int(mode_val(v2)) if v2.size else int(v[i])
    TA = np.abs(g - fill) > 10
    TA = imclose(TA, 2)
    TA = _keep_large(TA, 1.0 / 20.0)
    if TA.mean() < 0.05:
        TA = np.mean(g - fill, axis=-1) < -20 if g.ndim == 3 else (g - fill) < -20
        TA = imclose(imdilate(TA, 4), 6)
        TA = _keep_large(TA, 1.0 / 10.0)
    return TA


def preprocessing(gray, TA, pad=250):
    """padding (背景众数填充) -> 非组织置白 -> 反相 -> 高斯 sigma=2. 返回 (raw_pad uint8, impg float32, ta bool, fill)."""
    fill = int(mode_val(gray))
    H, W = gray.shape[:2]
    im = np.full((H + 2 * pad, W + 2 * pad), fill, np.uint8)
    im[pad:pad + H, pad:pad + W] = gray
    ta = np.zeros(im.shape, bool)
    ta[pad:pad + H, pad:pad + W] = TA > 0
    imp = im.copy()
    imp[~ta] = 255
    impg = imgaussfilt(255.0 - imp.astype(np.float32), 2)
    return im, impg, ta, fill


def apply_affine(img, angle, t, flip, interp=cv2.INTER_NEAREST, border=0.0):
    """对 (已 padding 的) 全分辨率 img 施加全局变换: 绕中心逆时针转 angle, 内容再平移 t (全分辨率像素); flip=1 先上下翻转.
    与小图上 imrotate+imtranslate 的语义精确一致: out(x) = in(c + R(x - c - t)), R = [[c,-s],[s,c]]."""
    Hp, Wp = img.shape[:2]
    c = np.array([(Wp - 1) / 2.0, (Hp - 1) / 2.0])
    R = _rot2(angle)
    xs = np.arange(Wp, dtype=np.float32) - c[0] - t[0]
    ys = np.arange(Hp, dtype=np.float32) - c[1] - t[1]
    mx = (R[0, 0] * xs[None, :] + R[0, 1] * ys[:, None] + c[0]).astype(np.float32)
    my = (R[1, 0] * xs[None, :] + R[1, 1] * ys[:, None] + c[1]).astype(np.float32)
    if flip:
        my = (Hp - 1) - my
    return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def affine_inverse_points(pts, angle, t, flip, shape_pad):
    """全局 backward 映射 P = c + R(Y - c - t) [+翻转] 的逆: 给定原 (padded, 翻转前) 坐标 P, 返回对齐帧坐标
    Y = c + t + R^-1 (P' - c), 其中 P' 为翻转后的采样位置. pts: (n,2) xy."""
    Hp, Wp = shape_pad
    c = np.array([(Wp - 1) / 2.0, (Hp - 1) / 2.0])
    p = np.asarray(pts, np.float64).copy()
    if flip:
        p[:, 1] = (Hp - 1) - p[:, 1]
    return c + np.asarray(t, np.float64) + (_rot2(-angle) @ (p - c).T).T


# ----------------------------------------------------------------------------- 弹性配准
def _reg_ims_ELS(amv0, arf0, rf=2):
    """只估平移 (图块): x2 降采样, 双向 calc_transform 平均. 返回 (X, Y) = -平移 (backward 位移)."""
    amv = resize_scale(amv0, 1.0 / rf)
    arf = resize_scale(arf0, 1.0 / rf)
    try:
        xy1 = calc_transform(arf, amv)
    except Exception:
        xy1 = (0.0, 0.0)
    try:
        xy2 = calc_transform(amv, arf)
    except Exception:
        xy2 = (0.0, 0.0)
    xyt = 0.5 * (np.asarray(xy1) - np.asarray(xy2))
    return -xyt[0] * rf, -xyt[1] * rf


def _fill_vals(xgg, ygg, cc, with_std=False):
    """fill_vals 的返回值语义 (MATLAB 按值传递: 函数内的 xgg(cc)=dxgg(cc) 不影响调用方, 空格在真正填好前严格为 0).
    这里在副本上算, 绝不就地修改 xgg/ygg —— 否则分子 (全体邻居之和) 含被写坏的空格值而分母只数有效邻居, 迭代填洞会指数爆炸."""
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float64)
    xgg = np.array(xgg, np.float64, copy=True)
    ygg = np.array(ygg, np.float64, copy=True)
    valid = (~cc).astype(np.float64)
    denom = cv2.filter2D(valid, -1, k, borderType=cv2.BORDER_CONSTANT)
    sx = sy = None
    if with_std:
        acc_x = np.zeros_like(xgg)
        acc_y = np.zeros_like(ygg)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                kk = np.zeros((3, 3))
                kk[1 + dy, 1 + dx] = 1.0
                nx = cv2.filter2D(xgg, -1, kk, borderType=cv2.BORDER_CONSTANT)
                ny = cv2.filter2D(ygg, -1, kk, borderType=cv2.BORDER_CONSTANT)
                nd = cv2.filter2D(valid, -1, kk, borderType=cv2.BORDER_CONSTANT)
                acc_x += (nx - xgg) ** 2 * nd
                acc_y += (ny - ygg) ** 2 * nd
        d_ = denom.copy()
        d_[d_ == 0] = 1
        sx = np.sqrt(acc_x / d_)
        sy = np.sqrt(acc_y / d_)
        sx[cc] = 0
        sy[cc] = 0
    d_ = denom.copy()
    d_[d_ == 0] = 1
    dxgg = cv2.filter2D(xgg, -1, k, borderType=cv2.BORDER_CONSTANT) / d_
    dygg = cv2.filter2D(ygg, -1, k, borderType=cv2.BORDER_CONSTANT) / d_
    return dxgg, dygg, denom, sx, sy


def make_final_grids(xgg0, ygg0, bf, xnodes0, ynodes0, szim, thin=5):
    """离群块剔除 + 填洞 + 高斯 sigma=1 + 边缘复制 + 样条插值 -> D (szim[0], szim[1], 2). 节点坐标 0-based, 未 padding 帧.
    xnodes0/ynodes0: 图块中心的 0-based 坐标 (padded 帧)."""
    xgg = xgg0.astype(np.float64).copy()
    ygg = ygg0.astype(np.float64).copy()
    mxy = 75.0
    xgg[(xgg > mxy) | (ygg > mxy)] = -5000.0
    cempty = xgg == -5000.0
    xgg[cempty] = 0.0
    ygg[cempty] = 0.0
    dxgg, dygg, _, sxgg, sygg = _fill_vals(xgg, ygg, cempty, with_std=True)
    with np.errstate(divide="ignore", invalid="ignore"):      # 原码: m1(m1==Inf)=0; NaN 比较为假
        m1 = np.abs((xgg - dxgg) / dxgg)
        m2 = np.abs((ygg - dygg) / dygg)
    m1[np.isinf(m1)] = 0
    m2[np.isinf(m2)] = 0
    dds = (sxgg > 50) | (sygg > 50)
    ddm = (m1 > 5) | (m2 > 5)
    ddp = (np.abs(xgg) > 80) | (np.abs(ygg) > 80)
    dd = (dds | ddm | ddp) & ~cempty
    xgg[dd] = dxgg[dd]
    ygg[dd] = dygg[dd]
    cc = cempty.copy()
    count = 1
    while cc.any() and count < 500:
        dxgg, dygg, denom, _, _ = _fill_vals(xgg, ygg, cc)
        cfill = (denom > 2) & cc
        xgg[cfill] = dxgg[cfill]
        ygg[cfill] = dygg[cfill]
        cc = cc & ~cfill
        count += 1
    xgg = imgaussfilt(xgg, 1)
    ygg = imgaussfilt(ygg, 1)
    xgg = np.concatenate([xgg[:1], xgg, xgg[-1:]], axis=0)
    xgg = np.concatenate([xgg[:, :1], xgg, xgg[:, -1:]], axis=1)
    ygg = np.concatenate([ygg[:1], ygg, ygg[-1:]], axis=0)
    ygg = np.concatenate([ygg[:, :1], ygg, ygg[:, -1:]], axis=1)
    # 节点坐标: 边界 0 / szim-1, 中间为 unique(图块中心)-bf, 全部在输出 (/thin) 网格上; 与 (ny+2, nx+2) 的网格一一对应
    Ho = int(round(szim[0] / thin))
    Wo = int(round(szim[1] / thin))
    xs = np.concatenate([[0.0], np.unique((np.asarray(xnodes0, np.float64) - bf) / thin), [float(Wo - 1)]])
    ys = np.concatenate([[0.0], np.unique((np.asarray(ynodes0, np.float64) - bf) / thin), [float(Ho - 1)]])
    if not (np.all(np.diff(xs) > 0) and np.all(np.diff(ys) > 0)):
        raise ValueError(f"make_final_grids: 节点坐标非单调 xs={xs[:3]}..{xs[-3:]} ys={ys[:3]}..{ys[-3:]}")
    if xgg.shape != (ys.size, xs.size):
        raise ValueError(f"make_final_grids: 网格 {xgg.shape} 与节点数 {(ys.size, xs.size)} 不符")
    xq = np.arange(Wo, dtype=np.float64)
    yq = np.arange(Ho, dtype=np.float64)
    D = np.empty((Ho, Wo, 2), np.float64)
    for c, g in ((0, xgg), (1, ygg)):
        k = min(3, xs.size - 1, ys.size - 1)
        spl = RectBivariateSpline(ys, xs, g, kx=k, ky=k, s=0)
        D[..., c] = spl(yq, xq)
    return D


def calculate_elastic_registration(imrfR, immvR, TArf, TAmv, sz=251, bf=200, di=100, cutoff=0.15, rng=None, pool=None):
    """返回 Dmv (Hp, Wp, 2) float32 backward 位移 (本帧), 全分辨率."""
    if rng is None:
        rng = np.random.default_rng(0)
    cc = 10
    m = (sz - 1) // 2 + 1
    Hp, Wp = immvR.shape
    fillm = float(mode_val(immvR))
    fillr = float(mode_val(imrfR))
    mv = imgaussfilt(np.pad(immvR, bf, mode="constant", constant_values=fillm), 3)
    rf = imgaussfilt(np.pad(imrfR, bf, mode="constant", constant_values=fillr), 3)
    tamv = np.pad(TAmv > 0, bf, mode="constant", constant_values=False)
    tarf = np.pad(TArf > 0, bf, mode="constant", constant_values=False)
    H, W = mv.shape

    def _grid(n0):
        # MATLAB: n:di:H_pad - m - bf (1-based 含端点); 0-based: (n0-1) : di : (H_pad - m - bf - 1)
        return np.arange(n0 - 1, H - m - bf, di, dtype=np.int64)

    nx = int(rng.integers(1, int(round(di / 2.0)) + 1)) + bf + m
    ny = int(rng.integers(1, int(round(di / 2.0)) + 1)) + bf + m
    xs = _grid(nx)
    ys = _grid(ny)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((Hp, Wp, 2), np.float32)
    GX, GY = np.meshgrid(xs, ys)
    gx = GX.ravel()
    gy = GY.ravel()
    r = m - 1                                    # 窗口半径 125 -> 251 px
    xg_idx = ((gx - gx.min()) // di).astype(int)
    yg_idx = ((gy - gy.min()) // di).astype(int)
    xgg0 = np.full((len(ys), len(xs)), -5000.0)
    ygg0 = np.full((len(ys), len(xs)), -5000.0)

    def _tile(img, x, y):
        return img[y - r:y + r + 1, x - r:x + r + 1]

    # 组织占比: 动片只数中心 (去掉 10 px 边), 参考片数整块; 取 min / sz^2
    def _check(k):
        x, y = gx[k], gy[k]
        tm = _tile(tamv, x, y)[cc + 1:-(cc + 1), cc + 1:-(cc + 1)].sum()
        tr = _tile(tarf, x, y).sum()
        return min(tm, tr) / float(sz * sz)

    with ThreadPoolExecutor(max_workers=8) as ex0:
        checks = list(ex0.map(_check, range(len(gx))))
    ok = [k for k in range(len(gx)) if checks[k] > cutoff]

    def _match(k):
        x, y = gx[k], gy[k]
        return _reg_ims_ELS(_tile(mv, x, y), _tile(rf, x, y), 2)

    if ok:
        with ThreadPoolExecutor(max_workers=8) as ex0:
            res = list(ex0.map(_match, ok))
        for k, (X, Y) in zip(ok, res):
            xgg0[yg_idx[k], xg_idx[k]] = X
            ygg0[yg_idx[k], xg_idx[k]] = Y

    szim = (Hp, Wp)
    if max(szim) > 2000:
        D_small = make_final_grids(xgg0, ygg0, bf / 5.0, xs / 5.0, ys / 5.0, (szim[0] / 5.0, szim[1] / 5.0), thin=1)
        D = np.stack([cv2.resize(D_small[..., c], (Wp, Hp), interpolation=cv2.INTER_CUBIC) for c in range(2)], axis=-1)
    else:
        D = make_final_grids(xgg0, ygg0, bf, xs, ys, szim, thin=1)
    return D.astype(np.float32)


# ----------------------------------------------------------------------------- 链式全栈
@dataclass
class CodaTransform:
    sec: int
    flip: int
    angle: float
    t: tuple
    pad: int
    shape_raw: tuple
    D: np.ndarray | None = None          # (Hp, Wp, 2) float32, padded 帧; None = 无弹性
    R: float = 0.0
    ref_used: str = "A"
    extra: dict = field(default_factory=dict)

    def to_npz(self, path):
        Dq = None
        if self.D is not None:
            Dq = np.clip(np.round(self.D * 64.0), -32768, 32767).astype(np.int16)
        np.savez_compressed(path, flip=self.flip, angle=self.angle, t=np.asarray(self.t, np.float64), pad=self.pad,
                            shape_raw=np.asarray(self.shape_raw, np.int64), R=self.R, ref_used=self.ref_used,
                            D=Dq if Dq is not None else np.zeros(0, np.int16),
                            extra=json.dumps(self.extra))

    @classmethod
    def from_npz(cls, path):
        z = np.load(path, allow_pickle=False)
        Dq = z["D"]
        D = Dq.astype(np.float32) / 64.0 if Dq.size else None
        return cls(sec=-1, flip=int(z["flip"]), angle=float(z["angle"]), t=tuple(z["t"].tolist()), pad=int(z["pad"]),
                   shape_raw=tuple(z["shape_raw"].tolist()), D=D, R=float(z["R"]), ref_used=str(z["ref_used"]),
                   extra=json.loads(str(z["extra"])))


def scale_transform(T: CodaTransform, k: float, shape_full=None):
    """把在缩小 k 倍的输入上估得的变换换算到全分辨率帧 (CODA 的用法: 1x 图上配准, 变换作用到高分辨率).
    角度不变, 平移/padding/位移场幅值 x k, 位移场双线性放大 k 倍."""
    D = None
    if T.D is not None:
        Hp, Wp = T.D.shape[:2]
        D = np.stack([cv2.resize(T.D[..., c], (int(round(Wp * k)), int(round(Hp * k))), interpolation=cv2.INTER_LINEAR) * k
                      for c in range(2)], axis=-1).astype(np.float32)
    shape_full = tuple(int(v) for v in shape_full) if shape_full is not None else tuple(int(round(v * k)) for v in T.shape_raw)
    return CodaTransform(T.sec, T.flip, T.angle, (T.t[0] * k, T.t[1] * k), int(round(T.pad * k)), shape_full, D, T.R,
                         T.ref_used, dict(T.extra))


def backward_map(T: CodaTransform, X, Y, with_D=True):
    """对齐帧 (padded) 坐标 (X, Y) -> 原 padded 坐标. 先弹性 D, 再全局仿射 (+翻转)."""
    X = X.astype(np.float32)
    Y = Y.astype(np.float32)
    if with_D and T.D is not None:
        Dx = cv2.remap(T.D[..., 0], X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Dy = cv2.remap(T.D[..., 1], X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        X = X + Dx
        Y = Y + Dy
    Hp, Wp = T.D.shape[:2] if T.D is not None else (T.shape_raw[0] + 2 * T.pad, T.shape_raw[1] + 2 * T.pad)
    c = np.array([(Wp - 1) / 2.0, (Hp - 1) / 2.0], np.float32)
    R = _rot2(T.angle).astype(np.float32)
    ca, sa = float(R[0, 0]), float(R[1, 0])
    x = X - c[0] - np.float32(T.t[0])
    y = Y - c[1] - np.float32(T.t[1])
    xi = ca * x - sa * y + c[0]
    yi = sa * x + ca * y + c[1]
    if T.flip:
        yi = np.float32(Hp - 1) - yi
    return xi, yi


def render(T: CodaTransform, gray, fill, interp="nearest"):
    """输出到与输入相同的原始帧 (参考片不动). interp='nearest' 复现 CODA 两次 nearest 重采样; 'linear' 单次双线性."""
    p = T.pad
    H, W = gray.shape
    Hp, Wp = H + 2 * p, W + 2 * p
    padded = np.full((Hp, Wp), fill, np.uint8)
    padded[p:p + H, p:p + W] = gray
    xs = np.arange(W, dtype=np.float32) + p
    ys = np.arange(H, dtype=np.float32) + p
    Xr, Yr = np.meshgrid(xs, ys)
    if interp == "nearest":
        Xall, Yall = np.meshgrid(np.arange(Wp, dtype=np.float32), np.arange(Hp, dtype=np.float32))
        xi, yi = backward_map(T, Xall, Yall, with_D=False)
        immvG = cv2.remap(padded, xi, yi, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        Xs, Ys = Xr, Yr
        if T.D is not None:
            Dx = cv2.remap(T.D[..., 0], Xr, Yr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            Dy = cv2.remap(T.D[..., 1], Xr, Yr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            Xs, Ys = Xr + Dx, Yr + Dy
        return cv2.remap(immvG, Xs, Ys, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    xi, yi = backward_map(T, Xr, Yr, with_D=True)
    fl = cv2.INTER_LINEAR if interp == "linear" else cv2.INTER_NEAREST
    return cv2.remap(padded, xi, yi, fl, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def apply_to_image(T: CodaTransform, img, fill, interp=cv2.INTER_NEAREST):
    """把某片的 CODA 变换作用到同帧的另一张图 (如 landmark 图), 输出到原始帧. 单通道或 RGB 均可."""
    p = T.pad
    H, W = img.shape[:2]
    Hp, Wp = H + 2 * p, W + 2 * p
    if img.ndim == 2:
        padded = np.full((Hp, Wp), fill, img.dtype)
        padded[p:p + H, p:p + W] = img
    else:
        padded = np.full((Hp, Wp, img.shape[2]), fill, img.dtype)
        padded[p:p + H, p:p + W] = img
    xs = np.arange(W, dtype=np.float32) + p
    ys = np.arange(H, dtype=np.float32) + p
    Xr, Yr = np.meshgrid(xs, ys)
    if interp == cv2.INTER_NEAREST:
        Xall, Yall = np.meshgrid(np.arange(Wp, dtype=np.float32), np.arange(Hp, dtype=np.float32))
        xi, yi = backward_map(T, Xall, Yall, with_D=False)
        g = cv2.remap(padded, xi, yi, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        Xs, Ys = Xr, Yr
        if T.D is not None:
            Xs = Xr + cv2.remap(T.D[..., 0], Xr, Yr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            Ys = Yr + cv2.remap(T.D[..., 1], Xr, Yr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.remap(g, Xs, Ys, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    xi, yi = backward_map(T, Xr, Yr, with_D=True)
    return cv2.remap(padded, xi, yi, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def forward_points(T: CodaTransform, pts, n_iter=12):
    """原始帧点 (n,2) xy -> 输出 (原始) 帧坐标: 解 x + D(x) = A^-1(p) 的不动点."""
    p = T.pad
    P = np.asarray(pts, np.float64) + p
    Hp, Wp = (T.D.shape[:2] if T.D is not None else (T.shape_raw[0] + 2 * T.pad, T.shape_raw[1] + 2 * T.pad))
    Y0 = affine_inverse_points(P, T.angle, T.t, T.flip, (Hp, Wp))
    if T.D is None:
        return Y0 - p
    x = Y0.copy()
    for _ in range(n_iter):
        dx = cv2.remap(T.D[..., 0], x[:, 0].astype(np.float32).reshape(1, -1), x[:, 1].astype(np.float32).reshape(1, -1),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        dy = cv2.remap(T.D[..., 1], x[:, 0].astype(np.float32).reshape(1, -1), x[:, 1].astype(np.float32).reshape(1, -1),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        x = Y0 - np.stack([dx, dy], axis=1)
    return x - p


def register_stack(grays, TAs, ref, sz=251, bf=200, di=100, pad=250, cutoff=0.15, ct=0.945, rsc=6,
                   n_threads=8, log=print, save_dir=None, done=None, on_done=None, elastic=True, sec_ids=None):
    """CODA calculate_image_registration 主循环 (先向下 ref-1..0, 再向上 ref+1..N-1, 顺序; 第二方向前两对的 B/C 参考取第一方向的前两片).

    grays: list[uint8 HxW]; TAs: list[bool]; ref: 参考片的下标; sec_ids: 每个下标对应的片号 (文件名/回调用, 默认 = 下标).
    返回 list[CodaTransform | None] (下标 = 片序).
    save_dir 非空: 每片算完即落盘 <save_dir>/sec_<片号>.npz (可按 done 集合 (片号) 续跑), 回调 on_done(片号, T) 之后释放内存里的 D.
    """
    N = len(grays)
    ids = list(range(N)) if sec_ids is None else [int(v) for v in sec_ids]
    pool = ThreadPoolExecutor(max_workers=n_threads) if n_threads > 1 else None
    rng = np.random.default_rng(0)
    transforms: list = [None] * N
    H, W = grays[0].shape
    Hp, Wp = H + 2 * pad, W + 2 * pad
    Z = np.zeros((Hp, Wp, 2), np.float32)

    def _prep(k):
        return preprocessing(grays[k], TAs[k], pad)

    imc_raw, imc_g, ta_c, fill_c = _prep(ref)
    transforms[ref] = CodaTransform(ids[ref], 0, 0.0, (0.0, 0.0), pad, (H, W), None, 1.0, "ref")
    if save_dir is not None:
        transforms[ref].to_npz(f"{save_dir}/sec_{ids[ref]:04d}.npz")
    D_acc = {ref: Z}
    A = (imc_g, ta_c, ref)
    B = (imc_g, ta_c, ref)
    C = (imc_g, ta_c, ref)
    img0 = img00 = None
    order = list(range(ref - 1, -1, -1)) + list(range(ref + 1, N))
    keep = {ref} | set(order[:2])                 # 第二方向开始时 B/C 要用第一方向前两片的累加场
    t_start = time.time()
    for kk, mv in enumerate(order):
        t1 = time.time()
        if mv == ref + 1:                         # 第二个方向开始: 重置 A, B/C 取第一方向前两片
            if img0 is not None:
                B = img0
            if img00 is not None:
                C = img00
            A = (imc_g, ta_c, ref)
        raw_m, g_m, ta_m, fill_m = _prep(mv)
        if save_dir is not None and done is not None and ids[mv] in done:
            T = CodaTransform.from_npz(f"{save_dir}/sec_{ids[mv]:04d}.npz")
            T.sec = ids[mv]
            g_aligned = apply_affine(g_m, T.angle, T.t, T.flip)
            ta_aligned = apply_affine(ta_m.astype(np.float32), T.angle, T.t, T.flip) > 0.5
        else:
            gA = calculate_global_reg(A[0], g_m, rsc, 5, pool)
            R, gB, gC = gA["R"], None, None
            RB = RC = 0.4
            if R < ct:
                gB = calculate_global_reg(B[0], g_m, rsc, 5, pool)
                RB = gB["R"]
                if RB < ct:
                    gC = calculate_global_reg(C[0], g_m, rsc, 5, pool)
                    RC = gC["R"]
            RR = [R, RB, RC]
            ii = int(np.argmax(RR))
            g_sel, ref_sel = (gA, A) if ii == 0 else ((gB, B) if ii == 1 else (gC, C))
            krf = ref_sel[2]
            g_aligned = g_sel["aligned"]
            ta_aligned = apply_affine(ta_m.astype(np.float32), g_sel["angle"], g_sel["t"], g_sel["flip"]) > 0.5
            T = CodaTransform(ids[mv], g_sel["flip"], g_sel["angle"], (float(g_sel["t"][0]), float(g_sel["t"][1])), pad, (H, W),
                              None, float(max(RR)), "ABC"[ii],
                              {"R_A": round(R, 4), "R_B": round(RB, 4), "R_C": round(RC, 4), "krf": int(ids[krf])})
            # 弹性 (图块网格随机偏移沿链推进, 与原码一样逐对消耗 randi); elastic=False 时只保留全局 (消融用)
            if elastic:
                Dmv = calculate_elastic_registration(ref_sel[0], g_aligned, ref_sel[1], ta_aligned, sz, bf, di, cutoff, rng)
            else:
                Dmv = Z
            if kk == 0:
                D_acc[A[2]] = Z
            T.D = (D_acc[krf] + Dmv).astype(np.float32) if elastic else None
            if save_dir is not None:
                T.to_npz(f"{save_dir}/sec_{ids[mv]:04d}.npz")
        transforms[mv] = T
        D_acc[mv] = T.D if T.D is not None else Z
        # 参考滚动
        C = B
        B = A
        A = (g_aligned, ta_aligned, mv)
        if kk == 0:
            img0 = (g_aligned, ta_aligned, mv)
        if kk == 1:
            img00 = (g_aligned, ta_aligned, mv)
        log(f"  [{time.time()-t_start:6.0f}s] sec {ids[mv]:4d} ({kk+1}/{len(order)}) rot={T.angle:+7.2f} "
            f"t=({T.t[0]:+7.1f},{T.t[1]:+7.1f}) flip={T.flip} R={T.R:.3f} ref={T.ref_used} {T.extra} ({time.time()-t1:.1f}s)")
        if on_done is not None:
            on_done(ids[mv], T, grays[mv], fill_m)        # 原始 (未 padding) 灰度; g_m 是配准用的反相补图
        # 只保留还需要的累加场 (A/B/C + 第一方向前两片), 已落盘的从内存释放
        for k in list(D_acc.keys()):
            if k not in (A[2], B[2], C[2]) and k not in keep:
                D_acc.pop(k, None)
        if save_dir is not None and T.D is not None and mv not in keep and mv not in (A[2], B[2], C[2]):
            T.D = None
    if pool is not None:
        pool.shutdown()
    return transforms
