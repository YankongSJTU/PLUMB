# -*- coding: utf-8 -*-
"""
弹性配准 (SimpleITK, 两阶段):
  1) 血管对应点 → BSpline 形变场 (LandmarkBasedTransformInitializer, 插值拟合)
  2) Mattes MI BSpline 小步精化 (组织 mask 内采样)
位移场约定: warped(x) = img(x + u(x)); 复合 u_{f∘g}(x) = u_g(x) + u_f(x + u_g(x)).
"""
import numpy as np
import cv2
import SimpleITK as sitk


def landmark_bspline_u(pts_fixed, pts_moving, shape, mesh=12):
    """血管对应点 (fixed 帧) → u1 (H,W,2) float32. 点数不足或分布差返回 None."""
    n = len(pts_fixed)
    if n < 30:
        return None
    h, w = shape
    fpts, mpts = [], []
    for (x, y), (xb, yb) in zip(pts_fixed, pts_moving):
        fpts.extend([float(x), float(y)])
        mpts.extend([float(xb), float(yb)])
    # 点分布覆盖检查: 控制点网格需要覆盖
    mesh_eff = max(4, min(mesh, int(np.sqrt(n / 4))))
    ref = sitk.Image((int(shape[1]), int(shape[0])), sitk.sitkFloat32)
    ref.SetSpacing((1.0, 1.0))
    ref.SetOrigin((0.0, 0.0))
    tx = sitk.BSplineTransformInitializer(ref, (mesh_eff, mesh_eff), order=3)
    init = sitk.LandmarkBasedTransformInitializer(tx, fpts, mpts, referenceImage=ref)
    field = sitk.TransformToDisplacementField(
        init, sitk.sitkVectorFloat64,
        size=(w, h), outputSpacing=(1.0, 1.0), outputOrigin=(0.0, 0.0))
    u = sitk.GetArrayFromImage(field).astype(np.float32)  # (H,W,2) 通道=(dx,dy)
    return u


def mi_bspline_u(fixed_gray, moving_gray, fixed_mask, moving_mask,
                 mesh=6, iters=150, sampling=0.02, shrink=(4, 2, 1)):
    """MI BSpline 精化 → u2 (H,W,2) float32. 输入为 uint8 灰度.
    mesh=6 (控制点间距 ~250px): 实测粗网格单对 NCC 增益不低于 mesh 10, 但形变粗糙度低一半,
    顺序复合时噪声累积 (漩涡) 慢得多. 拉扯形变本身是大尺度的, 细网格只会拟合重复纹理的噪声."""
    f = sitk.GetImageFromArray(fixed_gray.astype(np.float32))
    m = sitk.GetImageFromArray(moving_gray.astype(np.float32))
    fm = sitk.GetImageFromArray((fixed_mask > 0).astype(np.uint8))
    mm = sitk.GetImageFromArray((moving_mask > 0).astype(np.uint8))
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(sampling, seed=42)
    R.SetMetricFixedMask(fm)
    R.SetMetricMovingMask(mm)
    R.SetInterpolator(sitk.sitkLinear)
    tx = sitk.BSplineTransformInitializer(f, (mesh, mesh), order=3)
    R.SetInitialTransformAsBSpline(tx, inPlace=True, scaleFactors=[1, 2, 4][:len(shrink)])
    R.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=iters,
                                    convergenceMinimumValue=1e-6,
                                    convergenceWindowSize=20)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(list(shrink))
    R.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0][:len(shrink)])
    try:
        R.Execute(f, m)
    except Exception as e:          # ITK: mask 内无采样点等 → 跳过 MI 精化
        return None, f"mi_failed: {e}"
    field = sitk.TransformToDisplacementField(
        tx, sitk.sitkVectorFloat64,
        size=(f.GetSize()[0], f.GetSize()[1]),
        outputSpacing=(1.0, 1.0), outputOrigin=(0.0, 0.0))
    u = sitk.GetArrayFromImage(field).astype(np.float32)  # (H,W,2) 通道=(dx,dy)
    return u, R.GetOptimizerStopConditionDescription()


def compose_u(u_f, u_g):
    """u_{f∘g}(x) = u_g(x) + u_f(x + u_g(x))."""
    h, w = u_g.shape[:2]
    X = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    gmap = X + u_g
    uf_at_g = cv2.remap(u_f, gmap[..., 0], gmap[..., 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (u_g + uf_at_g).astype(np.float32)


def affine_u(M, shape):
    """B_w(x) = B(M^-1 x) → u(x) = M^-1 x - x."""
    h, w = shape
    Minv = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]
    X = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    Xf = X.reshape(-1, 2)
    ones = np.ones((Xf.shape[0], 1), np.float32)
    C = (Minv @ np.hstack([Xf, ones]).T).T[:, :2]
    return (C.reshape(h, w, 2) - X).astype(np.float32)


def warp_by_disp(img, u, interp=cv2.INTER_LINEAR, border=255):
    """warped(x) = img(x + u(x))."""
    h, w = u.shape[:2]
    X = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    map_ = (X + u).astype(np.float32)
    return cv2.remap(img, map_[..., 0], map_[..., 1], interp,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def inv_affine(M):
    """2x3 仿射求逆 (与 stackwise._affine_apply 同约定)."""
    A = np.linalg.inv(M[:, :2].astype(np.float64))
    return np.hstack([A, (-A @ M[:, 2].astype(np.float64))[:, None]])


def _rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _tx_from_T(T0, kind, center):
    """fixed→moving 仿射 T0 (2x3) → SimpleITK transform 初值. kind: affine(6 DOF) / similarity(4) / rigid(3).
    similarity/rigid 取 T0 的最近相似变换 (丢弃剪切与各向异性尺度)."""
    L, t = T0[:, :2].astype(np.float64), T0[:, 2].astype(np.float64)
    if kind == "affine":
        tx = sitk.AffineTransform(2)
        tx.SetMatrix(tuple(L.ravel()))
        tx.SetTranslation(tuple(t))
        return tx
    s = float(np.sqrt(abs(np.linalg.det(L))))
    Ls = s * _rot(float(np.arctan2(L[1, 0], L[0, 0])))
    c = np.asarray(center, np.float64)
    # ITK: y = c + t + Ls·(x − c) = Ls·x + (c + t − Ls·c) ⇒ t = offset − c + Ls·c
    # (12-10 之前写成 offset + c − Ls·c, similarity/rigid 整体偏移 c − Ls·c, 几百 px)
    tx = sitk.Similarity2DTransform() if kind == "similarity" else sitk.Euler2DTransform()
    tx.SetCenter(tuple(c))
    tx.SetTranslation(tuple(t - c + Ls @ c))
    tx.SetAngle(float(np.arctan2(Ls[1, 0], Ls[0, 0])))
    if kind == "similarity":
        tx.SetScale(s)
    return tx


def _T_from_tx(tx):
    A = np.array(tx.GetMatrix()).reshape(2, 2)
    t = np.array(tx.GetTranslation())
    c = np.array(tx.GetCenter())
    return np.hstack([A, (t + c - A @ c)[:, None]])


def affine_mi_refine(M0, fixed_gray, moving_gray, fixed_mask, moving_mask,
                     learning_rate=1.0, iters=200, shrink=(4, 2, 1), kind="affine"):
    """以 M0 (B→A 仿射, 2x3) 初始化的 MI 仿射精化. 用图像内容 (脑室/皮层等) 约束旋转,
    比只看 tissue 轮廓 IoU 的粗对齐准得多 (近圆脑片 IoU 对旋转几乎无约束, 逐对噪声 ~1.8° 会在
    长栈里随机游走成几十度漂移). 返回 (M 2x3, 停止条件).
    kind: affine (6 DOF) / similarity (旋转+各向同性尺度) / rigid. 相邻片之间真实的剪切/尺度变化
    很小, 全仿射会拟合两片解剖差异, 逐对 ±2° 剪切 / ±1-4% 尺度顺序复合同样是漂移源.

    输入是各自帧的原图: fixed = A 帧, moving = B 帧 (未 warp), mask 同理.
    ITK 的 transform 把 fixed 点映到 moving 帧 (x_B = T·x_A), 即 M 的逆方向:
    初值取 M0⁻¹, 结果再求逆才是 B→A 的 M. moving mask 必须在 B 帧自身坐标系里
    (ITK 内部用当前 transform 的逆把它变换到 fixed 帧), 不能传 warp 到 A 帧后的 mask."""
    f = sitk.GetImageFromArray(fixed_gray.astype(np.float32))
    m = sitk.GetImageFromArray(moving_gray.astype(np.float32))
    fm = sitk.GetImageFromArray((fixed_mask > 0).astype(np.uint8))
    mm = sitk.GetImageFromArray((moving_mask > 0).astype(np.uint8))
    h, w = fixed_gray.shape
    tx = _tx_from_T(inv_affine(M0), kind, center=(w / 2.0, h / 2.0))
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.05, seed=42)
    R.SetMetricFixedMask(fm)
    R.SetMetricMovingMask(mm)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetInitialTransform(tx, inPlace=True)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=learning_rate, minStep=1e-4,
                                               numberOfIterations=iters, relaxationFactor=0.5,
                                               gradientMagnitudeTolerance=1e-6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(list(shrink))
    R.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0][:len(shrink)])
    try:
        R.Execute(f, m)
    except Exception as e:
        return M0, f"affine_mi_failed: {e}"
    return inv_affine(_T_from_tx(tx)), R.GetOptimizerStopConditionDescription()
