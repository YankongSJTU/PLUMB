# -*- coding: utf-8 -*-
"""Step 2 公开 SOTA 方法统一公平基准测试套件 (全部在 ~/vesselreg/env_sota 下运行).

支持两大对比维度 (全部输出标准 2048×2048 灰度 PNG 序列, 统一由 eval_sota_unified.py 评测):
  维度 A (Table 1A, 端到端全栈, 全部从同一未配准 raw_2048 出发, 不使用任何我们的位姿):
    - valis       : VALIS v1.2.0 (Nat. Commun. 2023, SuperPoint+SuperGlue + OpticalFlowWarper)
    - dhr_e2e     : DeeperHistReg v1.0.1 (2024, default_initial_nonrigid 链式复合)
    - elastix_e2e : itk-elastix v5.4.8 (多分辨率 Affine + BSpline MI 链式复合)
    - coda        : CODA (Kiemen et al., Nat. Methods 2022) 配准核心的 Python 复现 vreg/coda_reg.py (Radon 全旋转搜索 + 互相关平移
                    的全局链 + 分块平移弹性, 顺序链, 无位姿图; 纯 CPU, 不需要 env_sota)
  维度 B (Table 1B, 相同全局位姿图 pose_2048 起点 + 相同 ±2 邻居模板 Groupwise 2 轮, 纯单挑弹性核心):
    - ants_gw     : ANTsPy v0.6.3 SyNCC (SyNOnly + 局部互相关 CC, 微分同胚金标准)
    - elastix_gw  : itk-elastix BSpline (多分辨率 Mattes MI + BendingEnergy)
    - dhr_gw      : DeeperHistReg Non-Rigid (2024, default_nonrigid_high_resolution on GPU)

用法:
  python scripts/run_sota_bench.py prep        --data pancreas --out sota_bench/pancreas [--blank-frag]
  python scripts/run_sota_bench.py valis       --bench sota_bench/pancreas [--no-rematch-rot --rescue-rigid]
  python scripts/run_sota_bench.py valis_report --pickle <bench>/valis_work/post_rigid.pickle   # 只看刚性阶段体检
  python scripts/run_sota_bench.py dhr_e2e     --bench sota_bench/pancreas
  python scripts/run_sota_bench.py elastix_e2e --bench sota_bench/pancreas
  python scripts/run_sota_bench.py ants_gw     --bench sota_bench/pancreas --workers 16
  python scripts/run_sota_bench.py elastix_gw  --bench sota_bench/pancreas --workers 16
  python scripts/run_sota_bench.py dhr_gw      --bench sota_bench/pancreas --passes 2
  python scripts/run_sota_bench.py coda        --bench sota_bench/pancreas --threads 16   # → coda_2048/ + coda_2048_globalonly/
"""
import os
import sys
import json
import time
import shutil
import argparse
import tempfile
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import cv2
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
from vreg import stackwise as SW
from vreg import qc as QC
from vreg.imio import imread, imwrite
import export_stack as ES
import run_stack as RS


def _render_2048_from_grid(data: Path, s: int, grid15: np.ndarray, blank_frag: bool = False, safe_border: bool = False):
    gray = imread(data / f"sec_{s:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
    tis = imread(data / f"sec_{s:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None
    frag = None
    if blank_frag:
        frag = imread(data / f"sec_{s:04d}_frag.png", cv2.IMREAD_GRAYSCALE)
        if frag is not None and frag.shape != gray.shape[:2]:
            frag = cv2.resize(frag, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    sc, off = ES.section_placement(gray, tis if tis is not None else np.zeros_like(gray), 1536)
    e = 2048.0 / 1536.0
    u = (np.arange(2048, dtype=np.float32) + 0.5) / e - 0.5
    mx, my = np.meshgrid(u, u)
    gx = cv2.remap(grid15[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gy = cv2.remap(grid15[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    nat_x = (gx - off[0] + 0.5) / sc - 0.5
    nat_y = (gy - off[1] + 0.5) / sc - 0.5
    r = 1.0 / (e * sc)
    src = gray
    if r > 1.15:
        src = cv2.GaussianBlur(gray, (0, 0), 0.55 * np.sqrt(r * r - 1.0))
    if safe_border:
        # OpenCV 4.10 的 remap(INTER_LINEAR, BORDER_CONSTANT, 240) 在坐标略越界时对黑底源图会产出 60/75 之类的伪值
        # (landmark 圆盘图); 改成 0 边界 remap 后再把越界像素 (双线性需要邻居都在 [-0.5, W-0.5]) 置 240
        img = cv2.remap(src, nat_x, nat_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        outside = (nat_x < -0.5) | (nat_x > gray.shape[1] - 0.5) | (nat_y < -0.5) | (nat_y > gray.shape[0] - 0.5)
        img[outside] = 240
    else:
        img = cv2.remap(src, nat_x, nat_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    if frag is not None:
        fm = cv2.remap(frag, nat_x, nat_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img[fm > 0] = 240
    m = cv2.remap(tis, nat_x, nat_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) if tis is not None else np.full((2048, 2048), 255, np.uint8)
    return img, m


def _read_bench_meta(bench: Path):
    meta = json.loads((bench / "bench_meta.json").read_text())
    return meta["secs"], int(meta["ref"])


def _build_template_2048(vol, vmask, k, neigh_r=2):
    N, H, W = vol.shape
    num = np.zeros((H, W), np.float64)
    den = np.zeros((H, W), np.float64)
    w_tot = 0.0
    for d in range(-neigh_r, neigh_r + 1):
        if d == 0:
            continue
        j = k + d
        if 0 <= j < N:
            wj = max(1.0, neigh_r + 0.5 - abs(d))
            v = vmask[j] > 0
            num += wj * np.where(v, vol[j].astype(np.float64), 0.0)
            den += wj * v
            w_tot += wj
    valid = den > 0.5 * w_tot
    # 关键修复: 组织掩码外统一填充亮场白背景 240 (与 pose_2048 一致), 避免黑背景 0 导致
    # DeeperHistReg (flip_intensity=True) 将黑底误认为高亮前景而逐轮放大, 以及 ANTs CC 边缘梯度反相!
    T = np.where(valid, num / np.maximum(den, 1e-6), 240.0)
    T = np.clip(T, 0, 255).astype(np.uint8)
    return T, valid


def _clean_ext_black(img: np.ndarray, bg: int = 240) -> np.ndarray:
    """将某些配准工具 (ANTs/VALIS/Elastix) 在画布外缘填的 0 背景转为统一的 240 白底."""
    out = img.copy()
    blk = (out <= 5).astype(np.uint8)
    if blk.sum() > 2000:
        H, W = out.shape
        pad = np.pad(blk, 1, mode="constant", constant_values=1)
        cv2.floodFill(pad, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 2)
        out[pad[1:-1, 1:-1] == 2] = bg
    return out


# ==============================================================================
# 1. PREP: 生成完全统一的 raw_2048 与 pose_2048 标准输入序列
# ==============================================================================
def cmd_prep(a):
    data = Path(a.data)
    bench = Path(a.out)
    raw_png = bench / "raw_2048"
    raw_tif = bench / "raw_2048_tif"
    pose_png = bench / "pose_2048"
    pose_msk = bench / "pose_2048_mask"
    for d in (raw_png, raw_tif, pose_png, pose_msk):
        d.mkdir(parents=True, exist_ok=True)

    hr_dir = data / "export_hr_vsal_2048"
    if not hr_dir.exists():                         # 没跑 GPU 高分辩阶段的公开数据集: 只用 export_2048 取片号列表
        hr_dir = data / "export_2048"
    secs = sorted(int(p.stem.split("_")[1]) for p in hr_dir.glob("sec_[0-9][0-9][0-9][0-9].png"))
    ref = secs[len(secs) // 2]
    pfile = data / "pairs_g_lr" / "poses.npz"
    poses = RS.load_poses(pfile)
    I23 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64)
    X15 = np.stack(np.meshgrid(np.arange(1536), np.arange(1536)), axis=-1).astype(np.float32)

    print(f"=== 准备统一 SOTA 基准输入: {data} ({len(secs)} 片, ref={ref}) ===", flush=True)
    t0 = time.time()

    def _one(s):
        cv2.setNumThreads(1)
        # raw
        im_r, _ = _render_2048_from_grid(data, s, X15, blank_frag=a.blank_frag)
        imwrite(raw_png / f"sec_{s:04d}.png", im_r, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        rgb_r = np.stack([im_r, im_r, im_r], axis=-1)
        tifffile.imwrite(str(raw_tif / f"sec_{s:04d}.tif"), rgb_r, photometric="rgb")
        # pose
        P = poses.get(s, I23).astype(np.float32)
        g_p = SW._affine_apply(P, X15)
        im_p, m_p = _render_2048_from_grid(data, s, g_p, blank_frag=a.blank_frag)
        imwrite(pose_png / f"sec_{s:04d}.png", im_p, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        imwrite(pose_msk / f"sec_{s:04d}.png", m_p, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return s

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(_one, secs))
    lm_dirs = [d for d in (a.lm_dirs or "").split(",") if d]
    for lm in lm_dirs:                                           # 公开基准的 landmark 圆盘图: 与 raw_2048 完全相同的摆位/缩放
        lm_out = bench / f"raw_2048_lm_{lm.replace('lm_', '')}"
        lm_out.mkdir(parents=True, exist_ok=True)

        def _one_lm(s, lm=lm, lm_out=lm_out):
            cv2.setNumThreads(1)
            im_l, _ = _render_2048_from_grid(data / lm, s, X15, blank_frag=False, safe_border=True)
            if im_l is None:          # 该片没有这一组 landmark (前列腺集合 b 的第 1 片), 跳过
                return
            imwrite(lm_out / f"sec_{s:04d}.png", im_l, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(_one_lm, secs))
    (bench / "bench_meta.json").write_text(json.dumps({
        "data": str(data), "secs": secs, "ref": ref, "blank_frag": bool(a.blank_frag), "lm_dirs": lm_dirs
    }, indent=2))
    print(f"完成 prep ({len(secs)} 片, {time.time()-t0:.1f}s) → {bench}", flush=True)


# ==============================================================================
# 2. VALIS (Nat. Commun. 2023, v1.2.0): 端到端全栈
# ==============================================================================
try:
    from valis.preprocessing import ImageProcesser as _ValisImageProcesser
except Exception:
    _ValisImageProcesser = object


class GrayBrightfieldProcessor(_ValisImageProcesser):
    """顶层可 pickle 亮场灰度处理器: 避开 VALIS 默认 Lab 色彩聚类 find_dominant_colors 在纯灰度图上的空序列崩溃,
    同时按亮场反相灰度 (暗底+亮组织) 供 SuperPoint/SuperGlue 与 OpticalFlow 配准."""
    def __init__(self, image, src_f, level, series, *args, **kwargs):
        super().__init__(image=image, src_f=src_f, level=level, series=series, *args, **kwargs)

    def _to_gray_u8(self):
        im = self.image
        g = im[..., 0] if im.ndim == 3 else im
        if g.dtype != np.uint8:
            g = np.clip(g, 0, 255).astype(np.uint8)
        return g

    def create_mask(self):
        g = self._to_gray_u8()
        m = (g < 228).astype(np.uint8) * 255
        k = max(5, min(31, (min(g.shape) // 40) | 1))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
        if int((m > 0).sum()) < max(64, int(0.002 * m.size)):
            m = np.full(g.shape, 255, dtype=np.uint8)
        return m

    def process_image(self, *args, **kwargs):
        from skimage import exposure as sk_exp
        g = self._to_gray_u8()
        inv = (255 - g).astype(np.float32)
        p1, p99 = np.percentile(inv, [1.0, 99.5])
        if p99 > p1 + 1.0:
            out = sk_exp.rescale_intensity(inv, in_range=(float(p1), float(p99)), out_range=(0, 255))
        else:
            out = inv
        return np.clip(out, 0, 255).astype(np.uint8)


def valis_apply_patches(no_rematch_rot=False):
    """VALIS 运行前的两处补丁 (独立成函数, 供诊断/复跑脚本复用)."""
    from valis import registration as valis_reg

    # 关键修复: VALIS rigid_register() 结束后调用 Slide.get_bg_color_px_pos() -> find_dominant_colors()
    # 在纯灰度 3 通道图 (Lab a=b=0) 上会因色彩峰不足 3 个抛 ValueError; 安全兜底返回亮场白底 [240,240,240].
    if not getattr(valis_reg.Slide.get_bg_color_px_pos, "_vreg_safe", False):
        _orig_get_bg = valis_reg.Slide.get_bg_color_px_pos

        def _safe_get_bg_color_px_pos(self, cspace="Hunter LAB"):
            try:
                return _orig_get_bg(self, cspace=cspace)
            except ValueError:
                self.bg_color = np.array([240, 240, 240], dtype=np.uint8)
                self.bg_px_pos_rc = (0, 0)

        _safe_get_bg_color_px_pos._vreg_safe = True
        valis_reg.Slide.get_bg_color_px_pos = _safe_get_bg_color_px_pos

    if no_rematch_rot:
        # 仅在 rematch() 预旋转阶段限制极端尺度 (>1.8 或 <0.55), 防止撕裂切片尺度爆炸至 6369×5788 触发 80GB OOM;
        # 正常尺度切片与原生 VALIS 完全一致.
        from valis import serial_rigid as valis_sr
        from skimage import transform as sk_tf
        if not getattr(valis_sr.transform.SimilarityTransform, "_vreg_safe", False):
            _OrigSim = sk_tf.SimilarityTransform

            class _SafeSimTransform(_OrigSim):
                def estimate(self, src, dst, *args, **kwargs):
                    ok = super().estimate(src, dst, *args, **kwargs)
                    sc = float(self.scale) if ok else 0.0
                    if (not ok) or (not np.isfinite(sc)) or sc > 1.8 or sc < 0.55:
                        et = sk_tf.EuclideanTransform()
                        ok = et.estimate(src, dst)
                        self.params = et.params if ok else np.eye(3)
                    return ok

            _SafeSimTransform._vreg_safe = True
            valis_sr.transform.SimilarityTransform = _SafeSimTransform


def _valis_geometry(M_dict, shapes, ref_name):
    """每片刚性变换在当前对齐画布 (processed 尺度) 里的几何: 正向角点包围盒 / 尺度 / 旋转 / 与参考片包围盒的重叠比例.
    M 是逆向变换 (对齐帧 -> processed 源图), warp_xy 内部求逆取正向; 角点算法与 VALIS
    extract_rigid_transforms_from_serial_rigid 完全一致: get_corners_of_image(processed_img_shape_rc) -> warp_xy(M).
    M_dict: {name: 3x3}, shapes: {name: processed_img_shape_rc}."""
    from valis import warp_tools
    rows = []
    for name, M in M_dict.items():
        corners = warp_tools.get_corners_of_image(shapes[name])[:, ::-1].astype(float)
        wc = warp_tools.warp_xy(corners, M=M)
        x0, y0 = wc.min(axis=0)
        x1, y1 = wc.max(axis=0)
        A = np.asarray(M, dtype=float)[:2, :2]
        rows.append({
            "name": name, "is_ref": name == ref_name,
            "scale": float(np.sqrt(abs(np.linalg.det(A)))),
            "rot": float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
            "x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1),
            "shape_rc": [int(v) for v in shapes[name]],
        })
    rr = next(r for r in rows if r["is_ref"])
    for r in rows:
        iw = max(0.0, min(r["x1"], rr["x1"]) - max(r["x0"], rr["x0"]))
        ih = max(0.0, min(r["y1"], rr["y1"]) - max(r["y0"], rr["y0"]))
        r["overlap"] = iw * ih / max(1e-9, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))
    return rows, rr


def _valis_canvas(M_dict, shapes):
    """VALIS 约定的画布: 全部片正向角点的包围盒, pad_T 把它平移到非负 (新 M = M @ pad_T).
    返回 (pad, shape_rc)."""
    from valis import warp_tools
    min_x = min_y = np.inf
    max_x = max_y = -np.inf
    for name, M in M_dict.items():
        corners = warp_tools.get_corners_of_image(shapes[name])[:, ::-1].astype(float)
        wc = warp_tools.warp_xy(corners, M=M)
        min_x = min(min_x, float(wc[:, 0].min()))
        max_x = max(max_x, float(wc[:, 0].max()))
        min_y = min(min_y, float(wc[:, 1].min()))
        max_y = max(max_y, float(wc[:, 1].max()))
    pad = np.eye(3)
    pad[0, 2] = min_x
    pad[1, 2] = min_y
    shape = np.array([int(np.ceil(max_y - min_y)), int(np.ceil(max_x - min_x))])
    return pad, shape


def _valis_print_report(rows, rr, shape, label):
    """打印体检摘要. 画布远大于参考片 = 有片被刚性变换甩飞, 之后 create_crop_masks / create_original_composite_img /
    create_non_rigid_reg_mask 全都在巨型画布上跑 (合成 brainB 实测: 24 h / 309 GB 没跑完, 正常 <1 min)."""
    H, W = (int(v) for v in shape)
    oth = [r for r in rows if not r["is_ref"]]
    sc = np.array([r["scale"] for r in oth])
    ov = np.array([r["overlap"] for r in oth])
    rt = np.abs([r["rot"] for r in oth])
    summary = {
        "label": label, "n": len(rows), "aligned_img_shape_rc": [H, W],
        "ref": rr["name"], "ref_shape_rc": rr["shape_rc"],
        "canvas_over_ref": [round(H / rr["shape_rc"][0], 2), round(W / rr["shape_rc"][1], 2)],
        "scale_med": round(float(np.median(sc)), 4), "scale_min": round(float(sc.min()), 4), "scale_max": round(float(sc.max()), 4),
        "rot_abs_med": round(float(np.median(rt)), 2),
        "overlap_min": round(float(ov.min()), 4), "overlap_med": round(float(np.median(ov)), 4),
        "n_overlap_lt_025": int((ov < 0.25).sum()), "n_overlap_lt_05": int((ov < 0.5).sum()),
    }
    print(f"[VALIS RIGID REPORT {label}] canvas {H}x{W} ({summary['canvas_over_ref'][0]}x/{summary['canvas_over_ref'][1]}x of ref {rr['shape_rc']}); "
          f"scale med {summary['scale_med']} [{summary['scale_min']}, {summary['scale_max']}]; |rot| med {summary['rot_abs_med']} deg; "
          f"bbox-overlap med {summary['overlap_med']}, <0.25: {summary['n_overlap_lt_025']}, <0.5: {summary['n_overlap_lt_05']}", flush=True)
    worst = sorted(oth, key=lambda r: (r["overlap"], -abs(np.log(r["scale"]))))[:12]
    for r in worst:
        print(f"    {r['name']:<16s} scale {r['scale']:9.3f} rot {r['rot']:8.2f} overlap {r['overlap']:6.3f} "
              f"bbox [{r['x0']:.0f},{r['y0']:.0f}]-[{r['x1']:.0f},{r['y1']:.0f}]", flush=True)
    return summary


def _valis_rescue_M(M_dict, shapes, ref_name, scale_range=(0.4, 2.5), min_overlap=0.25):
    """刚性放置明显失败的片 (尺度出界, 或与参考帧包围盒几乎不重叠) 重置为 "居中于参考片" 的纯平移,
    再按全部片重算画布 (pad_T 约定与 VALIS 相同). 正常片一律不动. 等价于 VALIS 自己对刚性失败片
    "Will not rigidly warp" 的退回, 只是保证组织落在画布内; 这些片之后仍等于没配准 (已知真值评测如实计为失败).
    返回 (summary, new_M_dict, new_shape); 没有片被重置时后两者为 None."""
    rows, rr = _valis_geometry(M_dict, shapes, ref_name)
    bad = [r for r in rows if (not r["is_ref"]) and ((not scale_range[0] <= r["scale"] <= scale_range[1]) or r["overlap"] < min_overlap)]
    summary = {"n_rescued": len(bad), "scale_range": [float(v) for v in scale_range], "min_overlap": float(min_overlap),
               "rescued": [{k: r[k] for k in ("name", "scale", "rot", "overlap")} for r in bad]}
    if not bad:
        return summary, None, None
    newM = dict(M_dict)
    for r in bad:
        h, w = (int(v) for v in shapes[r["name"]])
        tx = 0.5 * (rr["x0"] + rr["x1"]) - 0.5 * w
        ty = 0.5 * (rr["y0"] + rr["y1"]) - 0.5 * h
        newM[r["name"]] = np.array([[1.0, 0.0, -tx], [0.0, 1.0, -ty], [0.0, 0.0, 1.0]])  # 逆向: 源 = 对齐帧 - t
    pad, shape = _valis_canvas(newM, shapes)
    for name in newM:
        newM[name] = newM[name] @ pad
    summary["new_aligned_img_shape_rc"] = [int(v) for v in shape]
    return summary, newM, shape


def valis_rigid_report(registrar, label=""):
    """对已有 registrar (Slide.M 已设置) 打印体检并返回 (summary, rows)."""
    M_dict = {n: s.M for n, s in registrar.slide_dict.items()}
    shapes = {n: s.processed_img_shape_rc for n, s in registrar.slide_dict.items()}
    rows, rr = _valis_geometry(M_dict, shapes, registrar.get_ref_slide().name)
    return _valis_print_report(rows, rr, registrar.aligned_img_shape_rc, label), rows


def valis_rescue_rigid_outliers(registrar, scale_range=(0.4, 2.5), min_overlap=0.25):
    """对已有 registrar 原地重置甩飞片, 并按 register()/rigid_register() 刚性阶段末尾相同方式更新画布
    (processed 尺度 + 全分辨率 + 裁剪 mask). 生产路径用的是 extract_rigid_transforms_from_serial_rigid 包装
    (更早, 在 VALIS 把 mask/叠图 warp 进画布之前); 这里供测试与补救使用."""
    M_dict = {n: s.M for n, s in registrar.slide_dict.items()}
    shapes = {n: s.processed_img_shape_rc for n, s in registrar.slide_dict.items()}
    summary, newM, shape = _valis_rescue_M(M_dict, shapes, registrar.get_ref_slide().name, scale_range, min_overlap)
    if newM is None:
        return summary
    for n, s in registrar.slide_dict.items():
        s.M = newM[n]
        s.reg_img_shape_rc = shape
    registrar.aligned_img_shape_rc = shape
    full = registrar.get_aligned_slide_shape(0)
    registrar.aligned_slide_shape_rc = full
    for s in registrar.slide_dict.values():
        s.aligned_slide_shape_rc = full
    registrar.create_crop_masks()
    return summary


def _valis_instrument_mask_creation():
    """给 warp_img / CLAHE 逐步打时间戳 (尺寸与耗时), 仅调试用 (VREG_VALIS_DEBUG_WARP=1), 用于定位画布爆炸.
    2026-12-17 教训: 包装函数里误写成调用自己 (_w 而不是 _ow) → 无限递归, 白跑一次 38 min 的作业."""
    from valis import registration as valis_reg
    if getattr(valis_reg.Slide.warp_img, "_vreg_timed", False):
        return
    _ow = valis_reg.Slide.warp_img

    def _w(self, *a, **k):
        t = time.time()
        r = _ow(self, *a, **k)
        print(f"    [warp] {self.name} -> {getattr(r, 'shape', None)} {time.time() - t:.2f}s", flush=True)
        return r

    _w._vreg_timed = True
    valis_reg.Slide.warp_img = _w
    _oc = valis_reg.exposure.equalize_adapthist

    def _c(img, *a, **k):
        t = time.time()
        r = _oc(img, *a, **k)
        print(f"    [clahe] {getattr(img, 'shape', None)} {time.time() - t:.2f}s", flush=True)
        return r

    valis_reg.exposure.equalize_adapthist = _c


def valis_export(registrar, bench: Path, secs, t_reg: float, t0: float, rigid_dim: int, nr_dim: int, extra_meta=None):
    """VALIS 对齐结果导出: warp_and_save_slides -> .ome.tiff -> 统一 2048×2048 灰度 PNG + run_meta.json."""
    from valis import registration as valis_reg
    warp_dir = bench / "valis_warped_ome"
    out_dir = bench / "valis_2048"
    out_dir.mkdir(parents=True, exist_ok=True)
    registrar.warp_and_save_slides(str(warp_dir), crop="reference")
    try:
        valis_reg.kill_jvm()
    except Exception:
        pass

    # 将 VALIS 输出的 .ome.tiff 转为统一 2048×2048 灰度 PNG
    n_ok = 0
    for s in secs:
        cands = list(warp_dir.glob(f"sec_{s:04d}.*"))
        if not cands:
            continue
        im = tifffile.imread(str(cands[0]), key=0)
        if im.ndim == 3:
            if im.shape[0] in (3, 4) and im.shape[2] not in (3, 4):
                im = np.transpose(im[:3], (1, 2, 0))
            g = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
        else:
            g = im
        if g.shape != (2048, 2048):
            g = cv2.resize(g, (2048, 2048), interpolation=cv2.INTER_AREA)
        imwrite(out_dir / f"sec_{s:04d}.png", _clean_ext_black(g), ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        n_ok += 1

    elapsed = time.time() - t0
    meta = {"method": "VALIS_1.2.0", "n_secs": len(secs), "n_ok": n_ok,
            "reg_sec": round(t_reg, 1), "total_sec": round(elapsed, 1),
            "rigid_dim": rigid_dim, "nr_dim": nr_dim}
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"VALIS 完成 {n_ok}/{len(secs)} 片, 总耗时 {elapsed:.1f}s → {out_dir}", flush=True)
    return meta


def cmd_valis(a):
    from valis import registration as valis_reg

    valis_apply_patches(no_rematch_rot=getattr(a, "no_rematch_rot", False))
    bench = Path(a.bench)
    secs, ref = _read_bench_meta(bench)
    src_dir = bench / "raw_2048_tif"
    work_dir = bench / "valis_work"
    if getattr(a, "lm_only", False):                      # 只补 landmark 图 (不重跑配准, 不动 valis_work)
        _valis_lm_only(a, bench, secs)
        return
    out_dir = bench / "valis_2048"
    out_dir.mkdir(parents=True, exist_ok=True)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if (bench / "valis_warped_ome").exists():
        shutil.rmtree(bench / "valis_warped_ome")

    ref_name = f"sec_{ref:04d}.tif"
    rescue = getattr(a, "rescue_rigid", False)
    rescue_info = {}
    if rescue:
        # 在 VALIS 算出每片刚性 M 和画布尺寸的那一刻 (extract_rigid_transforms_from_serial_rigid) 做体检: 明显甩飞的片
        # (尺度出界 / 与参考帧几乎不重叠) 居中重置并重算画布. 必须在这之后的所有步骤之前 —— 否则
        # create_crop_masks / create_original_composite_img / create_non_rigid_reg_mask 全在几万像素宽的画布上跑
        # (合成 brainB 实测: 24 h / 309 GB 没跑完; 第二次作业 220619 刚性后 14 min 还没走到非刚性阶段, 已取消).
        _orig_extract = valis_reg.Valis.extract_rigid_transforms_from_serial_rigid

        def _extract_with_rescue(self, rigid_registrar):
            slide_M_dict, shape, cropped_M, cropped_shape, matches = _orig_extract(self, rigid_registrar)
            shapes = {n: s.processed_img_shape_rc for n, s in self.slide_dict.items()}
            ref_n = self.get_ref_slide().name
            rows, rr = _valis_geometry(slide_M_dict, shapes, ref_n)
            before = _valis_print_report(rows, rr, shape, "before-rescue")
            res, newM, new_shape = _valis_rescue_M(slide_M_dict, shapes, ref_n)
            if newM is None:
                return slide_M_dict, shape, cropped_M, cropped_shape, matches
            rows2, rr2 = _valis_geometry(newM, shapes, ref_n)
            after = _valis_print_report(rows2, rr2, new_shape, "after-rescue")
            rescue_info.update({"before": before, "after": after, "rescue": res})
            (bench / "valis_rescue.json").write_text(json.dumps(rescue_info, indent=1))
            return newM, new_shape, cropped_M, cropped_shape, matches

        valis_reg.Valis.extract_rigid_transforms_from_serial_rigid = _extract_with_rescue

        _orig_rigid = valis_reg.Valis.rigid_register

        def _rigid_then_pickle(self):
            r = _orig_rigid(self)
            try:  # 刚性阶段的完整状态, 非刚性阶段失败时可从这里续, 不必重跑 ~30 min 的刚性
                import pickle
                with open(work_dir / "post_rigid.pickle", "wb") as f:
                    pickle.dump(self, f)
                print("post_rigid.pickle 已写入", flush=True)
            except Exception as e:
                print(f"post_rigid.pickle 写入失败: {e!r}", flush=True)
            return r

        valis_reg.Valis.rigid_register = _rigid_then_pickle
    if os.environ.get("VREG_VALIS_DEBUG_WARP", "0") == "1":
        _valis_instrument_mask_creation()

    print(f"=== [VALIS E2E] {bench} ({len(secs)} 片, ref={ref_name}, rigid_dim={a.rigid_dim}, nr_dim={a.nr_dim}, "
          f"safe_rematch={getattr(a, 'no_rematch_rot', False)}, rescue_rigid={rescue}) ===", flush=True)
    t0 = time.time()
    registrar = valis_reg.Valis(
        str(src_dir), str(work_dir),
        imgs_ordered=True,
        reference_img_f=ref_name,
        align_to_reference=True,
        max_processed_image_dim_px=a.rigid_dim,
        max_non_rigid_registration_dim_px=a.nr_dim,
        crop="reference",
    )
    res = registrar.register(
        brightfield_processing_cls=GrayBrightfieldProcessor,
        brightfield_processing_kwargs={},
    )
    # Valis.register() 自己吞掉异常 (只打印 traceback 后返回 None), 这里必须显式终止, 否则会去导出垃圾再死在 pyvips 里
    if not res or res[0] is None or res[1] is None:
        raise SystemExit("VALIS register() 失败 (见上方 traceback), 不导出")
    t_reg = time.time() - t0
    print(f"VALIS register() 完成 ({t_reg:.1f}s), 开始导出对齐切片...", flush=True)
    # 完整状态 (含非刚性 bk_dxdy) 存一份: 之后只补 landmark 图 warp 时不必重跑 ~30 min 的配准 (--lm-only)
    try:
        import pickle
        with open(work_dir / "post_nonrigid.pickle", "wb") as f:
            pickle.dump(registrar, f)
        print("post_nonrigid.pickle 已写入", flush=True)
    except Exception as e:
        print(f"post_nonrigid.pickle 写入失败: {e!r}", flush=True)
    _valis_warp_lm(registrar, bench, secs, getattr(a, "lm_dirs", "") or "")
    extra = {"rescue_rigid": rescue_info.get("rescue", {}).get("n_rescued", 0)} if rescue else None
    valis_export(registrar, bench, secs, t_reg, t0, a.rigid_dim, a.nr_dim, extra)


def _valis_warp_lm(registrar, bench: Path, secs, lm_dirs_str: str):
    """landmark 圆盘图 (公开基准): 用每片 Slide 的完整变换 warp (与 warp_and_save_slides 同 crop="reference"), nearest 保灰度级.
    VALIS 的 slide_dict 键是去扩展名的文件名 (valtils.get_name), 不是 "sec_XXXX.tif"."""
    lm_dirs = [d for d in lm_dirs_str.split(",") if d]
    for lm in lm_dirs:
        lm_in = bench / f"raw_2048_{lm}"
        lm_out = bench / f"valis_2048_{lm}"
        if not lm_in.exists():
            print(f"[WARN] {lm_in} 不存在, 跳过 landmark warp", flush=True)
            continue
        lm_out.mkdir(parents=True, exist_ok=True)
        n_lm = 0
        for s in secs:
            img = imread(lm_in / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
            sobj = registrar.slide_dict.get(f"sec_{s:04d}") or registrar.slide_dict.get(f"sec_{s:04d}.tif")
            if img is None or sobj is None:
                print(f"[WARN] VALIS slide_dict 里没有 sec_{s:04d} (键: {list(registrar.slide_dict)[:3]}...)", flush=True)
                continue
            try:
                w = sobj.warp_img(img, non_rigid=True, crop="reference", interp_method="nearest")
                if hasattr(w, "numpy"):
                    w = w.numpy()
                w = np.asarray(w)
                if w.ndim == 3:
                    w = w[..., 0]
                if w.shape != img.shape:
                    w = cv2.resize(w, img.shape[::-1], interpolation=cv2.INTER_NEAREST)
                imwrite(lm_out / f"sec_{s:04d}.png", w.astype(np.uint8), ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
                n_lm += 1
            except Exception as e:
                print(f"[WARN] VALIS warp lm sec {s}: {e!r}", flush=True)
        print(f"VALIS landmark 图 {lm}: {n_lm}/{len(secs)} → {lm_out}", flush=True)


def _valis_lm_only(a, bench: Path, secs):
    """--lm-only: 从 post_nonrigid.pickle 恢复 registrar, 只重做 landmark 圆盘图 warp."""
    import pickle
    with open(bench / "valis_work" / "post_nonrigid.pickle", "rb") as f:
        registrar = pickle.load(f)
    _valis_warp_lm(registrar, bench, secs, getattr(a, "lm_dirs", "") or "")


def cmd_valis_report(a):
    """加载 registrar pickle (post_rigid.pickle 或完整的 *_registrar.pickle) 只做刚性体检."""
    import pickle
    with open(a.pickle, "rb") as f:
        registrar = pickle.load(f)
    summary, rows = valis_rigid_report(registrar, a.pickle)
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


# ==============================================================================
# 3. DeeperHistReg (2024) 端到端链式全栈 (dhr_e2e)
# ==============================================================================
def _dhr_run_pair(src_tif: Path, tgt_tif: Path, tmp_root: Path, preset: str, device: str, case_name: str = "pair"):
    import pyvips
    import deeperhistreg
    import SimpleITK as sitk
    from deeperhistreg.dhr_pipeline import registration_params as dhr_rp

    # 关键修复: 彻底禁用 libvips 按路径缓存, 避免循环内多对图像读到缓存的旧切片!
    try:
        pyvips.cache_set_max(0)
        pyvips.cache_set_max_files(0)
    except Exception:
        pass

    cfg = getattr(dhr_rp, preset)()
    cfg["device"] = device
    cfg["logging_path"] = None
    out_p = tmp_root / "out"
    tmp_p = tmp_root / "tmp"
    out_p.mkdir(parents=True, exist_ok=True)
    deeperhistreg.run_registration(
        source_path=str(src_tif),
        target_path=str(tgt_tif),
        output_path=str(out_p),
        registration_parameters=cfg,
        case_name=case_name,
        save_displacement_field=True,
        copy_target=False,
        delete_temporary_results=True,
        temporary_path=str(tmp_p),
    )
    im = tifffile.imread(str(out_p / "warped_source.tiff"), key=0)
    if im.ndim == 3:
        g = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    else:
        g = im
    # 计算位移场折叠率 (如有)
    fold = 0.0
    df_p = out_p / "displacement_field.mha"
    if df_p.exists():
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(df_p)))
        # arr shape (2, h, w) -> (h, w, 2); 注意 DHR 保存的是像素位移或归一化位移, 仅当尺度为像素时算 Jacobian
        if arr.ndim == 3 and arr.shape[0] == 2:
            u = np.transpose(arr, (1, 2, 0)).astype(np.float32)
            # DHR displacement_field 在降采尺度 (如 307x307) 上单位是相对其自身分辨率的 px
            _, _, _, fold = QC.jacobian_stats(u, None)
    return g, float(fold)


def _dhr_chain_proc(gpu_id, secs, indices, step, raw_dir_str, out_dir_str, preset, ref_img_path_str, t0):
    """独立子进程绑定单卡 (CUDA_VISIBLE_DEVICES=gpu_id, device='cuda:0'), 避免 DeeperHistReg 内部默认 cuda:0 冲突."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    raw_dir, out_dir = Path(raw_dir_str), Path(out_dir_str)
    prev_img = imread(ref_img_path_str, cv2.IMREAD_GRAYSCALE)
    n_fail = 0
    done = 0
    with tempfile.TemporaryDirectory(prefix=f"dhr_g{gpu_id}_") as td:
        tdp = Path(td)
        for idx in indices:
            s = secs[idx]
            out_p = out_dir / f"sec_{s:04d}.png"
            if out_p.exists() and out_p.stat().st_size > 10000:
                prev_img = imread(out_p, cv2.IMREAD_GRAYSCALE)
                done += 1
                continue
            src_img = imread(raw_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
            work_sub = tdp / f"s_{s}_{done}"
            work_sub.mkdir(parents=True, exist_ok=True)
            # 每对使用独立唯一文件路径 + 唯一 case_name, 双重杜绝 pyvips 缓存复用
            src_tif = work_sub / f"src_{s}.tif"
            tgt_tif = work_sub / f"tgt_{s}.tif"
            tifffile.imwrite(str(src_tif), np.stack([src_img] * 3, -1), photometric="rgb")
            tifffile.imwrite(str(tgt_tif), np.stack([prev_img] * 3, -1), photometric="rgb")
            try:
                g, _ = _dhr_run_pair(src_tif, tgt_tif, work_sub, preset, dev, case_name=f"e2e_{s}")
                if g.shape != (2048, 2048):
                    g = cv2.resize(g, (2048, 2048), interpolation=cv2.INTER_AREA)
                g = _clean_ext_black(g)
            except Exception as e:
                print(f"  [gpu{gpu_id} WARN] sec {s} DHR 失败: {str(e)[:120]}", flush=True)
                g = src_img
                n_fail += 1
            finally:
                shutil.rmtree(work_sub, ignore_errors=True)
            prev_img = g
            imwrite(out_p, g, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            done += 1
            if done % 15 == 0 or done == len(indices):
                print(f"  [{time.time()-t0:5.0f}s gpu{gpu_id}] dir={step:+d} {done}/{len(indices)} (fail={n_fail})", flush=True)


def cmd_dhr_e2e(a):
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis_env:
        gpu_ids = [x.strip() for x in vis_env.split(",") if x.strip()]
    else:
        import torch
        gpu_ids = [str(i) for i in range(max(1, torch.cuda.device_count()))]

    bench = Path(a.bench)
    secs, ref = _read_bench_meta(bench)
    raw_dir = bench / "raw_2048"
    out_dir = bench / "dhr_e2e_2048"
    if getattr(a, "force", False) and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_idx = secs.index(ref)
    print(f"=== [DeeperHistReg E2E Chain] {bench} ({len(secs)} 片, ref={ref}, gpus={gpu_ids}, preset={a.preset}) ===", flush=True)
    t0 = time.time()

    ref_img = imread(raw_dir / f"sec_{ref:04d}.png", cv2.IMREAD_GRAYSCALE)
    ref_out = out_dir / f"sec_{ref:04d}.png"
    imwrite(ref_out, ref_img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])

    fwd_idx = list(range(ref_idx + 1, len(secs)))
    bwd_idx = list(range(ref_idx - 1, -1, -1))
    ctx = mp.get_context("spawn")
    if len(gpu_ids) >= 2:
        p1 = ctx.Process(target=_dhr_chain_proc, args=(gpu_ids[0], secs, fwd_idx, +1, str(raw_dir), str(out_dir), a.preset, str(ref_out), t0))
        p2 = ctx.Process(target=_dhr_chain_proc, args=(gpu_ids[1], secs, bwd_idx, -1, str(raw_dir), str(out_dir), a.preset, str(ref_out), t0))
        p1.start(); p2.start()
        p1.join(); p2.join()
    else:
        p1 = ctx.Process(target=_dhr_chain_proc, args=(gpu_ids[0], secs, fwd_idx, +1, str(raw_dir), str(out_dir), a.preset, str(ref_out), t0))
        p1.start(); p1.join()
        p2 = ctx.Process(target=_dhr_chain_proc, args=(gpu_ids[0], secs, bwd_idx, -1, str(raw_dir), str(out_dir), a.preset, str(ref_out), t0))
        p2.start(); p2.join()

    elapsed = time.time() - t0
    (out_dir / "run_meta.json").write_text(json.dumps({
        "method": f"DeeperHistReg_E2E_{a.preset}", "n_secs": len(secs), "total_sec": round(elapsed, 1),
    }, indent=2))
    print(f"DeeperHistReg E2E 完成 ({elapsed:.1f}s) → {out_dir}", flush=True)


# ==============================================================================
# 4. itk-elastix 端到端链式全栈 (elastix_e2e)
# ==============================================================================
def _elastix_pair(fixed_u8: np.ndarray, moving_u8: np.ndarray, with_affine: bool = True, grid_sp: int = 48):
    import itk
    pobj = itk.ParameterObject.New()
    if with_affine:
        p_rig = pobj.GetDefaultParameterMap("rigid")
        p_rig["MaximumNumberOfIterations"] = ["250"]
        p_rig["NumberOfSpatialSamples"] = ["4096"]
        p_rig["DefaultPixelValue"] = ["240"]
        pobj.AddParameterMap(p_rig)
        p_aff = pobj.GetDefaultParameterMap("affine")
        p_aff["MaximumNumberOfIterations"] = ["250"]
        p_aff["NumberOfSpatialSamples"] = ["4096"]
        p_aff["DefaultPixelValue"] = ["240"]
        pobj.AddParameterMap(p_aff)
    p_bs = pobj.GetDefaultParameterMap("bspline")
    p_bs["MaximumNumberOfIterations"] = ["250"]
    p_bs["NumberOfSpatialSamples"] = ["4096"]
    p_bs["FinalGridSpacingInPhysicalUnits"] = [str(grid_sp)]
    p_bs["DefaultPixelValue"] = ["240"]
    pobj.AddParameterMap(p_bs)

    f_itk = itk.image_from_array(fixed_u8.astype(np.float32))
    m_itk = itk.image_from_array(moving_u8.astype(np.float32))
    res_img, _ = itk.elastix_registration_method(
        f_itk, m_itk, parameter_object=pobj, log_to_console=False
    )
    arr = np.clip(itk.array_from_image(res_img), 0, 255).astype(np.uint8)
    return _clean_ext_black(arr)


def _elastix_chain_proc(secs, indices, step, raw_dir_str, out_dir_str, ref_out_str, t0):
    """独立子进程跑单向 itk-elastix 链式配准 (ITK Python wrapper 非线程安全, 必须独立进程)."""
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "4"
    raw_dir, out_dir = Path(raw_dir_str), Path(out_dir_str)
    prev = imread(ref_out_str, cv2.IMREAD_GRAYSCALE)
    done = 0
    for idx in indices:
        s = secs[idx]
        out_p = out_dir / f"sec_{s:04d}.png"
        if out_p.exists() and out_p.stat().st_size > 10000:
            prev = imread(out_p, cv2.IMREAD_GRAYSCALE)
            done += 1
            continue
        src = imread(raw_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
        try:
            g = _elastix_pair(prev, src, with_affine=True, grid_sp=64)
        except Exception as e:
            print(f"  [WARN] elastix sec {s} 失败: {str(e)[:100]}", flush=True)
            g = src
        prev = g
        imwrite(out_p, g, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        done += 1
        if done % 15 == 0 or done == len(indices):
            print(f"  [{time.time()-t0:5.0f}s] dir={step:+d} {done}/{len(indices)}", flush=True)


def cmd_elastix_e2e(a):
    bench = Path(a.bench)
    secs, ref = _read_bench_meta(bench)
    raw_dir = bench / "raw_2048"
    out_dir = bench / "elastix_e2e_2048"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_idx = secs.index(ref)
    ref_img = imread(raw_dir / f"sec_{ref:04d}.png", cv2.IMREAD_GRAYSCALE)
    ref_out = out_dir / f"sec_{ref:04d}.png"
    imwrite(ref_out, ref_img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print(f"=== [itk-elastix E2E Chain] {bench} ({len(secs)} 片, ref={ref}) ===", flush=True)
    t0 = time.time()

    ctx = mp.get_context("spawn")
    fwd_idx = list(range(ref_idx + 1, len(secs)))
    bwd_idx = list(range(ref_idx - 1, -1, -1))
    p1 = ctx.Process(target=_elastix_chain_proc, args=(secs, fwd_idx, +1, str(raw_dir), str(out_dir), str(ref_out), t0))
    p2 = ctx.Process(target=_elastix_chain_proc, args=(secs, bwd_idx, -1, str(raw_dir), str(out_dir), str(ref_out), t0))
    p1.start(); p2.start(); p1.join(); p2.join()
    elapsed = time.time() - t0
    (out_dir / "run_meta.json").write_text(json.dumps({"method": "itk_elastix_E2E", "n_secs": len(secs), "total_sec": round(elapsed, 1)}, indent=2))
    print(f"itk-elastix E2E 完成 ({elapsed:.1f}s) → {out_dir}", flush=True)


# ==============================================================================
# 5. Table 1B 弹性核心同位姿起点公平单挑: ANTs SyNCC / itk-elastix BSpline / DeeperHistReg NR
# ==============================================================================
def _ants_gw_worker(task):
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
    import ants
    k, s, T_u8, A_u8, out_p_str, syn_iters = task
    t0 = time.time()
    fi = ants.from_numpy(T_u8.astype(np.float32))
    mi = ants.from_numpy(A_u8.astype(np.float32))
    reg = ants.registration(
        fixed=fi, moving=mi, type_of_transform="SyNOnly",
        syn_metric="CC", syn_sampling=4,
        reg_iterations=syn_iters, verbose=False,
    )
    w = np.clip(reg["warpedmovout"].numpy(), 0, 255).astype(np.uint8)
    w = _clean_ext_black(w)
    # 计算 Jacobian 折叠率 (ANTs 原生 create_jacobian_determinant_image)
    fold = 0.0
    try:
        jimg = ants.create_jacobian_determinant_image(fi, reg["fwdtransforms"][0], do_log=False)
        jarr = jimg.numpy()
        tis = A_u8 < 228
        if tis.sum() > 500:
            fold = float((jarr[tis] <= 0).mean())
    except Exception:
        pass
    # 清理 ANTs 临时文件
    for tf in reg.get("fwdtransforms", []) + reg.get("invtransforms", []):
        try:
            if os.path.exists(tf):
                os.remove(tf)
        except Exception:
            pass
    imwrite(Path(out_p_str), w, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return k, s, fold, time.time() - t0


def _elastix_gw_worker(task):
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
    k, s, T_u8, A_u8, out_p_str, grid_sp = task
    t0 = time.time()
    try:
        w = _elastix_pair(T_u8, A_u8, with_affine=False, grid_sp=grid_sp)
    except Exception:
        w = A_u8
    imwrite(Path(out_p_str), w, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return k, s, 0.0, time.time() - t0


def _run_cpu_gw(bench: Path, method: str, passes: int, workers: int, extra_param, force: bool = False):
    secs, ref = _read_bench_meta(bench)
    pose_dir = bench / "pose_2048"
    mask_dir = bench / "pose_2048_mask"
    out_dir = bench / f"{method}_2048"
    if force and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vol = np.stack([imread(pose_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    vmask = np.stack([imread(mask_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    print(f"=== [{method} Groupwise from pose_2048] {bench} ({len(secs)} 片, passes={passes}, workers={workers}) ===", flush=True)
    t0 = time.time()
    worker_fn = _ants_gw_worker if method == "ants_gw" else _elastix_gw_worker
    max_fold = 0.0

    for it in range(1, passes + 1):
        t_p = time.time()
        p_dir = out_dir / f"pass_{it}"
        p_dir.mkdir(exist_ok=True)
        tasks = []
        for k, s in enumerate(secs):
            fp = p_dir / f"sec_{s:04d}.png"
            if fp.exists() and fp.stat().st_size > 10000:
                continue
            T, _ = _build_template_2048(vol, vmask, k, neigh_r=2)
            tasks.append((k, s, T, vol[k], str(fp), extra_param))
        print(f"  [pass {it}] 待跑 {len(tasks)}/{len(secs)} 片...", flush=True)
        folds = []
        if tasks:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for done_i, (k, s, ff, dt) in enumerate(ex.map(worker_fn, tasks), 1):
                    folds.append(ff)
                    if done_i % 20 == 0 or done_i == len(tasks):
                        print(f"    [{time.time()-t_p:5.0f}s] {done_i}/{len(tasks)} sec={s} fold={ff:.5f} ({dt:.1f}s)", flush=True)
        if folds:
            max_fold = max(max_fold, max(folds))
        # 更新 vol 供下一轮使用
        vol = np.stack([imread(p_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
        print(f"  [pass {it}] 完成 ({time.time()-t_p:.0f}s), max_fold={max(folds) if folds else 0:.6f}", flush=True)

    # 最终 pass 链接/复制到 out_dir 根目录供 eval_sota_unified.py 直接读取
    last_dir = out_dir / f"pass_{passes}"
    for s in secs:
        shutil.copy2(last_dir / f"sec_{s:04d}.png", out_dir / f"sec_{s:04d}.png")
    elapsed = time.time() - t0
    (out_dir / "run_meta.json").write_text(json.dumps({
        "method": method, "n_secs": len(secs), "passes": passes,
        "max_fold": max_fold, "total_sec": round(elapsed, 1),
    }, indent=2))
    print(f"{method} 完成 ({elapsed:.1f}s) → {out_dir}", flush=True)


def cmd_ants_gw(a):
    iters = tuple(int(x) for x in a.syn_iters.split(","))
    _run_cpu_gw(Path(a.bench), "ants_gw", a.passes, a.workers, iters, force=getattr(a, "force", False))


def cmd_elastix_gw(a):
    _run_cpu_gw(Path(a.bench), "elastix_gw", a.passes, a.workers, a.grid_sp, force=getattr(a, "force", False))


def _dhr_gw_proc(gpu_id, vol_npy_str, mask_npy_str, items, preset, t_p):
    """独立子进程绑定单张 GPU (CUDA_VISIBLE_DEVICES=gpu_id) 跑分配给它的切片列表."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    vol = np.load(vol_npy_str, mmap_mode="r")
    vmask = np.load(mask_npy_str, mmap_mode="r")
    done = 0
    with tempfile.TemporaryDirectory(prefix=f"dhr_gw_g{gpu_id}_") as td:
        tdp = Path(td)
        for k, s, fp_str in items:
            T, _ = _build_template_2048(vol, vmask, k, neigh_r=2)
            wsub = tdp / f"s_{s}_{done}"
            wsub.mkdir(parents=True, exist_ok=True)
            # 唯一路径 + 唯一 case_name, 双重杜绝 pyvips 缓存复用
            src_tif = wsub / f"src_{s}.tif"
            tgt_tif = wsub / f"tgt_{s}.tif"
            tifffile.imwrite(str(src_tif), np.stack([np.asarray(vol[k])] * 3, -1), photometric="rgb")
            tifffile.imwrite(str(tgt_tif), np.stack([T] * 3, -1), photometric="rgb")
            ff = 0.0
            try:
                g, ff = _dhr_run_pair(src_tif, tgt_tif, wsub, preset, dev, case_name=f"gw_{s}_{done}")
                if g.shape != (2048, 2048):
                    g = cv2.resize(g, (2048, 2048), interpolation=cv2.INTER_AREA)
                g = _clean_ext_black(g)
            except Exception as e:
                print(f"    [gpu{gpu_id} WARN] sec {s} 失败: {str(e)[:100]}", flush=True)
                g = np.asarray(vol[k])
            finally:
                shutil.rmtree(wsub, ignore_errors=True)
            imwrite(Path(fp_str), g, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            done += 1
            if done % 20 == 0 or done == len(items):
                print(f"    [{time.time()-t_p:5.0f}s gpu{gpu_id}] {done}/{len(items)} sec={s} fold={ff:.5f}", flush=True)


def cmd_dhr_gw(a):
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis_env:
        gpu_ids = [x.strip() for x in vis_env.split(",") if x.strip()]
    else:
        import torch
        gpu_ids = [str(i) for i in range(max(1, torch.cuda.device_count()))]

    bench = Path(a.bench)
    secs, ref = _read_bench_meta(bench)
    pose_dir = bench / "pose_2048"
    mask_dir = bench / "pose_2048_mask"
    out_dir = bench / "dhr_gw_2048"
    if getattr(a, "force", False) and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vol = np.stack([imread(pose_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    vmask = np.stack([imread(mask_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    print(f"=== [DeeperHistReg Non-Rigid Groupwise] {bench} ({len(secs)} 片, passes={a.passes}, gpus={gpu_ids}, preset={a.preset}) ===", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    vol_npy = out_dir / "_tmp_vol.npy"
    mask_npy = out_dir / "_tmp_mask.npy"
    np.save(str(mask_npy), vmask)

    for it in range(1, a.passes + 1):
        t_p = time.time()
        np.save(str(vol_npy), vol)
        p_dir = out_dir / f"pass_{it}"
        p_dir.mkdir(exist_ok=True)
        todo = []
        for k, s in enumerate(secs):
            fp = p_dir / f"sec_{s:04d}.png"
            if fp.exists() and fp.stat().st_size > 10000:
                continue
            todo.append((k, s, str(fp)))
        print(f"  [pass {it}] 待跑 {len(todo)}/{len(secs)} 片 ({len(gpu_ids)} GPU 独立进程)...", flush=True)
        if todo:
            ng = len(gpu_ids)
            chunks = [todo[i::ng] for i in range(ng)]
            procs = [ctx.Process(target=_dhr_gw_proc, args=(gpu_ids[i], str(vol_npy), str(mask_npy), chunks[i], a.preset, t_p))
                     for i in range(ng) if chunks[i]]
            for p in procs: p.start()
            for p in procs: p.join()
        vol = np.stack([imread(p_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
        print(f"  [pass {it}] 完成 ({time.time()-t_p:.0f}s)", flush=True)

    for f_ in (vol_npy, mask_npy):
        if f_.exists():
            f_.unlink()
    last_dir = out_dir / f"pass_{a.passes}"
    for s in secs:
        shutil.copy2(last_dir / f"sec_{s:04d}.png", out_dir / f"sec_{s:04d}.png")
    elapsed = time.time() - t0
    (out_dir / "run_meta.json").write_text(json.dumps({
        "method": f"DeeperHistReg_GW_{a.preset}", "n_secs": len(secs),
        "passes": a.passes, "total_sec": round(elapsed, 1),
    }, indent=2))
    print(f"DeeperHistReg GW 完成 ({elapsed:.1f}s) → {out_dir}", flush=True)


# ==============================================================================
# 7. CODA (Kiemen et al., Nat. Methods 2022) 配准核心的 Python 复现 (vreg/coda_reg.py), 端到端顺序链
# ==============================================================================
def _unify_canvas_bg(img, canvas_val=240, bg_val=255):
    """raw_2048 画布外围的 remap 填充值 (240) 统一成切片背景 (255): CODA 的组织检测按 |I-背景|>10, 否则外围会被当成组织."""
    m = (img == canvas_val).astype(np.uint8)
    if m.sum() == 0:
        return img
    H, W = img.shape
    pad = np.pad(m, 1, mode="constant", constant_values=1)
    cv2.floodFill(pad, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 2)
    img = img.copy()
    img[pad[1:-1, 1:-1] == 2] = bg_val
    return img


def cmd_coda(a):
    from vreg import coda_reg as CR
    cv2.setNumThreads(1)
    bench = Path(a.bench)
    secs, ref = _read_bench_meta(bench)
    raw_dir = bench / "raw_2048"
    out_dir = bench / a.out_name
    out_g = bench / (a.out_name + "_globalonly")
    work = bench / "coda_work" / a.out_name
    for d in (out_dir, out_g, work):
        d.mkdir(parents=True, exist_ok=True)
    ref_idx = secs.index(ref)
    grays = [_unify_canvas_bg(imread(raw_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)) for s in secs]
    shape_full = grays[0].shape
    k = 1.0 / a.in_scale                      # 配准帧 -> 全分辨率帧 的倍数
    grays_reg = [CR.resize_scale(g, a.in_scale) for g in grays] if a.in_scale != 1.0 else grays
    TAs = [CR.find_tissue_area(g) for g in grays_reg]
    done = {s for s in secs if s != ref and (work / f"sec_{s:04d}.npz").exists()
            and (out_dir / f"sec_{s:04d}.png").exists() and (out_g / f"sec_{s:04d}.png").exists()}
    print(f"=== [CODA (Kiemen 2022, Python 复现)] {bench} ({len(secs)} 片, ref={ref}); 已完成 {len(done)}/{len(secs) - 1} ===", flush=True)

    def on_done(mv, T, g_m, fill_m):
        Tf = CR.scale_transform(T, k, shape_full) if k != 1.0 else T          # 变换作用到全分辨率原图 (CODA 的 1x -> 高分辨率用法)
        g_full = grays[secs.index(mv)]
        fill_full = int(CR.mode_val(g_full))
        img = CR.render(Tf, g_full, fill_full, a.interp)
        imwrite(out_dir / f"sec_{mv:04d}.png", img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        Tg = CR.CodaTransform(Tf.sec, Tf.flip, Tf.angle, Tf.t, Tf.pad, Tf.shape_raw, None)
        imwrite(out_g / f"sec_{mv:04d}.png", CR.render(Tg, g_full, fill_full, a.interp), ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])

    t0 = time.time()
    for d in (out_dir, out_g):                                    # 参考片不动
        imwrite(d / f"sec_{ref:04d}.png", grays[ref_idx], ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
    transforms = CR.register_stack(grays_reg, TAs, ref_idx, sz=a.sz, bf=a.bf, di=a.di, pad=a.pad, cutoff=a.cutoff,
                                   ct=a.ct, rsc=a.rsc, n_threads=a.threads, log=lambda s: print(s, flush=True),
                                   save_dir=str(work), done=done, on_done=on_done, elastic=not a.no_elastic, sec_ids=secs)
    elapsed = time.time() - t0
    rows = [{"sec": s, "angle": round(T.angle, 3), "t": [round(T.t[0], 2), round(T.t[1], 2)], "flip": T.flip,
             "R": round(T.R, 4), "ref_used": T.ref_used, **T.extra} for s, T in zip(secs, transforms) if T is not None]
    (out_dir / "run_meta.json").write_text(json.dumps({
        "method": "CODA (Kiemen et al. 2022) registration core, Python reimplementation (vreg/coda_reg.py)",
        "params": {"sz": a.sz, "bf": a.bf, "di": a.di, "pad": a.pad, "cutoff": a.cutoff, "ct": a.ct, "rsc": a.rsc,
                   "interp": a.interp, "elastic": not a.no_elastic, "in_scale": a.in_scale},
        "n_secs": len(secs), "ref": ref, "total_sec": round(elapsed, 1), "sections": rows}, indent=2))
    print(f"CODA 完成 ({elapsed:.1f}s) → {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--blank-frag", action="store_true")
    p.add_argument("--lm-dirs", default="", help="landmark 圆盘图目录 (相对 --data, 逗号分隔, 如 lm_1,lm_2): 同样摆位渲染到 raw_2048_lm_<obs>/")
    p.add_argument("--workers", type=int, default=16)

    p = sub.add_parser("valis")
    p.add_argument("--bench", required=True)
    p.add_argument("--rigid-dim", type=int, default=1024)
    p.add_argument("--nr-dim", type=int, default=2048)
    p.add_argument("--no-rematch-rot", action="store_true")
    p.add_argument("--rescue-rigid", action="store_true",
                   help="刚性阶段后体检: 尺度出界或与参考帧几乎不重叠的片居中重置并重算画布 (画布爆炸时非刚性阶段跑不完)")
    p.add_argument("--lm-dirs", default="", help="landmark 圆盘图目录后缀 (逗号分隔, 如 lm_1,lm_2 → 读 raw_2048_lm_1 写 valis_2048_lm_1)")
    p.add_argument("--lm-only", action="store_true", help="不重跑配准: 从 valis_work/post_nonrigid.pickle 恢复, 只重做 --lm-dirs 的 landmark 图 warp")

    p = sub.add_parser("valis_report")
    p.add_argument("--pickle", required=True)
    p.add_argument("--out", default=None)

    p = sub.add_parser("dhr_e2e")
    p.add_argument("--bench", required=True)
    p.add_argument("--preset", default="default_initial_nonrigid")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("elastix_e2e")
    p.add_argument("--bench", required=True)

    p = sub.add_parser("ants_gw")
    p.add_argument("--bench", required=True)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--syn-iters", default="60,40,20")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("elastix_gw")
    p.add_argument("--bench", required=True)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--grid-sp", type=int, default=48)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("dhr_gw")
    p.add_argument("--bench", required=True)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--preset", default="default_nonrigid_high_resolution")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("coda", help="CODA (Kiemen 2022) 配准核心 Python 复现, 端到端顺序链 (CPU)")
    p.add_argument("--bench", required=True)
    p.add_argument("--out-name", default="coda_2048")
    p.add_argument("--sz", type=int, default=251, help="弹性图块尺寸 (CODA regE.szE)")
    p.add_argument("--bf", type=int, default=200, help="弹性图块缓冲 (regE.bfE)")
    p.add_argument("--di", type=int, default=100, help="弹性图块间隔 (regE.diE)")
    p.add_argument("--pad", type=int, default=250, help="全图 padding (padall)")
    p.add_argument("--cutoff", type=float, default=0.15, help="图块组织占比阈值")
    p.add_argument("--ct", type=float, default=0.945, help="A/B/C 参考回退阈值")
    p.add_argument("--rsc", type=int, default=6, help="全局阶段降采样倍数")
    p.add_argument("--interp", default="nearest", choices=["nearest", "linear"], help="nearest = CODA 原样两次 nearest 重采样")
    p.add_argument("--no-elastic", action="store_true", help="只做全局配准")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--in-scale", type=float, default=1.0,
                   help="配准前把输入缩小到此比例 (0.5 = CODA 设计的 ~10 µm/px 1x 尺度), 变换再作用到 2048 原图")

    a = ap.parse_args()
    {
        "prep": cmd_prep,
        "valis": cmd_valis,
        "valis_report": cmd_valis_report,
        "dhr_e2e": cmd_dhr_e2e,
        "elastix_e2e": cmd_elastix_e2e,
        "ants_gw": cmd_ants_gw,
        "elastix_gw": cmd_elastix_gw,
        "dhr_gw": cmd_dhr_gw,
        "coda": cmd_coda,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
