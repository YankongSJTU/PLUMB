# -*- coding: utf-8 -*-
"""所有方法 (Ours + VALIS + DeeperHistReg + ANTs SyN + Elastix + Raw/Pose) 的绝对统一同口径评测脚本.

输入: 任意方法导出的 2048×2048 (若非 2048 自动抗混叠缩至 2048) 对齐切片序列目录 <dir>/sec_XXXX.png
     (支持灰度或 RGB, 自动统一转灰度; 严格在指定 --secs 切片集合上评测).
输出指标 (全无偏、跨方法绝对统一):
  1) 细/中尺度图像对齐:
     - adj_b10_2048  (相邻片组织内 NCC, blur=1.0@2048 ≈ 1.5@3072)
     - skip2_b10_2048 (跨 2 片组织内 NCC, 防相邻过拟合)
     - skip5_b20_2048 (跨 5 片中尺度 NCC, 衡量长程连贯性/抗漂移)
     - ncc1536_b4    (降回 1536 的标准 blur4 NCC 总体 + 最远端深度箱)
  2) 3D 血管连续性 (vreg/vessel_track.py, 纯封闭亮腔检测 + 全局最优 Hungarian 追踪):
     - lumen_dice_adj_med, lumen_dice_skip2_med (无参数 3D 管腔掩码 Dice)
     - n_tracks_ge5 / ge10 / ge20, track_len_max
     - sigma_lat_med_ge10, smooth_res_med_ge10 (2048 px)
  3) 可视化: 输出标准 4 列矢状正交重切图 <out_dir>/<name>_sagittal.png 供并排制图.

用法:
  python scripts/eval_sota_unified.py --name valis --stack-dir sota_bench/pancreas/valis_2048 \
      --ref-export pancreas/export_hr_vsal_2048 --out sota_bench/pancreas/eval_valis.json --workers 24
"""
import sys
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from vreg import hires as HR
from vreg import vessel_track as VT
from vreg import qc as QC
from vreg.imio import imread, imwrite
import run_stack as RS


def load_2048_gray(stack_dir: Path, secs, workers: int = 16):
    def _one(s):
        p = stack_dir / f"sec_{s:04d}.png"
        if not p.exists():
            # 兼容 .tif / .jpg 命名
            for ext in (".tif", ".tiff", ".jpg"):
                alt = stack_dir / f"sec_{s:04d}{ext}"
                if alt.exists():
                    p = alt
                    break
        im = imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None:
            return np.full((2048, 2048), 240, np.uint8), False
        if im.shape != (2048, 2048):
            im = cv2.resize(im, (2048, 2048), interpolation=cv2.INTER_AREA)
        return im, True

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_one, secs))
    vol = np.stack([r[0] for r in res], axis=0)
    ok_mask = [r[1] for r in res]
    return vol, ok_mask


def pair_ncc_2048(vol, ok_flags, step: int, blur: float, workers: int = 16):
    tasks = [(k, k + step) for k in range(len(ok_flags) - step) if ok_flags[k] and ok_flags[k + step]]

    def _one(ij):
        i, j = ij
        a, b = vol[i], vol[j]
        # 兼容黑底 (0) 与白底 (240) 两种背景: 排除近白 (>=225) 与纯黑 (<=10) 的画布填充背景
        m = (a < 225) & (b < 225) & (a > 10) & (b > 10)
        return HR.ncc_masked(a, b, m, blur)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        vals = [v for v in ex.map(_one, tasks) if np.isfinite(v)]
    return float(np.median(vals)) if vals else float("nan"), len(vals)


def eval_stack(name: str, stack_dir: Path, secs, ref_sec: int, workers: int = 16,
               out_sagittal: Path = None):
    t0 = time.time()
    vol, ok_flags = load_2048_gray(stack_dir, secs, workers=workers)
    n_ok = sum(ok_flags)
    # 统一将外部纯黑填充像素 (<=5, 某些工具如 ANTs/VALIS 边界填 0) 规范为白背景 240 以便一致检测血管与矢状显示
    vol_clean = vol.copy()
    for k in range(len(secs)):
        g = vol_clean[k]
        # 只把与图像四边连通的纯黑背景转为 240 (保护组织内部极暗像素)
        blk = (g <= 5).astype(np.uint8)
        if blk.sum() > 5000:
            H, W = g.shape
            pad = np.pad(blk, 1, mode="constant", constant_values=1)
            cv2.floodFill(pad, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 2)
            ext_blk = pad[1:-1, 1:-1] == 2
            g[ext_blk] = 240

    adj_b10, n1 = pair_ncc_2048(vol_clean, ok_flags, step=1, blur=1.0, workers=workers)
    adj_b20, _ = pair_ncc_2048(vol_clean, ok_flags, step=1, blur=2.0, workers=workers)
    skip2_b10, n2 = pair_ncc_2048(vol_clean, ok_flags, step=2, blur=1.0, workers=workers)
    skip5_b20, n5 = pair_ncc_2048(vol_clean, ok_flags, step=5, blur=2.0, workers=workers)

    # 1536 标准 blur4 指标 + 深度分箱
    with ThreadPoolExecutor(max_workers=workers) as ex:
        vol15 = np.stack(list(ex.map(lambda k: cv2.resize(vol_clean[k], (1536, 1536), interpolation=cv2.INTER_AREA),
                                     range(len(secs)))), axis=0)
    reached = {s for s, f in zip(secs, ok_flags) if f}
    st15 = RS.qc_stats(vol15, vol15, secs, reached, ref_sec)

    # 3D 血管检测与追踪 (严格统一参数, 与 run_vessel_eval.py 100% 一致)
    def _det_one(k):
        if not ok_flags[k]:
            return k, [], np.zeros((1024, 1024), np.uint8)
        dets, lm, _ = VT.detect_vessels_gray(vol_clean[k], None, z=k, sec=secs[k],
                                             detect_dark=False, return_mask=True)
        return k, dets, cv2.resize(lm, (1024, 1024), interpolation=cv2.INTER_NEAREST)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        dres = list(ex.map(_det_one, range(len(secs))))
    dres.sort(key=lambda x: x[0])
    dets_z = [r[1] for r in dres]
    masks = [r[2] for r in dres]
    tracks = VT.track_vessels_3d(dets_z, max_gap=2, base_dist_gate=16.0, max_area_ratio=2.8)
    vmet = VT.evaluate_vessel_continuity(dets_z, tracks, lumen_masks=masks)

    if out_sagittal is not None:
        tmask = vol_clean.min(axis=0) < 232
        col_ids = np.where(tmask.mean(axis=0) > 0.3)[0]
        cols = np.linspace(col_ids.min(), col_ids.max(), 4).astype(int) if len(col_ids) else [1024]
        out_sagittal.parent.mkdir(parents=True, exist_ok=True)
        QC.sagittal_reslice(vol_clean, list(cols), out_png=out_sagittal)

    res = {
        "name": name,
        "stack_dir": str(stack_dir),
        "n_secs": len(secs),
        "n_ok": n_ok,
        "adj_b10_2048": round(adj_b10, 4),
        "adj_b20_2048": round(adj_b20, 4),
        "skip2_b10_2048": round(skip2_b10, 4),
        "skip5_b20_2048": round(skip5_b20, 4),
        "ncc1536_b4": round(float(st15["adj_ncc_aligned_med"]), 4) if st15["adj_ncc_aligned_med"] is not None else float("nan"),
        "by_depth_1536": st15["adj_ncc_by_depth"],
        "vessel": vmet,
        "eval_sec": round(time.time() - t0, 1),
    }
    print(f"[{name:20s}] ok={n_ok}/{len(secs)} | b1.0 adj={adj_b10:.4f} k2={skip2_b10:.4f} | "
          f"k5_b2={skip5_b20:.4f} | 1536_b4={res['ncc1536_b4']:.4f} | "
          f"vDice(adj/k2)={vmet['lumen_dice_adj_med']:.4f}/{vmet['lumen_dice_skip2_med']:.4f} | "
          f"tr>=10={vmet['n_tracks_ge10']} maxL={vmet['track_len_max']} "
          f"jit={vmet['sigma_lat_med_ge10']:.2f} sres={vmet['smooth_res_med_ge10']:.2f}px ({res['eval_sec']:.1f}s)",
          flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stack-dir", required=True)
    ap.add_argument("--ref-export", required=True, help="参考导出目录 (仅用来读取统一的切片编号列表)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sagittal", default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    ref_dir = Path(a.ref_export)
    secs = sorted(int(p.stem.split("_")[1]) for p in ref_dir.glob("sec_[0-9][0-9][0-9][0-9].png"))
    ref_sec = secs[len(secs) // 2]
    res = eval_stack(a.name, Path(a.stack_dir), secs, ref_sec, workers=a.workers,
                     out_sagittal=Path(a.sagittal) if a.sagittal else None)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
