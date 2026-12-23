# -*- coding: utf-8 -*-
"""测量 itk-elastix BSpline (grid_sp=48, 2-pass groupwise, 与 Table 1B 完全一致) 的真实 Jacobian 行列式与折叠率.
输出 JSON 写入 sota_bench/elastix_jacobian_eval.json 供论文 Table 1B 报告.
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg.imio import imread
import run_sota_bench as SB


def _eval_one_slice(task):
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
    import itk

    s, T_u8, A_u8, grid_sp = task
    pobj = itk.ParameterObject.New()
    p_bs = pobj.GetDefaultParameterMap("bspline")
    p_bs["MaximumNumberOfIterations"] = ["250"]
    p_bs["NumberOfSpatialSamples"] = ["4096"]
    p_bs["FinalGridSpacingInPhysicalUnits"] = [str(grid_sp)]
    p_bs["DefaultPixelValue"] = ["240"]
    pobj.AddParameterMap(p_bs)

    f_itk = itk.image_from_array(T_u8.astype(np.float32))
    m_itk = itk.image_from_array(A_u8.astype(np.float32))
    _, res_tp = itk.elastix_registration_method(
        f_itk, m_itk, parameter_object=pobj, log_to_console=False
    )

    tfx = itk.TransformixFilter.New(m_itk)
    tfx.SetTransformParameterObject(res_tp)
    tfx.SetComputeSpatialJacobian(True)
    tfx.SetLogToConsole(False)
    tfx.Update()
    # Spatial Jacobian determinant image is written or accessible via OutputDirectory;
    # More reliably, compute deformation field directly in memory!
    tfx2 = itk.TransformixFilter.New(m_itk)
    tfx2.SetTransformParameterObject(res_tp)
    tfx2.SetComputeDeformationField(True)
    tfx2.SetLogToConsole(False)
    tfx2.Update()
    df = itk.array_from_image(tfx2.GetOutputDeformationField())
    # df shape: (H, W, 2) where df[...,0]=dx, df[...,1]=dy (in pixels)
    dx = df[..., 0].astype(np.float32)
    dy = df[..., 1].astype(np.float32)
    dux_dx = cv2.Sobel(dx, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    dux_dy = cv2.Sobel(dx, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    duy_dx = cv2.Sobel(dy, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    duy_dy = cv2.Sobel(dy, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    det = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx

    tis = (T_u8 < 228) & (T_u8 > 10)
    # 去掉边缘 8px 避免 Sobel 边界效应
    tis[:8, :] = False; tis[-8:, :] = False; tis[:, :8] = False; tis[:, -8:] = False
    vals = det[tis] if tis.sum() > 500 else det[8:-8, 8:-8].ravel()
    fold_frac = float((vals <= 0.0).mean())
    jac_min = float(vals.min())
    jac_p01 = float(np.percentile(vals, 1.0))
    u_mag = np.hypot(dx, dy)[tis] if tis.sum() > 500 else np.hypot(dx, dy).ravel()
    return {
        "sec": int(s),
        "fold_frac": fold_frac,
        "jac_min": jac_min,
        "jac_p01": jac_p01,
        "u_med": float(np.median(u_mag)),
        "u_p99": float(np.percentile(u_mag, 99.0)),
    }


def eval_dataset(bench: Path, grid_sp: int, n_sample: int, workers: int):
    secs, _ = SB._read_bench_meta(bench)
    pose_dir = bench / "pose_2048"
    mask_dir = bench / "pose_2048_mask"
    vol = np.stack([imread(pose_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    vmask = np.stack([imread(mask_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)

    # 均匀抽样 (避开首尾 2 片)
    idxs = np.linspace(2, len(secs) - 3, min(n_sample, len(secs) - 4)).round().astype(int)
    idxs = sorted(set(int(i) for i in idxs))
    tasks = []
    for k in idxs:
        T, _ = SB._build_template_2048(vol, vmask, k, neigh_r=2)
        tasks.append((secs[k], T, vol[k], grid_sp))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_eval_one_slice, tasks))
    folds = [r["fold_frac"] for r in rows]
    jmins = [r["jac_min"] for r in rows]
    jp01s = [r["jac_p01"] for r in rows]
    umeds = [r["u_med"] for r in rows]
    up99s = [r["u_p99"] for r in rows]
    summary = {
        "n_eval": len(rows),
        "grid_sp": grid_sp,
        "n_folded_slices": int(sum(1 for f in folds if f > 0.0)),
        "fold_frac_max": float(max(folds)),
        "fold_frac_mean": float(np.mean(folds)),
        "jac_min_worst": float(min(jmins)),
        "jac_min_med": float(np.median(jmins)),
        "jac_p01_med": float(np.median(jp01s)),
        "u_med": float(np.median(umeds)),
        "u_p99_med": float(np.median(up99s)),
        "elapsed_sec": round(time.time() - t0, 1),
        "per_slice": rows,
    }
    print(f"[{bench.name:10s}] n={len(rows)} folded={summary['n_folded_slices']}/{len(rows)} | "
          f"fold_max={summary['fold_frac_max']:.5f} fold_mean={summary['fold_frac_mean']:.5f} | "
          f"jac_min_worst={summary['jac_min_worst']:+.4f} jac_min_med={summary['jac_min_med']:+.4f} "
          f"jac_p01={summary['jac_p01_med']:+.4f} | u_med={summary['u_med']:.2f} u_p99={summary['u_p99_med']:.1f}px ({summary['elapsed_sec']}s)",
          flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/export/home/kongyan/vesselreg/sota_bench")
    ap.add_argument("--grid-sp", type=int, default=48)
    ap.add_argument("--n-sample", type=int, default=40)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="/export/home/kongyan/vesselreg/sota_bench/elastix_jacobian_eval.json")
    a = ap.parse_args()

    res = {}
    for ds in ("pancreas", "brainA", "brainB"):
        res[ds] = eval_dataset(Path(a.root) / ds, a.grid_sp, a.n_sample, a.workers)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"Saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
