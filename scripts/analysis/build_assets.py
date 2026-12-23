# -*- coding: utf-8 -*-
"""论文素材构建 (在 A800 集群 ~/vesselreg 下用 venv python 运行, 纯 CPU):

  1. 矢状正交重切面板: 每个数据集固定 3 条 in-plane 行, 对全部方法取同一位置的 x-z 重切 → analysis/assets/sag_*.png
  2. 原始切片缩略图 (连续 3 片, 展示随机摆放 / 撕裂)           → analysis/assets/raw_*.png
  3. 指标: 归一化锐度 (对比度归一化 Laplacian 能量)、长程 skip NCC (k=20/50)、相邻片旋转角分布 → analysis/assets/metrics.json

用法: python -I scripts/analysis/build_assets.py [--workers 24]
"""
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

ROOT = Path("/export/home/kongyan/vesselreg")
sys.path.insert(0, str(ROOT))
from vreg import hires as HR            # noqa: E402
from vreg.imio import imread, imwrite   # noqa: E402
import run_stack as RS                  # noqa: E402

OUT = ROOT / "paper" / "assets"

DATASETS = {
    "pancreas": dict(bench="sota_bench/pancreas", rel="pancreas"),
    "brainA": dict(bench="sota_bench/brainA", rel="brainA"),
    "brainB": dict(bench="sota_bench/brainB", rel="brainB/sections_v5"),
}

# 图中展示的方法 (顺序即图中行序)
SAG_METHODS = [
    ("raw", "{bench}/raw_2048"),
    ("elastix_e2e", "{bench}/elastix_e2e_2048"),
    ("valis", "{bench}/valis_2048"),
    ("dhr_e2e", "{bench}/dhr_e2e_2048"),
    ("pose", "{bench}/pose_2048"),
    ("ours", "{rel}/export_hr_vsal_2048"),
]

# 指标统计覆盖的全部方法
ALL_METHODS = SAG_METHODS + [
    ("stack_gw", "{rel}/export_2048"),
    ("stack_hr", "{rel}/export_hr_2048"),
    ("elastix_gw", "{bench}/elastix_gw_2048"),
    ("ants_gw", "{bench}/ants_gw_2048"),
    ("dhr_gw", "{bench}/dhr_gw_2048"),
    ("ours_b1a", "{bench}/ours_b1a_2048"),
]

RAW_THUMBS = {"pancreas": [46, 47, 48], "brainA": [196, 197, 198], "brainB": [185, 186, 187]}


def tissue(g):
    return (g < 225) & (g > 10)


def load_stack(d, secs, workers):
    def _one(s):
        return imread(Path(d) / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_one, secs))
    if any(r is None for r in res):
        return None
    return np.stack(res, axis=0)


def list_secs(d):
    return sorted(int(p.stem.split("_")[1]) for p in Path(d).glob("sec_[0-9][0-9][0-9][0-9].png"))


def build_sagittal(ds, cfg, workers):
    """每个数据集取 K 个固定 x 列 (K 随层数自适应, 使拼图接近方形), 对全部方法用同一组列做 y-z 正交重切.
    每条带: 行 = y (裁到组织 y 范围), 列 = z (层序); K 条带横向拼接 → sag_<ds>_<method>.png"""
    ours_dir = ROOT / cfg["rel"] / "export_hr_vsal_2048"
    secs = list_secs(ours_dir)
    n = len(secs)
    ours = load_stack(ours_dir, secs, workers)
    tm = tissue(ours)
    col_frac = tm.mean(axis=(0, 1))
    xs = np.where(col_frac > 0.25)[0]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    row_frac = tm[:, :, x0:x1].mean(axis=(0, 2))
    ys = np.where(row_frac > 0.5)[0]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    K = int(min(16, max(4, round(1500.0 / n))))
    cols = [int(round(x0 + (i + 0.5) * (x1 - x0) / K)) for i in range(K)]
    info = {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "cols": cols, "K": K, "n": n, "gap": 6}
    print(f"[{ds}] tissue x=[{x0},{x1}) y=[{y0},{y1}) K={K} n={n}", flush=True)

    for name, sub in SAG_METHODS:
        d = ROOT / sub.format(bench=cfg["bench"], rel=cfg["rel"])
        out_p = OUT / f"sag_{ds}_{name}.png"
        if out_p.exists():
            continue
        if name == "ours":
            vol = ours
        else:
            vol = load_stack(d, secs, workers)
            if vol is None:
                print(f"  [{ds}/{name}] missing slices, skip", flush=True)
                continue
        strips = []
        for c in cols:
            s = vol[:, y0:y1, c].T.astype(np.uint8)      # (y, z): 行 = y, 列 = z
            strips.append(cv2.copyMakeBorder(s, 0, 0, 0, info["gap"], cv2.BORDER_CONSTANT, value=255))
        imwrite(out_p, np.concatenate(strips, axis=1), ".png")
        print(f"  saved {out_p.name}", flush=True)
    return info


def build_raw_thumbs(workers):
    for ds, lst in RAW_THUMBS.items():
        d = ROOT / DATASETS[ds]["bench"] / "raw_2048"
        for s in lst:
            out_p = OUT / f"raw_{ds}_{s:04d}.png"
            if out_p.exists():
                continue
            g = imread(d / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
            imwrite(out_p, g, ".png")
    print("raw thumbs done", flush=True)


def sharpness(ds, cfg, name, sub, secs, ref_val, workers):
    """对比度归一化锐度: std(Laplacian) / std(intensity), 仅组织内; 返回相对参考的百分比."""
    d = ROOT / sub.format(bench=cfg["bench"], rel=cfg["rel"])
    samp = secs[3::max(1, len(secs) // 40)][:48]
    vals = []
    for s in samp:
        g = imread(d / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        m = tissue(g)
        if m.sum() < 5000:
            continue
        f = g.astype(np.float32)
        lap = cv2.Laplacian(f, cv2.CV_32F)
        sd = float(f[m].std())
        if sd < 1e-3:
            continue
        vals.append(float(lap[m].std()) / sd)
    return float(np.median(vals)) if vals else float("nan")


def skip_ncc(ds, cfg, name, sub, secs, workers, skips=(20, 50)):
    d = ROOT / sub.format(bench=cfg["bench"], rel=cfg["rel"])
    step = max(1, len(secs) // 190)
    ss = secs[::step]
    vol = load_stack(d, ss, workers)
    if vol is None:
        return {}
    vol = np.stack([cv2.resize(v, (1024, 1024), interpolation=cv2.INTER_AREA) for v in vol], axis=0)
    res = {}
    for k in skips:
        vals = []
        for i in range(len(ss) - k):
            a, b = vol[i], vol[i + k]
            m = tissue(a) & tissue(b)
            if m.sum() < 4000:
                continue
            v = HR.ncc_masked(a, b, m, 2.0)
            if np.isfinite(v):
                vals.append(v)
        res[f"k{k}"] = [round(float(np.median(vals)), 4), len(vals)] if vals else [float("nan"), 0]
    return res


def adj_rotation(ds, cfg):
    poses = RS.load_poses(ROOT / cfg["rel"] / "pairs_g_lr" / "poses.npz")
    secs = sorted(poses.keys())
    th = np.array([np.degrees(np.arctan2(poses[s][1, 0], poses[s][0, 0])) for s in secs])
    d = np.diff(th)
    d = (d + 180.0) % 360.0 - 180.0
    ad = np.abs(d)
    sc = np.array([np.hypot(poses[s][0, 0], poses[s][1, 0]) for s in secs])
    return {"sec": [int(s) for s in secs], "abs_deg": [round(float(x), 3) for x in ad],
            "median": round(float(np.median(ad)), 2), "p25": round(float(np.percentile(ad, 25)), 2),
            "p75": round(float(np.percentile(ad, 75)), 2), "frac_gt45": round(float((ad > 45).mean()), 3),
            "scale_min": round(float(sc.min()), 3), "scale_max": round(float(sc.max()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {"sagittal": {}, "sharpness": {}, "skip_ncc": {}, "adj_rot": {}}
    for ds, cfg in DATASETS.items():
        ours_dir = ROOT / cfg["rel"] / "export_hr_vsal_2048"
        secs = list_secs(ours_dir)
        metrics["sagittal"][ds] = build_sagittal(ds, cfg, a.workers)
        metrics["adj_rot"][ds] = adj_rotation(ds, cfg)
        ar = metrics["adj_rot"][ds]
        print(f"[{ds}] adjacent |drot| median={ar['median']} p25={ar['p25']} p75={ar['p75']} >45deg={ar['frac_gt45']}", flush=True)
        ref_pose = None
        for name, sub in ALL_METHODS:
            if name == "pose":
                continue
            p = ROOT / sub.format(bench=cfg["bench"], rel=cfg["rel"])
            if not p.exists():
                continue
            ref_dir = "raw" if name in ("elastix_e2e", "valis", "dhr_e2e") else "pose"
            if ref_pose is None:
                ref_pose = {"raw": sharpness(ds, cfg, "raw", "{bench}/raw_2048", secs, None, a.workers),
                            "pose": sharpness(ds, cfg, "pose", "{bench}/pose_2048", secs, None, a.workers)}
            v = sharpness(ds, cfg, name, sub, secs, None, a.workers)
            metrics["sharpness"].setdefault(ds, {})[name] = {
                "sharp": round(v, 5), "pct_of_" + ref_dir: round(100.0 * v / ref_pose[ref_dir], 1)}
            metrics["skip_ncc"].setdefault(ds, {})[name] = skip_ncc(ds, cfg, name, sub, secs, a.workers)
            print(f"  [{ds}/{name}] sharp={v:.5f} ({metrics['sharpness'][ds][name]['pct_of_' + ref_dir]}%) "
                  f"skip={metrics['skip_ncc'][ds][name]}", flush=True)
        metrics["sharpness"][ds]["pose"] = {"sharp": round(ref_pose["pose"], 5), "pct_of_pose": 100.0}
        metrics["sharpness"][ds]["raw"] = {"sharp": round(ref_pose["raw"], 5), "pct_of_raw": 100.0}
    build_raw_thumbs(a.workers)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print("done →", OUT / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
