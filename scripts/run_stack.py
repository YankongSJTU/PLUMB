# -*- coding: utf-8 -*-
"""
栈合成 + QC: 复合位移场到中间参考片 → 对齐栈 → 矢状重切/融合条带/血管轨迹平滑度.
用法: python scripts/run_stack.py --data <dir> --start S --end E [--ref auto]
输出: <data>/stack/{aligned_vol.npy, raw_vol.npy, qc_*.png, stats.json}
"""
import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from vreg import stackwise as SW
from vreg import qc as QC
from vreg.imio import imread, imwrite


def _load_mask(data_dir, sec, work):
    """工作画布上的组织 mask (与 load_gray 同摆位, 最近邻缩放)."""
    t = imread(Path(data_dir) / f"sec_{sec:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    if t is None:
        return np.zeros((work, work), np.uint8)
    h, w = t.shape
    s = work / max(h, w)
    t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(t)
    c = (ys.mean(), xs.mean()) if len(ys) else (h * s / 2, w * s / 2)
    off = (int(work / 2 - c[1]), int(work / 2 - c[0]))
    out = np.zeros((work, work), np.uint8)
    x0, y0 = off
    x1, y1 = x0 + t.shape[1], y0 + t.shape[0]
    if x1 > 0 and y1 > 0 and x0 < work and y0 < work:
        out[max(0, y0):min(y1, work), max(0, x0):min(x1, work)] = \
            t[max(0, -y0):min(t.shape[0], work - y0), max(0, -x0):min(t.shape[1], work - x0)]
    return out


def load_gray(data_dir, sec, work):
    g = imread(Path(data_dir) / f"sec_{sec:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    h, w = g.shape
    s = work / max(h, w)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t = imread(Path(data_dir) / f"sec_{sec:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) if t is not None else np.zeros_like(g)
    hh, ww = g.shape
    ys, xs = np.nonzero(t)
    c = (ys.mean(), xs.mean()) if len(ys) else (hh / 2, ww / 2)
    off = (int(work / 2 - c[1]), int(work / 2 - c[0]))
    out = np.full((work, work), 240, np.uint8)
    x0, y0 = off
    x1, y1 = x0 + ww, y0 + hh
    if x1 > 0 and y1 > 0 and x0 < work and y0 < work:
        out[max(0, y0):min(y1, work), max(0, x0):min(x1, work)] = \
            g[max(0, -y0):min(hh, work - y0), max(0, -x0):min(ww, work - x0)]
    return out


def _ncc_pair(a_, b_):
    """组织重叠区 (双方都 <225) 内的模糊灰度 NCC; 重叠太小返回 None."""
    m = (a_ < 225) & (b_ < 225)
    if m.sum() < 5000:
        return None
    ga = cv2.GaussianBlur(a_, (0, 0), 4)[m]; gb = cv2.GaussianBlur(b_, (0, 0), 4)[m]
    ga = ga - ga.mean(); gb = gb - gb.mean()
    den = np.sqrt((ga * ga).sum() * (gb * gb).sum())
    return float((ga * gb).sum() / den) if den > 0 else 0.0


DEPTH_BINS = ((0, 20), (20, 50), (50, 100), (100, 150), (150, 250), (250, 10000))


def qc_stats(vol_raw, vol_al, secs, reached, ref):
    """相邻片对齐质量 (直接指标): 组织重叠区内的灰度 NCC, 对齐前 vs 后 (中位数), 并按到参考片的
    深度分箱 —— 顺序复合的漂移 (无论仿射还是弹性) 都表现为离 ref 越远相邻片越对不上.
    raw/aligned 必须在同一组对上计算 (任一失败则整对跳过)."""
    adj_raw, adj_al, adj_depth, pairs_ok = [], [], [], []
    for k in range(len(secs) - 1):
        if secs[k] not in reached or secs[k + 1] not in reached:
            continue
        r = _ncc_pair(vol_raw[k].astype(np.float32), vol_raw[k + 1].astype(np.float32))
        al = _ncc_pair(vol_al[k].astype(np.float32), vol_al[k + 1].astype(np.float32))
        if r is None or al is None:
            continue
        adj_raw.append(r); adj_al.append(al); pairs_ok.append(secs[k])
        adj_depth.append(min(abs(secs[k] - ref), abs(secs[k + 1] - ref)))
    by_depth = []
    for lo_, hi_ in DEPTH_BINS:
        v = [x for x, d in zip(adj_al, adj_depth) if lo_ <= d < hi_]
        if v:
            by_depth.append({"depth": [lo_, hi_], "n": len(v), "ncc_med": float(np.median(v))})
    return {"adj_n_raw": len(adj_raw),
            "adj_ncc_raw_med": float(np.median(adj_raw)) if adj_raw else None,
            "adj_ncc_aligned_med": float(np.median(adj_al)) if adj_al else None,
            "adj_ncc_gain_med": float(np.median(np.array(adj_al) - np.array(adj_raw))) if adj_al else None,
            "adj_ncc_by_depth": by_depth,
            "_per_pair": list(zip(pairs_ok, adj_raw, adj_al, adj_depth))}


def qc_images(vol_raw, vol_al, out, prefix="", reslice_cols=6, work=1536):
    """融合条带 + 矢状重切 (取组织内列). 返回所用的列."""
    fs = QC.fuse_strip(vol_al, n=10)
    imwrite(out / f"qc_fuse_aligned{prefix}.png", fs)
    fs0 = QC.fuse_strip(vol_raw, n=10)
    imwrite(out / f"qc_fuse_raw{prefix}.png", fs0)
    tmask = vol_al.min(axis=0) < 235
    col_ids = np.where(tmask.mean(axis=0) > 0.5)[0]
    cols = np.linspace(col_ids.min(), col_ids.max(), reslice_cols).astype(int) \
        if len(col_ids) else [work // 2]
    QC.sagittal_reslice(vol_raw, list(cols), out_png=out / f"qc_sagittal_raw{prefix}.png")
    QC.sagittal_reslice(vol_al, list(cols), out_png=out / f"qc_sagittal_aligned{prefix}.png")
    return [int(c) for c in cols]


def load_poses(pfile):
    z = np.load(str(pfile))
    return {int(s): P.astype(np.float64) for s, P in zip(z["secs"], z["P"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--ref", type=int, default=0, help="0=自动取中位")
    ap.add_argument("--work", type=int, default=1536)
    ap.add_argument("--reslice-cols", type=int, default=6)
    ap.add_argument("--out-subdir", default="stack", help="输出子目录 (多套片对对比时用别名)")
    ap.add_argument("--pairs-subdir", default="pairs", help="片对子目录 (与 run_pairs 一致)")
    ap.add_argument("--poses", default=None, help="位姿图 npz (默认自动用 <data>/<pairs_subdir>_lr/poses.npz)")
    ap.add_argument("--no-poses", action="store_true", help="不用位姿图 (纯顺序复合)")
    ap.add_argument("--anchor-sigma", type=float, default=None,
                    help="质心再锚定的 z 平滑尺度 (片); 默认: 用位姿图时 0 (关闭), 否则 5")
    a = ap.parse_args()
    cv2.setNumThreads(4)          # cv2 默认按机器核数开线程池 (GPU6: 64), 共享机器上别超额
    data = Path(a.data)
    out = data / a.out_subdir
    out.mkdir(exist_ok=True, parents=True)
    secs = list(range(a.start, a.end + 1))
    ref = a.ref if a.ref else secs[len(secs) // 2]

    t0 = time.time()
    pairs = SW.load_pairs(data / a.pairs_subdir, secs)
    print(f"pairs {len(pairs)} 个, ref={ref}", flush=True)

    # 位姿图 (run_pose.py solve 的产物): 每片绝对仿射, 替代链乘积的仿射部分
    poses = None
    pfile = Path(a.poses) if a.poses else data / (a.pairs_subdir + "_lr") / "poses.npz"
    if not a.no_poses and pfile.exists():
        poses = load_poses(pfile)
        print(f"位姿图 {pfile}: {len(poses)} 片", flush=True)
    anchor_sigma = a.anchor_sigma if a.anchor_sigma is not None else (0.0 if poses else 5.0)

    # 原始 (仅质心摆位) 与对齐栈 (从 ref 向两侧顺序复合, 每片一步)
    vol_raw = np.stack([load_gray(data, s, a.work) for s in secs])
    vol_al = np.full_like(vol_raw, 240)
    grids = SW.build_grids(ref, secs, pairs, (a.work, a.work), anchor_sigma=anchor_sigma, poses=poses)
    reached = set(grids)
    for s, g in grids.items():
        k = s - a.start
        vol_al[k] = cv2.remap(vol_raw[k], g[..., 0], g[..., 1], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    for k, s in enumerate(secs):
        if s not in reached:
            print(f"  sec {s}: 断链", flush=True)
            vol_al[k] = vol_raw[k]
    n_chain = len(reached)
    print(f"链通 {n_chain}/{len(secs)}, {time.time()-t0:.0f}s", flush=True)

    np.save(out / "aligned_vol.npy", vol_al)
    np.save(out / "raw_vol.npy", vol_raw)
    cols = qc_images(vol_raw, vol_al, out, "", a.reslice_cols, a.work)

    # 片对汇总
    import csv as _csv
    with open(out / "pairs_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = _csv.writer(f)
        w.writerow(["i", "j", "dice", "n_inlier", "lowconf", "span"])
        for (i, j) in sorted(pairs):
            p = pairs[(i, j)]
            w.writerow([i, j, round(p["dice"], 3), p["n_inlier"],
                        p["lowconf"], p["span"]])

    stats = {"n_chain": n_chain, "n_secs": len(secs), "ref": ref,
             "poses": bool(poses), "anchor_sigma": anchor_sigma}
    stats.update(qc_stats(vol_raw, vol_al, secs, reached, ref))
    stats["cols"] = cols
    with open(out / "adj_ncc.csv", "w", newline="", encoding="utf-8-sig") as f:   # 逐对明细
        w = _csv.writer(f)
        w.writerow(["i", "ncc_raw", "ncc_aligned", "depth"])
        for i, r, al, d in stats.pop("_per_pair"):
            w.writerow([i, round(r, 4), round(al, 4), d])
    # Jacobian 折叠统计 (u 定义在 B 帧 = 后一片, 只在后一片的组织内统计)
    folds = []
    for i in sorted(pairs):
        mj = _load_mask(data, i[1], a.work)
        mn, p1, med, ff = QC.jacobian_stats(pairs[i]["u"], mj)
        folds.append({"pair": i, "det_min": mn, "det_p1": p1, "fold_frac": ff})
    stats["jac_fold_pairs"] = int(sum(1 for f in folds if f["fold_frac"] > 0.01))
    stats["jac_worst"] = sorted(folds, key=lambda f: f["fold_frac"], reverse=True)[:10]
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=float))
    print(json.dumps({k: stats[k] for k in ["n_chain", "poses", "adj_n_raw", "adj_ncc_raw_med",
                                            "adj_ncc_aligned_med", "adj_ncc_gain_med",
                                            "adj_ncc_by_depth", "jac_fold_pairs"]}, indent=1), flush=True)
    print(f"QC 完成 → {out}", flush=True)


if __name__ == "__main__":
    main()
