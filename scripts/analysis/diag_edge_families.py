# -*- coding: utf-8 -*-
"""两族长程边 (链初值 ±45° 局部扫描 vs 360° 全局搜索) 在同一批片对上的对比: 旋转差 / 各自记录的 NCC /
在图上实际重算的 NCC (blur 8, 组织内). 用来判定两族边不一致时谁对.
用法: python -I scripts/analysis/diag_edge_families.py --data <dir> --chain-sub <sub> --global-sub <sub> [--show 25]"""
import sys
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pairs import load_work
from vreg import posegraph as PG

_G = {}


def ncc_one(args):
    i, j, Mc, Mg = args
    import cv2
    cv2.setNumThreads(2)
    A = load_work(_G["data"], i, 1536)
    B = load_work(_G["data"], j, 1536)
    return (PG.ncc_warped(A["gray"], B["gray"], A["tissue"], B["tissue"], Mc),
            PG.ncc_warped(A["gray"], B["gray"], A["tissue"], B["tissue"], Mg),
            PG.overlap_frac(A, B, Mc), PG.overlap_frac(A, B, Mg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--chain-sub", required=True)
    ap.add_argument("--global-sub", required=True)
    ap.add_argument("--show", type=int, default=25)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    C = PG.load_edges(Path(a.data) / a.chain_sub)
    G = PG.load_edges(Path(a.data) / a.global_sub)
    common = sorted(set(C) & set(G))
    rows = []
    for k in common:
        d = abs(PG._wrap_deg(PG.rot_polar(C[k]["M"]) - PG.rot_polar(G[k]["M"])))
        rows.append((k, j - i if False else (k[1] - k[0]), d, C[k]["ncc"], G[k]["ncc"]))
    d = np.array([r[2] for r in rows])
    print(f"共同边 {len(common)}: 两族旋转差 |Δrot| 中位 {np.median(d):.1f}°, >30° 的 {(d > 30).sum()} 条, >90° 的 {(d > 90).sum()} 条")
    for kk in sorted({r[1] for r in rows}):
        v = np.array([r[2] for r in rows if r[1] == kk])
        print(f"  k={kk:2d}: n={len(v)}  |Δrot| 中位 {np.median(v):5.1f}°  >30°: {(v > 30).sum()}")
    bad = [r for r in rows if r[2] > 30]
    bad.sort(key=lambda r: -r[2])
    _G["data"] = a.data
    jobs = [(k[0], k[1], C[k]["M"], G[k]["M"]) for (k, _, _, _, _) in bad[:a.show]]
    with Pool(a.procs) as pool:
        res = pool.map(ncc_one, jobs)
    print("不一致的边 (按旋转差排序, 前", len(jobs), "条): (i,j,k) | Δrot | 记录的 ncc: 链初值 / 全局 | 图上重算 ncc: 链 / 全局 | 重叠: 链 / 全局")
    for (k, kk, dd, nc, ng), (rc, rg, oc, og) in zip(bad, res):
        print(f"  ({k[0]:3d},{k[1]:3d}) k={kk:2d} | {dd:6.1f}° | {nc:.3f} / {ng:.3f} | {rc:.3f} / {rg:.3f} | {oc:.2f} / {og:.2f}"
              + ("   ← 链初值边错" if rg > rc + 0.03 else ("   ← 全局边错" if rc > rg + 0.03 else "")))


if __name__ == "__main__":
    main()
