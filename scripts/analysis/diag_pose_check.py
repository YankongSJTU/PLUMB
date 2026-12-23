# -*- coding: utf-8 -*-
"""位姿图的留出验证: 用求解时没用过的跨度 (ks, 链初值 + 局部扫描 + MI 精化) 作为 "真值边",
比较它与 链乘积 / 位姿图解 的相对变换差 (ring 误差, px).
  - 对链是乐观估计 (边从链初值出发, 只在有证据时才离开);
  - 对位姿图是公平检验 (这些边没参与求解).
用法:
  python -I run_pose.py edges --data <dir> --start 1 --end N --ks 6,12,24 --sub pairs_lr_val   # 先算验证边
  python -I scripts/analysis/diag_pose_check.py <data_dir> [val_sub] [pairs_subdir]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from vreg import posegraph as PG


def to3(M):
    return np.vstack([M, [0, 0, 1]])


def ring_err(Md, Mc, c=(768.0, 768.0), rings=((350.0, 6), (600.0, 6))):
    S = PG._samples(rings, c)
    return float(np.linalg.norm(S @ to3(Md).T - S @ to3(Mc).T, axis=1).mean())


def main():
    data = Path(sys.argv[1])
    sub = sys.argv[2] if len(sys.argv) > 2 else "pairs_lr_val"
    psub = sys.argv[3] if len(sys.argv) > 3 else "pairs"       # 片对子目录 (位姿图在 <psub>_lr)
    pairs = PG.load_pair_affine(data / psub)
    z = np.load(str(data / (psub + "_lr") / "poses.npz"))
    P = {int(s): p for s, p in zip(z["secs"], z["P"])}
    ref = int(z["ref"])
    chain = PG.chain_affine(ref, sorted(P), pairs)
    val = PG.load_edges(data / sub)
    by_k = {}
    for (i, j), e in sorted(val.items()):
        if i not in P or j not in P:
            continue
        rel_pose = (to3(P[i]) @ np.linalg.inv(to3(P[j])))[:2]
        rel_chain = (to3(chain[i]) @ np.linalg.inv(to3(chain[j])))[:2] if (i in chain and j in chain) else None
        ep = ring_err(e["M"], rel_pose)
        ec = ring_err(e["M"], rel_chain) if rel_chain is not None else np.nan
        dr = PG.rot(e["M"]) - PG.rot(rel_pose)
        by_k.setdefault(j - i, []).append((ep, ec, dr, e["ncc"], e["overlap"]))
    print(f"验证边目录 {sub}, ref={ref}")
    print(" k |  n | 对 位姿图 ring 误差: 中位  p90 | 对 链乘积 ring 误差: 中位  p90 | |Δrot| 对位姿图 中位 | 边 ncc 中位")
    for k in sorted(by_k):
        a = np.array(by_k[k])
        print(f"{k:2d} | {len(a):3d} | {np.median(a[:,0]):6.1f} {np.percentile(a[:,0],90):6.1f} | "
              f"{np.nanmedian(a[:,1]):6.1f} {np.nanpercentile(a[:,1],90):6.1f} | "
              f"{np.median(np.abs(a[:,2])):5.2f}° | {np.median(a[:,3]):.2f}")


if __name__ == "__main__":
    main()
