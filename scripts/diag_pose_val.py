# -*- coding: utf-8 -*-
"""位姿图的留出验证 (多个解对比): 验证边 (求解时没用过的跨度) 当 "真值边", 比较每个解的相对变换与它的 ring 误差 (px).
  python -I scripts/diag_pose_val.py <data_dir> <val_sub> <poses1.npz> [poses2.npz ...] [--min-ncc 0.3]
只统计 ncc ≥ min-ncc 的验证边 (低 NCC 的边本身不可信)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from vreg import posegraph as PG


def to3(M):
    return np.vstack([M, [0, 0, 1]])


def ring_err(Md, Mc, rings=((350.0, 6), (600.0, 6))):
    S = PG._samples(rings)
    return float(np.linalg.norm(S @ to3(Md).T - S @ to3(Mc).T, axis=1).mean())


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data, sub, files = Path(args[0]), args[1], args[2:]
    min_ncc = 0.3
    for a in sys.argv[1:]:
        if a.startswith("--min-ncc="):
            min_ncc = float(a.split("=")[1])
    val = PG.load_edges(data / sub)
    sols = []
    for f in files:
        z = np.load(f)
        sols.append((Path(f).parent.name + "/" + Path(f).name, {int(s): p for s, p in zip(z["secs"], z["P"])}))
    ks = sorted({j - i for (i, j) in val})
    table = {name: {k: [] for k in ks} for name, _ in sols}
    for (i, j), e in sorted(val.items()):
        if e["ncc"] < min_ncc or any(i not in P or j not in P for _, P in sols):
            continue
        for name, P in sols:
            rel = (to3(P[i]) @ np.linalg.inv(to3(P[j])))[:2]
            table[name][j - i].append((ring_err(e["M"], rel), abs((PG.rot(e["M"]) - PG.rot(rel) + 180) % 360 - 180)))
    print(f"验证边目录 {sub} (ncc ≥ {min_ncc})")
    for name, _ in sols:
        print(f"解 {name}:")
        allerr = []
        for k in ks:
            a = np.array(table[name][k]) if table[name][k] else np.zeros((0, 2))
            if len(a) == 0:
                continue
            allerr += list(a[:, 0])
            print(f"  k={k:2d}: n={len(a):3d}  ring 误差 中位 {np.median(a[:, 0]):6.1f} p90 {np.percentile(a[:, 0], 90):6.1f} px"
                  f"  | Δrot 中位 {np.median(a[:, 1]):5.2f}°")
        if allerr:
            print(f"  全部: 中位 {np.median(allerr):.1f} px")


if __name__ == "__main__":
    main()
