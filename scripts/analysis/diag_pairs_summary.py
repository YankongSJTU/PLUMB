# -*- coding: utf-8 -*-
"""片对质量摘要 / 两套片对对比: ncc 分布, lowconf 数, fallback 分布; 给两个目录时逐对比较 (Δncc, Δrot).
用法: python -I scripts/analysis/diag_pairs_summary.py <pairs_dir> [<pairs_dir2>]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import posegraph as PG


def load(D):
    out = {}
    for f in sorted(Path(D).glob("pair_*.npz")):
        i, j = (int(x) for x in f.stem.split("_")[1:3])
        if j != i + 1:
            continue
        z = np.load(str(f))
        out[i] = dict(ncc=float(z["ncc"]), low=int(z["lowconf"]), fb=int(z["fallback"]),
                      rot=PG.rot_polar(z["M"]), ncc0=float(z["ncc_coarse"]))
    return out


def summ(name, P):
    ncc = np.array([p["ncc"] for p in P.values()])
    low = sum(p["low"] for p in P.values())
    fbs = {k: sum(p["fb"] == k for p in P.values()) for k in sorted({p["fb"] for p in P.values()})}
    print(f"{name}: {len(P)} 对, lowconf {low}, fallback {fbs}; ncc 分位 10/25/50/75/90 = "
          + " ".join(f"{v:.3f}" for v in np.percentile(ncc, [10, 25, 50, 75, 90]))
          + f"; <0.3: {(ncc < 0.3).sum()}, <0.4: {(ncc < 0.4).sum()}, <0.5: {(ncc < 0.5).sum()}, ≥0.7: {(ncc >= 0.7).sum()}")


def main():
    A = load(sys.argv[1])
    summ(sys.argv[1], A)
    if len(sys.argv) > 2:
        B = load(sys.argv[2])
        summ(sys.argv[2], B)
        common = sorted(set(A) & set(B))
        d = np.array([B[i]["ncc"] - A[i]["ncc"] for i in common])
        dr = np.array([abs(PG._wrap_deg(B[i]["rot"] - A[i]["rot"])) for i in common])
        print(f"逐对: B−A 的 Δncc 中位 {np.median(d):+.3f}; B 更好 (>+0.03): {(d > 0.03).sum()}, A 更好 (<−0.03): {(d < -0.03).sum()}; "
              f"旋转差 >20° 的对 {(dr > 20).sum()}")
        for i in common:
            if abs(d[list(common).index(i)]) > 0.08 or dr[list(common).index(i)] > 30:
                print(f"   {i:4d}: A ncc {A[i]['ncc']:.3f} rot {A[i]['rot']:+7.1f} low {A[i]['low']} | "
                      f"B ncc {B[i]['ncc']:.3f} rot {B[i]['rot']:+7.1f} low {B[i]['low']}")


if __name__ == "__main__":
    main()
