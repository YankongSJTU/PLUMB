# -*- coding: utf-8 -*-
"""片对质量按段 (每 seg 片) 汇总: ncc 中位 / <0.4 的对数 / lowconf 数 / 大旋转对数. 用法: python -I scripts/analysis/diag_pairs_segments.py <pairs_dir> [seg=20]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import posegraph as PG
from diag.diag_pairs_summary import load

P = load(sys.argv[1])
seg = int(sys.argv[2]) if len(sys.argv) > 2 else 20
keys = sorted(P)
print(" 段起始   ncc中位  n<0.4  lowconf  |rot|>45°   玻片/片范围")
for lo in range(1, keys[-1] + 2, seg):
    ss = [k for k in keys if lo <= k < lo + seg]
    if not ss:
        continue
    ncc = [P[k]["ncc"] for k in ss]
    print(f"{lo:6d}    {np.median(ncc):6.3f}   {sum(x < 0.4 for x in ncc):3d}     {sum(P[k]['low'] for k in ss):3d}      "
          f"{sum(abs(P[k]['rot']) > 45 for k in ss):3d}      {ss[0]}-{ss[-1] + 1}")
bad = [k for k in keys if P[k]["ncc"] < 0.3]
print("ncc<0.3 的对 (i):", " ".join(str(k) for k in bad))
