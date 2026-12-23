# -*- coding: utf-8 -*-
"""相邻对旋转角分布 (切片是否随机摆放): 直方图 + 每 20 片一段的 |rot| 中位. 用法: python -I scripts/analysis/diag_adj_rot.py <pairs_dir>"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import posegraph as PG

D = Path(sys.argv[1])
rows = []
for f in sorted(D.glob("pair_*.npz")):
    i, j = (int(x) for x in f.stem.split("_")[1:3])
    if j != i + 1:
        continue
    z = np.load(str(f))
    th = PG.rot_polar(z["M"])
    rows.append((i, abs((th + 180) % 360 - 180), float(z["ncc"]), int(z["lowconf"])))
th = np.array([r[1] for r in rows])
print(f"相邻对 {len(rows)}: |rot| 分位 10/25/50/75/90 = " + " ".join(f"{v:.0f}" for v in np.percentile(th, [10, 25, 50, 75, 90]))
      + f"; >15°: {(th > 15).sum()}, >45°: {(th > 45).sum()}, >90°: {(th > 90).sum()}, >150°: {(th > 150).sum()}")
h, edges = np.histogram(th, bins=np.arange(0, 181, 15))
print("直方图 (每 15°):", " ".join(f"{int(edges[k])}-{int(edges[k+1])}:{h[k]}" for k in range(len(h))))
print("段  |rot|中位  >45°的对数")
for lo in range(1, len(rows) + 2, 20):
    seg = [r for r in rows if lo <= r[0] < lo + 20]
    if seg:
        print(f"{lo:4d}  {np.median([r[1] for r in seg]):6.1f}   {sum(r[1] > 45 for r in seg):2d}")
