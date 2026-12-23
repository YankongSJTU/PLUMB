# -*- coding: utf-8 -*-
"""位姿图解里相邻片的相对旋转分布 (|Δrot|): 切片若本来同向, 这里应几乎全是小角度; 大角度成段出现 = 那一段的解可疑.
用法: python -I scripts/analysis/diag_pose_adj_rot.py <poses.npz> [thr=30]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import posegraph as PG

z = np.load(sys.argv[1])
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
P = {int(s): p for s, p in zip(z["secs"], z["P"])}
ss = sorted(P)
d = [(s, abs(PG._wrap_deg(PG.rot_polar(P[s + 1]) - PG.rot_polar(P[s])))) for s in ss if s + 1 in P]
v = np.array([x for _, x in d])
print(f"相邻相对旋转 (位姿图解): n={len(v)} |Δrot| 分位 10/25/50/75/90/95 = "
      + " ".join(f"{x:.1f}" for x in np.percentile(v, [10, 25, 50, 75, 90, 95]))
      + f"; >{thr:.0f}°: {(v > thr).sum()} 对, >90°: {(v > 90).sum()}, >150°: {(v > 150).sum()}")
big = [s for s, x in d if x > thr]
print("大角度的片对 (i,i+1):", " ".join(str(s) for s in big))
sc = np.array([np.sqrt(abs(np.linalg.det(P[s][:, :2]))) for s in ss])
print(f"位姿尺度: 分位 5/25/50/75/95 = " + " ".join(f"{x:.2f}" for x in np.percentile(sc, [5, 25, 50, 75, 95])))
