# -*- coding: utf-8 -*-
"""求解器边界情况: 精确可解 / 某片只有零权重边 (必须有限, 退回链) / 断链处的先验.
用法: python -I tests/test_solver_edgecases.py [rot|lin]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from vreg import posegraph as PG


def sim(rot_deg, t, c=(768.0, 768.0)):
    th = np.deg2rad(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.array(c)
    return np.hstack([R, (c + np.array(t) - R @ c)[:, None]])


METHOD = sys.argv[1] if len(sys.argv) > 1 else "rot"
N = 20
ref = 10
secs = list(range(1, N + 1))
rng = np.random.default_rng(0)
inc = {(s, s + 1): sim(rng.uniform(-180, 180), rng.normal(0, 200, 2)) for s in secs[:-1]}
truth = PG.chain_affine(ref, secs, {k: {"M": v} for k, v in inc.items()})
edges = {k: (v.copy(), 1.0) for k, v in inc.items()}
for k in (2, 4, 8):
    for i in secs[:-1]:
        j = i + k
        if j > N:
            continue
        edges[(i, j)] = ((PG.to3(truth[i]) @ np.linalg.inv(PG.to3(truth[j])))[:2], 0.5)
c = np.array([768.0, 768.0, 1.0])
P, res, w = PG.solve_poses(secs, edges, ref, method=METHOD)
print("精确可解: 中心最大误差", round(max(np.abs(P[s] @ c - truth[s] @ c).max() for s in secs), 3),
      "旋转最大误差", round(max(abs(PG.rot(P[s]) - PG.rot(truth[s])) for s in secs), 4))
E3 = {k: ((v[0], 0.0) if 6 in k else v) for k, v in edges.items()}
P3, _, _ = PG.solve_poses(secs, E3, ref, method=METHOD)
print("片 6 只有零权重边: 有限", bool(np.all(np.isfinite(P3[6]))),
      "旋转误差", round(abs(PG.rot(P3[6]) - PG.rot(truth[6])), 3),
      "中心误差 px", round(float(np.linalg.norm(P3[6] @ c - truth[6] @ c)), 1))
E4 = {k: (v[0], (0.0 if (12 in k and k[1] - k[0] <= 2) else v[1])) for k, v in edges.items()}
P4, _, _ = PG.solve_poses(secs, E4, ref, prescreen=False, method=METHOD)
print("片 12 的相邻/k=2 边零权重 (靠 k=4,8 边): 中心误差",
      [round(float(np.linalg.norm(P4[s] @ c - truth[s] @ c)), 2) for s in (11, 12, 13)])
