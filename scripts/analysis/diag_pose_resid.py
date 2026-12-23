# -*- coding: utf-8 -*-
"""逐类残差: 对一个位姿图解, 把每条边的残差拆成 角度残差 (θ_i−θ_j−rot(M_ij)) 和 中心点位移残差
(P_i·c − M_ij·P_j·c), 按跨度/权重分箱统计. 用来比较两个解各自 "拟合了什么".
用法: python -I scripts/analysis/diag_pose_resid.py <data_dir> <sub_with_edges> <pairs_subdir> <poses.npz>"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from vreg import posegraph as PG


def main():
    data, sub, psub, pf = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    pairs = PG.load_pair_affine(data / psub)
    lr = PG.load_edges(data / sub)
    z = np.load(pf)
    P = {int(s): p.astype(np.float64) for s, p in zip(z["secs"], z["P"])}
    edges = {}
    for (i, j), p in pairs.items():
        base = 1.0 if p["lowconf"] == 0 else (0.3 if p["fallback"] in (1, 2) else 0.1)
        conf = float(np.clip(p["ncc"] / 0.6, 0.15, 1.0)) if p["ncc"] > 0 else 0.15
        edges[(i, j)] = (p["M"].astype(np.float64), base * conf)
    for (i, j), e in lr.items():
        w = max(e["overlap"], 0.0) * float(np.clip(e["ncc"], 0, 1)) / np.sqrt(max(j - i, 1))
        edges[(i, j)] = (e["M"].astype(np.float64), w)
    c = np.array([768.0, 768.0, 1.0])
    rows = {}
    for (i, j), (M, w) in edges.items():
        if i not in P or j not in P or not (w > 0):
            continue
        a = PG._wrap_deg(PG.rot_polar(P[i]) - PG.rot_polar(P[j]) - PG.rot_polar(M))
        t = float(np.linalg.norm(P[i] @ c - (M[:, :2] @ (P[j] @ c) + M[:, 2])))
        sc = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
        aniso = float(np.linalg.svd(M[:, :2], compute_uv=False)[0] / np.linalg.svd(M[:, :2], compute_uv=False)[1])
        rows[(i, j)] = (j - i, w, a, t, sc, aniso, abs(PG.rot(M) - PG.rot_polar(M)))
    print(f"解 {pf}: 边 {len(rows)}")
    for name, sel in (("k=1 w≥0.5", lambda k, w: k == 1 and w >= 0.5), ("k=1 w<0.5", lambda k, w: k == 1 and w < 0.5),
                      ("k=2", lambda k, w: k == 2), ("k=4", lambda k, w: k == 4), ("k=8", lambda k, w: k == 8),
                      ("k=16", lambda k, w: k == 16), ("k=32", lambda k, w: k == 32)):
        v = np.array([r[2:] for r in rows.values() if sel(r[0], r[1])])
        if not len(v):
            continue
        print(f"  {name:10s} n={len(v):4d} | 角度残差 中位 {np.median(np.abs(v[:, 0])):5.2f}° p90 {np.percentile(np.abs(v[:, 0]), 90):6.2f}° | "
              f"中心位移残差 中位 {np.median(v[:, 1]):5.1f} p90 {np.percentile(v[:, 1], 90):6.1f} px | "
              f"边尺度 中位 {np.median(v[:, 2]):.3f} | 各向异性 中位 {np.median(v[:, 3]):.3f} | rot−极分解 中位 {np.median(v[:, 4]):.2f}°")


if __name__ == "__main__":
    main()
