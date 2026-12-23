# -*- coding: utf-8 -*-
"""诊断: 在已知真值实验里, 管线的长程边测量 rot(M_ij) 相对真值相对旋转的偏差是否随跨度 (j - i) 系统变化.
真值: 第 i 片被施加的相似变换 S_i (旋转 θ_i, 尺度 s_i, synth/<ds>/truth.json). 同一解剖点在 i 的扰动图里位于 S_i(y),
在 j 的扰动图里位于 S_j(y), 所以 "j 坐标 → i 坐标" 的真值旋转 = θ_i − θ_j (环绕 ±180°), 真值尺度 = s_i / s_j.
用法: python -I scripts/analysis/diag_edge_bias.py <ds>
"""
import sys
import json
from pathlib import Path

import numpy as np

ROOT = Path("/export/home/kongyan/vesselreg")
sys.path.insert(0, str(ROOT))
from vreg import posegraph as PG   # noqa: E402

ds = sys.argv[1]
truth = json.loads((ROOT / f"synth/{ds}/truth.json").read_text())["sections"]
th = {int(k): v["rot_deg"] for k, v in truth.items()}
sc = {int(k): v["scale"] for k, v in truth.items()}
rows = []
for f in sorted((ROOT / f"synth/{ds}/pairs_g_lr").glob("edge_*.npz")):
    _, i, j = f.stem.split("_")
    i, j = int(i), int(j)
    z = np.load(str(f))
    M = z["M"]
    r_meas = PG.rot(M)
    r_true = (th[i] - th[j] + 180.0) % 360.0 - 180.0
    d = (r_meas - r_true + 180.0) % 360.0 - 180.0
    s_meas = float(np.hypot(M[0, 0], M[1, 0]))
    rows.append((i, j, j - i, d, s_meas - sc[i] / sc[j], float(z["ncc"])))
R = np.array(rows)
print(f"[{ds}] edges: {len(R)}")
for k in sorted(set(R[:, 2].astype(int))):
    m = (R[:, 2].astype(int) == k) & (np.abs(R[:, 3]) < 30)        # 排除完全配错的边
    if m.sum() == 0:
        continue
    d = R[m, 3]
    print(f"  span {k:3d}: n={m.sum():4d}  rotation bias (measured - true): median {np.median(d):+.3f}°  mean {d.mean():+.3f}°  "
          f"p10/p90 {np.percentile(d, 10):+.2f}/{np.percentile(d, 90):+.2f}  | bias/span median {np.median(d) / k:+.4f}°/section  "
          f"| scale bias median {np.median(R[m, 4]):+.4f} | gross (|d|>30°) {int((np.abs(R[R[:, 2].astype(int) == k, 3]) > 30).sum())}")
good = np.abs(R[:, 3]) < 30
A = np.stack([R[good, 2], np.ones(good.sum())], 1)
slope, icpt = np.linalg.lstsq(A, R[good, 3], rcond=None)[0]
print(f"  linear fit over good edges: bias = {icpt:+.3f}° + {slope:+.5f}°/section × span")
