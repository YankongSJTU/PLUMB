# -*- coding: utf-8 -*-
"""重复扫描检测: 对齐栈里相邻对的精细尺度 NCC (blur 1), 按片号奇偶分组.
同一物理切面的两次扫描 → 精细 NCC 明显高于 z 相邻片 (细胞级纹理一致).
用法: python -I scripts/analysis/diag_duplicates.py <aligned_vol.npy> [tile]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import cv2

vol = np.load(sys.argv[1], mmap_mode="r")
N = vol.shape[0]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 1          # 抽样步长 (2 = 隔一对算一次)
cv2.setNumThreads(8)


def ncc_fine(a, b):
    m = (a < 215) & (b < 215)
    if m.sum() < 20000:
        return np.nan
    x = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)[m]
    y = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 1.0)[m]
    x -= x.mean(); y -= y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


vals = {}
for k in range(0, N - 1, step):
    a = np.asarray(vol[k])[384:1152, 384:1152]
    b = np.asarray(vol[k + 1])[384:1152, 384:1152]
    vals[(k + 1, k + 2)] = ncc_fine(a, b)
ks = sorted(vals)
odd = np.array([vals[k] for k in ks if k[0] % 2 == 1])       # (奇, 偶) = 同玻片内对 (若每玻片 2 片)
even = np.array([vals[k] for k in ks if k[0] % 2 == 0])      # (偶, 奇) = 跨玻片对
odd, even = odd[np.isfinite(odd)], even[np.isfinite(even)]
print(f"N={N}: 精细 NCC  (奇,偶) 对 n={len(odd)} 中位 {np.median(odd):.3f} p25 {np.percentile(odd,25):.3f} p75 {np.percentile(odd,75):.3f} | "
      f"(偶,奇) 对 n={len(even)} 中位 {np.median(even):.3f} p25 {np.percentile(even,25):.3f} p75 {np.percentile(even,75):.3f}")
top = sorted(ks, key=lambda k: -(vals[k] if np.isfinite(vals[k]) else -9))[:12]
print("精细 NCC 最高的 12 对:", [(k[0], round(vals[k], 3)) for k in top])
