# -*- coding: utf-8 -*-
"""长程边日志统计: 每个跨度 k 的最终 NCC 分布 / 候选名次 / 局部扫描触边比例.
用法: python -I scripts/analysis/diag_edges_log.py <edges_log>"""
import re
import sys
from collections import defaultdict

import numpy as np

rows = defaultdict(list)
pat = re.compile(r"k=\s*(\d+) ncc\s+([-\d.]+)→([-\d.]+)→([-\d.]+)\s+ov=([\d.]+)\s+dth=\s*([+-][\d.]+)°\s+mi=(\d)\s+(?:rank=(\d+)\s+)?rot=")
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = pat.search(line)
    if not m:
        continue
    k = int(m.group(1))
    rows[k].append((float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)),
                    float(m.group(6)), int(m.group(7)), int(m.group(8)) if m.group(8) else -1))
print("  k |    n | 最终 ncc 分位 10/25/50/75/90 | <0.3  <0.4 | overlap 中位 | dth 触边 (|dth|≥11) | 非首选候选胜出")
for k in sorted(rows):
    a = np.array(rows[k])
    f = a[:, 2]
    print(f"{k:3d} | {len(a):4d} | " + " ".join(f"{v:.3f}" for v in np.percentile(f, [10, 25, 50, 75, 90]))
          + f" | {(f < 0.3).sum():4d} {(f < 0.4).sum():4d} | {np.median(a[:, 3]):.2f} | {(np.abs(a[:, 4]) >= 11).sum():4d} | {(a[:, 6] > 0).sum()}")
