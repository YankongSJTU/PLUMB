# -*- coding: utf-8 -*-
"""空白/近空白切片普查: tissue 像素数, 大核开运算后的面积 (细线如笔画的圈会被开掉), 灰度均值.
用法: python -X utf8 -I scripts/analysis/diag_blank.py <sections_dir>"""
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg.imio import imread

cv2.setNumThreads(2)
D = Path(sys.argv[1])
secs = sorted(int(p.stem.split("_")[1]) for p in D.glob("sec_*_tissue.png"))
rows = []
for s in secs:
    t = imread(D / f"sec_{s:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    g = imread(D / f"sec_{s:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
    if t is None or g is None:
        rows.append((s, 0, 0, 0.0, 0))
        continue
    m = (t > 0).astype(np.uint8)
    k = max(3, int(0.03 * max(m.shape)) | 1)
    op = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    gmean = float(g[m > 0].mean()) if m.any() else 0.0
    rows.append((s, int(m.sum()), int(op.sum()), gmean, m.size))
print(" sec  tissue_px  opened_px  opened/tissue  gray_mean  (canvas_px)")
sus = []
for s, a, b, gm, n in rows:
    frac = b / max(a, 1)
    if a < 0.03 * n or frac < 0.5 or gm > 225:
        sus.append(s)
        print(f"{s:4d}  {a:9d}  {b:9d}     {frac:5.2f}      {gm:6.1f}   ({n})")
print(f"可疑 (组织 <3% 画布 / 开运算后 <50% / 组织内灰度均值 >225): {len(sus)} 片: {sus}")
fr = np.array([b / n for s, a, b, gm, n in rows])
print(f"主组织占画布比例: 分位 5/25/50/75/95 = " + " ".join(f"{v:.2f}" for v in np.percentile(fr, [5, 25, 50, 75, 95])))
