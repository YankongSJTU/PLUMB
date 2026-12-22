# -*- coding: utf-8 -*-
"""位姿图目检: 若干片的 raw vs 位姿图仿射对齐 (缩略图), 上排 raw 下排 aligned.
用法: python -I scripts/diag_pose_montage.py <data_dir> <poses.npz> <out.png> <sec,sec,...>"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import cv2

from vreg import stackwise as SW
from vreg.imio import imwrite
import run_stack as RS

data, poses_npz, out, show = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
cv2.setNumThreads(4)
poses = RS.load_poses(poses_npz)
X = np.stack(np.meshgrid(np.arange(1536), np.arange(1536)), axis=-1).astype(np.float32)


def tile(img, txt):
    t = cv2.cvtColor(cv2.resize(img, (300, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    cv2.putText(t, txt, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return t


def hrow(tiles, sep):
    out_ = tiles[0]
    for t in tiles[1:]:
        out_ = np.hstack([out_, sep, t])
    return out_


sep = np.full((300, 4, 3), 255, np.uint8)
rows = [[], []]
for s in show:
    if s not in poses:
        continue
    g = RS.load_gray(Path(data), s, 1536)
    gr = SW._affine_apply(poses[s].astype(np.float32), X)
    a = cv2.remap(g, gr[..., 0], gr[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    rows[0].append(tile(g, f"{s} raw"))
    rows[1].append(tile(a, f"{s} aligned"))
top, bot = hrow(rows[0], sep), hrow(rows[1], sep)
img = np.vstack([top, np.full((6, top.shape[1], 3), 180, np.uint8), bot])
imwrite(out, img)
sc = [round(float(np.sqrt(abs(np.linalg.det(poses[s][:, :2])))), 2) for s in show if s in poses]
print("saved", out, "| pose scales", sc)
