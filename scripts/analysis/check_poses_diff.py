# -*- coding: utf-8 -*-
"""比较两个 poses.npz (同一数据集先后两次位姿图求解): 每片绝对旋转差 / 画布中心位置差.
用法: python -I scripts/analysis/check_poses_diff.py <poses_prev.npz> <poses_new.npz>"""
import sys
import math

import numpy as np

a = np.load(sys.argv[1])
b = np.load(sys.argv[2])
A = {int(s): P for s, P in zip(a["secs"], a["P"])}
B = {int(s): P for s, P in zip(b["secs"], b["P"])}
common = sorted(set(A) & set(B))


def rot(M):
    return math.degrees(math.atan2(M[1, 0], M[0, 0]))


c = np.array([768.0, 768.0, 1.0])
d = np.array([abs((rot(B[s]) - rot(A[s]) + 180.0) % 360.0 - 180.0) for s in common])
t = np.array([np.linalg.norm(B[s] @ c - A[s] @ c) for s in common])
print(f"片数 {len(common)} (旧 {len(A)} / 新 {len(B)}): Δrot 中位 {np.median(d):.3f}° 最大 {d.max():.3f}° | "
      f"中心位置差 中位 {np.median(t):.2f} px 最大 {t.max():.2f} px")
