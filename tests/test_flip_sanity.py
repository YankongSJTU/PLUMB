# -*- coding: utf-8 -*-
"""镜像检验的自检: 把一片人为镜像后, flip_test 应判 H1 (翻转) 胜, 且 NCC 接近原对的 H0.
用法: python -I tests/test_flip_sanity.py <data_dir> <i> <j>"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import cv2
from run_pairs import load_work
from vreg import flip as FL

cv2.setNumThreads(4)
D, i, j = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
A = load_work(D, i, 1536)
B = load_work(D, j, 1536)
r = FL.flip_test(A, B, refine=False)
print(f"原对 ({i},{j}): H0 ncc {r['ncc0']:.3f} rot {r['rot0']:+7.1f} | H1 ncc {r['ncc1']:.3f} rot {r['rot1']:+7.1f}  → 判定 {'翻转' if r['ncc1'] > r['ncc0'] else '不翻'}")
Bm = FL.flip_work(B)
r2 = FL.flip_test(A, Bm, refine=False)
print(f"人为镜像 {j} 后: H0 ncc {r2['ncc0']:.3f} rot {r2['rot0']:+7.1f} | H1 ncc {r2['ncc1']:.3f} rot {r2['rot1']:+7.1f}  → 判定 {'翻转' if r2['ncc1'] > r2['ncc0'] else '不翻'}")
