# -*- coding: utf-8 -*-
"""矢状面局部放大 (原始 vs 对齐, 上下排): 取工作画布的第 x 列, 沿 z 取 [z0,z1) 的片, y 取 [y0,y1), 放大 scale 倍.
用来目检细结构 (血管截面/脑室壁) 跨片是否连续. 用法:
  python -I scripts/analysis/diag_sagittal_zoom.py --dir <stack_dir> --x 768 --z0 150 --z1 250 --y0 400 --y1 800 --out x.png [--scale 3]"""
import argparse
from pathlib import Path

import numpy as np
import cv2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg.imio import imwrite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="含 aligned_vol.npy / raw_vol.npy 的目录 (片号 1 起 = 下标 0)")
    ap.add_argument("--x", type=int, default=768)
    ap.add_argument("--z0", type=int, default=1)
    ap.add_argument("--z1", type=int, default=101)
    ap.add_argument("--y0", type=int, default=400)
    ap.add_argument("--y1", type=int, default=800)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    va = np.load(str(Path(a.dir) / "aligned_vol.npy"), mmap_mode="r")
    vr = np.load(str(Path(a.dir) / "raw_vol.npy"), mmap_mode="r")
    z0, z1 = a.z0 - 1, min(a.z1 - 1, va.shape[0])
    sl_a = np.asarray(va[z0:z1, a.y0:a.y1, a.x]).astype(np.float32)      # (z, y)
    sl_r = np.asarray(vr[z0:z1, a.y0:a.y1, a.x]).astype(np.float32)
    # (z, y) → 图像 (行=y, 列=z): 转置; z 方向每片 1 列, 先按 scale 放大
    ia = cv2.resize(np.ascontiguousarray(sl_a.T), None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST)
    ir = cv2.resize(np.ascontiguousarray(sl_r.T), None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST)
    ia = cv2.cvtColor(ia.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    ir = cv2.cvtColor(ir.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    h = min(ia.shape[0], ir.shape[0])
    ia, ir = ia[:h], ir[:h]
    for img, txt in ((ir, f"raw x={a.x} sec {a.z0}-{a.z1} y {a.y0}-{a.y1}"), (ia, "aligned")):
        cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    out = np.vstack([ir, np.full((8, ir.shape[1], 3), 180, np.uint8), ia])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imwrite(Path(a.out), out, ".png")
    print("saved", a.out, out.shape)


if __name__ == "__main__":
    main()
