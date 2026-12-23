# -*- coding: utf-8 -*-
"""SOTA 结果目检蒙太奇: 每行一个方法目录, 列 = [切片 s | 切片 s+1 | 两者灰度差 ×3 (错位处出现双轮廓)].
用法: python scripts/analysis/diag_sota_montage.py <bench_dir> <out_png> <sec> <sub1> [<sub2> ...]
"""
import sys
from pathlib import Path

import numpy as np
import cv2


def rd(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def main():
    bench, out, s = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    subs = sys.argv[4:]
    D = 512
    rows = []
    for sub in subs:
        a = rd(bench / sub / f"sec_{s:04d}.png")
        b = rd(bench / sub / f"sec_{s + 1:04d}.png")
        if a is None or b is None:
            continue
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        d = np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * 3, 0, 255).astype(np.uint8)
        tiles = [cv2.resize(x, (D, D), interpolation=cv2.INTER_AREA) for x in (a, b, d)]
        row = np.concatenate(tiles, axis=1)
        row = cv2.copyMakeBorder(row, 34, 4, 4, 4, cv2.BORDER_CONSTANT, value=60)
        cv2.putText(row, f"{sub}  sec {s} | {s + 1} | |diff|x3", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)
        rows.append(row)
    img = np.concatenate(rows, axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print(f"saved {out} {img.shape}")


if __name__ == "__main__":
    main()
