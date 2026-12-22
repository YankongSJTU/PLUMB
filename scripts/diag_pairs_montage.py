# -*- coding: utf-8 -*-
"""相邻片叠图蒙太奇 (raw vs 对齐后): 每行一对 (i, i+1) = [raw i | raw i+1 | raw 叠图 | 对齐叠图].
叠图: R=B=i+1, G=i → 组织重合处灰, 只在 i 里的呈绿色, 只在 i+1 里的呈品红.
用法: python -X utf8 -I scripts/diag_pairs_montage.py --data runs/brainB/sections_v3 --sub stack_gw_aff \
        --secs 5,15,25,145,217,326 --out runs/local_diag/brainB_v3_pairs.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_refine import ncc_masked


def tile(img, label, px):
    t = cv2.cvtColor(cv2.resize(img, (px, px), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    cv2.putText(t, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return t


def overlay(a, b, px):
    """a=cur (G), b=next (R,B); 组织 (灰度<225) 各占一个通道."""
    ra = cv2.resize(a, (px, px), interpolation=cv2.INTER_AREA)
    rb = cv2.resize(b, (px, px), interpolation=cv2.INTER_AREA)
    o = np.zeros((px, px, 3), np.uint8)
    o[..., 1] = ra
    o[..., 0] = rb
    o[..., 2] = rb
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sub", default="stack_gw_aff")
    ap.add_argument("--secs", required=True, help="每对的起始片号, 逗号分隔")
    ap.add_argument("--out", required=True)
    ap.add_argument("--px", type=int, default=360)
    a = ap.parse_args()
    D = Path(a.data) / a.sub
    va = np.load(str(D / "aligned_vol.npy"), mmap_mode="r")
    vr = np.load(str(D / "raw_vol.npy"), mmap_mode="r")
    rows = []
    for s in [int(x) for x in a.secs.split(",")]:
        i = s - 1
        A, B = np.asarray(va[i]), np.asarray(va[i + 1])
        n_al = ncc_masked(A, B, (A < 225) & (B < 225))
        R1, R2 = np.asarray(vr[i]), np.asarray(vr[i + 1])
        n_raw = ncc_masked(R1, R2, (R1 < 225) & (R2 < 225))
        g = 6
        sep = np.full((a.px, g, 3), 255, np.uint8)
        o_raw, o_al = overlay(R1, R2, a.px), overlay(A, B, a.px)
        row = [tile(R1, f"{s} raw", a.px), tile(R2, f"{s + 1} raw", a.px), sep, o_raw, sep, o_al]
        cv2.putText(o_raw, f"overlay raw {n_raw:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(o_al, f"overlay aligned {n_al:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        rows.append(np.hstack(row))
        rows.append(np.full((g, rows[0].shape[1], 3), 255, np.uint8))
        print(f"pair {s}-{s + 1}: raw ncc {n_raw:.3f}  aligned ncc {n_al:.3f}", flush=True)
    out = np.vstack(rows[:-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", out)[1].tofile(str(a.out))
    print("saved", a.out, out.shape)


if __name__ == "__main__":
    main()
