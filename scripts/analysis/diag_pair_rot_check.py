# -*- coding: utf-8 -*-
"""相邻片 "大角度相对旋转是真的吗" 检查: 对若干片对, 比较组织内 NCC (blur 8) 在
  (a) 恒等 (原始摆位, 两片质心都已居中)  (b) 位姿图解的相对变换  (c) 360° 扫描的最优 (步 2°, 只转绕中心, 相位相关定平移)
三种情况下的值. (b)≈(c) ≫ (a) → 大角度是真的; (a)≈(c) → 位姿图解错了.
用法: python -I scripts/analysis/diag_pair_rot_check.py --data <dir> --poses <npz> --pairs 63,68,113,190,201,158"""
import sys
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pairs import load_work
from vreg import posegraph as PG
from vreg.coarse import ncc_warped, _iou_of, _phase_refine

_G = {}


def one(i):
    import cv2
    cv2.setNumThreads(2)
    P = _G["P"]
    A = load_work(_G["data"], i, 1536)
    B = load_work(_G["data"], i + 1, 1536)
    tA, tB, gA, gB = A["tissue"], B["tissue"], A["gray"], B["gray"]
    n_id = ncc_warped(gA, gB, tA, tB, np.float64([[1, 0, 0], [0, 1, 0]]))
    Mp = (PG.to3(P[i]) @ np.linalg.inv(PG.to3(P[i + 1])))[:2]    # 片 i+1 帧 → 片 i 帧: 把 B 对到 A
    n_sol = ncc_warped(gA, gB, tA, tB, Mp)
    c = (768.0, 768.0)
    best = (-9, 0)
    for d in range(0, 360, 2):
        M2 = PG.about(np.float64([[1, 0, 0], [0, 1, 0]]), c, 1.0, np.deg2rad(d))
        M3, iou = _phase_refine(tA, tB, M2)
        v = ncc_warped(gA, gB, tA, tB, M3)
        if v > best[0]:
            best = (v, d)
    return i, n_id, n_sol, PG.rot_polar(Mp), best[0], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    z = np.load(a.poses)
    _G["P"] = {int(s): p.astype(np.float64) for s, p in zip(z["secs"], z["P"])}
    _G["data"] = a.data
    with Pool(a.procs) as pool:
        rows = pool.map(one, [int(x) for x in a.pairs.split(",")])
    print("  i  | NCC 恒等(原始) | 位姿图解: NCC   相对旋转 | 360°扫描最优: NCC  角度")
    for i, n_id, n_sol, r, nb, db in rows:
        tag = "大角度是真的" if nb > n_id + 0.05 and abs(r - db) <= 6 else ("解可疑" if abs(r - db) > 6 else "原始即可")
        print(f"{i:4d} |    {n_id:.3f}     |   {n_sol:.3f}   {PG._wrap_deg(r):+7.1f}°  |   {nb:.3f}   {db:+4d}°   {tag}")


if __name__ == "__main__":
    main()
