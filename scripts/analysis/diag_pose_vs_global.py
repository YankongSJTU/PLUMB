# -*- coding: utf-8 -*-
"""位姿图解 vs 直接全局配准: 对若干远距片对 (i,j) 做 360° 全局搜索对齐 (不依赖位姿), 比较其旋转/平移与
位姿图给出的相对变换 P_i·P_j⁻¹. 位姿图若在某段整体偏转 (长程边不够长/不够多时的慢漂移), 这里会暴露.
用法: python -I scripts/analysis/diag_pose_vs_global.py --data <dir> --poses <poses.npz> --pairs 186:80,186:120 [--procs 8]"""
import sys
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_pairs import load_work
from vreg import posegraph as PG
from vreg import flip as FL

_G = {}


def one(args):
    i, j, work, threads = args
    import cv2
    cv2.setNumThreads(threads)
    A = load_work(_G["data"], i, work)
    B = load_work(_G["jdir"], j, work) if _G.get("jdir") else load_work(_G["data"], j, work)
    g = FL.best_align(A, B, refine=True)
    M = (PG.to3(_G["P"][i]) @ np.linalg.inv(PG.to3(_G["P"][j])))[:2]
    c = np.array([768.0, 768.0, 1.0])
    dth = PG._wrap_deg(g["rot"] - PG.rot_polar(M))
    # 平移差: 两变换把 j 的画布中心映到 i 帧的位置差
    dt = float(np.linalg.norm(g["M"] @ c - M @ c))
    return (i, j, g["ncc"], g["rot"], PG.rot_polar(M), dth, dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--pairs", required=True, help="i:j,i:j")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--work", type=int, default=1536)
    a = ap.parse_args()
    z = np.load(a.poses)
    _G["P"] = {int(s): p.astype(np.float64) for s, p in zip(z["secs"], z["P"])}
    _G["data"] = a.data
    jobs = [tuple(int(x) for x in p.split(":")) for p in a.pairs.split(",")]
    with Pool(a.procs) as pool:
        rows = pool.map(one, [(i, j, a.work, a.threads) for i, j in jobs])
    print("   i    j | 全局对齐: ncc    rot | 位姿图: rot  | Δrot   Δ中心px")
    for (i, j, ncc, rg, rp, dth, dt) in rows:
        flag = " <<<" if abs(dth) > 20 else ""
        print(f"{i:4d} {j:4d} |   {ncc:.3f}  {rg:+7.1f} |   {rp:+7.1f}  | {dth:+6.1f}  {dt:6.1f}{flag}")


if __name__ == "__main__":
    main()
