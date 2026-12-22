# -*- coding: utf-8 -*-
"""位姿图求解器的合成数据单元测试 (有真值).
N 片沿 z 排列, 真值绝对位姿 = 相邻真值增量 (小旋转 + 平移, 含若干真实大角度跳变) 的累乘.
生成边: 相邻边 (带 σ=1° 噪声, 其中 frac_bad 比例是 ±20° 的粗大错误) + 跨度 k 的长程边
(噪声随 k 增大). 比较 链乘积 / 位姿图 的每片绝对旋转误差与中心位置误差.
用法: python -I tests/test_posegraph_synth.py [N] [frac_bad] [seed]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from vreg import posegraph as PG


def sim(rot_deg, t=(0.0, 0.0), s=1.0, c=(768.0, 768.0)):
    th = np.deg2rad(rot_deg)
    R = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    off = np.array(c) + np.array(t) - R @ np.array(c)
    return np.hstack([R, off[:, None]])


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    frac_bad = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rng = np.random.default_rng(seed)
    ref = N // 2
    secs = list(range(1, N + 1))
    # 真值: 相对增量 (后片 → 前片 方向). 相邻真值旋转 ~N(0.2°, 1°), 每 40 片一次 ~90° 的真实跳变
    true_inc = {}
    for s in secs[:-1]:
        rot = rng.normal(0.2, 1.0)
        if s % 40 == 0:
            rot += rng.choice([-90.0, 90.0, 180.0]) + rng.normal(0, 1.0)
        true_inc[(s, s + 1)] = sim(rot, (rng.normal(0, 3), rng.normal(0, 3)))
    truth = PG.chain_affine(ref, secs, {k: {"M": v} for k, v in true_inc.items()})
    edges = {}
    for k, Mt in true_inc.items():
        # 扰动作用在固定帧 (片 i 帧) 的映射结果上: M_noisy = sim(δrot, δt)·M_true
        if rng.random() < frac_bad:
            M = (sim(rng.choice([-20.0, 20.0]), rng.normal(0, 30, 2)) @ PG.to3(Mt))[:2]
        else:
            M = (sim(rng.normal(0, 1.0), rng.normal(0, 2, 2)) @ PG.to3(Mt))[:2]
        edges[k] = (M, 1.0)
    n_lr = 0
    for k in (2, 4, 8, 16, 32):
        for i in secs[:-1]:
            j = i + k
            if j > N:
                continue
            Mt = (PG.to3(truth[i]) @ np.linalg.inv(PG.to3(truth[j])))[:2]
            sig = 0.5 + 0.05 * k
            M = (sim(rng.normal(0, sig), rng.normal(0, 2 + 0.5 * k, 2)) @ PG.to3(Mt))[:2]
            edges[(i, j)] = (M, 0.9 * 0.9 / np.sqrt(k))
            n_lr += 1
    P, res, w = PG.solve_poses(secs, edges, ref)
    c = np.array([768.0, 768.0, 1.0])

    def err(A):
        r = np.array([abs((PG.rot(A[s]) - PG.rot(truth[s]) + 180) % 360 - 180) for s in secs])
        t = np.array([np.linalg.norm(A[s] @ c - truth[s] @ c) for s in secs])
        return r, t

    r_chain, t_chain = err(PG.chain_affine(ref, secs, {k: {"M": v[0]} for k, v in edges.items() if k[1] - k[0] == 1}))
    r_pose, t_pose = err(P)
    print(f"N={N}, 坏相邻边 {frac_bad:.0%}, 长程边 {n_lr}")
    for name, r, t in (("链乘积", r_chain, t_chain), ("位姿图", r_pose, t_pose)):
        print(f"  {name}: 旋转误差 中位 {np.median(r):.2f}° p90 {np.percentile(r, 90):.2f}° 最大 {r.max():.2f}° | "
              f"中心位置误差 中位 {np.median(t):.1f}px 最大 {t.max():.1f}px")
    bad = [(k, v) for k, v in res.items() if k[1] - k[0] == 1]
    bw = sorted(bad, key=lambda kv: -kv[1])[:int(len(bad) * frac_bad)]
    print(f"  残差最大的 {len(bw)} 条相邻边的最终权重: 中位 {np.median([w[k] for k, _ in bw]):.3f} "
          f"(Huber 把它们压下去了; 全部边权重中位 {np.median(list(w.values())):.3f})")


if __name__ == "__main__":
    main()
