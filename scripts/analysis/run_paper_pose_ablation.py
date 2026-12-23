# -*- coding: utf-8 -*-
"""论文 Table 2: 全局位姿图 2×2 因子分解 + 纯链基线统一评测脚本.
在全部 3 个数据集 (pancreas, brainA, brainB/sections_v5) 上, 用同一套独立留出 360° 全局搜索验证边
(pairs_g_lr_val, k=6/12/24, ncc >= min_ncc) 评测 6 种配置:
  A0_raw:          恒等 (无配准)
  A1_chain:        相邻对 pairs_mc 顺序链式复合 (无长程边/无位姿图)
  A2_chainLR_lin:  链初值长程边 (pairs_chain_lr) + 线性 (a,b) 求解器
  A3_chainLR_rot:  链初值长程边 (pairs_chain_lr) + 旋转优先求解器
  A4_globalLR_lin: 360° 全局搜索长程边 (pairs_g_lr) + 线性 (a,b) 求解器
  A5_globalLR_rot: 360° 全局搜索长程边 (pairs_g_lr) + 旋转优先求解器 (Ours Full)

输出: <out_dir>/table2_pose_ablation.json 及 Markdown 汇总表.
"""
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import posegraph as PG


def to3(M):
    return np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])


def ring_err(Md, Mc, rings=((350.0, 6), (600.0, 6))):
    S = PG._samples(rings)
    return float(np.linalg.norm(S @ to3(Md).T - S @ to3(Mc).T, axis=1).mean())


def build_edges_dict(pairs, lr, ks=(2, 4, 8, 16, 32)):
    ks_set = set(ks)
    edges = {}
    for (i, j), p in pairs.items():
        base = 1.0 if p["lowconf"] == 0 else (0.3 if p["fallback"] in (1, 2) else 0.1)
        conf = float(np.clip(p["ncc"] / 0.6, 0.15, 1.0)) if p["ncc"] > 0 else 0.15
        edges[(i, j)] = (p["M"], base * conf)
    for (i, j), e in lr.items():
        if j - i not in ks_set:
            continue
        w = max(e["overlap"], 0.0) * float(np.clip(e["ncc"], 0.0, 1.0)) / np.sqrt(max(j - i, 1))
        edges[(i, j)] = (e["M"], w)
    return edges


def eval_pose_on_val(P_dict, val_edges, min_ncc=0.4):
    ks = sorted({j - i for (i, j) in val_edges})
    by_k = {k: [] for k in ks}
    for (i, j), e in sorted(val_edges.items()):
        if e["ncc"] < min_ncc or i not in P_dict or j not in P_dict:
            continue
        rel = (to3(P_dict[i]) @ np.linalg.inv(to3(P_dict[j])))[:2]
        re = ring_err(e["M"], rel)
        drot = abs((PG.rot(e["M"]) - PG.rot(rel) + 180.0) % 360.0 - 180.0)
        by_k[j - i].append((re, drot))
    out = {}
    all_re, all_dr = [], []
    for k in ks:
        arr = np.array(by_k[k], dtype=np.float64) if by_k[k] else np.zeros((0, 2))
        if len(arr):
            out[f"k{k}"] = {
                "n": int(len(arr)),
                "ring_med": round(float(np.median(arr[:, 0])), 2),
                "ring_p90": round(float(np.percentile(arr[:, 0], 90)), 2),
                "drot_med": round(float(np.median(arr[:, 1])), 2),
                "drot_p90": round(float(np.percentile(arr[:, 1], 90)), 2),
            }
            all_re.extend(arr[:, 0].tolist())
            all_dr.extend(arr[:, 1].tolist())
    out["all"] = {
        "n": int(len(all_re)),
        "ring_med": round(float(np.median(all_re)), 2) if all_re else float("nan"),
        "ring_p90": round(float(np.percentile(all_re, 90)), 2) if all_re else float("nan"),
        "drot_med": round(float(np.median(all_dr)), 2) if all_dr else float("nan"),
        "drot_p90": round(float(np.percentile(all_dr, 90)), 2) if all_dr else float("nan"),
    }
    return out


def run_dataset(name: str, data_dir: Path, start: int, end: int, min_ncc: float = 0.4):
    print(f"\n================ Table 2 位姿图消融: {name} ({data_dir}) ================", flush=True)
    pairs = PG.load_pair_affine(data_dir / "pairs_mc")
    lr_global = PG.load_edges(data_dir / "pairs_g_lr")
    lr_chain = PG.load_edges(data_dir / "pairs_chain_lr") if (data_dir / "pairs_chain_lr").exists() else {}
    val_edges = PG.load_edges(data_dir / "pairs_g_lr_val")

    secs = list(range(start, end + 1))
    ref = secs[len(secs) // 2]
    I23 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64)

    sols = {}
    sols["A0_raw"] = {s: I23 for s in secs}
    sols["A1_chain"] = PG.chain_affine(ref, secs, pairs)

    if lr_chain:
        e_ch = build_edges_dict(pairs, lr_chain)
        P_cl, _, _ = PG.solve_poses(secs, e_ch, ref, huber=10.0, method="lin")
        sols["A2_chainLR_lin"] = P_cl
        P_cr, _, _ = PG.solve_poses(secs, e_ch, ref, huber=10.0, method="rot")
        sols["A3_chainLR_rot"] = P_cr

    e_gl = build_edges_dict(pairs, lr_global)
    P_gl, _, _ = PG.solve_poses(secs, e_gl, ref, huber=10.0, method="lin")
    sols["A4_globalLR_lin"] = P_gl
    P_gr, _, _ = PG.solve_poses(secs, e_gl, ref, huber=10.0, method="rot")
    sols["A5_globalLR_rot"] = P_gr

    # 统一在所有方案都有解的验证边公共集合上评估 (防止缺片干扰)
    common_secs = set(secs)
    for nm, P in sols.items():
        common_secs &= set(P.keys())
    val_filtered = {k: v for k, v in val_edges.items() if k[0] in common_secs and k[1] in common_secs}

    results = {}
    print(f"独立 360° 留出验证边 (ncc >= {min_ncc}, 公共连通片 {len(common_secs)}/{len(secs)}):")
    print(f"{'配置':18s} | {'k=6 med/p90':>15s} | {'k=12 med/p90':>15s} | {'k=24 med/p90':>15s} | {'All med/p90 px':>16s} | {'All Δrot med/p90':>16s}")
    print("-" * 108)
    for nm, P in sols.items():
        ev = eval_pose_on_val(P, val_filtered, min_ncc=min_ncc)
        results[nm] = ev
        def fmt_k(kk):
            d = ev.get(f"k{kk}")
            return f"{d['ring_med']:6.1f}/{d['ring_p90']:6.1f}" if d else "      n/a      "
        da = ev["all"]
        print(f"{nm:18s} | {fmt_k(6):>15s} | {fmt_k(12):>15s} | {fmt_k(24):>15s} | "
              f"{da['ring_med']:7.1f}/{da['ring_p90']:7.1f} | {da['drot_med']:6.2f}°/{da['drot_p90']:6.2f}°",
              flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/export/home/kongyan/vesselreg")
    ap.add_argument("--out", default="/export/home/kongyan/vesselreg/paper_ablation/table2_pose_ablation.json")
    ap.add_argument("--min-ncc", type=float, default=0.4)
    a = ap.parse_args()
    root = Path(a.root)
    all_res = {}
    for nm, rel, s, e in [
        ("pancreas", "pancreas", 1, 92),
        ("brainA", "brainA", 1, 392),
        ("brainB", "brainB/sections_v5", 1, 370),
    ]:
        all_res[nm] = run_dataset(nm, root / rel, s, e, min_ncc=a.min_ncc)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_res, indent=2, default=float))
    print(f"\n已保存 → {out}", flush=True)


if __name__ == "__main__":
    main()
