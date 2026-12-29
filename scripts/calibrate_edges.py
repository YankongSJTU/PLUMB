# -*- coding: utf-8 -*-
"""长程边平移的跨度系统偏差校准 (2026-12-28): 每个跨度 k, 计算 边 − 链乘积 在 B 片组织质心处的位移向量 (A 帧),
取二维中位数 b_k (所有边同方向的系统分量; 随机游走的链各段方向不同, 中位数≈0), 每条边的平移减去 alpha·b_k → 新边目录.
前列腺: 边−链 96% 同向, |b_k| ~1 px/片×k (landmark 证明链更准: 359 vs 1119 µm); brainA: 链漂是随机游走, 向量中位数小.
用法: python -I scripts/calibrate_edges.py <data_dir> [--sub pairs_g_lr] [--out pairs_g_cal] [--alpha 1.0] [--pairs-subdir pairs_mc] [--ks 2,4,8,16,32]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (vreg 包与 run_pairs.py 都在这里)
from vreg import posegraph as PG  # noqa: E402
from run_pairs import load_work  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--sub", default="pairs_g_lr")
    ap.add_argument("--out", default=None)
    ap.add_argument("--alpha", default="auto", help="扣除比例: 数字 (0=不动, 1=全扣) 或 auto = 按同向占比门控 (≥0.95 全扣, ≤0.75 不扣, 之间线性)")
    ap.add_argument("--pairs-subdir", default="pairs_mc")
    ap.add_argument("--ks", default="2,4,8,16,32")
    ap.add_argument("--apply-model", default=None, help="不重新估计, 把已有 bias_model.json 应用到 --sub (如 pairs_g_lr_val) → --out")
    A = ap.parse_args()
    data = Path(A.data).resolve()
    if A.apply_model:
        apply_model(A.apply_model, data, A.sub, A.out or (A.sub + "_cal"))
        return
    out = data / (A.out or (A.sub + "_cal"))
    out.mkdir(exist_ok=True)
    pairs = PG.load_pair_affine(data / A.pairs_subdir)
    ks = [int(x) for x in A.ks.split(",")]
    cent = {}

    def c_of(s):
        if s not in cent:
            w = load_work(str(data), s, 1536)
            ys, xs = np.nonzero(w["tissue"]) if w is not None else (None, None)
            cent[s] = None if ys is None or len(xs) == 0 else np.array([xs.mean(), ys.mean(), 1.0])
        return cent[s]

    files = sorted((data / A.sub).glob("edge_*.npz"))
    by_k = {k: [] for k in ks}
    for f in files:
        i, j = (int(x) for x in f.stem.split("_")[1:3])
        if j - i in by_k:
            by_k[j - i].append((f, i, j))
    bias, alpha_k, raw_bias, agree, n_k = {}, {}, {}, {}, {}
    print(f"{'k':>3s} {'n':>5s} {'b_x':>7s} {'b_y':>7s} {'|b|':>6s} {'同向占比':>7s} {'|b|/k':>6s} {'alpha':>6s}")
    for k in ks:
        D = []
        for f, i, j in by_k[k]:
            c = c_of(j)
            Mc, jj = PG.chain_M(pairs, i, k)
            if c is None or Mc is None or jj != j:
                continue
            Me = np.load(str(f))["M"]
            d = (PG.to3(Me) @ c - PG.to3(Mc) @ c)[:2]
            D.append(d)
        if len(D) < 5:
            print(f"{k:3d} {len(D):5d}  (链不完整, 不校准)")
            bias[k] = raw_bias[k] = np.zeros(2)
            alpha_k[k] = 0.0
            agree[k], n_k[k] = 0.0, 0
            continue
        D = np.array(D)
        b = np.median(D, axis=0)
        frac_dir = float(((D * b).sum(1) > 0).mean())        # 与 b 夹角 < 90° 的边占比 (系统偏差 → 接近 1; 链随机漂移 → ~0.5–0.7)
        if A.alpha == "auto":
            al = float(np.clip((frac_dir - 0.75) / (0.95 - 0.75), 0.0, 1.0))
        elif A.alpha == "gate":
            al = 1.0 if frac_dir >= 0.75 else 0.0
        else:
            al = float(A.alpha)
        raw_bias[k], agree[k], n_k[k] = b, frac_dir, len(D)
        bias[k] = al * b
        alpha_k[k] = al
        print(f"{k:3d} {len(D):5d} {b[0]:+7.1f} {b[1]:+7.1f} {np.linalg.norm(b):6.1f} {frac_dir:7.2f} {np.linalg.norm(b) / k:6.2f} {al:6.2f}")
    n = 0
    for k in ks:
        for f, i, j in by_k[k]:
            z = dict(np.load(str(f)))
            z["M"] = z["M"].astype(np.float64)
            z["M"][:, 2] -= bias[k]
            z["tshift_cal"] = -np.asarray(bias[k])
            np.savez(str(out / f.name), **z)
            n += 1
    import json
    json.dump({"alpha": A.alpha, "source": A.sub, "pairs": A.pairs_subdir,
               "spans": {str(k): {"b": [float(x) for x in raw_bias[k]], "applied": [float(x) for x in bias[k]],
                                  "agree": agree[k], "n": n_k[k]} for k in ks}},
              open(out / "bias_model.json", "w"), indent=1)
    print(f"→ {out.name}: {n} 条边, alpha={A.alpha}; 偏差模型 {out / 'bias_model.json'}")


def apply_model(model_path, data, sub, out):
    """把已估计的跨度偏差模型 (bias_model.json) 应用到另一个边目录 (如留出验证边 pairs_g_lr_val):
    跨度不在模型里的按 b(k)/k 在相邻已知跨度间线性插值 (偏差 ∝ k). 验证边与求解边同一估计器, 偏差相同, 应一起校准."""
    import json
    data = Path(data).resolve()
    model = json.load(open(model_path))
    spans = sorted(int(k) for k in model["spans"])
    bk = {k: np.array(model["spans"][str(k)]["applied"]) / k for k in spans}   # 每片偏差

    def b_of(k):
        if k in bk:
            return bk[k] * k
        lo = max([s for s in spans if s < k], default=None)
        hi = min([s for s in spans if s > k], default=None)
        if lo is None or hi is None:                       # 外推: 用最近的已知跨度
            s = lo if hi is None else hi
            return bk[s] * k
        w = (k - lo) / (hi - lo)
        return ((1 - w) * bk[lo] + w * bk[hi]) * k
    out = data / out
    out.mkdir(exist_ok=True)
    n = 0
    for f in sorted((data / sub).glob("edge_*.npz")):
        i, j = (int(x) for x in f.stem.split("_")[1:3])
        b = b_of(j - i)
        z = dict(np.load(str(f)))
        z["M"] = z["M"].astype(np.float64)
        z["M"][:, 2] -= b
        z["tshift_cal"] = -b
        np.savez(str(out / f.name), **z)
        n += 1
    print(f"→ {out.name}: {n} 条边按 {Path(model_path).name} 校准 (k=6/12/24 → b = "
          + ", ".join(f"{np.round(b_of(k), 1).tolist()}" for k in (6, 12, 24)) + ")")


if __name__ == "__main__":
    main()
