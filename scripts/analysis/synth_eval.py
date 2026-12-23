# -*- coding: utf-8 -*-
"""已知真值实验的评测 v2 (集群 CPU).

对每个 (方法, 切片 i): 把该方法的输出切片 O_i 与 "理想输出" I_i 做 360° 全局配准 (vreg.posegraph.global_edge),
得 Q_i: 理想输出坐标 → 该方法输出坐标. 理想输出 I_i = 合成输入按已知位姿精确还原后的样子
(仍含合成时加的弹性形变, 所以 O_i 与 I_i 之间的相似变换就是该片的位姿误差, 不再混入弹性场的视在旋转):
    I_i(y) = A_i( y + e_i(S(y)) ),          S(x) = s·R·(x − c) + c + t  (施加的相似变换, truth.json + 复放的随机弹性场)
全局画布偏移 F 取参考片附近 (|i − ref| <= 10) 且配准可靠 (NCC >= 0.5) 的切片的 Q_i 逐元素中位数
(不能只用参考片: 它在弹性阶段可能被大幅非刚性形变, 自身的重配准不可靠). 位姿误差 E_i = Q_i · F⁻¹ (见 scripts/analysis/summarize_synth.py).

v1 的教训: (a) 以参考栈切片 T_i 代替 I_i, 会把合成弹性场的大尺度旋转成分 (可达 10°) 当成位姿误差;
(b) 用 "未配准输入自身的配准矩阵" 去抵消是错的 —— 那是完整的施加位姿 (随机 ~90°), 不是小量.
每任务追加一行到 analysis/assets/synth_eval/<ds>_<method>.jsonl (可续跑); 汇总见本地 scripts/analysis/summarize_synth.py.
用法: python -I scripts/analysis/synth_eval.py --workers 48 [--check]
"""
import os
import sys
import json
import argparse
import time
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path("/export/home/kongyan/vesselreg")
sys.path.insert(0, str(ROOT))

import numpy as np                      # noqa: E402
import cv2                              # noqa: E402
from vreg import posegraph as PG        # noqa: E402
from vreg.imio import imread            # noqa: E402

OUT = ROOT / "paper" / "assets" / "synth_eval"
WORK = 1536
SEED, TRANS, E_SIGMA, E_GRID, CANVAS = 20261214, 60.0, 12.0, 7, 2048
DATASETS = {"pancreas": 92, "brainA": 392, "brainB": 368}
METHODS = [
    ("elastix_e2e", "sota_bench/synth_{ds}/elastix_e2e_2048"),
    ("valis", "sota_bench/synth_{ds}/valis_2048"),
    ("dhr_e2e", "sota_bench/synth_{ds}/dhr_e2e_2048"),
    ("ours", "synth/{ds}/export_2048"),
    ("coda", "sota_bench/synth_{ds}/coda_2048"),              # CODA (Kiemen 2022) 配准核心 Python 复现, 默认尺度
    ("coda_half", "sota_bench/synth_{ds}/coda_half_2048"),    # 同上, 配准帧缩小一半 (CODA 设计的 1x 尺度)
]
_P = {}


def _init():
    cv2.setNumThreads(1)


def perturb_params(ds):
    """复放 scripts/analysis/synth_make.py 的随机数序列, 得到每片施加的 (θ, s, t, 弹性控制点). 抽样顺序必须与 scripts/analysis/synth_make.py 一致."""
    if ds in _P:
        return _P[ds]
    rng = np.random.default_rng(SEED)
    out = {}
    for d in ["pancreas", "brainA", "brainB"]:
        for i in range(1, DATASETS[d] + 1):
            th = float(rng.uniform(-180.0, 180.0))
            sc2 = float(rng.uniform(0.94, 1.06))
            t = rng.uniform(-TRANS, TRANS, 2).astype(np.float32)
            ctrl = rng.normal(0.0, E_SIGMA, (E_GRID, E_GRID, 2)).astype(np.float32)
            if d == ds:
                out[i] = (th, sc2, t, ctrl)
        if d == ds:
            break
    _P[ds] = out
    return out


def ideal_1536(ds, i):
    """理想输出 I_i (1536 px): 参考栈切片 A_i 经 "已知相似变换的逆 + 合成弹性场" 的映射."""
    th, s, t, ctrl = perturb_params(ds)[i]
    a = imread(ROOT / f"synth/{ds}/truth_2048/sec_{i:04d}.png", cv2.IMREAD_GRAYSCALE)
    a = cv2.resize(a, (WORK, WORK), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:WORK, 0:WORK].astype(np.float32)
    c = (WORK - 1) / 2.0
    k = WORK / CANVAS
    r = np.deg2rad(th)
    R = s * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], np.float32)
    Rinv = np.linalg.inv(R)
    # S(x) (1536 尺度): s·R·(x − c) + c + t·k
    sx = R[0, 0] * (xx - c) + R[0, 1] * (yy - c) + c + t[0] * k
    sy = R[1, 0] * (xx - c) + R[1, 1] * (yy - c) + c + t[1] * k
    ex = cv2.resize(ctrl[..., 0], (WORK, WORK), interpolation=cv2.INTER_CUBIC) * k
    ey = cv2.resize(ctrl[..., 1], (WORK, WORK), interpolation=cv2.INTER_CUBIC) * k
    exs = cv2.remap(ex, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    eys = cv2.remap(ey, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # scripts/analysis/synth_make.py 里采样坐标是 u + e(x), u = S⁻¹(x) 已是参考栈坐标 → 扰动图 o(x) = A(S⁻¹(x) + e(x)),
    # 理想输出 I(y) = o(S(y)) = A(y + e(S(y))): 弹性位移直接加在参考栈坐标上, 不经过 R⁻¹/s
    return cv2.remap(a, xx + exs, yy + eys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)


def _img(p):
    im = imread(p, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    if im.shape != (WORK, WORK):
        im = cv2.resize(im, (WORK, WORK), interpolation=cv2.INTER_AREA)
    return im


def _one(task):
    ds, method, sub, i = task
    o = _img(ROOT / sub.format(ds=ds) / f"sec_{i:04d}.png")
    if o is None:
        return dict(ds=ds, method=method, i=i, error="missing")
    t = ideal_1536(ds, i)
    z = np.zeros((WORK, WORK), np.uint8)
    A = {"gray": o, "tissue": (((o < 225) & (o > 10)) * 255).astype(np.uint8), "hole": z}
    B = {"gray": t, "tissue": ((((t < 225) & (t > 10))) * 255).astype(np.uint8), "hole": z}
    t0 = time.time()
    try:
        r = PG.global_edge(A, B)
        M = np.asarray(r["M"], np.float64)                # 理想输出坐标 → 方法输出坐标
        return dict(ds=ds, method=method, i=int(i), ncc=round(float(r["ncc"]), 4), overlap=round(float(r["overlap"]), 3),
                    Q=[[round(float(v), 5) for v in row] for row in M], sec=round(time.time() - t0, 1))
    except Exception as e:                                # noqa: BLE001
        return dict(ds=ds, method=method, i=i, error=str(e)[:200])


def _check(ds):
    """复放校验: (1) 用复放的参数重新生成合成输入, 与 scripts/analysis/synth_make.py 当时写下的文件逐像素比较;
    (2) 理想输出的两条等价构造 (公式 A(y + e(S(y))) 与 直接对存盘的扰动图按 S 重采样) 互相比较."""
    worst = 0.0
    for i in (1, 2, 47, DATASETS[ds] // 2, DATASETS[ds]):
        th, s, t, ctrl = perturb_params(ds)[i]
        a = imread(ROOT / f"synth/{ds}/truth_2048/sec_{i:04d}.png", cv2.IMREAD_GRAYSCALE)
        yy, xx = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)
        c = (CANVAS - 1) / 2.0
        r = np.deg2rad(th)
        R = s * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], np.float32)
        Rinv = np.linalg.inv(R)
        u = (Rinv[0, 0] * (xx - c - t[0]) + Rinv[0, 1] * (yy - c - t[1]) + c).astype(np.float32)
        v = (Rinv[1, 0] * (xx - c - t[0]) + Rinv[1, 1] * (yy - c - t[1]) + c).astype(np.float32)
        e0 = cv2.resize(ctrl, (CANVAS, CANVAS), interpolation=cv2.INTER_CUBIC)
        o = cv2.remap(a, u + e0[..., 0], v + e0[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
        ref = imread(ROOT / f"synth/{ds}/perturbed_2048/sec_{i:04d}.png", cv2.IMREAD_GRAYSCALE)
        d = float(np.abs(o.astype(np.int16) - ref.astype(np.int16)).max())
        worst = max(worst, d)
        # (2) 理想输出一致性
        k = WORK / CANVAS
        rw = np.deg2rad(th)
        Rw = s * np.array([[np.cos(rw), -np.sin(rw)], [np.sin(rw), np.cos(rw)]], np.float32)
        yyw, xxw = np.mgrid[0:WORK, 0:WORK].astype(np.float32)
        p2 = cv2.resize(ref, (WORK, WORK), interpolation=cv2.INTER_AREA)
        # 像素中心映射: 2048 → 1536 时 y_w = (y_2048 + 0.5)·k − 0.5
        X = (xxw + 0.5) / k - 0.5          # 理想输出像素 → 参考栈 2048 坐标
        Y = (yyw + 0.5) / k - 0.5
        c2 = (CANVAS - 1) / 2.0
        SX = Rw[0, 0] * (X - c2) + Rw[0, 1] * (Y - c2) + c2 + t[0]      # → 扰动画布 2048 坐标
        SY = Rw[1, 0] * (X - c2) + Rw[1, 1] * (Y - c2) + c2 + t[1]
        direct = cv2.remap(p2, (SX + 0.5) * k - 0.5, (SY + 0.5) * k - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
        form = ideal_1536(ds, i)
        m = (direct < 235) & (form < 235)
        d2 = float(np.abs(direct.astype(np.int16) - form.astype(np.int16))[m].mean())
        x1 = direct[m].astype(np.float64); x2 = form[m].astype(np.float64)
        cc = float(np.corrcoef(x1, x2)[0, 1])
        print(f"  replay check {ds} sec {i}: rot {th:+.2f} input max-abs-diff {d} | ideal: formula-vs-direct mean abs diff {d2:.2f}, NCC {cc:.4f}", flush=True)
        worst = max(worst, d, d2)
    return worst


def _rows(p):
    if not p.exists():
        return []
    out = []
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.check:
        for ds in DATASETS:
            print(f"[{ds}] replay worst max-abs-diff = {_check(ds)}", flush=True)
        return
    tasks = []
    for ds in DATASETS:
        for m, sub in METHODS:
            d = ROOT / sub.format(ds=ds)
            have = {r["i"] for r in _rows(OUT / f"{ds}_{m}.jsonl") if "Q" in r}
            n_ready = sum(1 for i in range(1, DATASETS[ds] + 1) if (d / f"sec_{i:04d}.png").exists())
            if n_ready < DATASETS[ds]:
                print(f"[{ds}/{m}] output not ready ({n_ready}/{DATASETS[ds]}), skip", flush=True)
                continue
            tasks += [(ds, m, sub, i) for i in range(1, DATASETS[ds] + 1) if i not in have]
    tasks.sort(key=lambda t: (t[0], t[1], t[3]))
    print(f"tasks: {len(tasks)}", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_one, tasks, chunksize=1):
            with (OUT / f"{r['ds']}_{r['method']}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            n += 1
            if n % 100 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} ({time.time() - t0:.0f}s) {r['ds']} {r['method']} i={r['i']} ncc={r.get('ncc')}", flush=True)
    print("evaluation rows written; run scripts/analysis/summarize_synth.py locally for the summary", flush=True)


if __name__ == "__main__":
    main()
