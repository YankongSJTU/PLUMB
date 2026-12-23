# -*- coding: utf-8 -*-
"""全局一致性审计 (方法无关): 对每种方法的输出栈, 取跨度 d=12 / 24 的切片对 (k, k+d), 用与管线同一套
360° 全局配准 (vreg.posegraph.global_edge, 不用任何初值) 估计两片在 "公共对齐画布" 里仍然残留的相对位姿.

一个全局连贯的栈, 相隔 12 / 24 片的切片在公共画布中应当几乎重合 → 残差位姿接近单位变换;
顺序链方法会把漂移留在输出里 → 残差随跨度增大. 与本方法内部用的 "留出验证边" (Table 4) 同一口径.

每个任务把一行 JSON 追加到 analysis/assets/consistency/<ds>_<method>.jsonl (可续跑).
用法 (集群 CPU, 48 核约 50 分钟):
  sbatch --partition=cpu --cpus-per-task=48 --time=3:00:00 slurm/vreg_job.sh \
      ${VREG_PY:-venv/bin/python -I} scripts/analysis/audit_consistency.py --workers 48
"""
import os
import sys
import json
import argparse
import time
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path("/export/home/kongyan/vesselreg")
sys.path.insert(0, str(ROOT))

import numpy as np                      # noqa: E402
import cv2                              # noqa: E402
from vreg import posegraph as PG        # noqa: E402
from vreg.imio import imread            # noqa: E402

OUT = ROOT / "paper" / "assets" / "consistency"
WORK = 1536
SPANS = (12, 24)

DATASETS = {
    "pancreas": dict(bench="sota_bench/pancreas", rel="pancreas", step=2),
    "brainA": dict(bench="sota_bench/brainA", rel="brainA", step=8),
    "brainB": dict(bench="sota_bench/brainB", rel="brainB/sections_v5", step=8),
}
METHODS = [
    ("raw", "{bench}/raw_2048"),
    ("elastix_e2e", "{bench}/elastix_e2e_2048"),
    ("valis", "{bench}/valis_2048"),
    ("dhr_e2e", "{bench}/dhr_e2e_2048"),
    ("pose", "{bench}/pose_2048"),
    ("stack_gw", "{rel}/export_2048"),
    ("elastix_gw", "{bench}/elastix_gw_2048"),
    ("ants_gw", "{bench}/ants_gw_2048"),
    ("dhr_gw", "{bench}/dhr_gw_2048"),
    ("stack_hr", "{rel}/export_hr_2048"),
    ("ours", "{rel}/export_hr_vsal_2048"),
]

def _init():
    import faulthandler
    import sys as _sys
    faulthandler.enable(file=_sys.stderr)
    cv2.setNumThreads(1)


def _load_pair(d, secs, k, dd):
    """只读当前这一对切片 (不缓存整栈: 48 个 worker 各缓存一份 392×1536² 的 brainA 栈会被 cgroup OOM 杀掉)."""
    ims = []
    for i in (k, k + dd):
        im = imread(Path(d) / f"sec_{secs[i]:04d}.png", cv2.IMREAD_GRAYSCALE)
        if im is None:
            return None
        if im.shape != (WORK, WORK):
            im = cv2.resize(im, (WORK, WORK), interpolation=cv2.INTER_AREA)
        ims.append(im)
    return ims


def _one(task):
    ds, cfg, method, sub, secs, k, d = task
    pr = _load_pair(ROOT / sub.format(bench=cfg["bench"], rel=cfg["rel"]), secs, k, d)
    if pr is None:
        return dict(ds=ds, method=method, k=k, d=d, error="missing")
    z = np.zeros((WORK, WORK), np.uint8)
    A = {"gray": pr[0], "tissue": (((pr[0] < 225) & (pr[0] > 10)) * 255).astype(np.uint8), "hole": z}
    B = {"gray": pr[1], "tissue": (((pr[1] < 225) & (pr[1] > 10)) * 255).astype(np.uint8), "hole": z}
    t0 = time.time()
    try:
        r = PG.global_edge(A, B)
    except Exception as e:                                   # noqa: BLE001
        return dict(ds=ds, method=method, k=k, d=d, error=str(e)[:200])
    M = np.asarray(r["M"], np.float64)
    ring = float(np.linalg.norm(_S @ PG.to3(M).T - _S, axis=1).mean())   # 环上平均位置残差 (px @1536)
    ctr = float(np.linalg.norm((PG.to3(M) @ np.array([768.0, 768.0, 1.0]))[:2] - 768.0))
    s_ = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    return dict(ds=ds, method=method, k=int(k), sec_k=int(secs[k]), sec_j=int(secs[k + d]), d=int(d),
                rot=round(PG.rot(M), 3), ring=round(ring, 2), center=round(ctr, 2), scale=round(s_, 4),
                ncc=round(float(r["ncc"]), 4), overlap=round(float(r["overlap"]), 3),
                mi_ok=int(r["mi_ok"]), rank=int(r["rank"]), sec=round(time.time() - t0, 1))


_S = PG._samples()      # 环上采样点 (中心 + 半径 350 / 600 各 6 点), 与位姿图验证同一组


def _done_keys(p):
    keys = set()
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if "error" not in r:
                    keys.add((r["k"], r["d"]))
            except ValueError:
                continue
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="调试: 每个数据集只跑前 N 个任务")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for ds, cfg in DATASETS.items():
        ours = ROOT / f"{cfg['rel']}/export_hr_vsal_2048"
        secs = sorted(int(p.stem.split("_")[1]) for p in ours.glob("sec_[0-9][0-9][0-9][0-9].png"))
        n = len(secs)
        for method, sub in METHODS:
            p = OUT / f"{ds}_{method}.jsonl"
            have = _done_keys(p)
            for d in SPANS:
                for k in range(0, n - d, cfg["step"]):
                    if (k, d) not in have:
                        tasks.append((ds, cfg, method, sub, secs, k, d))
        if a.limit:
            break
    if a.limit:
        tasks = tasks[:a.limit]
    tasks.sort(key=lambda t: (t[0], t[2]))          # 同一栈的任务连在一起, 复用缓存
    print(f"tasks: {len(tasks)}", flush=True)
    files = {}
    t0 = time.time()
    n_done = 0
    # spawn: 每个 worker 是全新解释器, 不继承父进程的 cv2 / SimpleITK 线程状态.
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_one, tasks, chunksize=1):
            files.setdefault((r["ds"], r["method"]), open(OUT / f"{r['ds']}_{r['method']}.jsonl", "a", encoding="utf-8"))
            files[(r["ds"], r["method"])].write(json.dumps(r) + "\n")
            files[(r["ds"], r["method"])].flush()
            n_done += 1
            if n_done % 50 == 0 or n_done == len(tasks):
                print(f"  {n_done}/{len(tasks)} ({time.time() - t0:.0f}s) last: {r['ds']} {r['method']} "
                      f"k={r['k']} d={r['d']} rot={r.get('rot')} ring={r.get('ring')} ncc={r.get('ncc')}", flush=True)
    for f in files.values():
        f.close()

    # ---- 汇总: 公共切片对集合 = 在 "仅全局位姿" 栈 (未做弹性, 无模糊偏差) 上配准可靠的那些对 (ncc >= 0.30),
    #      所有方法在同一组对上统计, 避免各方法自身 ncc 筛选带来的选择偏差.
    def _rows(ds, method):
        p = OUT / f"{ds}_{method}.jsonl"
        if not p.exists():
            return []
        return [r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()) if "error" not in r]

    summ = {}
    for ds in DATASETS:
        pose_rows = _rows(ds, "pose")
        valid = {(r["k"], r["d"]) for r in pose_rows if r["ncc"] >= 0.30}
        for method, _ in METHODS:
            rows = _rows(ds, method)
            for d in SPANS:
                rr = [r for r in rows if r["d"] == d and (r["k"], r["d"]) in valid]
                if not rr:
                    continue
                own = [r for r in rr if r["ncc"] >= 0.30]

                def st(rs, key, fn=np.abs):
                    v = np.array([fn(r[key]) for r in rs]) if rs else np.array([np.nan])
                    return round(float(np.nanmedian(v)), 2), round(float(np.nanpercentile(v, 90)), 2)

                summ.setdefault(ds, {}).setdefault(method, {})[f"d{d}"] = {
                    "n_common": len(rr), "n_own_ok": len(own),
                    "rot_med": st(rr, "rot")[0], "rot_p90": st(rr, "rot")[1],
                    "ring_med": st(rr, "ring", lambda x: x)[0], "ring_p90": st(rr, "ring", lambda x: x)[1],
                    "rot_med_ok": st(own, "rot")[0], "rot_p90_ok": st(own, "rot")[1],
                    "ring_med_ok": st(own, "ring", lambda x: x)[0], "ring_p90_ok": st(own, "ring", lambda x: x)[1],
                    "ncc_med": round(float(np.median([r["ncc"] for r in rr])), 3),
                }
    (OUT.parent / "consistency_summary.json").write_text(json.dumps(summ, indent=1))
    for ds, mm in summ.items():
        print(f"=== {ds}: residual pose of sections d apart in each method output (common pairs; median / p90) ===", flush=True)
        for method, v in mm.items():
            print(f"  {method:12s} " + " | ".join(
                f"d{d}: rot {v[f'd{d}']['rot_med']}/{v[f'd{d}']['rot_p90']}° ring {v[f'd{d}']['ring_med']}/{v[f'd{d}']['ring_p90']}px "
                f"(n={v[f'd{d}']['n_common']}, own-ok {v[f'd{d}']['n_own_ok']})"
                for d in SPANS if f"d{d}" in v), flush=True)


if __name__ == "__main__":
    main()
