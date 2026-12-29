# -*- coding: utf-8 -*-
"""位姿图驱动: 长程边配准 + 全局仿射求解 (消除顺序复合的漂移).
用法 (本地/服务器通用; 调度器模式同 run_pairs: 每条边一个一次性子进程):
  长程边:  python scripts/run_pose.py edges --data <dir> --start 1 --end 392 --ks 2,4,8,16,32 \
              [--workers 16] [--kind similarity] [--python-cmd "..."]
  单条边:  python scripts/run_pose.py edges --single --data <dir> --i 20 --k 8
  求解:    python scripts/run_pose.py solve --data <dir> --start 1 --end 392 [--ref 0=自动] [--ks 2,4,8,16,32]
产物: <data>/<pairs_subdir>_lr/edge_XXXX_YYYY.npz (M: 后片帧→前片帧, ncc_init/ncc_scan/ncc, overlap, dth, mi_ok, kind)
      <data>/<pairs_subdir>_lr/poses.npz      (secs, P: ref 帧 → 片 s 帧的 2x3, 每片一个) —— run_stack 自动使用
      第二轮 (--init pose --force): 用第一轮位姿图解做初值重算长程边 (链上坏对不再带偏初值), 再 solve
"""
import os
import sys
import json
import shlex
import signal
import argparse
import subprocess
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from vreg import posegraph as PG


def _blank(data_dir, sec):
    from vreg.imio import imread
    import cv2
    t = imread(Path(data_dir) / f"sec_{sec:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    return t is None or (t > 0).sum() == 0


PAIRS_SUBDIR = "pairs"          # 片对子目录 (--pairs-subdir), 与 run_pairs/run_stack 一致


def write_adjacent_cache(data_dir, sub="pairs_lr"):
    """把相邻对的 (i, j, M) 存成一个小 npz, 子进程秒读 (否则每个子进程都要开 391 个 npz)."""
    pairs = PG.load_pair_affine(Path(data_dir) / PAIRS_SUBDIR)
    keys = sorted(pairs)
    out = Path(data_dir) / sub
    out.mkdir(exist_ok=True, parents=True)
    np.savez(str(out / "_adjacent.npz"), i=np.array([k[0] for k in keys]), j=np.array([k[1] for k in keys]),
             M=np.array([pairs[k]["M"] for k in keys]))
    return pairs


def do_edge(data_dir, i, k, work, kind, init="chain", sub="pairs_lr"):
    """(i, i+k) 长程边: 初值 → 局部扫描 → MI 精化 → 写 npz. 返回状态行.
    init: chain = 链乘积 (第一轮); pose = 上一轮位姿图解的相对变换 P_i·P_{i+k}⁻¹ (第二轮, 链上若有坏对,
    链初值会被带偏几十度, 局部扫描救不回来; 位姿图初值不受影响);
    global = 360° 全局搜索 (PG.global_edge, 不用任何初值): 切片逐片随机摆放、相邻对 1/4 不可靠的栈 (brainB),
    断点两侧整块差几十到一百多度, 链/位姿初值的 ±45° 窗口里没有真解."""
    out = Path(data_dir) / sub / f"edge_{i:04d}_{i+k:04d}.npz"
    if out.exists():
        return "skip"
    adj = Path(data_dir) / sub / "_adjacent.npz"
    if adj.exists():
        z = np.load(str(adj))
        pairs = {(int(a_), int(b_)): {"M": M, "span": int(b_ - a_)} for a_, b_, M in zip(z["i"], z["j"], z["M"])}
    else:
        pairs = PG.load_pair_affine(Path(data_dir) / PAIRS_SUBDIR)
    j = i + k
    if init == "global":
        if _blank(data_dir, i) or _blank(data_dir, j):
            return "blank"
        from run_pairs import load_work
        A = load_work(data_dir, i, work)
        B = load_work(data_dir, j, work)
        r = PG.global_edge(A, B)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out), M=r["M"].astype(np.float64), ncc=r["ncc"], ncc_init=r["ncc_top1"],
                 ncc_scan=r["ncc_scan"], overlap=r["overlap"], dth=r["dth"], kind=r["kind"],
                 mi_ok=r["mi_ok"], span=k, init=init)
        return (f"k={k:2d} ncc {r['ncc_top1']:.3f}→{r['ncc_scan']:.3f}→{r['ncc']:.3f} ov={r['overlap']:.2f} "
                f"dth={r['dth']:+5.1f}° mi={r['mi_ok']} rank={r['rank']} rot={PG.rot(r['M']):+7.1f}°")
    if init == "pose":
        z = np.load(str(Path(data_dir) / (PAIRS_SUBDIR + "_lr") / "poses.npz"))   # 位姿图总在主目录
        P = {int(s): p for s, p in zip(z["secs"], z["P"])}
        if i not in P or i + k not in P:
            return "nOPose"
        M0 = (PG.to3(P[i]) @ np.linalg.inv(PG.to3(P[i + k])))[:2]
    else:
        M0, jj = PG.chain_M(pairs, i, k)
        if jj != j:
            return "broken"                      # 跨接后对不上号
    if M0 is None:
        return "broken"                          # 链断
    if _blank(data_dir, i) or _blank(data_dir, j):
        return "blank"
    from run_pairs import load_work
    A = load_work(data_dir, i, work)
    B = load_work(data_dir, j, work)
    r = PG.refine_edge(A, B, M0, kind=kind)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out), M=r["M"].astype(np.float64), ncc=r["ncc"], ncc_init=r["ncc_init"],
             ncc_scan=r["ncc_scan"], overlap=r["overlap"], dth=r["dth"], kind=r["kind"],
             mi_ok=r["mi_ok"], span=k, init=init)
    return (f"k={k:2d} ncc {r['ncc_init']:.3f}→{r['ncc_scan']:.3f}→{r['ncc']:.3f} "
            f"ov={r['overlap']:.2f} dth={r['dth']:+5.1f}° mi={r['mi_ok']} rot={PG.rot(r['M']):+7.1f}°")


def run_one_subprocess(python_cmd, script, args, timeout, env):
    cmd = python_cmd + ["-I", script] + args
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", env=env,
                         start_new_session=(os.name == "posix"))
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            else:
                p.kill()
        except (ProcessLookupError, PermissionError):
            pass
        p.communicate()
        return -9, "timeout", ""
    lines = [l for l in (out or "").splitlines() if l.strip()]
    return p.returncode, (lines[-1] if lines else ""), (err or "").strip().splitlines()[-1:] or [""]


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.time()

    def log(self, i, k, msg):
        with self.lock:
            print(f"[{time.time()-self.t0:6.0f}s {i:4d}+{k:2d}] {msg}", flush=True)


def scheduler_job(python_cmd, script, data, i, k, work, kind, init, sub, timeout, env, st):
    args = ["edges", "--single", "--data", data, "--i", str(i), "--k", str(k),
            "--kind", kind, "--init", init, "--sub", sub,
            "--pairs-subdir", PAIRS_SUBDIR, "--work", str(work)]
    for attempt in range(2):
        rc, line, errtail = run_one_subprocess(python_cmd, script, args, timeout, env)
        if rc == 0 and line:
            st.log(i, k, line)
            return
        st.log(i, k, f"attempt{attempt+1} rc={rc} '{line or (errtail or [''])[0][:120]}'")
    st.log(i, k, "FAILED (无产物)")


def cmd_edges(a):
    if a.single:
        import cv2
        cv2.setNumThreads(max(1, a.threads))
        msg = do_edge(a.data, a.i, a.k, a.work, a.kind, a.init, a.sub)
        print(msg, flush=True)
        return
    ks = [int(x) for x in a.ks.split(",")]
    if a.end is None:
        ap.error("批量模式需要 --end (末片序号)")
    write_adjacent_cache(a.data, a.sub)
    lr = Path(a.data) / a.sub
    jobs = []
    for k in ks:
        for i in range(a.start, a.end - k + 1, a.step):
            f = lr / f"edge_{i:04d}_{i+k:04d}.npz"
            if f.exists() and not a.force:
                continue
            if a.force and f.exists():
                f.unlink()
            jobs.append((i, k))
    print(f"待跑 {len(jobs)} 条边 (ks={ks}, init={a.init}), workers={a.workers}, kind={a.kind}", flush=True)
    python_cmd = shlex.split(os.path.expanduser(a.python_cmd)) if a.python_cmd else [sys.executable]
    script = str(Path(__file__).resolve())
    env = dict(os.environ)
    env.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", str(a.threads))
    env.setdefault("OMP_NUM_THREADS", str(a.threads))
    env["PYTHONIOENCODING"] = "utf-8"      # 子进程 stdout 统一 utf-8 (中文 Windows 管道默认 GBK)
    st = Stats()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(scheduler_job, python_cmd, script, a.data, i, k, a.work, a.kind, a.init,
                          a.sub, a.timeout, env, st) for i, k in jobs]
        for f in futs:
            f.result()
    print(f"完成, 用时 {time.time()-st.t0:.0f}s", flush=True)


def cmd_solve(a):
    pairs = PG.load_pair_affine(Path(a.data) / a.pairs_subdir)
    if a.end is None:                                    # 默认取最大片号
        a.end = max(max(i, j) for i, j in pairs)
    lr = PG.load_edges(Path(a.data) / a.sub)
    secs = list(range(a.start, a.end + 1))
    ref = a.ref if a.ref else secs[len(secs) // 2]
    ks = set(int(x) for x in a.ks.split(","))
    edges = {}
    for (i, j), p in pairs.items():
        # 相邻边权重: 低置信降级对打折; 粗对齐 NCC 低的 "ok" 对同样不可全信 (ncc<0.3 的对实测能偏十几度)
        base = 1.0 if p["lowconf"] == 0 else (0.3 if p["fallback"] in (1, 2) else 0.1)
        conf = float(np.clip(p["ncc"] / 0.6, 0.15, 1.0)) if p["ncc"] > 0 else 0.15
        edges[(i, j)] = (p["M"], base * conf)
    n_adj = len(edges)
    for (i, j), e in lr.items():
        if j - i not in ks:
            continue
        w = max(e["overlap"], 0.0) * float(np.clip(e["ncc"], 0, 1)) / np.sqrt(max(j - i, 1))
        edges[(i, j)] = (e["M"], w)
    print(f"边: 相邻 {n_adj}, 长程 {len(edges) - n_adj}, ref={ref}", flush=True)
    t0 = time.time()
    P, res, w = PG.solve_poses(secs, edges, ref, huber=a.huber, method=a.solver)
    print(f"求解[{a.solver}] {time.time()-t0:.1f}s, 连通 {len(P)}/{len(secs)} 片; 预筛剔除 {PG.LAST_SCREEN['dropped']} 条边, "
          f"为孤立片放回 {len(PG.LAST_SCREEN['rescued'])} 条; 尺度离谱归一的片: {PG.LAST_SCREEN['scale_fixed']}", flush=True)
    if PG.LAST_SCREEN.get("trans_w"):
        print("平移边权重 (跨度:权重): " + " ".join(f"{k}:{v:g}" for k, v in PG.LAST_SCREEN["trans_w"].items()), flush=True)
    if "angle_res" in PG.LAST_SCREEN:
        ar = np.array(list(PG.LAST_SCREEN["angle_res"].values()))
        print(f"角度残差: 中位 {np.median(np.abs(ar)):.2f}° p90 {np.percentile(np.abs(ar), 90):.2f}°; "
              f"角度离群 (>{45}°) 的边 {len(PG.LAST_SCREEN['rot_outliers'])} 条", flush=True)
    # 残差按跨度统计
    for k in sorted(set(j - i for (i, j) in res)):
        v = np.array([r for (i, j), r in res.items() if j - i == k])
        print(f"  k={k:2d}: n={len(v):3d} 残差 中位 {np.median(v):5.1f} p90 {np.percentile(v, 90):5.1f} max {v.max():6.1f} px")
    worst = sorted(res.items(), key=lambda kv: -kv[1])[:a.show]
    for (i, j), r in worst:
        src = "lr" if (i, j) in lr else "adj"
        print(f"  最差: ({i},{j}) {src} 残差 {r:6.1f} px 权重 {w[(i, j)]:.2f}")
    # 漂移: 位姿图 vs 纯链
    chain = {} if a.no_chain else PG.chain_affine(ref, secs, pairs)
    rows = PG.drift_rows(P, chain, ref, (a.work / 2, a.work / 2))
    out = Path(a.data) / a.sub
    out.mkdir(exist_ok=True)
    ss = np.array([r[0] for r in rows])
    # --poses-name: 同一批边可以解出多个变体 (如 VREG_TRANS_W 不同) 互不覆盖; 默认仍是 poses.npz
    sfx = "" if a.poses_name == "poses" else "_" + a.poses_name
    np.savez(str(out / f"poses{sfx}.npz"), secs=ss, P=np.array([P[s] for s in ss]), ref=ref)
    with open(out / f"edges_summary{sfx}.csv", "w", encoding="utf-8-sig") as f:
        f.write("i,j,k,ncc,overlap,residual_px,weight\n")
        for (i, j) in sorted(res):
            e = lr.get((i, j))
            f.write(f"{i},{j},{j-i},{e['ncc'] if e else ''},{e['overlap'] if e else ''},"
                    f"{res[(i,j)]:.2f},{w[(i,j)]:.3f}\n")
    d = np.array([[r[3], r[4], r[5]] for r in rows])
    ok = np.isfinite(d[:, 0])
    if ok.any():
        print(f"漂移 (位姿图 − 链, {ok.sum()} 片): Δrot 端点 {d[ok,0][0]:+.1f}° / {d[ok,0][-1]:+.1f}°, "
              f"|Δrot| 最大 {np.nanmax(np.abs(d[:,0])):.1f}° | Δscale 范围 [{np.nanmin(d[:,1]):+.3f}, {np.nanmax(d[:,1]):+.3f}] | "
              f"中心位移 最大 {np.nanmax(d[:,2]):.0f}px")
    print("每 20 片 (sec, rot, scale, Δrot, Δscale, Δc):")
    for r in rows[::20] + [rows[-1]]:
        print("  " + " ".join(f"{x:+8.2f}" if isinstance(x, float) else f"{x:4d}" for x in r))
    json.dump({"ref": ref, "n_edges": len(edges), "n_pose": len(P), "trans_w": os.environ.get("VREG_TRANS_W", "")},
              open(out / f"poses_meta{sfx}.json", "w"))
    print(f"→ {out / f'poses{sfx}.npz'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["edges", "solve"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--ks", default="2,4,8,16,32", help="长程边的跨度")
    ap.add_argument("--kind", default="similarity", choices=["affine", "similarity", "rigid"])
    ap.add_argument("--init", default="chain", choices=["chain", "pose", "global"],
                    help="长程边的初值来源: chain/pose = ±45° 局部扫描; global = 360° 全局搜索")
    ap.add_argument("--force", action="store_true", help="重算已存在的长程边")
    ap.add_argument("--step", type=int, default=1, help="起点片号步长 (验证边抽样时用 3-4)")
    ap.add_argument("--pairs-subdir", default="pairs", help="片对子目录 (与 run_pairs 一致)")
    ap.add_argument("--sub", default=None, help="边/位姿图输出子目录 (默认 <pairs_subdir>_lr; 留出跨度验证时用别名)")
    ap.add_argument("--poses-name", default="poses", help="solve 输出文件名 (不含 .npz); 变体实验用, 如 poses_k1")
    ap.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--i", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--k", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--work", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--python-cmd", default=None)
    ap.add_argument("--ref", type=int, default=0)
    ap.add_argument("--huber", type=float, default=10.0, help="鲁棒损失的尺度 δ (px), cauchy")
    ap.add_argument("--solver", default="rot", choices=["rot", "lin"],
                    help="rot = 旋转优先 (默认; 断点处整块偏 180° 也能解); lin = 旧的全线性求解器 (对照)")
    ap.add_argument("--show", type=int, default=15)
    ap.add_argument("--no-chain", action="store_true")
    a = ap.parse_args()
    global PAIRS_SUBDIR
    PAIRS_SUBDIR = a.pairs_subdir
    if a.sub is None:
        a.sub = a.pairs_subdir + "_lr"
    (cmd_edges if a.cmd == "edges" else cmd_solve)(a)


if __name__ == "__main__":
    main()
