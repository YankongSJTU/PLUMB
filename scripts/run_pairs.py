# -*- coding: utf-8 -*-
"""
批量相邻片对配准驱动 (本地/服务器通用).
用法:
  批量(调度器): python scripts/run_pairs.py --data <dir> --start 1 --end 703 \
                    [--workers 20] [--timeout 900] [--retries 1] \
                    [--python-cmd "/path/to/python"]
  单对(子进程): python scripts/run_pairs.py --single --data <dir> --i 20
数据目录约定: sec_XXXX_gray.png, sec_XXXX_tissue.png, sec_XXXX_hole.png
输出: <data>/<pairs-subdir>/pair_XXXX_YYYY.npz  (空白片自动跨接 i→i+2; --pairs-subdir 默认 pairs)

单对流程 (register_pair_AB):
  ① 粗对齐 coarse_pair: 360°/15° IoU 扫描 (相位相关定平移) → IoU 峰 ∪ 模糊灰度 NCC 峰 (默认开)
     → 各自细扫 → 候选按 NCC 择优 → blob 匹配 + RANSAC 门控
  ①' 仿射精化 (默认开): 粗对齐的前 N 个候选 (--n-cand, 默认 3) 各做 ±45° NCC 扫描 (0.5°) + MI similarity,
     带验收 (与长程边同一套), 取最终 NCC 最高的; 再重做 blob 匹配/内点筛选. npz 里记 ncc_coarse→ncc, drot_refine
  ② 血管对应点 → BSpline  ③ Mattes MI BSpline (组织内采样)
  低置信对只保留仿射 (见 _do_pair).

批量模式是纯调度器: 每对在一个一次性子进程里执行, 从根上规避 SimpleITK
线程池在长驻 pool worker 里的偶发自旋死锁 (GPU6 上曾整池挂死 15h)。
单对超时 (subprocess timeout, 杀进程组) 自动重试; 重试仍失败写 identity
兜底 npz (lowconf=1) 保持链完整。子进程线程数上限由 --threads 控制
(默认 3, 避免 workers×64 线程的超额订阅)。
"""
import os
import sys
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

PAIRS_SUBDIR = "pairs"      # 片对输出子目录 (--pairs-subdir): 对比不同粗对齐设置时并存两套片对


def _pdir(data_dir):
    return Path(data_dir) / PAIRS_SUBDIR


def load_work(data_dir, sec, work=1536):
    import cv2
    from vreg.imio import imread
    gray = imread(Path(data_dir) / f"sec_{sec:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    h, w = gray.shape
    s = work / max(h, w)
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t = imread(Path(data_dir) / f"sec_{sec:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    ho = imread(Path(data_dir) / f"sec_{sec:04d}_hole.png", cv2.IMREAD_GRAYSCALE)
    t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) if t is not None else np.zeros_like(g)
    ho = cv2.resize(ho, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) if ho is not None else np.zeros_like(g)
    hh, ww = g.shape
    ys, xs = np.nonzero(t)
    c = (ys.mean(), xs.mean()) if len(ys) else (hh / 2, ww / 2)
    off = (int(work / 2 - c[1]), int(work / 2 - c[0]))
    def place(a, fill):
        out = np.full((work, work), fill, np.uint8)
        x0, y0 = off
        x1, y1 = x0 + a.shape[1], y0 + a.shape[0]
        if x1 <= 0 or y1 <= 0 or x0 >= work or y0 >= work:
            return out
        out[max(0, y0):min(y1, work), max(0, x0):min(x1, work)] = \
            a[max(0, -y0):min(a.shape[0], work - y0), max(0, -x0):min(a.shape[1], work - x0)]
        return out
    return {"gray": place(g, 240), "tissue": place(t, 0), "hole": place(ho, 0)}


def _refine_adj_enabled():
    import os
    return os.environ.get("VREG_REFINE_ADJ", "1") != "0"


def _elastic_enabled():
    """VREG_NO_ELASTIC=1 / --no-elastic: 相邻对只做仿射 (跳过 landmark + MI BSpline, 省掉 ~80% 的单对时间).
    逐对弹性场沿链复合时要么被平滑抹掉 (σ=40, brainA 实测比纯仿射还差) 要么噪声 √N 累积; 最终弹性场
    由 run_refine.py 的 groupwise 估计 (--init affine 不用逐对 u), 这种用法下逐对 MI 阶段是白算."""
    import os
    return os.environ.get("VREG_NO_ELASTIC", "0") != "1"


def _n_cand():
    """相邻对仿射精化评估的粗对齐候选数 (VREG_N_CAND / --n-cand, 默认 3; 1 = 只精化首选候选的旧行为)."""
    import os
    return int(os.environ.get("VREG_N_CAND", "3"))


def register_pair_AB(A, B):
    import cv2
    from vreg.coarse import coarse_pair, rotation_candidates
    from vreg import elastic as EL
    from vreg import posegraph as PG
    h, w = A["gray"].shape
    c = None
    if _refine_adj_enabled() and _n_cand() > 1:
        # 多候选精化 (2026-12-11): 粗对齐的前 N 个候选 (IoU 峰 ∪ NCC 峰) 各走一遍 ±45° NCC 扫描 + MI 精化
        # (带验收), 取最终 NCC 最高的. 只精化首选候选时, 真解若排在别的候选里 (brainB: 切片随机摆放, 近圆
        # 轮廓的 IoU/NCC 峰排序不可靠, 1/4 的相邻对首选是错的), ±45° 窗口够不着 → LOWCONF/MINROT.
        cands = rotation_candidates(A["tissue"], B["tissue"], A["gray"], B["gray"])
        best = None
        for (M0, iou0, ncc0) in cands[:_n_cand()]:
            if iou0 < 0.15:
                continue
            r = PG.refine_edge(A, B, M0, kind="similarity")
            if best is None or r["ncc"] > best[1]["ncc"]:
                best = (ncc0, r)
        if best is not None:
            c = coarse_pair(A, B, M_override=best[1]["M"])      # blob 匹配 / 内点筛选; 旋转可信度按最终 NCC
            c["ncc_coarse"] = float(best[0])
            c["drot_refine"] = float(PG.rot(c["M"]) - PG.rot(cands[0][0]))
            c["mi_ok"] = best[1]["mi_ok"]
    if c is None:
        c = coarse_pair(A, B)
        if _refine_adj_enabled() and c["dice"] >= 0.20:
            # 仿射精化 (与长程边同一套): 粗对齐结果附近 ±45° 的模糊灰度 NCC 扫描 (0.5°) + MI similarity,
            # 带验收 (NCC 不降 / Δrot≤5° / 尺度 0.9-1.1). 粗对齐的 15° 粗扫 + 2° 细扫精度不够, 且近圆脑片上
            # IoU 定不了旋转; 实测 brainA 相邻对粗旋转能错 20° (长程边从同一初值出发能到 NCC 0.94-0.96).
            r = PG.refine_edge(A, B, c["M"], kind="similarity")
            if abs(PG.rot(r["M"]) - PG.rot(c["M"])) > 0.05 or np.linalg.norm(r["M"][:, 2] - c["M"][:, 2]) > 0.5:
                c0 = c
                c = coarse_pair(A, B, M_override=r["M"])      # 用精化后的 M 重做 blob 匹配 / 内点筛选
                c["ncc_coarse"] = float(c0["ncc"])
                c["drot_refine"] = float(PG.rot(c["M"]) - PG.rot(c0["M"]))
                c["mi_ok"] = r["mi_ok"]
    M = c["M"]
    B_w = cv2.warpAffine(B["gray"], M, (w, h))
    mB = ((cv2.warpAffine((B["tissue"] > 0).astype(np.uint8) * 255, M, (w, h)) > 0) &
          (cv2.warpAffine((B["hole"] > 0).astype(np.uint8) * 255, M, (w, h)) == 0)).astype(np.uint8) * 255
    fA = ((A["tissue"] > 0) & (A["hole"] == 0)).astype(np.uint8) * 255
    ptsB_w = (M[:, :2] @ c["ptsB"].T + M[:, 2:3]).T if len(c["ptsB"]) else np.zeros((0, 2))
    u_lm = EL.landmark_bspline_u(c["ptsA"], ptsB_w, (h, w))
    if u_lm is not None:
        B_w1 = EL.warp_by_disp(B_w, u_lm)
        mB1 = EL.warp_by_disp(mB, u_lm, interp=cv2.INTER_NEAREST, border=0)
    else:
        B_w1, mB1 = B_w, mB
    u_mi = None
    if _elastic_enabled():
        u_mi, _ = EL.mi_bspline_u(A["gray"], B_w1, fA, mB1)   # 失败返回 None (跳过 MI)
    us = [EL.affine_u(M, (h, w)), u_lm if _elastic_enabled() else None, u_mi]
    us = [u for u in us if u is not None]
    out = us[0]
    for u in us[1:]:
        out = EL.compose_u(out, u)
    return M, out.astype(np.float32), c


def _do_pair(args):
    """单对: 载入→(跨接判定)→配准→写 npz. 返回 (i, 状态行)."""
    data_dir, i, work = args
    out1 = _pdir(data_dir) / f"pair_{i:04d}_{i+1:04d}.npz"
    out2 = _pdir(data_dir) / f"pair_{i:04d}_{i+2:04d}.npz"
    if out1.exists() or out2.exists():
        return (i, "skip")
    A = load_work(data_dir, i, work)
    if A is None or A["tissue"].sum() == 0:
        return (i, "blankA")
    B = load_work(data_dir, i + 1, work)
    if B is None or B["tissue"].sum() == 0:
        B = load_work(data_dir, i + 2, work)      # i+1 空白 → 跨接 i+2
        j = i + 2
        if B is None or B["tissue"].sum() == 0:
            return (i, "blank")
    else:
        j = i + 1
    out = _pdir(data_dir) / f"pair_{i:04d}_{j:04d}.npz"
    try:
        M, u, c = register_pair_AB(A, B)
    except Exception as e:
        return (i, f"error: {e}")
    # 低置信降级: 内点过少 / 完全对不上 / 旋转选择不可信 (NCC<0.2: 内容反相关或不相关,
    # 碎片片的机会匹配会让内点数虚高) → 仅仿射 (防垃圾弹性场)
    # 注: 碎片片 mask dice 天然低 (内容不同), 不作为主判据
    trusted = bool(c.get("rot_trusted", 1))
    no_overlap = c["dice"] < 0.20            # 组织 mask 几乎不重叠 (碎片片): 任何对齐证据都不可靠
    lowconf = (c["n_inlier"] < 15) or (c["dice"] < 0.10) or (not trusted) or no_overlap
    fallback = 0
    if lowconf:
        from vreg import elastic as EL
        fallback = 1 if trusted else 2      # 2 = 旋转不可信 (M = 多候选精化里 NCC 最高的; --n-cand 1 时为最小旋转候选)
        if no_overlap:
            # IoU/相位相关给出的平移是垃圾 (中心可偏几百 px), 小重叠区的 NCC 也是噪声;
            # 退回 identity (load_work 已把质心对齐)
            fallback = 3
            M = np.float32([[1, 0, 0], [0, 1, 0]])
        u = EL.affine_u(M, u.shape[:2])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out), M=M, u=u, dice=c["dice"],
                        n_match=c["n_match"], n_inlier=c["n_inlier"],
                        n_lm=len(c["ptsA"]), lowconf=int(lowconf), span=j - i,
                        ncc=c.get("ncc", 0.0), resid_med=c.get("resid_med", 99.0),
                        ransac_used=c.get("ransac_used", 0), fallback=fallback,
                        ncc_coarse=c.get("ncc_coarse", c.get("ncc", 0.0)),
                        drot_refine=c.get("drot_refine", 0.0), rot_trusted=int(bool(c.get("rot_trusted", 1))))
    tag = "BRIDGE " if j == i + 2 else ""
    return (i, f"{'LOWCONF ' if lowconf else 'ok '}{tag}d={c['dice']:.2f} ncc={c.get('ncc_coarse', 0):.2f}→{c.get('ncc', 0):.2f} "
                f"drot={c.get('drot_refine', 0):+.1f} "
                f"inl={c['n_inlier']}{'' if not fallback else (' IDENTITY' if fallback == 3 else (' UNTRUST' if fallback == 2 else ' AFFINE'))}")


# ---------------- 调度器 (批量模式) ----------------

def pair_done(data_dir, i):
    out1, out2 = (_pdir(data_dir) / f"pair_{i:04d}_{k:04d}.npz" for k in (i + 1, i + 2))
    return out1.exists() or out2.exists()


def write_fallback(data_dir, i, work):
    """兜底: identity 仿射 + 零位移场, lowconf=1, 保持栈链完整."""
    out = _pdir(data_dir) / f"pair_{i:04d}_{i+1:04d}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out), M=np.float32([[1, 0, 0], [0, 1, 0]]),
                        u=np.zeros((work, work, 2), np.float32), dice=0.0,
                        n_match=0, n_inlier=0, n_lm=0, lowconf=1, span=1)


def run_one_subprocess(python_cmd, script, data, i, work, timeout, env):
    """一次性子进程跑 --single; 返回 (rc, 末行stdout, stderr尾). 超时杀进程组."""
    cmd = python_cmd + ["-I", script, "--single", "--data", data,
                        "--i", str(i), "--work", str(work), "--pairs-subdir", PAIRS_SUBDIR]
    # 中文 Windows 上子进程 stdout 默认 GBK, 父进程按 utf-8 解码会抛异常 → 状态行丢失被当成失败重试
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
        out, err = p.communicate()
        return -9, (out or "").strip(), (err or "").strip()
    lines = [l for l in (out or "").splitlines() if l.strip()]
    return p.returncode, (lines[-1] if lines else ""), (err or "").strip().splitlines()[-1:] or [""]


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.ok = self.low = self.skip = self.err = self.blank = self.fall = 0

    def log(self, i, msg):
        with self.lock:
            if msg.startswith("ok"):
                self.ok += 1
            elif msg.startswith("LOWCONF"):
                self.low += 1
            elif msg.startswith("skip"):
                self.skip += 1
            elif msg.startswith("blank"):
                self.blank += 1
            elif msg.startswith("FALLBACK"):
                self.fall += 1
            else:
                self.err += 1
            print(f"[{time.time()-self.t0:6.0f}s {i:4d}] {msg}", flush=True)


def scheduler_job(python_cmd, script, data, i, work, timeout, retries, env, stats):
    for attempt in range(retries + 1):
        rc, line, errtail = run_one_subprocess(python_cmd, script, data, i, work, timeout, env)
        if rc == 0 and line:
            stats.log(i, line)
            return
        stats.log(i, f"attempt{attempt+1} rc={rc} '{line or (errtail or [''])[0][:120]}'")
    write_fallback(data, i, work)
    stats.log(i, f"FALLBACK identity (rc={rc}, retries={retries})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--i", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)                     # 对 (start..end-1, +1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work", type=int, default=1536)
    ap.add_argument("--pairs-subdir", default="pairs", help="片对输出子目录 (如 pairs_ncc)")
    ap.add_argument("--timeout", type=int, default=900, help="单对子进程秒上限")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--threads", type=int, default=3, help="子进程 ITK/OMP 线程上限")
    ap.add_argument("--no-ncc-peaks", action="store_true",
                    help="关闭粗对齐的 NCC 峰候选 (默认开; 退回纯 IoU 峰)")
    ap.add_argument("--no-refine-adj", action="store_true",
                    help="关闭相邻对的仿射精化 (NCC 局部扫描 + MI similarity; 默认开)")
    ap.add_argument("--no-elastic", action="store_true",
                    help="相邻对只做仿射, 跳过 landmark + MI BSpline (弹性场全交给 run_refine 的 groupwise; 快 ~5 倍)")
    ap.add_argument("--n-cand", type=int, default=3,
                    help="相邻对仿射精化评估的粗对齐候选数 (默认 3; 1 = 只精化首选候选的旧行为)")
    ap.add_argument("--python-cmd", default=None,
                    help="interpreter used for the per-pair subprocesses, default sys.executable")
    a = ap.parse_args()
    global PAIRS_SUBDIR
    PAIRS_SUBDIR = a.pairs_subdir
    os.environ["VREG_NCC_PEAKS"] = "0" if a.no_ncc_peaks else os.environ.get("VREG_NCC_PEAKS", "1")   # 子进程继承
    os.environ["VREG_REFINE_ADJ"] = "0" if a.no_refine_adj else os.environ.get("VREG_REFINE_ADJ", "1")
    if a.no_elastic:
        os.environ["VREG_NO_ELASTIC"] = "1"
    os.environ["VREG_N_CAND"] = str(a.n_cand)                 # 子进程继承

    if a.single:                                          # 子进程模式
        if a.i is None:
            ap.error("--single 需要 --i")
        # OpenCV 默认按机器核数开线程池 (64), 与 ITK 的线程上限无关; 几十个子进程并发时
        # 总线程数会撞 ulimit -u (GPU6: 4096) → fork 失败 / segfault
        import cv2
        cv2.setNumThreads(max(1, a.threads))
        _, msg = _do_pair((a.data, a.i, a.work))
        print(msg, flush=True)
        sys.exit(3 if msg.startswith("error") else 0)

    if a.start is None or a.end is None:
        ap.error("批量模式需要 --start/--end")

    python_cmd = (shlex.split(os.path.expanduser(a.python_cmd)) if a.python_cmd
                  else [sys.executable])
    script = str(Path(__file__).resolve())
    env = dict(os.environ)
    env.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", str(a.threads))
    env.setdefault("OMP_NUM_THREADS", str(a.threads))
    env["PYTHONIOENCODING"] = "utf-8"

    tasks = [i for i in range(a.start, a.end) if not pair_done(a.data, i)]
    n_skip = (a.end - a.start) - len(tasks)
    print(f"待跑 {len(tasks)} 对 (skip {n_skip}), workers={a.workers}, "
          f"timeout={a.timeout}s, threads/child={a.threads}", flush=True)
    stats = Stats()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(scheduler_job, python_cmd, script, a.data, i, a.work,
                          a.timeout, a.retries, env, stats) for i in tasks]
        for f in futs:
            f.result()
    print(f"完成 ok={stats.ok} lowconf={stats.low} skip={stats.skip} "
          f"blank={stats.blank} fallback={stats.fall} err={stats.err} "
          f"用时 {time.time()-stats.t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
