# -*- coding: utf-8 -*-
"""组内一致性精化 (groupwise): 弹性场的不累积估计.

顺序复合的弹性残差是逐对 MI 弹性场 (真形变 + 过拟合噪声) 的累加, 噪声按 √N 随机游走; 为了压住它,
compose_all 每步对残差做空间平滑 (smooth_sigma=40) 并限幅 —— 连血管尺度的真实形变也一起抹掉了.
这里换一种估计方式: 每片单独对 "邻居已对齐图像的加权平均" (模板) 做一次 MI BSpline 增量配准:
  - 模板由前后各 Kg 片 (不含自己) 在 ref 帧平均得到, 解剖上就是该片应有的样子 (比单片更干净);
  - 每片的增量场直接从 "该片 vs 模板" 估计, 不沿链累加 → 误差不累积, 不需要平滑/限幅;
  - 迭代 passes 轮 (Jacobi): 每轮所有片同时向邻居共识移动一步, 收敛到局部一致.
共模的慢漂移 (整段一起偏) 这一步看不见, 由位姿图 (run_pose.py) 的长程边负责: 仿射看全局, 弹性看局部.

用法 (调度器模式, 每片一个一次性子进程; 断点续跑: 已有增量的片跳过):
  python scripts/run_refine.py --data <dir> --start 1 --end 392 [--passes 2] [--neigh 2] [--workers 16]
子进程: python scripts/run_refine.py --single --vol <npy> --vmask <npy> --i <k> --neigh 195,197 --w .5,1 --out <npz>
产物: <data>/stack_gw/{aligned_vol.npy, raw_vol.npy, qc_*.png, stats.json, grids/sec_XXXX.npz}
      grids 存 float32 采样网格 (ref 帧位置 → 片帧位置), 供原分辨率导出用.
"""
import os
import sys
import json
import time
import argparse
import subprocess
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from vreg import stackwise as SW
from vreg import posegraph as PG
from vreg import elastic as EL
from vreg import qc as QC
from vreg import hires as HR
from vreg.imio import imread, imwrite
import run_stack as RS


def ncc_masked(a, b, m, blur=4.0):
    if m.sum() < 5000:
        return np.nan
    x = cv2.GaussianBlur(a.astype(np.float32), (0, 0), blur)[m]
    y = cv2.GaussianBlur(b.astype(np.float32), (0, 0), blur)[m]
    x = x - x.mean(); y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else 0.0


def do_job(a):
    """子进程: 第 k 片 vs 邻居模板 → 增量 u (ref 帧, A'(x) = A(x+u(x)))."""
    vol = np.load(a.vol, mmap_mode="r")
    vm = np.load(a.vmask, mmap_mode="r")
    neigh = [int(x) for x in a.neigh_list.split(",") if x]
    ws = [float(x) for x in a.w.split(",")]
    shape = vol[a.i].shape
    num = np.zeros(shape, np.float64)
    den = np.zeros(shape, np.float64)
    for j, wj in zip(neigh, ws):
        v = np.asarray(vm[j]) > 0
        num += wj * np.where(v, np.asarray(vol[j], np.float64), 0.0)
        den += wj * v
    valid = den > 0.5 * sum(ws)
    if valid.sum() < 20000:
        return "notemplate"
    T = np.clip(num / np.maximum(den, 1e-6), 0, 255).astype(np.uint8)
    A = np.asarray(vol[a.i])
    V = np.asarray(vm[a.i]) > 0
    m0 = valid & V
    n0 = ncc_masked(T, A, m0)
    shrink = tuple(int(x) for x in a.shrink.split(","))
    u, stop = EL.mi_bspline_u(T, A, valid.astype(np.uint8) * 255, V.astype(np.uint8) * 255,
                              mesh=a.mesh, iters=a.mi_iters, sampling=a.sampling, shrink=shrink)
    if u is None:
        np.savez(a.out, ok=0, stop=str(stop))
        return f"mi_failed {str(stop)[:60]}"
    mag = np.linalg.norm(u, axis=-1)
    p99 = float(np.percentile(mag[V], 99))
    over = mag > a.max_inc                                 # 逐像素限幅 (只压超限处, 不整体缩小)
    if over.any():
        u = u * (a.max_inc / np.maximum(mag, 1e-6))[..., None]
    A2 = EL.warp_by_disp(A, u, border=240)
    V2 = EL.warp_by_disp(V.astype(np.uint8) * 255, u, interp=cv2.INTER_NEAREST, border=0) > 0
    n1 = ncc_masked(T, A2, valid & V2)
    if n1 < n0 - 0.01:                                     # MI 跑飞 (与长程边的验收同理): 丢弃该增量
        np.savez(a.out, ok=0, ncc0=n0, ncc1=n1, p99=p99, stop=str(stop))
        return f"REJECT ncc {n0:.3f}→{n1:.3f} |u|p99={p99:.0f}px"
    np.savez(a.out, u=u.astype(np.float32), ncc0=n0, ncc1=n1, p99=p99, ok=1, stop=str(stop))
    return f"ncc {n0:.3f}→{n1:.3f} |u|p99={min(p99, a.max_inc):.0f}px" + (" (clipped)" if over.any() else "")


def run_one_subprocess(python_cmd, args, timeout, env):
    p = subprocess.Popen(python_cmd + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", env=env,
                         start_new_session=(os.name == "posix"))
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                import signal
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            else:
                p.kill()
        except (ProcessLookupError, PermissionError):
            pass
        p.communicate()
        return -9, "timeout", ""
    lines = [l for l in (out or "").splitlines() if l.strip()]
    return p.returncode, (lines[-1] if lines else ""), (err or "").strip().splitlines()[-1:] or [""]


def load_volumes(data, secs, work):
    """work=1536: 原来的工作画布; work=3072: 原生分辨率重采的 2× 画布 (vreg/hires.py, 摆位是 1536 的精确 2 倍,
    1536 的采样网格直接 ×2 就能用). 其它值走 1536 的老路径."""
    vol, tmask = [], []
    for s in secs:
        if work == 3072:
            sec = HR.load_x2(data, s, 1536)
            g = sec["gray"] if sec is not None else None
            t = sec["tissue"] if sec is not None else None
        else:
            g = RS.load_gray(data, s, work)
            t = RS._load_mask(data, s, work)
        vol.append(g if g is not None else np.full((work, work), 240, np.uint8))
        tmask.append(t if t is not None else np.zeros((work, work), np.uint8))
    return np.stack(vol), np.stack(tmask)


def fine_adj_ncc(vol, secs, blur=1.5):
    """相邻片组织内 NCC (细尺度 blur, 画布像素单位) 的中位数 —— 2× 画布上衡量细胞/血管级对齐."""
    vals = []
    for k in range(len(secs) - 1):
        A, B = vol[k], vol[k + 1]
        m = (A < 225) & (B < 225)
        if m.sum() < 5000:
            continue
        x = cv2.GaussianBlur(A.astype(np.float32), (0, 0), blur)[m]
        y = cv2.GaussianBlur(B.astype(np.float32), (0, 0), blur)[m]
        x = x - x.mean(); y = y - y.mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        if den > 0:
            vals.append(float((x * y).sum() / den))
    return float(np.median(vals)) if vals else float("nan")


def render(vol_raw, tmask, grids):
    vol_al = np.full(vol_raw.shape, 240, np.uint8)
    vol_valid = np.zeros(vol_raw.shape, np.uint8)
    for k, g in enumerate(grids):
        if g is None:
            vol_al[k] = vol_raw[k]
            vol_valid[k] = tmask[k]
            continue
        vol_al[k] = cv2.remap(vol_raw[k], g[..., 0], g[..., 1], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=240)
        vol_valid[k] = cv2.remap(tmask[k], g[..., 0], g[..., 1], cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return vol_al, vol_valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--ref", type=int, default=0)
    ap.add_argument("--work", type=int, default=1536)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--out-subdir", default="stack_gw", help="输出子目录 (不同设置对比时用别名)")
    ap.add_argument("--force-restart", action="store_true", help="设置变了仍续用本目录: 清掉旧增量文件")
    ap.add_argument("--neigh", type=int, default=2, help="模板取前后各几片")
    ap.add_argument("--mesh", type=int, default=6, help="BSpline 基础网格 (末层细化 4x → 间距 64px)")
    ap.add_argument("--mi-iters", type=int, default=100)
    ap.add_argument("--sampling", type=float, default=0.02)
    ap.add_argument("--shrink", default="4,2,1")
    ap.add_argument("--max-inc", type=float, default=40.0, help="单轮增量 p99 限幅 (px)")
    ap.add_argument("--smooth", type=float, default=10.0, help="增量场空间平滑 sigma (px), 0 关闭")
    ap.add_argument("--pairs-subdir", default="pairs", help="片对子目录 (与 run_pairs 一致)")
    ap.add_argument("--poses", default=None, help="位姿图 npz (默认自动用 <data>/<pairs_subdir>_lr/poses.npz; 变体实验时指定)")
    ap.add_argument("--init", default="chain", choices=["chain", "affine", "grids"],
                    help="起点: chain = 位姿图/链仿射 + 链弹性残差 (平滑限幅); affine = 纯仿射; "
                         "grids = 已有的 1536 采样网格 (--init-grids, 默认 <data>/stack_gw/grids), 用于在其上做 2× 精化")
    ap.add_argument("--init-grids", default=None, help="init=grids 时的网格目录 (grid_XXXX.npz, 1536 画布约定)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--python-cmd", default=None)
    ap.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--vol", help=argparse.SUPPRESS)
    ap.add_argument("--vmask", help=argparse.SUPPRESS)
    ap.add_argument("--i", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--neigh-list", dest="neigh_list", help=argparse.SUPPRESS)
    ap.add_argument("--w", default="", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.single:
        cv2.setNumThreads(max(1, a.threads))
        print(do_job(a), flush=True)
        return

    data = Path(a.data)
    out = data / a.out_subdir
    out.mkdir(exist_ok=True, parents=True)
    # 断点续跑依赖已有的增量文件: 设置变了就必须换输出目录 (或 --force-restart 清掉旧增量)
    sig = {k: getattr(a, k) for k in ("pairs_subdir", "passes", "neigh", "mesh", "mi_iters", "sampling",
                                      "shrink", "max_inc", "smooth", "init", "ref", "start", "work", "init_grids")}
    mf = out / "meta.json"
    if mf.exists() and json.loads(mf.read_text()) != sig:
        if a.force_restart:
            for d in out.glob("inc_it*"):
                for f_ in d.glob("*.npz"):
                    f_.unlink()
        else:
            sys.exit(f"设置与 {mf} 里的不一致 —— 旧: {mf.read_text()} / 新: {json.dumps(sig)}; 换 --out-subdir 或加 --force-restart")
    mf.write_text(json.dumps(sig))
    if a.init == "affine":
        pairs = PG.load_pair_affine(data / a.pairs_subdir)          # 轻量 (不读 u 位移场)
    else:
        pairs = SW.load_pairs(data / a.pairs_subdir)
    if a.end is None:
        a.end = max(j for _, j in pairs)
    secs = list(range(a.start, a.end + 1))
    ref = a.ref if a.ref else secs[len(secs) // 2]
    pfile = Path(a.poses) if a.poses else data / (a.pairs_subdir + "_lr") / "poses.npz"
    poses = RS.load_poses(pfile) if pfile.exists() else None
    print(f"ref={ref}, 位姿图: {pfile.name if poses else '无 (纯链)'}, init={a.init}, passes={a.passes}, neigh=±{a.neigh}", flush=True)

    t0 = time.time()
    vol_raw, tmask = load_volumes(data, secs, a.work)
    X = np.stack(np.meshgrid(np.arange(a.work), np.arange(a.work)), axis=-1).astype(np.float32)
    if a.init == "grids":
        # 从已有的 1536 采样网格出发 (通常是 run_refine 1536 的结果), 在 2× 画布上继续做 groupwise 精化.
        # 2× 画布的摆位是 1536 的精确 2 倍, 所以网格直接按 G2(x) = 2·G(x/2) 放大.
        gd = Path(a.init_grids) if a.init_grids else data / "stack_gw" / "grids"
        grids_d = {}
        for s in secs:
            f = gd / f"grid_{s:04d}.npz"
            if f.exists():
                g = np.load(str(f))["grid"].astype(np.float32)
                grids_d[s] = HR.grid_x2(g) if a.work != g.shape[0] else g
        print(f"起点网格 {gd}: {len(grids_d)} 片 (画布 {a.work})", flush=True)
    elif a.init == "affine":
        # 纯仿射起点: 弹性场全部由 groupwise 估计, 不带入任何链累积量 (也不用读逐对 u)
        if poses:
            grids_d = {s: SW._affine_apply(poses[s].astype(np.float32), X) for s in secs if s in poses}
        else:
            ch = PG.chain_affine(ref, secs, pairs)
            grids_d = {s: SW._affine_apply(ch[s].astype(np.float32), X) for s in secs if s in ch}
    else:
        grids_d = SW.build_grids(ref, secs, pairs, (a.work, a.work), anchor_sigma=0.0 if poses else 5.0,
                                 poses=poses)
    grids = [grids_d.get(s) for s in secs]
    reached = {s for s in secs if s in grids_d}

    import shlex
    python_cmd = (shlex.split(os.path.expanduser(a.python_cmd)) if a.python_cmd else [sys.executable])
    script = str(Path(__file__).resolve())
    env = dict(os.environ)
    env.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", str(a.threads))
    env.setdefault("OMP_NUM_THREADS", str(a.threads))
    env["PYTHONIOENCODING"] = "utf-8"      # 子进程 stdout 统一 utf-8 (中文 Windows 管道默认 GBK)

    history = []
    for it in range(a.passes + 1):
        if it > 0:
            np.save(out / "vol_al_it.npy", vol_al)        # 子进程用 mmap 读邻居
            np.save(out / "vol_valid_it.npy", vol_valid)
            fvol, fvm = str(out / "vol_al_it.npy"), str(out / "vol_valid_it.npy")
            inc_dir = out / f"inc_it{it - 1}"
            inc_dir.mkdir(exist_ok=True)
            jobs = []
            for k, s in enumerate(secs):
                f = inc_dir / f"inc_{s:04d}.npz"
                if f.exists():
                    continue
                neigh = [(k + d, max(1.0, a.neigh + 0.5 - abs(d))) for d in range(-a.neigh, a.neigh + 1)
                         if d != 0 and 0 <= k + d < len(secs) and secs[k + d] in reached and grids[k] is not None]
                if len(neigh) < 2:
                    continue
                args = ["-I", script, "--single", "--vol", fvol, "--vmask", fvm, "--i", str(k),
                        "--neigh-list", ",".join(str(j) for j, _ in neigh),
                        "--w", ",".join(f"{w:g}" for _, w in neigh), "--out", str(f),
                        "--mesh", str(a.mesh), "--mi-iters", str(a.mi_iters),
                        "--sampling", str(a.sampling), "--shrink", a.shrink,
                        "--max-inc", str(a.max_inc), "--threads", str(a.threads)]
                jobs.append((s, f, args))
            print(f"[pass {it}] 待跑 {len(jobs)} 片, workers={a.workers}", flush=True)
            lock = threading.Lock()
            t1 = time.time()
            n_done = [0]

            def job(s, f, args):
                for attempt in range(2):
                    rc, line, err = run_one_subprocess(python_cmd, args, a.timeout, env)
                    if rc == 0 and f.exists():
                        break
                with lock:
                    n_done[0] += 1
                    if n_done[0] % 25 == 0 or rc != 0:
                        print(f"  [{time.time()-t1:5.0f}s {n_done[0]:3d}/{len(jobs)}] sec {s}: {line or (err or [''])[0][:100]}", flush=True)
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                list(ex.map(lambda j: job(*j), jobs))
            # 应用增量
            mags = []
            for k, s in enumerate(secs):
                f = inc_dir / f"inc_{s:04d}.npz"
                if not f.exists():
                    continue
                z = np.load(str(f))
                if int(z["ok"]) != 1:
                    continue
                u = z["u"].astype(np.float32)
                if a.smooth > 0:
                    u = cv2.GaussianBlur(u, (0, 0), a.smooth, borderType=cv2.BORDER_REFLECT)
                mags.append(float(np.percentile(np.linalg.norm(u, axis=-1), 99)))
                mp = X + u
                grids[k] = cv2.remap(grids[k], mp[..., 0], mp[..., 1], cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
            print(f"[pass {it}] 增量 |u|p99 中位 {np.median(mags) if mags else 0:.1f}px 最大 {max(mags) if mags else 0:.1f}px, "
                  f"{time.time()-t1:.0f}s", flush=True)
        vol_al, vol_valid = render(vol_raw, tmask, grids)
        st = RS.qc_stats(vol_raw, vol_al, secs, reached, ref)
        row = {"pass": it, "ncc_med": st["adj_ncc_aligned_med"], "by_depth": st["adj_ncc_by_depth"]}
        if a.work == 3072:
            # 2× 画布: 细尺度 NCC (blur 1.5 @3072, 细胞/血管级) + 降回 1536 后的 NCC (blur 4, 与 1536 的结果可比)
            fine = fine_adj_ncc(vol_al, secs, 1.5)
            ds = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_al])
            ds_raw = None
            if it == 0:
                ds_raw = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_raw])
            st15 = RS.qc_stats(ds_raw if ds_raw is not None else ds, ds, secs, reached, ref)
            row.update(fine=fine, ncc1536=st15["adj_ncc_aligned_med"])
            if it == 0:
                row["fine_raw"] = fine
                row["ncc1536_raw"] = st15["adj_ncc_raw_med"]
            history.append(row)
            h0 = history[0]
            print(f"[pass {it}] 细尺度 NCC(blur1.5@3072) {fine:.4f} (起点 {h0.get('fine_raw', float('nan')):.4f}); "
                  f"降到 1536 后 NCC(blur4) {st15['adj_ncc_aligned_med']:.4f} (raw {h0.get('ncc1536_raw', float('nan')):.4f}); "
                  "按深度: " + " ".join(f"{b['depth'][0]}-{b['depth'][1] % 1000}:{b['ncc_med']:.3f}" for b in st["adj_ncc_by_depth"]),
                  flush=True)
        else:
            history.append(row)
            print(f"[pass {it}] 相邻 NCC 中位 {st['adj_ncc_aligned_med']:.4f} (raw {st['adj_ncc_raw_med']:.4f}); 按深度: "
                  + " ".join(f"{b['depth'][0]}-{b['depth'][1] % 1000}:{b['ncc_med']:.3f}" for b in st["adj_ncc_by_depth"]),
                  flush=True)

    # 落盘 + QC 图
    np.save(out / "aligned_vol.npy", vol_al)
    np.save(out / "raw_vol.npy", vol_raw)
    cols = RS.qc_images(vol_raw, vol_al, out, "", 6, a.work)
    QC.sagittal_reslice(vol_valid * 255, cols, out_png=out / "qc_valid_sagittal.png")
    st = RS.qc_stats(vol_raw, vol_al, secs, reached, ref)
    st.pop("_per_pair", None)
    st.update({"ref": ref, "poses": bool(poses), "passes": a.passes, "neigh": a.neigh,
               "history": history, "cols": cols})
    (out / "stats.json").write_text(json.dumps(st, indent=2, default=float))
    gdir = out / "grids"
    gdir.mkdir(exist_ok=True)
    for k, s in enumerate(secs):
        if grids[k] is not None:
            g = grids[k]
            if g.shape[0] != 1536:      # 存成 1536 画布约定 (x_1536 = x_3072/2): 精化增量是平滑的 (≥32px), 不损失
                g = cv2.resize(g.astype(np.float32), (1536, 1536), interpolation=cv2.INTER_LINEAR) * (1536.0 / g.shape[0])
            np.savez_compressed(str(gdir / f"grid_{s:04d}.npz"), grid=g.astype(np.float32))
    print(f"完成 → {out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
