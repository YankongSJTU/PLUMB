# -*- coding: utf-8 -*-
"""PyTorch GPU 细尺度 (3072 原生分辨率) Groupwise 弹性精化.

在现有 1536 groupwise 网格 (stack_gw/grids) 或位姿图仿射 (poses.npz) 之上, 将切片按原生分辨率重采到
3072 画布, 每片对前后各 K 片已对齐邻居的加权平均模板做多尺度 Cubic B-spline + SVF 微分同胚 + Masked LNCC
弹性增量估计 (vreg/gpu_elastic.py), Jacobi 迭代 passes 轮.

相比 CPU SimpleITK MI BSpline:
  - 单张 3072² 从 >900s 降到 ~6-10s (100× 以上提速), 且自动利用多张 GPU 并行;
  - 控制点可细至 16-32px @3072 (8-16px @1536), 覆盖细小血管与微结构尺度;
  - SVF + 弯曲能 + Jacobian 惩罚保证 0% 折叠; Masked LNCC 抗染色深浅不均与扫描条纹.

用法 (A800 集群 gpu 分区):
  python scripts/run_refine_gpu.py --data brainA --start 170 --end 222 --init grids --passes 2 --out-subdir stack_hr_gpu
产物:
  <data>/<out-subdir>/{stats.json, meta.json, grids/grid_XXXX.npz (1536 精确约定, 直供 export_stack.py),
                       qc_zoom_pairs.png, qc_sagittal_compare.png, qc_fuse_*.png, inc_it*/}
"""
import os
import sys
import json
import time
import queue
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from vreg import gpu_elastic as GE
from vreg import hires as HR
from vreg import stackwise as SW
from vreg import posegraph as PG
from vreg import qc as QC
from vreg import vessel_track as VT
from vreg.imio import imwrite
import run_stack as RS


def load_volumes_3072(data: Path, secs, io_workers: int = 12):
    """多线程加载 3072 原生分辨率画布 (gray, tissue)."""
    def _one(s):
        sec = HR.load_x2(data, s, 1536)
        if sec is None:
            return np.full((3072, 3072), 240, np.uint8), np.zeros((3072, 3072), np.uint8)
        return sec["gray"], sec["tissue"]

    with ThreadPoolExecutor(max_workers=io_workers) as ex:
        res = list(ex.map(_one, secs))
    vol = np.stack([r[0] for r in res], axis=0)
    tmask = np.stack([r[1] for r in res], axis=0)
    return vol, tmask


def render_parallel(vol_raw, tmask, grids, io_workers: int = 12):
    """多线程按当前采样网格渲染 vol_al 和 vol_valid."""
    N = len(grids)
    vol_al = np.full(vol_raw.shape, 240, np.uint8)
    vol_valid = np.zeros(vol_raw.shape, np.uint8)

    def _one(k):
        g = grids[k]
        if g is None:
            vol_al[k] = vol_raw[k]
            vol_valid[k] = tmask[k]
        else:
            vol_al[k] = cv2.remap(vol_raw[k], g[..., 0], g[..., 1], cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=240)
            vol_valid[k] = cv2.remap(tmask[k], g[..., 0], g[..., 1], cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    with ThreadPoolExecutor(max_workers=io_workers) as ex:
        list(ex.map(_one, range(N)))
    return vol_al, vol_valid


def pair_ncc_stats(vol, secs, reached, step: int = 1, blur: float = 1.5, io_workers: int = 12):
    """统计相距 step 片的组织内部 (双方均 <225) 细尺度 NCC 中位数与逐对明细."""
    tasks = []
    for k in range(len(secs) - step):
        if secs[k] in reached and secs[k + step] in reached:
            tasks.append((k, k + step))

    def _one(pair):
        i, j = pair
        A, B = vol[i], vol[j]
        m = (A < 225) & (B < 225)
        v = HR.ncc_masked(A, B, m, blur)
        return secs[i], secs[j], v

    with ThreadPoolExecutor(max_workers=io_workers) as ex:
        rows = list(ex.map(_one, tasks))
    vals = [v for _, _, v in rows if np.isfinite(v)]
    med = float(np.median(vals)) if vals else float("nan")
    return med, rows


def build_template(vol_al, vol_valid, neigh):
    """由邻居加权平均构造模板 (T uint8, valid_T bool)."""
    H, W = vol_al.shape[1:]
    num = np.zeros((H, W), np.float64)
    den = np.zeros((H, W), np.float64)
    w_tot = 0.0
    for j, wj in neigh:
        v = vol_valid[j] > 0
        num += wj * np.where(v, vol_al[j].astype(np.float64), 0.0)
        den += wj * v
        w_tot += wj
    valid_T = den > 0.5 * w_tot
    T = np.clip(num / np.maximum(den, 1e-6), 0, 255).astype(np.uint8)
    return T, valid_T


def _upsample_u_half(u_half: np.ndarray, H: int, W: int) -> np.ndarray:
    return cv2.resize(u_half.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def _downsample_u_half(u: np.ndarray) -> np.ndarray:
    H, W = u.shape[:2]
    return cv2.resize(u.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)


def make_zoom_qc(vol0, vol1, vol_valid, secs, reached, out_png: Path, n_pairs: int = 4, crop: int = 448):
    """生成 400+ px 原生分辨率局部血管/微结构放大叠图 (左: 起点, 中: 精化后, 右: 两者灰度差)."""
    cands = [k for k in range(len(secs) - 1) if secs[k] in reached and secs[k + 1] in reached]
    if not cands:
        return
    pick_idx = np.linspace(0, len(cands) - 1, min(n_pairs, len(cands))).astype(int)
    picks = [cands[i] for i in pick_idx]

    rows_img = []
    half = crop // 2
    for k in picks:
        a0, b0 = vol0[k], vol0[k + 1]
        a1, b1 = vol1[k], vol1[k + 1]
        vm = (vol_valid[k] > 0) & (vol_valid[k + 1] > 0)
        # 腐蚀避免挑到画布/组织最外边缘, 然后在内部挑梯度最丰富 (血管/结构最多) 的块
        vm_in = cv2.erode(vm.astype(np.uint8) * 255, np.ones((crop // 2, crop // 2), np.uint8)) > 0
        ys, xs = np.nonzero(vm_in)
        if len(ys) < 1000:
            ys, xs = np.nonzero(vm)
        if len(ys) < 100:
            continue
        # 计算局部高通能量找信息量最丰富的 ROI
        hp = np.abs(a1.astype(np.float32) - cv2.GaussianBlur(a1.astype(np.float32), (0, 0), 8.0))
        eng = cv2.boxFilter(hp * vm, -1, (crop, crop), normalize=True)
        # 限制 ROI 完全落于画布内
        H, W = a1.shape
        eng[:half, :] = 0; eng[H - half:, :] = 0; eng[:, :half] = 0; eng[:, W - half:] = 0
        eng[~vm_in] = 0
        if eng.max() > 0:
            cy, cx = np.unravel_index(int(np.argmax(eng)), eng.shape)
        else:
            cy, cx = int(np.median(ys)), int(np.median(xs))
            cy = int(np.clip(cy, half, H - half))
            cx = int(np.clip(cx, half, W - half))

        sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))

        def overlay(x, y):
            # 绿 = 片 k, 紫红(B+R) = 片 k+1, 灰白 = 精确重合
            rgb = np.zeros(x.shape + (3,), np.uint8)
            rgb[..., 1] = x
            rgb[..., 0] = y
            rgb[..., 2] = y
            return rgb

        p0 = overlay(a0[sl], b0[sl])
        p1 = overlay(a1[sl], b1[sl])
        # 绝对差放大 3× 直观显示残差重影减少
        d0 = np.clip(np.abs(a0[sl].astype(np.int16) - b0[sl].astype(np.int16)) * 3, 0, 255).astype(np.uint8)
        d1 = np.clip(np.abs(a1[sl].astype(np.int16) - b1[sl].astype(np.int16)) * 3, 0, 255).astype(np.uint8)
        d0_c = cv2.applyColorMap(d0, cv2.COLORMAP_INFERNO)
        d1_c = cv2.applyColorMap(d1, cv2.COLORMAP_INFERNO)

        m0 = (a0[sl] < 225) & (b0[sl] < 225)
        m1 = (a1[sl] < 225) & (b1[sl] < 225)
        n0 = HR.ncc_masked(a0[sl], b0[sl], m0, 1.5)
        n1 = HR.ncc_masked(a1[sl], b1[sl], m1, 1.5)
        lbl = f"sec {secs[k]}-{secs[k+1]} ({cx},{cy}) b1.5: {n0:.3f}->{n1:.3f}"
        for im, tag in [(p0, f"BEFORE | {lbl}"), (p1, "AFTER (GPU fine)"), (d0_c, "DIFF*3 BEFORE"), (d1_c, "DIFF*3 AFTER")]:
            cv2.rectangle(im, (0, 0), (crop, 24), (20, 20, 20), -1)
            cv2.putText(im, tag, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        rows_img.append(np.hstack([p0, p1, d0_c, d1_c]))

    if rows_img:
        imwrite(out_png, np.vstack(rows_img), ".png")


def make_sagittal_compare(vol0, vol1, out_png: Path, n_cols: int = 4):
    """生成 3072 矢状重切对比图 (上: pass 0 起点, 下: 精化后; 横向按需要放大便于看清每层)."""
    N, H, W = vol1.shape
    tmask = vol1.min(axis=0) < 232
    col_ids = np.where(tmask.mean(axis=0) > 0.35)[0]
    cols = np.linspace(col_ids.min(), col_ids.max(), n_cols).astype(int) if len(col_ids) else [W // 2]
    # 裁剪到组织的 y 范围避免大片白边
    row_ids = np.where(tmask.mean(axis=1) > 0.1)[0]
    y0 = max(0, int(row_ids.min()) - 40) if len(row_ids) else 0
    y1 = min(H, int(row_ids.max()) + 40) if len(row_ids) else H

    zx = max(1, int(round(360 / max(1, N))))  # 切片数少时沿 z 横向拉宽方便看血管轨迹
    strips_0, strips_1 = [], []
    for c in cols:
        s0 = vol0[:, y0:y1, c].T
        s1 = vol1[:, y0:y1, c].T
        if zx > 1:
            s0 = cv2.resize(s0, (N * zx, y1 - y0), interpolation=cv2.INTER_NEAREST)
            s1 = cv2.resize(s1, (N * zx, y1 - y0), interpolation=cv2.INTER_NEAREST)
        # 竖向超过 1500 时降采样一半便于阅览
        if s0.shape[0] > 1600:
            s0 = cv2.resize(s0, (s0.shape[1], s0.shape[0] // 2), interpolation=cv2.INTER_AREA)
            s1 = cv2.resize(s1, (s1.shape[1], s1.shape[0] // 2), interpolation=cv2.INTER_AREA)
        sep = np.full((s0.shape[0], 6), 120, np.uint8)
        strips_0.extend([s0, sep])
        strips_1.extend([s1, sep])
    top = np.hstack(strips_0[:-1])
    bot = np.hstack(strips_1[:-1])
    hsep = np.full((12, top.shape[1]), 60, np.uint8)
    imwrite(out_png, np.vstack([top, hsep, bot]), ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--ref", type=int, default=0)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--neigh", type=int, default=2, help="模板取前后各几片")
    ap.add_argument("--out-subdir", default="stack_hr_gpu")
    ap.add_argument("--init", default="grids", choices=["grids", "affine"])
    ap.add_argument("--init-grids", default=None, help="init=grids 时的 1536 网格目录 (默认 <data>/stack_gw/grids)")
    ap.add_argument("--pairs-subdir", default="pairs_mc", help="init=affine 时的片对目录")
    ap.add_argument("--stages", default="2:64:60:25:1.0,1:48:60:35:0.8,1:24:60:19+39:0.5",
                    help="多尺度阶段: ds:stride:iters:win1+win2:lr, 逗号分隔")
    ap.add_argument("--reg-bend", type=float, default=0.25)
    ap.add_argument("--reg-grad", type=float, default=0.05)
    ap.add_argument("--reg-disp", type=float, default=0.002)
    ap.add_argument("--reg-jac", type=float, default=2.0)
    ap.add_argument("--reg-mask", type=float, default=0.0)
    ap.add_argument("--vessel-weight", type=float, default=0.0,
                    help="模板管腔显著性加权 LNCC 增强倍数 (0=纯均权 LNCC; 如 3.0 表示管腔/管壁权重 4×)")
    ap.add_argument("--eval-vessels", action="store_true",
                    help="每轮额外评估 2048 3D 血管连续性指标 (lumenDice/tr>=10/sigma_lat/sres)")
    ap.add_argument("--lncc-eps", type=float, default=2.5e-4)
    ap.add_argument("--svf-steps", type=int, default=6)
    ap.add_argument("--max-inc", type=float, default=48.0, help="单轮最大允许位移 (3072 px)")
    ap.add_argument("--min-ncc-drop", type=float, default=0.008, help="模板细尺度 NCC 下降超过此值则拒收增量")
    ap.add_argument("--max-fold-accept", type=float, default=0.002, help="单轮增量可接受的最大折叠比例 (nosvf 消融时可放宽)")
    ap.add_argument("--io-workers", type=int, default=12)
    ap.add_argument("--save-vol", action="store_true", help="强制落盘 3072 aligned_vol.npy (大栈较占盘)")
    ap.add_argument("--force-restart", action="store_true", help="清掉旧增量重新跑")
    a = ap.parse_args()

    cv2.setNumThreads(2)
    if not torch.cuda.is_available():
        sys.exit("错误: 未检测到 CUDA GPU, 请提交到 gpu 分区 (--partition=gpu --gres=gpu:1)")
    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    stages = GE.parse_stages(a.stages)

    data = Path(a.data)
    out = data / a.out_subdir
    out.mkdir(parents=True, exist_ok=True)

    # 断点续跑配置签名校验
    sig = {k: getattr(a, k) for k in ("passes", "neigh", "init", "init_grids", "pairs_subdir", "stages",
                                      "reg_bend", "reg_grad", "reg_disp", "reg_jac", "reg_mask",
                                      "vessel_weight", "lncc_eps", "svf_steps", "max_inc", "start", "end", "ref")}
    mf = out / "meta.json"
    if mf.exists() and json.loads(mf.read_text()) != sig:
        if a.force_restart:
            for d_ in out.glob("inc_it*"):
                for f_ in d_.glob("*.npz"):
                    f_.unlink()
        else:
            sys.exit(f"设置与 {mf} 不一致; 请换 --out-subdir 或加 --force-restart")
    mf.write_text(json.dumps(sig, indent=2))

    # 确定切片区间
    if a.end is None:
        if a.init == "grids":
            gd_probe = Path(a.init_grids) if a.init_grids else data / "stack_gw" / "grids"
            all_s = sorted(int(p.stem.split("_")[1]) for p in gd_probe.glob("grid_*.npz"))
            a.end = max(all_s)
        else:
            all_s = sorted(int(p.stem.split("_")[1]) for p in data.glob("sec_*_gray.png"))
            a.end = max(all_s)
    secs = list(range(a.start, a.end + 1))
    ref = a.ref if a.ref else secs[len(secs) // 2]

    print(f"GPU: {n_gpus}× {gpu_names[0]} | data={data} secs={secs[0]}..{secs[-1]} ({len(secs)} 片) "
          f"ref={ref} passes={a.passes} neigh=±{a.neigh}", flush=True)
    print(f"stages={a.stages} reg=(bend={a.reg_bend}, grad={a.reg_grad}, disp={a.reg_disp}, "
          f"jac={a.reg_jac}, mask={a.reg_mask}, vessel_w={a.vessel_weight}) max_inc={a.max_inc}", flush=True)

    t0 = time.time()
    vol_raw, tmask = load_volumes_3072(data, secs, io_workers=a.io_workers)
    print(f"加载 3072 原生切片 {len(secs)} 片完成 ({time.time() - t0:.1f}s)", flush=True)

    # 初始化 3072 采样网格 (严格像素中心映射)
    grids_d = {}
    if a.init == "grids":
        gd = Path(a.init_grids) if a.init_grids else data / "stack_gw" / "grids"
        for s in secs:
            fp = gd / f"grid_{s:04d}.npz"
            if fp.exists():
                g15 = np.load(str(fp))["grid"].astype(np.float32)
                grids_d[s] = HR.grid_1536_to_3072(g15) if g15.shape[0] == 1536 else g15
        print(f"起点网格 {gd}: {len(grids_d)}/{len(secs)} 片 (已转精确 3072 像素中心)", flush=True)
    else:
        pfile = data / (a.pairs_subdir + "_lr") / "poses.npz"
        poses = RS.load_poses(pfile) if pfile.exists() else None
        if poses is None:
            sys.exit(f"init=affine 未找到位姿图: {pfile}")
        X15 = np.stack(np.meshgrid(np.arange(1536), np.arange(1536)), axis=-1).astype(np.float32)
        for s in secs:
            if s in poses:
                g15 = SW._affine_apply(poses[s].astype(np.float32), X15)
                grids_d[s] = HR.grid_1536_to_3072(g15)
        print(f"起点位姿图 {pfile}: {len(grids_d)}/{len(secs)} 片", flush=True)

    grids = [grids_d.get(s) for s in secs]
    reached = {s for s in secs if s in grids_d}
    X30 = np.stack(np.meshgrid(np.arange(3072), np.arange(3072)), axis=-1).astype(np.float32)
    # 累计相对 pass 0 的总 ref 帧位移 (用于监控漂移与总折叠)
    u_cum_ref = [np.zeros((3072, 3072, 2), np.float32) if g is not None else None for g in grids]

    vol_al, vol_valid = render_parallel(vol_raw, tmask, grids, io_workers=a.io_workers)
    vol_al_init = vol_al.copy()

    # 1536 raw 用于与 run_refine.py 同口径对比
    ds_raw = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_raw])

    history = []

    def _eval_vessels_2048():
        valid_ks = [k for k, s in enumerate(secs) if s in reached]

        def _one_v(idx_k):
            zi, k = idx_k
            g20 = cv2.resize(vol_al[k], (2048, 2048), interpolation=cv2.INTER_AREA)
            t20 = cv2.resize(vol_valid[k], (2048, 2048), interpolation=cv2.INTER_NEAREST)
            dets, lm, _ = VT.detect_vessels_gray(g20, t20, z=zi, sec=secs[k], detect_dark=False, return_mask=True)
            return zi, dets, cv2.resize(lm, (1024, 1024), interpolation=cv2.INTER_NEAREST)

        with ThreadPoolExecutor(max_workers=a.io_workers) as ex:
            res = list(ex.map(_one_v, enumerate(valid_ks)))
        res.sort(key=lambda x: x[0])
        dets_z = [r[1] for r in res]
        masks = [r[2] for r in res]
        tracks = VT.track_vessels_3d(dets_z, max_gap=2, base_dist_gate=16.0, max_area_ratio=2.8)
        return VT.evaluate_vessel_continuity(dets_z, tracks, lumen_masks=masks)

    def eval_pass(it_idx, pass_extra=None):
        b15_med, _ = pair_ncc_stats(vol_al, secs, reached, step=1, blur=1.5, io_workers=a.io_workers)
        b30_med, _ = pair_ncc_stats(vol_al, secs, reached, step=1, blur=3.0, io_workers=a.io_workers)
        s2_b15_med, _ = pair_ncc_stats(vol_al, secs, reached, step=2, blur=1.5, io_workers=a.io_workers)
        ds_al = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_al])
        st15 = RS.qc_stats(ds_raw, ds_al, secs, reached, ref)
        row = {
            "pass": it_idx,
            "adj_b15": b15_med,
            "adj_b30": b30_med,
            "skip2_b15": s2_b15_med,
            "ncc1536": st15["adj_ncc_aligned_med"],
            "ncc1536_raw": st15["adj_ncc_raw_med"],
            "by_depth_1536": st15["adj_ncc_by_depth"],
        }
        if a.eval_vessels:
            row["vessel"] = _eval_vessels_2048()
        if pass_extra:
            row.update(pass_extra)
        history.append(row)
        h0 = history[0]
        print(f"[pass {it_idx}] adj_b15={b15_med:.4f} (Δ{b15_med - h0['adj_b15']:+.4f}) | "
              f"adj_b30={b30_med:.4f} (Δ{b30_med - h0['adj_b30']:+.4f}) | "
              f"skip2_b15={s2_b15_med:.4f} (Δ{s2_b15_med - h0['skip2_b15']:+.4f}) | "
              f"1536_b4={st15['adj_ncc_aligned_med']:.4f} (raw {st15['adj_ncc_raw_med']:.4f})",
              flush=True)
        if a.eval_vessels:
            vm = row["vessel"]
            vm0 = h0["vessel"]
            print(f"          vessel: Dice(adj/k2)={vm['lumen_dice_adj_med']:.4f}/{vm['lumen_dice_skip2_med']:.4f} "
                  f"(Δ{vm['lumen_dice_adj_med']-vm0['lumen_dice_adj_med']:+.4f}/{vm['lumen_dice_skip2_med']-vm0['lumen_dice_skip2_med']:+.4f}) | "
                  f"tr(>=5/10/20)={vm['n_tracks_ge5']}/{vm['n_tracks_ge10']}/{vm['n_tracks_ge20']} maxL={vm['track_len_max']} | "
                  f"jit(>=10)={vm['sigma_lat_med_ge10']:.3f} sres={vm['smooth_res_med_ge10']:.3f}px",
                  flush=True)
        return row

    eval_pass(0)

    for it in range(1, a.passes + 1):
        t_pass = time.time()
        inc_dir = out / f"inc_it{it - 1}"
        inc_dir.mkdir(exist_ok=True)

        todo = []
        for k, s in enumerate(secs):
            if grids[k] is None:
                continue
            f = inc_dir / f"inc_{s:04d}.npz"
            if f.exists():
                continue
            neigh = [(k + d, max(1.0, a.neigh + 0.5 - abs(d))) for d in range(-a.neigh, a.neigh + 1)
                     if d != 0 and 0 <= k + d < len(secs) and secs[k + d] in reached]
            if len(neigh) < 2:
                continue
            todo.append((k, s, f, neigh))

        print(f"[pass {it}] 待跑 {len(todo)}/{len(reached)} 片 ({n_gpus} GPU)", flush=True)
        q_jobs = queue.Queue()
        for item in todo:
            q_jobs.put(item)

        lock = threading.Lock()
        done_cnt = [0]
        rej_cnt = [0]
        # 缓存本轮刚算好的全分辨率 u, 避免再次降采样/上采样损失 (续跑片从磁盘读 u_half 上采样)
        fresh_u = {}

        def gpu_worker(gpu_id: int):
            dev = torch.device(f"cuda:{gpu_id}")
            while True:
                try:
                    k, s, f, neigh = q_jobs.get_nowait()
                except queue.Empty:
                    break
                T, valid_T = build_template(vol_al, vol_valid, neigh)
                if valid_T.sum() < 40000:
                    np.savez_compressed(str(f), ok=0, reason="notemplate")
                    q_jobs.task_done()
                    continue
                A = vol_al[k]
                valid_A = vol_valid[k] > 0
                sal = VT.template_vessel_salience(T, valid_T) if a.vessel_weight > 0 else None
                u, info = GE.refine_slice_gpu(
                    T, A, valid_T, valid_A, device=dev, stages=stages,
                    reg_bend=a.reg_bend, reg_grad=a.reg_grad, reg_disp=a.reg_disp,
                    reg_jac=a.reg_jac, reg_mask=a.reg_mask, lncc_eps=a.lncc_eps,
                    svf_steps=a.svf_steps, max_inc=a.max_inc,
                    salience_map=sal, vessel_weight=a.vessel_weight,
                )
                # 验收门限: 细尺度 NCC 不大幅跌落且折叠率极低
                ok = 1
                reason = "ok"
                if (np.isfinite(info["ncc0_b15"]) and np.isfinite(info["ncc1_b15"])
                        and info["ncc1_b15"] < info["ncc0_b15"] - a.min_ncc_drop):
                    ok = 0
                    reason = "ncc_drop"
                elif info["fold_frac"] > a.max_fold_accept:
                    ok = 0
                    reason = "fold"

                # 真实染色组织内 (排除 229-239 扫描框白底) 的位移统计
                vm_stain = valid_A & (A < 225)
                mag = np.linalg.norm(u, axis=-1)
                in_p99 = float(np.percentile(mag[vm_stain], 99)) if vm_stain.sum() > 500 else info["u_p99"]

                np.savez_compressed(
                    str(f),
                    u_half=_downsample_u_half(u).astype(np.float32) if ok else np.zeros((1, 1, 2), np.float32),
                    ok=ok, reason=reason,
                    ncc0_b15=info["ncc0_b15"], ncc1_b15=info["ncc1_b15"],
                    ncc0_b40=info["ncc0_b40"], ncc1_b40=info["ncc1_b40"],
                    u_med=info["u_med"], u_p99=info["u_p99"], u_in_p99=in_p99,
                    jac_min=info["jac_min"], jac_p1=info["jac_p1"],
                    fold_frac=info["fold_frac"], elapsed=info["elapsed"],
                )
                with lock:
                    if ok:
                        fresh_u[k] = u
                    else:
                        rej_cnt[0] += 1
                    done_cnt[0] += 1
                    if done_cnt[0] % 10 == 0 or done_cnt[0] == len(todo) or not ok:
                        tag = "OK" if ok else f"REJECT({reason})"
                        print(f"  [{time.time() - t_pass:5.0f}s {done_cnt[0]:3d}/{len(todo)} gpu{gpu_id}] "
                              f"sec {s:4d} {tag}: T_b15 {info['ncc0_b15']:.4f}→{info['ncc1_b15']:.4f} "
                              f"|u| med={info['u_med']:.1f} p99={info['u_p99']:.1f} in_p99={in_p99:.1f}px "
                              f"jac_min={info['jac_min']:.3f} fold={info['fold_frac']:.5f} ({info['elapsed']:.1f}s)",
                              flush=True)
                q_jobs.task_done()

        if todo:
            threads = [threading.Thread(target=gpu_worker, args=(g,)) for g in range(n_gpus)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

        # 应用本轮增量到 3072 网格, 并更新相对 pass 0 的总位移场
        u_meds, u_p99s, u_in_p99s, jac_mins, folds = [], [], [], [], []
        cum_meds, cum_p99s, cum_folds = [], [], []
        n_applied = 0
        for k, s in enumerate(secs):
            if grids[k] is None:
                continue
            f = inc_dir / f"inc_{s:04d}.npz"
            if not f.exists():
                continue
            z = np.load(str(f))
            if int(z["ok"]) != 1:
                continue
            u = fresh_u.pop(k, None)
            if u is None:
                u = _upsample_u_half(z["u_half"], 3072, 3072)
            mp = X30 + u
            grids[k] = cv2.remap(grids[k], mp[..., 0], mp[..., 1], cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
            # 复合到相对 pass 0 的总 ref 帧位移: u_cum_new(x) = u(x) + u_cum(x + u(x))
            u_cum_ref[k] = u + cv2.remap(u_cum_ref[k], mp[..., 0], mp[..., 1], cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
            n_applied += 1
            u_meds.append(float(z["u_med"]))
            u_p99s.append(float(z["u_p99"]))
            u_in_p99s.append(float(z["u_in_p99"]) if "u_in_p99" in z else float(z["u_p99"]))
            jac_mins.append(float(z["jac_min"]))
            folds.append(float(z["fold_frac"]))

            vm = (vol_valid[k] > 0) & (vol_al[k] < 225)
            if vm.sum() > 500:
                cm = np.linalg.norm(u_cum_ref[k], axis=-1)[vm]
                cum_meds.append(float(np.median(cm)))
                cum_p99s.append(float(np.percentile(cm, 99)))
                _, _, _, cf = QC.jacobian_stats(u_cum_ref[k], vm.astype(np.uint8) * 255)
                cum_folds.append(cf)

        print(f"[pass {it}] 应用 {n_applied}/{len(reached)} (拒收 {rej_cnt[0]}), 用时 {time.time() - t_pass:.0f}s | "
              f"增量 |u| med={np.median(u_meds) if u_meds else 0:.1f} p99={np.median(u_p99s) if u_p99s else 0:.1f} "
              f"in_p99={np.median(u_in_p99s) if u_in_p99s else 0:.1f}px | "
              f"增量 jac_min中位={np.median(jac_mins) if jac_mins else 1:.3f} max_fold={max(folds) if folds else 0:.6f} | "
              f"累计偏移 med={np.median(cum_meds) if cum_meds else 0:.1f} p99={np.median(cum_p99s) if cum_p99s else 0:.1f}px "
              f"累计max_fold={max(cum_folds) if cum_folds else 0:.6f}", flush=True)

        vol_al, vol_valid = render_parallel(vol_raw, tmask, grids, io_workers=a.io_workers)
        eval_pass(it, {
            "n_applied": n_applied,
            "n_rejected": rej_cnt[0],
            "pass_sec": round(time.time() - t_pass, 1),
            "inc_u_med": float(np.median(u_meds)) if u_meds else 0.0,
            "inc_u_p99_med": float(np.median(u_p99s)) if u_p99s else 0.0,
            "inc_u_in_p99_med": float(np.median(u_in_p99s)) if u_in_p99s else 0.0,
            "inc_jac_min_worst": float(min(jac_mins)) if jac_mins else 1.0,
            "inc_fold_max": float(max(folds)) if folds else 0.0,
            "cum_u_med": float(np.median(cum_meds)) if cum_meds else 0.0,
            "cum_u_p99_med": float(np.median(cum_p99s)) if cum_p99s else 0.0,
            "cum_fold_max": float(max(cum_folds)) if cum_folds else 0.0,
        })

    # 落盘网格 (存为精确 1536 约定, 直接对接 export_stack.py)
    gdir = out / "grids"
    gdir.mkdir(exist_ok=True)
    t_save = time.time()

    def _save_grid(ks):
        k, s = ks
        if grids[k] is not None:
            g15 = HR.grid_3072_to_1536(grids[k])
            np.savez_compressed(str(gdir / f"grid_{s:04d}.npz"), grid=g15.astype(np.float32))

    with ThreadPoolExecutor(max_workers=min(8, a.io_workers)) as ex:
        list(ex.map(_save_grid, enumerate(secs)))
    print(f"保存 1536 精确采样网格 → {gdir} ({time.time() - t_save:.1f}s)", flush=True)

    # QC 可视化图
    make_zoom_qc(vol_al_init, vol_al, vol_valid, secs, reached, out / "qc_zoom_pairs.png", n_pairs=4, crop=448)
    make_sagittal_compare(vol_al_init, vol_al, out / "qc_sagittal_compare.png", n_cols=4)
    # 兼容原有 1536 QC 图
    ds_al = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_al])
    cols = RS.qc_images(ds_raw, ds_al, out, "", 6, 1536)

    if a.save_vol or len(secs) <= 80:
        np.save(out / "aligned_vol.npy", vol_al)

    # 保存逐对细尺度明细供对比 (例如与 m12 的 217-222 段同口径比对)
    _, per_pair_0 = pair_ncc_stats(vol_al_init, secs, reached, step=1, blur=1.5, io_workers=a.io_workers)
    _, per_pair_1 = pair_ncc_stats(vol_al, secs, reached, step=1, blur=1.5, io_workers=a.io_workers)
    _, per_pair_b3_0 = pair_ncc_stats(vol_al_init, secs, reached, step=1, blur=3.0, io_workers=a.io_workers)
    _, per_pair_b3_1 = pair_ncc_stats(vol_al, secs, reached, step=1, blur=3.0, io_workers=a.io_workers)
    per_pair = []
    for (s0, s1, v0), (_, _, v1), (_, _, w0), (_, _, w1) in zip(per_pair_0, per_pair_1, per_pair_b3_0, per_pair_b3_1):
        per_pair.append({"i": s0, "j": s1, "b15_0": v0, "b15_1": v1, "b30_0": w0, "b30_1": w1})

    st = {
        "data": str(data), "start": secs[0], "end": secs[-1], "n_secs": len(secs), "ref": ref,
        "gpu": gpu_names[0], "n_gpus": n_gpus, "stages": a.stages,
        "passes": a.passes, "neigh": a.neigh, "cols_1536": cols,
        "history": history, "per_pair_fine": per_pair,
        "total_sec": round(time.time() - t0, 1),
    }
    (out / "stats.json").write_text(json.dumps(st, indent=2, default=float))
    print(f"全部完成 → {out} (总耗时 {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
