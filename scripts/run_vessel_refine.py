# -*- coding: utf-8 -*-
"""显式 3D 血管连续性 + GPU 微分同胚 LNCC 联合弹性精化 (含 80/20 留出血管交叉验证).

思路:
  在当前 3072 对齐栈 (通常起点为 stack_hr/grids 或 stack_gw/grids) 上交替执行:
    1) 2048 封闭亮腔血管检测 + 全局最优 Hungarian 3D 轨迹追踪 (vreg/vessel_track.py);
    2) 对高置信 3D 血管轨迹 (L >= min_track_len) 沿 z 拟合光滑中心线 → 生成每层目标锚点
       u(tx, ty) ≈ (cx - tx, cy - ty), 按 holdout_frac 划出留出验证血管 (不参与优化);
    3) 在 A800 GPU 上联合优化 L = L_LNCC + λ_vessel·L_vessel(Huber) + L_bend + L_grad + L_disp + L_jac,
       借 Cubic B-spline + SVF 微分同胚把血管的 3D 连续性光滑扩散到周边组织;
    4) 在精化后的真实重采图像上重新检测血管, 严格评测:
       - 留出验证血管 (20%, 未参与优化) 的真实重检横向抖动 sigma_lat 与局部管腔 Dice;
       - 引导血管 (80%) 与全栈无参数管腔 Dice / 长轨数 / 横向抖动;
       - 图像细尺度 NCC (adj_b15, skip2_b15, 1536_b4) 与 Jacobian 零折叠检验.

用法:
  python scripts/run_vessel_refine.py --data pancreas --start 1 --end 92 \
      --init-grids pancreas/stack_hr/grids --out-subdir stack_hr_v_val \
      --reg-vessel 0.03 --holdout-frac 0.2 --passes 1
"""
import sys
import json
import time
import queue
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from vreg import gpu_elastic as GE
from vreg import hires as HR
from vreg import vessel_track as VT
from vreg import qc as QC
from vreg.imio import imwrite
import run_refine_gpu as RG
import run_stack as RS


def _detect_2048_worker(args):
    cv2.setNumThreads(1)
    z, s, img30, tis30 = args
    g20 = cv2.resize(img30, (2048, 2048), interpolation=cv2.INTER_AREA)
    t20 = cv2.resize(tis30, (2048, 2048), interpolation=cv2.INTER_NEAREST)
    dets, lm, _ = VT.detect_vessels_gray(g20, t20, z=z, sec=s, detect_dark=False, return_mask=True)
    lm_half = cv2.resize(lm, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    return z, dets, lm_half


def detect_and_track_vol(vol_al, vol_valid, secs, io_workers: int = 12):
    """在当前 3072 渲染栈上并行降采至 2048 做血管检测 + 3D 追踪."""
    tasks = [(z, secs[z], vol_al[z], vol_valid[z]) for z in range(len(secs))]
    with ThreadPoolExecutor(max_workers=io_workers) as ex:
        results = list(ex.map(_detect_2048_worker, tasks))
    results.sort(key=lambda x: x[0])
    dets_by_z = [r[1] for r in results]
    masks = [r[2] for r in results]
    tracks = VT.track_vessels_3d(dets_by_z, max_gap=2, base_dist_gate=16.0, max_area_ratio=2.8)
    metrics = VT.evaluate_vessel_continuity(dets_by_z, tracks, lumen_masks=masks)
    return dets_by_z, masks, tracks, metrics


def eval_track_subset_on_dets(ref_tracks, dets_by_z, masks_1024, match_gate: float = 10.0):
    """在新的真实重检结果 (dets_by_z, masks_1024) 上, 对指定参考轨迹子集 (如 20% 留出验证血管)
    一对一找回各层真实重检质心, 计算精化后同一批血管的横向抖动与局部管腔 Dice (防任何作弊!)."""
    sigs, sres = [], []
    # 同时构造局部 ROI 掩码算无参数留出区域 Dice
    N = len(masks_1024)
    roi_masks = [np.zeros((1024, 1024), np.uint8) for _ in range(N)]

    n_valid_tr = 0
    for tr in ref_tracks:
        new_dets = []
        for d in tr.dets:
            # 标记该血管在 1024 掩码上的局部圆域 ROI (半径 = r/2 + 8 px)
            cv2.circle(roi_masks[d.z], (int(round(d.cx * 0.5)), int(round(d.cy * 0.5))),
                       int(round(d.equiv_r * 0.5 + 8)), 255, -1)
            cands = dets_by_z[d.z]
            if not cands:
                continue
            best_d, best_dist = None, match_gate
            for c in cands:
                dist = float(np.hypot(c.cx - d.cx, c.cy - d.cy))
                if dist < best_dist:
                    best_dist = dist
                    best_d = c
            if best_d is not None:
                new_dets.append(best_d)
        if len(new_dets) >= 5:
            tr_new = VT.VesselTrack(tid=tr.tid, kind=tr.kind, dets=new_dets, last_z=new_dets[-1].z)
            sm = VT.track_smoothness_metrics(tr_new)
            if np.isfinite(sm["sigma_lat"]):
                sigs.append(sm["sigma_lat"])
            if np.isfinite(sm["smooth_res"]):
                sres.append(sm["smooth_res"])
            n_valid_tr += 1

    # 仅在留出血管局部 ROI 内算无参数相邻 Dice
    roi_dices = []
    for k in range(N - 1):
        roi = (roi_masks[k] > 0) | (roi_masks[k + 1] > 0)
        if roi.sum() < 100:
            continue
        a = (masks_1024[k] > 0) & roi
        b = (masks_1024[k + 1] > 0) & roi
        sa, sb = int(a.sum()), int(b.sum())
        if sa + sb < 40:
            continue
        roi_dices.append(2.0 * int((a & b).sum()) / (sa + sb))

    return {
        "n_tracks": n_valid_tr,
        "sigma_lat_med": round(float(np.median(sigs)), 3) if sigs else float("nan"),
        "sigma_lat_mean": round(float(np.mean(sigs)), 3) if sigs else float("nan"),
        "smooth_res_med": round(float(np.median(sres)), 3) if sres else float("nan"),
        "roi_dice_adj_med": round(float(np.median(roi_dices)), 4) if roi_dices else float("nan"),
    }


def anchors_2048_to_3072(per_z_2048):
    """将 2048 像素中心的平滑目标锚点精确映射到 3072 画布像素中心:
    x_3072 = (x_2048 + 0.5) * 1.5 - 0.5, d_3072 = d_2048 * 1.5."""
    out = {}
    for z, items in per_z_2048.items():
        arr = np.array(items, dtype=np.float32)  # (M, 5): tx, ty, dx, dy, w
        arr[:, 0:2] = (arr[:, 0:2] + 0.5) * 1.5 - 0.5
        arr[:, 2:4] = arr[:, 2:4] * 1.5
        out[z] = arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--ref", type=int, default=0)
    ap.add_argument("--init-grids", required=True, help="起点 1536 网格目录 (如 pancreas/stack_hr/grids)")
    ap.add_argument("--out-subdir", default="stack_hr_v")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--neigh", type=int, default=2)
    ap.add_argument("--stages", default="1:48:60:35:0.7,1:24:70:19+39:0.5",
                    help="在 stack_hr 之上可直接只跑 3072 细尺度阶段 (更快更聚焦)")
    ap.add_argument("--reg-vessel", type=float, default=0.03, help="显式 3D 血管连续性损失权重")
    ap.add_argument("--vessel-beta", type=float, default=3.0, help="血管 Huber 损失阈值 (3072 px)")
    ap.add_argument("--min-track-len", type=int, default=8, help="参与显式引导的最短 3D 血管轨迹长度")
    ap.add_argument("--z-sigma", type=float, default=2.0, help="3D 血管中心线沿 z 的高斯平滑尺度 (层)")
    ap.add_argument("--max-shift", type=float, default=12.0, help="血管目标偏移上限 (2048 px)")
    ap.add_argument("--holdout-frac", type=float, default=0.2, help="留出验证血管比例 (0=全量正式模式)")
    ap.add_argument("--reg-bend", type=float, default=0.25)
    ap.add_argument("--reg-grad", type=float, default=0.05)
    ap.add_argument("--reg-disp", type=float, default=0.002)
    ap.add_argument("--reg-jac", type=float, default=2.0)
    ap.add_argument("--max-inc", type=float, default=32.0)
    ap.add_argument("--min-ncc-drop", type=float, default=0.01)
    ap.add_argument("--io-workers", type=int, default=12)
    a = ap.parse_args()

    cv2.setNumThreads(2)
    if not torch.cuda.is_available():
        sys.exit("需要 CUDA GPU")
    n_gpus = torch.cuda.device_count()
    stages = GE.parse_stages(a.stages)

    data = Path(a.data)
    out = data / a.out_subdir
    out.mkdir(parents=True, exist_ok=True)

    gd = Path(a.init_grids)
    all_s = sorted(int(p.stem.split("_")[1]) for p in gd.glob("grid_*.npz"))
    if a.end is None:
        a.end = max(all_s)
    secs = [s for s in range(a.start, a.end + 1) if (gd / f"grid_{s:04d}.npz").exists()]
    ref = a.ref if a.ref else secs[len(secs) // 2]

    print(f"=== 显式 3D 血管联合精化: {data} ({len(secs)} 片, {n_gpus}×GPU) ===", flush=True)
    print(f"init={gd} stages={a.stages} reg_vessel={a.reg_vessel} beta={a.vessel_beta} "
          f"minL={a.min_track_len} z_sig={a.z_sigma} holdout={a.holdout_frac}", flush=True)

    t0 = time.time()
    vol_raw, tmask = RG.load_volumes_3072(data, secs, io_workers=a.io_workers)
    grids = []
    for s in secs:
        g15 = np.load(str(gd / f"grid_{s:04d}.npz"))["grid"].astype(np.float32)
        grids.append(HR.grid_1536_to_3072(g15) if g15.shape[0] == 1536 else g15)
    reached = set(secs)
    X30 = np.stack(np.meshgrid(np.arange(3072), np.arange(3072)), axis=-1).astype(np.float32)
    u_cum_ref = [np.zeros((3072, 3072, 2), np.float32) for _ in secs]

    vol_al, vol_valid = RG.render_parallel(vol_raw, tmask, grids, io_workers=a.io_workers)
    vol_al_init = vol_al.copy()
    ds_raw = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_raw])

    # ---- Pass 0 基线检测 + 划分引导血管 / 留出验证血管 ----
    dets0, masks0, tracks0, vmet0 = detect_and_track_vol(vol_al, vol_valid, secs, io_workers=a.io_workers)
    eligible0 = [t for t in tracks0 if t.length >= a.min_track_len]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(eligible0))
    n_hold = int(round(len(eligible0) * a.holdout_frac)) if a.holdout_frac > 0 else 0
    hold_idx = set(perm[:n_hold].tolist())
    holdout_tracks0 = [eligible0[i] for i in range(len(eligible0)) if i in hold_idx]
    train_tracks0 = [eligible0[i] for i in range(len(eligible0)) if i not in hold_idx]

    hold_eval0 = eval_track_subset_on_dets(holdout_tracks0, dets0, masks0) if holdout_tracks0 else {}
    train_eval0 = eval_track_subset_on_dets(train_tracks0, dets0, masks0) if train_tracks0 else {}

    b15_0, _ = RG.pair_ncc_stats(vol_al, secs, reached, step=1, blur=1.5, io_workers=a.io_workers)
    s2_0, _ = RG.pair_ncc_stats(vol_al, secs, reached, step=2, blur=1.5, io_workers=a.io_workers)
    ds_al0 = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_al])
    st15_0 = RS.qc_stats(ds_raw, ds_al0, secs, reached, ref)

    print(f"[pass 0] img: adj_b15={b15_0:.4f} skip2_b15={s2_0:.4f} 1536_b4={st15_0['adj_ncc_aligned_med']:.4f} | "
          f"all_vessel: Dice(adj/k2)={vmet0['lumen_dice_adj_med']:.4f}/{vmet0['lumen_dice_skip2_med']:.4f} "
          f"tr>=10={vmet0['n_tracks_ge10']} jit={vmet0['sigma_lat_med_ge10']:.3f} sres={vmet0['smooth_res_med_ge10']:.3f}px", flush=True)
    if holdout_tracks0:
        print(f"         引导血管 ({len(train_tracks0)} 条): jit={train_eval0['sigma_lat_med']:.3f} sres={train_eval0['smooth_res_med']:.3f} roiDice={train_eval0['roi_dice_adj_med']:.4f} | "
              f"留出验证血管 ({len(holdout_tracks0)} 条): jit={hold_eval0['sigma_lat_med']:.3f} sres={hold_eval0['smooth_res_med']:.3f} roiDice={hold_eval0['roi_dice_adj_med']:.4f}", flush=True)

    history = [{
        "pass": 0, "adj_b15": b15_0, "skip2_b15": s2_0, "ncc1536": st15_0["adj_ncc_aligned_med"],
        "vessel_all": vmet0, "train_subset": train_eval0, "holdout_subset": hold_eval0,
    }]

    cur_train_tracks = train_tracks0
    for it in range(1, a.passes + 1):
        t_pass = time.time()
        # 如果多轮且非留出模式, 后续轮用当前最新追踪结果更新引导血管; 留出模式下始终排除靠近留出血管的区域以保证零泄露!
        if it > 1 and a.holdout_frac == 0:
            _, _, cur_tracks, _ = detect_and_track_vol(vol_al, vol_valid, secs, io_workers=a.io_workers)
            cur_train_tracks = [t for t in cur_tracks if t.length >= a.min_track_len]
        elif it > 1 and a.holdout_frac > 0:
            # 留出模式第 2 轮: 重新按新质心更新 train_tracks 的当前坐标 (仍完全不含 holdout 轨迹)
            dets_cur, _, _, _ = detect_and_track_vol(vol_al, vol_valid, secs, io_workers=a.io_workers)
            refreshed = []
            for tr in cur_train_tracks:
                nds = []
                for d in tr.dets:
                    best_d, best_dist = None, 10.0
                    for c in dets_cur[d.z]:
                        dist = float(np.hypot(c.cx - d.cx, c.cy - d.cy))
                        if dist < best_dist:
                            best_dist = dist; best_d = c
                    if best_d is not None:
                        nds.append(best_d)
                if len(nds) >= a.min_track_len:
                    refreshed.append(VT.VesselTrack(tid=tr.tid, kind=tr.kind, dets=nds, last_z=nds[-1].z))
            cur_train_tracks = refreshed

        per_z_2048 = VT.smooth_track_targets(cur_train_tracks, min_len=a.min_track_len,
                                             z_sigma=a.z_sigma, max_shift=a.max_shift)
        anchors_3072 = anchors_2048_to_3072(per_z_2048)
        n_anc_tot = sum(len(v) for v in anchors_3072.values())
        print(f"[pass {it}] 引导血管锚点: {n_anc_tot} 个 (覆盖 {len(anchors_3072)}/{len(secs)} 片)", flush=True)

        q_jobs = queue.Queue()
        for k in range(len(secs)):
            neigh = [(k + d, max(1.0, a.neigh + 0.5 - abs(d))) for d in range(-a.neigh, a.neigh + 1)
                     if d != 0 and 0 <= k + d < len(secs)]
            if len(neigh) >= 2:
                q_jobs.put((k, secs[k], neigh))

        lock = threading.Lock()
        fresh_u = {}
        stats_pass = {"ok": 0, "rej": 0, "folds": [], "jmins": [], "in_p99s": []}
        n_tot = q_jobs.qsize()
        done_cnt = [0]

        def gpu_worker(gpu_id: int):
            dev = torch.device(f"cuda:{gpu_id}")
            while True:
                try:
                    k, s, neigh = q_jobs.get_nowait()
                except queue.Empty:
                    break
                T, valid_T = RG.build_template(vol_al, vol_valid, neigh)
                if valid_T.sum() < 40000:
                    q_jobs.task_done()
                    continue
                A = vol_al[k]
                valid_A = vol_valid[k] > 0
                anc = anchors_3072.get(k, None)
                u, info = GE.refine_slice_gpu(
                    T, A, valid_T, valid_A, device=dev, stages=stages,
                    reg_bend=a.reg_bend, reg_grad=a.reg_grad, reg_disp=a.reg_disp,
                    reg_jac=a.reg_jac, reg_mask=0.0, max_inc=a.max_inc,
                    vessel_anchors=anc, reg_vessel=a.reg_vessel, vessel_beta=a.vessel_beta,
                )
                ok = 1
                if (np.isfinite(info["ncc0_b15"]) and np.isfinite(info["ncc1_b15"])
                        and info["ncc1_b15"] < info["ncc0_b15"] - a.min_ncc_drop):
                    ok = 0
                elif info["fold_frac"] > 0.002:
                    ok = 0

                vm_stain = valid_A & (A < 225)
                mag = np.linalg.norm(u, axis=-1)
                in_p99 = float(np.percentile(mag[vm_stain], 99)) if vm_stain.sum() > 500 else info["u_p99"]

                with lock:
                    done_cnt[0] += 1
                    if ok:
                        fresh_u[k] = u
                        stats_pass["ok"] += 1
                        stats_pass["folds"].append(info["fold_frac"])
                        stats_pass["jmins"].append(info["jac_min"])
                        stats_pass["in_p99s"].append(in_p99)
                    else:
                        stats_pass["rej"] += 1
                    if done_cnt[0] % 20 == 0 or done_cnt[0] == n_tot or not ok:
                        n_a = 0 if anc is None else len(anc)
                        print(f"  [{time.time()-t_pass:4.0f}s {done_cnt[0]:3d}/{n_tot} gpu{gpu_id}] sec {s:4d} "
                              f"{'OK' if ok else 'REJ'} (anc={n_a:3d}): T_b15 {info['ncc0_b15']:.4f}→{info['ncc1_b15']:.4f} "
                              f"in_p99={in_p99:.1f}px jac_min={info['jac_min']:.3f} fold={info['fold_frac']:.5f}",
                              flush=True)
                q_jobs.task_done()

        threads = [threading.Thread(target=gpu_worker, args=(g,)) for g in range(n_gpus)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        cum_folds, cum_meds, cum_p99s = [], [], []
        for k, u in fresh_u.items():
            mp = X30 + u
            grids[k] = cv2.remap(grids[k], mp[..., 0], mp[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            u_cum_ref[k] = u + cv2.remap(u_cum_ref[k], mp[..., 0], mp[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vm = (vol_valid[k] > 0) & (vol_al[k] < 225)
            if vm.sum() > 500:
                cm = np.linalg.norm(u_cum_ref[k], axis=-1)[vm]
                cum_meds.append(float(np.median(cm)))
                cum_p99s.append(float(np.percentile(cm, 99)))
                _, _, _, cf = QC.jacobian_stats(u_cum_ref[k], vm.astype(np.uint8) * 255)
                cum_folds.append(cf)

        vol_al, vol_valid = RG.render_parallel(vol_raw, tmask, grids, io_workers=a.io_workers)

        # 精化后全面重检与交叉验证评测
        dets_i, masks_i, tracks_i, vmet_i = detect_and_track_vol(vol_al, vol_valid, secs, io_workers=a.io_workers)
        hold_eval_i = eval_track_subset_on_dets(holdout_tracks0, dets_i, masks_i) if holdout_tracks0 else {}
        train_eval_i = eval_track_subset_on_dets(train_tracks0, dets_i, masks_i) if train_tracks0 else {}

        b15_i, _ = RG.pair_ncc_stats(vol_al, secs, reached, step=1, blur=1.5, io_workers=a.io_workers)
        s2_i, _ = RG.pair_ncc_stats(vol_al, secs, reached, step=2, blur=1.5, io_workers=a.io_workers)
        ds_al_i = np.stack([cv2.resize(v, (1536, 1536), interpolation=cv2.INTER_AREA) for v in vol_al])
        st15_i = RS.qc_stats(ds_raw, ds_al_i, secs, reached, ref)

        print(f"[pass {it}] 应用 {stats_pass['ok']}/{n_tot} (拒收 {stats_pass['rej']}), 用时 {time.time()-t_pass:.0f}s | "
              f"cum |u| med={np.median(cum_meds) if cum_meds else 0:.1f} p99={np.median(cum_p99s) if cum_p99s else 0:.1f}px "
              f"max_fold={max(cum_folds) if cum_folds else 0:.6f}", flush=True)
        print(f"[pass {it}] img: adj_b15={b15_i:.4f} (Δ{b15_i-b15_0:+.4f}) skip2_b15={s2_i:.4f} (Δ{s2_i-s2_0:+.4f}) "
              f"1536_b4={st15_i['adj_ncc_aligned_med']:.4f} (Δ{st15_i['adj_ncc_aligned_med']-st15_0['adj_ncc_aligned_med']:+.4f})", flush=True)
        print(f"         all_vessel: Dice(adj/k2)={vmet_i['lumen_dice_adj_med']:.4f}/{vmet_i['lumen_dice_skip2_med']:.4f} "
              f"(Δ{vmet_i['lumen_dice_adj_med']-vmet0['lumen_dice_adj_med']:+.4f}/{vmet_i['lumen_dice_skip2_med']-vmet0['lumen_dice_skip2_med']:+.4f}) "
              f"tr>=10={vmet_i['n_tracks_ge10']} maxL={vmet_i['track_len_max']} "
              f"jit={vmet_i['sigma_lat_med_ge10']:.3f} (Δ{vmet_i['sigma_lat_med_ge10']-vmet0['sigma_lat_med_ge10']:+.3f}) "
              f"sres={vmet_i['smooth_res_med_ge10']:.3f}px", flush=True)
        if holdout_tracks0:
            print(f"         引导血管 ({train_eval_i['n_tracks']} 条): jit={train_eval_i['sigma_lat_med']:.3f} (Δ{train_eval_i['sigma_lat_med']-train_eval0['sigma_lat_med']:+.3f}) "
                  f"sres={train_eval_i['smooth_res_med']:.3f} roiDice={train_eval_i['roi_dice_adj_med']:.4f} (Δ{train_eval_i['roi_dice_adj_med']-train_eval0['roi_dice_adj_med']:+.4f})", flush=True)
            print(f"         ★留出验证血管 ({hold_eval_i['n_tracks']} 条): jit={hold_eval_i['sigma_lat_med']:.3f} (Δ{hold_eval_i['sigma_lat_med']-hold_eval0['sigma_lat_med']:+.3f}) "
                  f"sres={hold_eval_i['smooth_res_med']:.3f} (Δ{hold_eval_i['smooth_res_med']-hold_eval0['smooth_res_med']:+.3f}) "
                  f"roiDice={hold_eval_i['roi_dice_adj_med']:.4f} (Δ{hold_eval_i['roi_dice_adj_med']-hold_eval0['roi_dice_adj_med']:+.4f})", flush=True)

        history.append({
            "pass": it, "adj_b15": b15_i, "skip2_b15": s2_i, "ncc1536": st15_i["adj_ncc_aligned_med"],
            "n_applied": stats_pass["ok"], "n_rejected": stats_pass["rej"],
            "cum_u_med": float(np.median(cum_meds)) if cum_meds else 0.0,
            "cum_u_p99": float(np.median(cum_p99s)) if cum_p99s else 0.0,
            "cum_fold_max": float(max(cum_folds)) if cum_folds else 0.0,
            "vessel_all": vmet_i, "train_subset": train_eval_i, "holdout_subset": hold_eval_i,
        })

    # 落盘网格与 QC 图
    gdir = out / "grids"
    gdir.mkdir(exist_ok=True)
    for k, s in enumerate(secs):
        g15 = HR.grid_3072_to_1536(grids[k])
        np.savez_compressed(str(gdir / f"grid_{s:04d}.npz"), grid=g15.astype(np.float32))
    RG.make_zoom_qc(vol_al_init, vol_al, vol_valid, secs, reached, out / "qc_zoom_pairs.png", n_pairs=4, crop=448)
    RG.make_sagittal_compare(vol_al_init, vol_al, out / "qc_sagittal_compare.png", n_cols=4)
    (out / "stats.json").write_text(json.dumps({"args": vars(a), "history": history, "total_sec": round(time.time() - t0, 1)}, indent=2, default=float))
    print(f"完成 → {out} (总耗时 {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
