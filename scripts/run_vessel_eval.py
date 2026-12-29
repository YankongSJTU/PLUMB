# -*- coding: utf-8 -*-
"""三数据集 4 阶段 (raw / pose / stack_gw / stack_hr) 3D 血管连续性定量评测与 3D 血管树重建可视化.

在严格统一的 2048×2048 几何摆位与同一套检测/追踪器 (vreg/vessel_track.py) 下, 对比:
  1) raw:      仅质心居中 (无配准)
  2) pose:     全局位姿图仿射 (pairs_g_lr/poses.npz, 无弹性)
  3) stack_gw: 1536 粗弹性 groupwise (export_2048)
  4) stack_hr: 3072 GPU 细尺度微分同胚弹性 (export_hr_2048)

输出 (<out>/<dataset>/):
  - summary.json: 4 阶段完整定量指标 (无参数掩码 Dice + 3D 轨迹长度/连续率 + 横向抖动 + 同数量 Top-K 无幸存者偏差抖动)
  - tracks_stack_hr.json: stack_hr 的全部 3D 血管轨迹 (L>=5, 供 3D 可视化与显式血管约束使用)
  - vessel_3d_compare.png: XY/XZ/YZ 三视图 3D 血管树对比图 (pose vs stack_gw vs stack_hr)

用法:
  python -I run_vessel_eval.py --data brainA --out vessel_eval/brainA --workers 32
  python -I run_vessel_eval.py --data brainB/sections_v5 --out vessel_eval/brainB --blank-frag --workers 32
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from vreg import vessel_track as VT
from vreg import stackwise as SW
from vreg.imio import imread, imwrite
import export_stack as ES
import run_stack as RS


def _render_2048_from_grid(data: Path, s: int, grid15: np.ndarray, size: int = 2048,
                           work: int = 1536, blank_frag: bool = False):
    """与 export_stack.export_one 100% 一致的内存渲染 (2048 灰度 + tissue mask)."""
    gray = imread(data / f"sec_{s:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
    tis = imread(data / f"sec_{s:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None
    frag = None
    if blank_frag:
        frag = imread(data / f"sec_{s:04d}_frag.png", cv2.IMREAD_GRAYSCALE)
        if frag is not None and frag.shape != gray.shape[:2]:
            frag = cv2.resize(frag, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    sc, off = ES.section_placement(gray, tis if tis is not None else np.zeros_like(gray), work)
    e = size / work
    u = (np.arange(size, dtype=np.float32) + 0.5) / e - 0.5
    mx, my = np.meshgrid(u, u)
    gx = cv2.remap(grid15[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gy = cv2.remap(grid15[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    nat_x = (gx - off[0] + 0.5) / sc - 0.5
    nat_y = (gy - off[1] + 0.5) / sc - 0.5
    r = 1.0 / (e * sc)
    src = gray
    if r > 1.15:
        src = cv2.GaussianBlur(gray, (0, 0), 0.55 * np.sqrt(r * r - 1.0))
    img = cv2.remap(src, nat_x, nat_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    if frag is not None:
        fm = cv2.remap(frag, nat_x, nat_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img[fm > 0] = 240
    m = cv2.remap(tis, nat_x, nat_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) if tis is not None else None
    return img, m


def _detect_worker(task):
    """子进程单切片检测: 返回 (z, dets, lumen_mask_half) — mask 缩到 1024 省 IPC 与内存, Dice 精度一致."""
    cv2.setNumThreads(1)
    mode, z, s, data_str, extra, blank_frag = task
    data = Path(data_str)
    if mode == "export":
        exp_dir = Path(extra)
        img = imread(exp_dir / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
        tis = imread(exp_dir / f"sec_{s:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    else:
        # raw 或 pose: 现算 1536 仿射网格并渲染 2048
        X15 = np.stack(np.meshgrid(np.arange(1536), np.arange(1536)), axis=-1).astype(np.float32)
        if mode == "raw":
            g15 = X15
        else:
            P = np.asarray(extra, dtype=np.float32)
            g15 = SW._affine_apply(P, X15)
        img, tis = _render_2048_from_grid(data, s, g15, size=2048, work=1536, blank_frag=blank_frag)
    if img is None:
        return z, [], np.zeros((1024, 1024), np.uint8)
    dets, lm, _ = VT.detect_vessels_gray(img, tis, z=z, sec=s, detect_dark=False, return_mask=True)
    # 降采 1024 用于无参数掩码 Dice (省 4× IPC 内存, 同时保留全部管腔连通性)
    lm_half = cv2.resize(lm, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    return z, dets, lm_half


def eval_stage(name: str, mode: str, extra_map, secs, data: Path, blank_frag: bool, workers: int):
    t0 = time.time()
    tasks = []
    for z, s in enumerate(secs):
        ex = extra_map if mode == "export" else (None if mode == "raw" else extra_map[s])
        tasks.append((mode, z, s, str(data), ex, blank_frag))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_detect_worker, tasks))
    results.sort(key=lambda x: x[0])
    dets_by_z = [r[1] for r in results]
    masks = [r[2] for r in results]

    tracks = VT.track_vessels_3d(dets_by_z, max_gap=2, base_dist_gate=16.0, max_area_ratio=2.8)
    metrics = VT.evaluate_vessel_continuity(dets_by_z, tracks, lumen_masks=masks)

    # 额外计算分段与抖动分布, 供诊断显式约束潜力
    tr10 = [t for t in tracks if t.length >= 10]
    sigs10 = [VT.track_smoothness_metrics(t)["sigma_lat"] for t in tr10]
    sigs10 = [x for x in sigs10 if np.isfinite(x)]
    if sigs10:
        arr = np.array(sigs10)
        metrics["sigma_lat_gt2_frac"] = round(float((arr > 2.0).mean()), 4)
        metrics["sigma_lat_gt3_frac"] = round(float((arr > 3.0).mean()), 4)
        metrics["sigma_lat_p25_ge10"] = round(float(np.percentile(arr, 25)), 3)
        metrics["sigma_lat_p75_ge10"] = round(float(np.percentile(arr, 75)), 3)
    metrics["elapsed_s"] = round(time.time() - t0, 1)
    return metrics, dets_by_z, tracks


def _render_3d_panel(tracks, N_z: int, bg_gray: np.ndarray, title: str, min_len: int = 8):
    """单列三视图: 上 XY 俯视 (1024×1024, 叠中层切片淡背景), 下左 XZ 侧视 (512×420), 下右 YZ 侧视 (512×420).
    轨迹颜色按长度 JET 映射 (越长越暖红), 线宽 1-2px."""
    xy = cv2.cvtColor(cv2.resize(bg_gray, (1024, 1024), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    # 淡化背景突出彩色 3D 血管树
    xy = np.clip(xy.astype(np.float32) * 0.45 + 135.0, 0, 255).astype(np.uint8)

    H_side, W_side = 420, 512
    xz = np.full((H_side, W_side, 3), 20, np.uint8)
    yz = np.full((H_side, W_side, 3), 20, np.uint8)

    sel = [t for t in tracks if t.length >= min_len]
    # 先画短的再画长的, 避免长血管被盖住
    sel.sort(key=lambda t: t.length)
    max_l = max([t.length for t in sel] + [min_len + 1])

    for tr in sel:
        norm = min(1.0, (tr.length - min_len) / max(1.0, min(max_l, 50) - min_len))
        # Turbo/Jet 伪彩 (青蓝->绿->黄->橙红)
        col_arr = cv2.applyColorMap(np.array([[int(round(norm * 255))]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
        col = (int(col_arr[0]), int(col_arr[1]), int(col_arr[2]))
        thick = 2 if tr.length >= 15 else 1

        pts_xy = np.array([[int(round(d.cx * 0.5)), int(round(d.cy * 0.5))] for d in tr.dets], np.int32)
        cv2.polylines(xy, [pts_xy], False, col, thick, cv2.LINE_AA)

        # XZ: 横轴 = x (0..2048 -> 0..W_side), 纵轴 = z (0..N_z -> 30..H_side-12)
        pts_xz = np.array([
            [int(round(d.cx / 2048.0 * (W_side - 1))),
             int(round(30 + d.z / max(1, N_z - 1) * (H_side - 44)))]
            for d in tr.dets
        ], np.int32)
        cv2.polylines(xz, [pts_xz], False, col, 1, cv2.LINE_AA)

        # YZ: 横轴 = y, 纵轴 = z
        pts_yz = np.array([
            [int(round(d.cy / 2048.0 * (W_side - 1))),
             int(round(30 + d.z / max(1, N_z - 1) * (H_side - 44)))]
            for d in tr.dets
        ], np.int32)
        cv2.polylines(yz, [pts_yz], False, col, 1, cv2.LINE_AA)

    cv2.rectangle(xy, (0, 0), (1024, 38), (22, 22, 22), -1)
    cv2.putText(xy, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(xz, f"X-Z side view (L>={min_len}, n={len(sel)})", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(yz, f"Y-Z side view (z=0..{N_z-1})", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)

    sides = np.hstack([xz, yz])
    return np.vstack([xy, sides])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", default=None, help="位姿图 npz (默认自动探测 pairs_g_lr/poses.npz)")
    ap.add_argument("--blank-frag", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--min-len-viz", type=int, default=8)
    a = ap.parse_args()

    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 以 export_hr_2048 中的切片集合为准 (天然跳过空白片, 保证各阶段严格同集合)
    # 环境变量可覆盖各阶段目录 (变体实验: 校准位姿的 gw/末级, 或纯 LNCC 末级): VREG_GW_DIR, VREG_HR_DIR, VREG_FINAL_DIR, VREG_FINAL_NAME
    hr_dir = data / os.environ.get("VREG_HR_DIR", "export_hr_2048")
    gw_dir = data / os.environ.get("VREG_GW_DIR", "export_2048")
    vsal_dir = data / os.environ.get("VREG_FINAL_DIR", "export_hr_vsal_2048")
    final_name = os.environ.get("VREG_FINAL_NAME", "hr_vsal")
    secs = sorted(int(p.stem.split("_")[1]) for p in hr_dir.glob("sec_[0-9][0-9][0-9][0-9].png"))
    if not secs:
        sys.exit(f"未在 {hr_dir} 找到导出切片")

    pfile = Path(a.poses) if a.poses else data / "pairs_g_lr" / "poses.npz"
    if not pfile.exists():
        # 兼容 brainA 旧命名
        alt = data / "pairs_ncc_g_lr" / "poses.npz"
        if alt.exists():
            pfile = alt
    poses = RS.load_poses(pfile) if pfile.exists() else None
    print(f"=== 3D 血管连续性评测: {data} ({len(secs)} 片, poses={'有' if poses else '无'}) ===", flush=True)

    stages = [("raw", "raw", None)]
    if poses is not None:
        # 仅在所有切片都有位姿时评 pose (若有极个别缺失用恒等补)
        I23 = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        pose_map = {s: poses.get(s, I23) for s in secs}
        stages.append(("pose", "pose", pose_map))
    if gw_dir.exists():
        stages.append(("stack_gw", "export", str(gw_dir)))
    stages.append(("stack_hr", "export", str(hr_dir)))
    if vsal_dir.exists():
        stages.append((final_name, "export", str(vsal_dir)))

    all_metrics = {}
    all_tracks = {}
    for nm, mode, extra in stages:
        m, dets_z, tracks = eval_stage(nm, mode, extra, secs, data, a.blank_frag, a.workers)
        all_metrics[nm] = m
        all_tracks[nm] = tracks
        print(f"  [{nm:8s}] ({m['elapsed_s']:4.1f}s) dets/sl={m['n_dets_per_slice']:5.1f} | "
              f"lumenDice(adj/k2)={m['lumen_dice_adj_med']:.4f}/{m['lumen_dice_skip2_med']:.4f} | "
              f"tr(>=5/10/20)={m['n_tracks_ge5']:4d}/{m['n_tracks_ge10']:3d}/{m['n_tracks_ge20']:3d} "
              f"maxL={m['track_len_max']:3d} cont10={100*m['continuity_rate_ge10']:4.1f}% | "
              f"sigma_lat(>=10) med={m['sigma_lat_med_ge10']:.3f} p90={m['sigma_lat_p90_ge10']:.3f} "
              f"sres={m['smooth_res_med_ge10']:.3f}px", flush=True)

    # 同数量 Top-K 最长轨迹横向抖动对比 (消除幸存者偏差)
    cand_stages = [nm for nm in ("pose", "stack_gw", "stack_hr", final_name) if nm in all_tracks]
    k_common = min(len([t for t in all_tracks[nm] if t.length >= 10]) for nm in cand_stages) if cand_stages else 0
    topk_cmp = {}
    if k_common >= 5:
        for nm in cand_stages:
            top_t = all_tracks[nm][:k_common]
            sigs = [VT.track_smoothness_metrics(t)["sigma_lat"] for t in top_t]
            sres = [VT.track_smoothness_metrics(t)["smooth_res"] for t in top_t]
            lens = [t.length for t in top_t]
            topk_cmp[nm] = {
                "K": k_common,
                "len_med": float(np.median(lens)),
                "sigma_lat_med": round(float(np.nanmedian(sigs)), 3),
                "smooth_res_med": round(float(np.nanmedian(sres)), 3),
            }
        print(f"  [Top-{k_common} 最长轨迹无偏对照] " +
              " | ".join(f"{nm}: len_med={v['len_med']:.0f}, sigma_lat={v['sigma_lat_med']:.3f}px, sres={v['smooth_res_med']:.3f}px"
                         for nm, v in topk_cmp.items()), flush=True)

    # 保存 summary.json 与最新最优阶段的 3D 血管轨迹 (L>=5)
    best_stage = "hr_vsal" if "hr_vsal" in all_tracks else "stack_hr"
    summary = {"data": str(data), "n_secs": len(secs), "best_stage": best_stage,
               "stages": all_metrics, "topk_unbiased": topk_cmp}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    hr_tr_json = []
    for tr in all_tracks[best_stage]:
        if tr.length < 5:
            continue
        sm = VT.track_smoothness_metrics(tr)
        hr_tr_json.append({
            "tid": tr.tid, "kind": tr.kind, "length": tr.length, "z_span": tr.z_span,
            "sigma_lat": sm["sigma_lat"], "smooth_res": sm["smooth_res"],
            "pts": [[d.z, d.sec, round(d.cx, 2), round(d.cy, 2), round(d.equiv_r, 2), round(d.contrast, 1)] for d in tr.dets],
        })
    (out / f"tracks_{best_stage}.json").write_text(json.dumps({"n_secs": len(secs), "secs": secs, "tracks": hr_tr_json}))

    # 3D 血管树三视图对比 PNG (若有 hr_vsal 则对比 pose vs stack_gw vs hr_vsal)
    mid_sec = secs[len(secs) // 2]
    bg_dir = vsal_dir if vsal_dir.exists() else hr_dir
    bg_mid = imread(bg_dir / f"sec_{mid_sec:04d}.png", cv2.IMREAD_GRAYSCALE)
    viz_stages = ("pose", "stack_gw", "hr_vsal") if "hr_vsal" in all_tracks else ("pose", "stack_gw", "stack_hr")
    panels = []
    for nm in viz_stages:
        if nm not in all_tracks:
            continue
        m = all_metrics[nm]
        title = (f"{nm} | Dice={m['lumen_dice_adj_med']:.3f} | "
                 f"tr>=10:{m['n_tracks_ge10']} maxL={m['track_len_max']} | "
                 f"jit={m['sigma_lat_med_ge10']:.2f}px")
        panels.append(_render_3d_panel(all_tracks[nm], len(secs), bg_mid, title, min_len=a.min_len_viz))
    if panels:
        sep = np.full((panels[0].shape[0], 8, 3), 80, np.uint8)
        canvas = np.hstack([p for pair in zip(panels, [sep] * len(panels)) for p in pair][:-1])
        # 缩到宽 2400 便于清晰阅览与传输
        sc = 2400.0 / canvas.shape[1]
        canvas = cv2.resize(canvas, (2400, int(round(canvas.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        imwrite(out / "vessel_3d_compare.png", canvas, ".png")
        print(f"  保存 3D 血管树对比图 → {out / 'vessel_3d_compare.png'}", flush=True)


if __name__ == "__main__":
    main()
