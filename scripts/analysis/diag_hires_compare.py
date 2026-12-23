# -*- coding: utf-8 -*-
"""高分辨率 (3072) 弹性精化多方案同口径对比:
在指定切片区间上对比 起点 (stack_gw 1536) vs CPU m12 (若有) vs GPU 精化方案 (一个或多个),
输出:
  1) 逐对/汇总细尺度 NCC (blur=1.5, blur=3.0 @3072) + 跨 2 片 (k=2) 防过拟合 NCC;
  2) 并排局部 400×400 @3072 血管/脑室放大红绿叠图对比 PNG (直观肉眼验收).

用法:
  python -I scripts/analysis/diag_hires_compare.py --data brainA --start 217 --end 222 \
      --dirs stack_gw,stack_hr_m12,stack_hr_gpu --out qc/compare_hr_217_222.png
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import hires as HR
from vreg.imio import imwrite


def render_from_grids(data: Path, subdir: str, secs):
    gdir = data / subdir / "grids"
    vol = []
    for s in secs:
        sec = HR.load_x2(data, s, 1536)
        gp = gdir / f"grid_{s:04d}.npz"
        if sec is None or not gp.exists():
            vol.append(np.full((3072, 3072), 240, np.uint8))
            continue
        g15 = np.load(str(gp))["grid"].astype(np.float32)
        g30 = HR.grid_1536_to_3072(g15) if g15.shape[0] == 1536 else g15
        vol.append(HR.warp_x2(sec["gray"], g30))
    return np.stack(vol, axis=0)


def eval_vol(vol, secs):
    b15, b30, k2 = [], [], []
    for k in range(len(secs) - 1):
        a, b = vol[k], vol[k + 1]
        m = (a < 225) & (b < 225)
        b15.append((secs[k], secs[k + 1], HR.ncc_masked(a, b, m, 1.5)))
        b30.append((secs[k], secs[k + 1], HR.ncc_masked(a, b, m, 3.0)))
    for k in range(len(secs) - 2):
        a, b = vol[k], vol[k + 2]
        m = (a < 225) & (b < 225)
        k2.append((secs[k], secs[k + 2], HR.ncc_masked(a, b, m, 1.5)))
    return b15, b30, k2


def overlay_rg(x, y):
    rgb = np.zeros(x.shape + (3,), np.uint8)
    rgb[..., 1] = x
    rgb[..., 0] = y
    rgb[..., 2] = y
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--dirs", required=True, help="逗号分隔的子目录名, 如 stack_gw,stack_hr_m12,stack_hr_gpu")
    ap.add_argument("--out", default=None, help="输出局部血管放大对比 PNG 路径")
    ap.add_argument("--crop", type=int, default=448)
    a = ap.parse_args()

    data = Path(a.data)
    secs = list(range(a.start, a.end + 1))
    dirs = [x.strip() for x in a.dirs.split(",") if x.strip()]

    vols = {}
    stats = {}
    for d in dirs:
        vols[d] = render_from_grids(data, d, secs)
        stats[d] = eval_vol(vols[d], secs)

    print(f"=== 同口径 3072 细尺度对比 ({a.data} sec {a.start}..{a.end}, 均经 grids -> 精确像素中心重采) ===")
    hdr = f"{'方案':16s} | {'adj b1.5 中位':>13s} | {'adj b3.0 中位':>13s} | {'skip2 b1.5 中位':>15s}"
    print(hdr)
    print("-" * len(hdr))
    for d in dirs:
        b15, b30, k2 = stats[d]
        m15 = np.nanmedian([v for _, _, v in b15])
        m30 = np.nanmedian([v for _, _, v in b30])
        mk2 = np.nanmedian([v for _, _, v in k2])
        print(f"{d:16s} | {m15:13.4f} | {m30:13.4f} | {mk2:15.4f}")

    if len(secs) <= 12:
        print("\n逐对 blur=1.5 明细:")
        print("pair      | " + " | ".join(f"{d:>12s}" for d in dirs))
        for idx in range(len(secs) - 1):
            s0, s1 = secs[idx], secs[idx + 1]
            row = f"{s0:4d}-{s1:4d} | " + " | ".join(f"{stats[d][0][idx][2]:12.4f}" for d in dirs)
            print(row)

    if a.out:
        # 选最多 3 对, 在每对上挑 2 个高对比度内部 ROI (含血管/脑室壁) 并排对比各方案
        ref_v = vols[dirs[-1]]
        n_p = min(3, len(secs) - 1)
        picks = np.linspace(0, len(secs) - 2, n_p).astype(int)
        half = a.crop // 2
        rows = []
        for k in picks:
            vm = (ref_v[k] < 225) & (ref_v[k + 1] < 225)
            vm_in = cv2.erode(vm.astype(np.uint8) * 255, np.ones((a.crop // 4, a.crop // 4), np.uint8)) > 0
            hp = np.abs(ref_v[k].astype(np.float32) - cv2.GaussianBlur(ref_v[k].astype(np.float32), (0, 0), 8.0))
            eng = cv2.boxFilter(hp * vm, -1, (a.crop, a.crop), normalize=True)
            H, W = ref_v[k].shape
            eng[:half, :] = 0; eng[H - half:, :] = 0; eng[:, :half] = 0; eng[:, W - half:] = 0
            eng[~vm_in] = 0
            if eng.max() > 0:
                cy, cx = np.unravel_index(int(np.argmax(eng)), eng.shape)
                cy, cx = int(cy), int(cx)
            else:
                ys, xs = np.nonzero(vm)
                cy = int(np.clip(np.median(ys), half, H - half))
                cx = int(np.clip(np.median(xs), half, W - half))
            sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
            tiles = []
            for d in dirs:
                pa, pb = vols[d][k][sl], vols[d][k + 1][sl]
                ov = overlay_rg(pa, pb)
                m = (pa < 225) & (pb < 225)
                sc = HR.ncc_masked(pa, pb, m, 1.5)
                cv2.rectangle(ov, (0, 0), (a.crop, 26), (18, 18, 18), -1)
                cv2.putText(ov, f"{d} | {secs[k]}-{secs[k+1]} b1.5={sc:.3f}", (6, 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
                tiles.append(ov)
            rows.append(np.hstack(tiles))
        out_p = Path(a.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        imwrite(out_p, np.vstack(rows), ".png")
        print(f"保存对比拼图 → {out_p}")


if __name__ == "__main__":
    main()
