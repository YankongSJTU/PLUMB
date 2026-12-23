# -*- coding: utf-8 -*-
"""在三个数据集的 export_hr_2048 代表性切片上抽检血管截面检测器 (vreg/vessel_track.py),
输出全局叠图 + 512×512 局部 1:1 放大叠图, 供肉眼验收检测器精度与参数调节.
用法:
  python -I scripts/analysis/diag_vessel_detect.py --root /export/home/kongyan/vesselreg --out qc/vessel_detect_check
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import vessel_track as VT
from vreg.imio import imread, imwrite


def check_one(img_path: Path, tis_path: Path, tag: str, out_dir: Path, detect_dark: bool):
    gray = imread(img_path, cv2.IMREAD_GRAYSCALE)
    tis = imread(tis_path, cv2.IMREAD_GRAYSCALE) if tis_path.exists() else None
    dets, lm, dm = VT.detect_vessels_gray(gray, tis, detect_dark=detect_dark, return_mask=True)
    n_l = sum(1 for d in dets if d.kind == "lumen")
    n_d = sum(1 for d in dets if d.kind == "dark")
    r_med = np.median([d.equiv_r for d in dets]) if dets else 0.0
    print(f"  {tag:24s}: total={len(dets):4d} (lumen={n_l:4d}, dark={n_d:3d}), equiv_r_med={r_med:.1f}px", flush=True)

    # 叠图: 青色=lumen 轮廓+圆心, 橙色=dark 轮廓
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cnts_l, _ = cv2.findContours(lm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, cnts_l, -1, (220, 180, 0), 2)   # BGR 青蓝
    if dm.any():
        cnts_d, _ = cv2.findContours(dm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts_d, -1, (0, 140, 255), 2)  # BGR 橙

    # 全局缩略 1024 + 选血管最密集的一个 512×512 区域做 1:1 放大 (×2 显示成 1024)
    full10 = cv2.resize(vis, (1024, 1024), interpolation=cv2.INTER_AREA)
    H, W = gray.shape
    crop = 512
    half = crop // 2
    # 用检出点密度找最丰富的区域
    dens = np.zeros((H, W), np.float32)
    for d in dets:
        ix, iy = int(np.clip(d.cx, 0, W - 1)), int(np.clip(d.cy, 0, H - 1))
        dens[iy, ix] += 1.0
    dens = cv2.boxFilter(dens, -1, (crop, crop), normalize=False)
    dens[:half, :] = 0; dens[H - half:, :] = 0; dens[:, :half] = 0; dens[:, W - half:] = 0
    if dens.max() > 0:
        cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    else:
        cy, cx = H // 2, W // 2
    sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    # 在全局图上标红框
    cv2.rectangle(full10, ((cx - half) // 2, (cy - half) // 2), ((cx + half) // 2, (cy + half) // 2), (0, 0, 255), 2)
    zoom10 = cv2.resize(vis[sl], (1024, 1024), interpolation=cv2.INTER_NEAREST)
    raw10 = cv2.resize(cv2.cvtColor(gray[sl], cv2.COLOR_GRAY2BGR), (1024, 1024), interpolation=cv2.INTER_NEAREST)

    for im, lbl in [(full10, f"{tag} | lumen={n_l} dark={n_d}"),
                    (raw10, f"RAW 512x512 ({cx},{cy})"),
                    (zoom10, "DETECTED (cyan=lumen, orange=dark)")]:
        cv2.rectangle(im, (0, 0), (1024, 34), (20, 20, 20), -1)
        cv2.putText(im, lbl, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    return np.hstack([full10, raw10, zoom10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/export/home/kongyan/vesselreg")
    ap.add_argument("--out", default="qc/vessel_detect_check")
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    plan = [
        ("pancreas", "pancreas/export_hr_2048", [20, 47, 80], False),
        ("brainA", "brainA/export_hr_2048", [80, 197, 320], False),
        ("brainB", "brainB/sections_v5/export_hr_2048", [80, 186, 300], False),
    ]
    for name, rel, secs, dd in plan:
        print(f"=== {name} ===", flush=True)
        rows = []
        for s in secs:
            p = root / rel / f"sec_{s:04d}.png"
            tp = root / rel / f"sec_{s:04d}_tissue.png"
            if p.exists():
                rows.append(check_one(p, tp, f"{name}_sec{s:04d}", out, dd))
        if rows:
            # 宽 3072 略缩到 2400 便于快速传输与清晰阅览
            grid = np.vstack(rows)
            sc = 2400.0 / grid.shape[1]
            grid = cv2.resize(grid, (2400, int(round(grid.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            imwrite(out / f"detect_{name}.png", grid, ".png")
            print(f"  saved {out / f'detect_{name}.png'}", flush=True)


if __name__ == "__main__":
    main()
