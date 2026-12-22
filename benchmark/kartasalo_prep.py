# -*- coding: utf-8 -*-
"""Kartasalo 2018 3D 组织重建基准 → 本管线输入 (集群 CPU 作业).

输入 (解压后的不可信数据, 用 -I 运行): <src>/Data_to_IDA/{liver,prostate}/NNN.tif  全分辨率 RGB TIFF
      (肝 21249x19457, 0.46 µm/px, PackBits 条带) + <src>/Data_to_IDA/fiducialcoordinates_*.txt
产物:
  <out>/sec_XXXX_gray.png|_tissue.png|_hole.png          目标分辨率 (默认 4 µm/px, 与 pancreas 一致), 与 server_prep_pancreas.py 同一套掩码
  <out>/lm_<obs>/sec_XXXX_gray.png (+_tissue.png 复制)      landmark 圆盘图, 集合 a = 该片作为配对 (i, i+1) 第一张时的 4 个点 (灰度级 35/60/85/110, 黑底 0)
  <out>/lm_<obs>b/sec_XXXX_gray.png                          集合 b = 该片作为配对 (i-1, i) 第二张时的 4 个点 (仅前列腺; 同样的灰度级, 单独一张图:
        同一片的两个集合是同一批特征被标了两次 (中位相距 65-90 µm), 画在一张图里会互相覆盖)
  <out>/landmarks_scaled_obs<obs>.json  每片每点的坐标 (gray 图像素坐标, x 向右 y 向下) 及缩放信息
  <out>/prep_manifest.csv
用法: python -I benchmark/kartasalo_prep.py --src <extracted>/Data_to_IDA --set liver --out kartasalo/liver --observer 1 [--workers 8]
"""
import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import cv2
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server_prep_pancreas import tissue_and_holes   # noqa: E402
from vreg.imio import imwrite                        # noqa: E402

LEVELS_A = [35, 60, 85, 110]
LEVELS_B = [35, 60, 85, 110]     # 集合 b 单独一张图, 用同样的灰度级
DISK_R_FRAC = 0.007      # 圆盘半径 = 图像短边 × 0.007 (肝 2238 → 16 px, 前列腺 1709 → 12 px)
# 坐标文件里每个点的两个数与表头一致: 第一个是 y (行), 第二个是 x (列) (肝/前列腺都如此).
# 2026-12-22 核验: 肝 003/020/021 按 y 在前画圈正好落在 4 个激光孔上 (runs/sota_qc/kartasalo/liver_dbg/liver_convention_check.png),
# 按 x 在前则是随机组织位置; 前列腺按 x 在前有 233/148 个点落到 1709×2575 的图像之外, y 在前 0 个.
COORD_ORDER = {"liver": "yx", "prostate": "yx"}


def read_fiducials(txt, order="xy"):
    """返回 [(filename, pts)], pts = [(x, y)] × 4 (肝) 或 8 (前列腺: 前 4 为集合 a, 后 4 为集合 b)."""
    rows = []
    with open(txt, encoding="utf-8-sig") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            vals = [float(v) for v in parts[1:] if v.strip() != ""]
            pts = []
            for k in range(0, len(vals) - 1, 2):
                a, b = vals[k], vals[k + 1]
                pts.append((a, b) if order == "xy" else (b, a))     # 统一成 (x, y): x = 列, y = 行
            rows.append((parts[0].strip(), pts))
    return header, rows


def process_one(args):
    src_tif, out, observer, k, target_um, mpp, pts_a, pts_b = args
    t0 = time.time()
    out = Path(out)
    g_out, t_out, h_out = out / f"sec_{k:04d}_gray.png", out / f"sec_{k:04d}_tissue.png", out / f"sec_{k:04d}_hole.png"
    meta_p = out / f"sec_{k:04d}_prep.json"
    row = {"sec": k, "src": Path(src_tif).name}
    if not (g_out.exists() and t_out.exists() and meta_p.exists()):
        cv2.setNumThreads(2)
        with tifffile.TiffFile(src_tif) as tf:
            arr = tf.series[0].asarray()                    # (H, W, 3) uint8
        img = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr    # 与 PIL convert('L') 同一 luma 公式
        del arr
        H0, W0 = img.shape
        s = mpp / target_um                                  # 原像素 → 目标像素 的比例
        if max(H0, W0) * s > 4096:
            s = 4096 / max(H0, W0)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        tis, ho = tissue_and_holes(img)
        imwrite(g_out, img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
        imwrite(t_out, tis, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
        imwrite(h_out, ho, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
        meta_p.write_text(json.dumps({"scale": s, "shape": [img.shape[0], img.shape[1]], "src_shape": [H0, W0]}), encoding="utf-8")
    else:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        img = cv2.imread(str(g_out), cv2.IMREAD_GRAYSCALE)
        tis = cv2.imread(str(t_out), cv2.IMREAD_GRAYSCALE)
        ho = cv2.imread(str(h_out), cv2.IMREAD_GRAYSCALE)
        s = meta["scale"]
    h, w = img.shape
    r = max(6, int(round(min(h, w) * DISK_R_FRAC)))
    lm = {"sec": k, "scale": s, "shape": [h, w], "a": [], "b": []}
    for grp, pts, levels, suffix in (("a", pts_a, LEVELS_A, ""), ("b", pts_b, LEVELS_B, "b")):
        if not pts:
            continue
        disk = np.zeros((h, w), np.uint8)
        for j, (x, y) in enumerate(pts):                 # pts = (x, y), 原图像素坐标
            xx, yy = x * s, y * s
            lm[grp].append([round(xx, 3), round(yy, 3)])
            cv2.circle(disk, (int(round(xx)), int(round(yy))), r, levels[j], -1, lineType=cv2.LINE_8)
        lm_dir = out / f"lm_{observer}{suffix}"
        lm_dir.mkdir(parents=True, exist_ok=True)
        imwrite(lm_dir / f"sec_{k:04d}_gray.png", disk, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
        imwrite(lm_dir / f"sec_{k:04d}_tissue.png", tis, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
    row.update(ok=1, w=w, h=h, scale=round(s, 6), um_px=round(mpp / s, 3),
               tissue_pct=round(100 * float(tis.mean()) / 255, 2), hole_pct=round(100 * float(ho.mean()) / 255, 2),
               sec_time=round(time.time() - t0, 1))
    return row, lm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="解压目录, 其下有 liver/ prostate/ 和 fiducialcoordinates_*.txt")
    ap.add_argument("--set", required=True, choices=["liver", "prostate"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--observer", type=int, default=1, choices=[1, 2])
    ap.add_argument("--target-um", type=float, default=4.0)
    ap.add_argument("--mpp", type=float, default=0.46, help="原始 µm/px (20x)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 片 (调试)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    txt = src / f"fiducialcoordinates_{a.set}_observer{a.observer}.txt"
    header, rows = read_fiducials(txt, COORD_ORDER[a.set])
    n_pts = len(rows[0][1])
    by_name = {name: pts for name, pts in rows}
    tifs = sorted((src / a.set).glob("*.tif"))
    if a.limit:
        tifs = tifs[: a.limit]
    print(f"[{a.set}] {len(tifs)} TIFF, fiducials {len(rows)} rows x {n_pts} pts; header: {header[:6]}", flush=True)
    jobs = []
    for k, p in enumerate(tifs, 1):
        pts_a = by_name[p.name][:4] if p.name in by_name else []          # 本片作为配对 (k, k+1) 的第一张
        prev = tifs[k - 2].name if k >= 2 else None                        # 前列腺: 本片作为配对 (k-1, k) 的第二张 → 上一行后 4 个点
        pts_b = by_name[prev][4:8] if (n_pts == 8 and prev in by_name) else []
        jobs.append((str(p), str(out), a.observer, k, a.target_um, a.mpp, pts_a, pts_b))
    rows_out, lms = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for row, lm in ex.map(process_one, jobs):
            rows_out.append(row); lms.append(lm)
            print(f"  [{row['sec']}/{len(jobs)}] {row['src']} {row.get('w')}x{row.get('h')} um/px={row.get('um_px')} "
                  f"tissue={row.get('tissue_pct')}% hole={row.get('hole_pct')}% ({row.get('sec_time')}s)", flush=True)
    keys = sorted({k for r in rows_out for k in r}, key=lambda x: (x != "sec", x))
    with open(out / "prep_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for r in rows_out:
            wr.writerow({k: r.get(k, "") for k in keys})
    meta = {"set": a.set, "observer": a.observer, "src": str(src), "target_um": a.target_um, "mpp": a.mpp,
            "levels_a": LEVELS_A, "levels_b": LEVELS_B, "disk_r_frac": DISK_R_FRAC, "coord_order": COORD_ORDER[a.set],
            "sections": [{"sec": l["sec"], "scale": l["scale"], "shape": l["shape"], "a": l["a"], "b": l["b"]} for l in lms]}
    (out / f"landmarks_scaled_obs{a.observer}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"done → {out}", flush=True)


if __name__ == "__main__":
    main()
