# -*- coding: utf-8 -*-
"""导出对齐后的切片 (工作画布 1536 → 更高分辨率): 用 run_refine.py / run_stack.py 的采样网格回采原始切片.
每个输出像素 x_e (导出画布) → 工作画布坐标 x_w → grid_s(x_w) = 该片工作画布上的位置 → 原始图像素坐标
→ cv2.remap 原始 gray. 导出画布与 ref 帧对齐, 所有片同一画布 → 可直接堆成 3D.

用法:
  python scripts/export_stack.py --data <sections> --grids <stack_gw/grids> --out <dir> [--size 2048] [--workers 8]
产物: <out>/sec_XXXX.png (灰度, 背景 240) + <out>/sec_XXXX_tissue.png + manifest.csv (每片的 scale/offset)
      网格文件: grid_XXXX.npz (键 grid, float32 (1536,1536,2)); run_stack.py 的网格可用 --from-stack 现算
"""
import sys
import csv
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from vreg.imio import imread, imwrite


def section_placement(gray, tissue, work):
    """与 run_pairs.load_work 完全一致的摆位: 缩放比 s 与整数偏移 off."""
    h, w = gray.shape
    s = work / max(h, w)
    t = cv2.resize(tissue, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(t)
    c = (ys.mean(), xs.mean()) if len(ys) else (h * s / 2, w * s / 2)
    return s, (int(work / 2 - c[1]), int(work / 2 - c[0]))


def export_one(data, gdir, out, s, work, size, blank_frag=False, safe_border=False):
    gp = Path(gdir) / f"grid_{s:04d}.npz"
    gray = imread(Path(data) / f"sec_{s:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
    tis = imread(Path(data) / f"sec_{s:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
    frag = None
    if blank_frag:
        frag = imread(Path(data) / f"sec_{s:04d}_frag.png", cv2.IMREAD_GRAYSCALE)      # prep_fragments.py 的次级碎片
        if frag is not None and frag.shape != gray.shape[:2]:
            frag = cv2.resize(frag, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    if gray is None or not gp.exists():
        return s, None
    grid = np.load(str(gp))["grid"].astype(np.float32)
    sc, off = section_placement(gray, tis if tis is not None else np.zeros_like(gray), work)
    e = size / work
    # 导出像素中心 → 工作画布坐标 (像素中心约定)
    u = (np.arange(size, dtype=np.float32) + 0.5) / e - 0.5
    mx, my = np.meshgrid(u, u)
    gx = cv2.remap(grid[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gy = cv2.remap(grid[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # 工作画布坐标 → 原图像素坐标 (与 load_work 的 resize+place 互逆)
    nat_x = (gx - off[0] + 0.5) / sc - 0.5
    nat_y = (gy - off[1] + 0.5) / sc - 0.5
    # 降采样时先低通, 避免线性插值混叠
    r = 1.0 / (e * sc)
    src = gray
    if r > 1.15:
        sig = 0.55 * np.sqrt(r * r - 1.0)
        src = cv2.GaussianBlur(gray, (0, 0), sig)
    if safe_border:
        # OpenCV 4.10 remap(INTER_LINEAR, BORDER_CONSTANT, 240) 对黑底源图 (landmark 圆盘图) 在略越界处产出 60/75 伪值:
        # 先 0 边界 remap, 再把越界像素置 240
        img = cv2.remap(src, nat_x, nat_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        outside = (nat_x < -0.5) | (nat_x > gray.shape[1] - 0.5) | (nat_y < -0.5) | (nat_y > gray.shape[0] - 0.5)
        img[outside] = 240
    else:
        img = cv2.remap(src, nat_x, nat_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    if frag is not None:                     # 次级碎片 (单独摆放的小脑块等) 没有参与配准: 导出时抹成背景
        fm = cv2.remap(frag, nat_x, nat_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img[fm > 0] = 240
    imwrite(Path(out) / f"sec_{s:04d}.png", img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if tis is not None:
        m = cv2.remap(tis, nat_x, nat_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        imwrite(Path(out) / f"sec_{s:04d}_tissue.png", m)
    return s, {"sec": s, "scale": round(sc, 6), "off_x": off[0], "off_y": off[1],
               "native_w": gray.shape[1], "native_h": gray.shape[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="工作切片目录 (sec_XXXX_gray.png)")
    ap.add_argument("--grids", required=True, help="采样网格目录 (grid_XXXX.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048, help="导出画布边长 (与工作画布同中心同朝向)")
    ap.add_argument("--work", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--safe-border", action="store_true", help="越界像素自己置 240 (landmark 圆盘图等黑底图必须开, 见 export_one)")
    ap.add_argument("--blank-frag", action="store_true",
                    help="把 sec_XXXX_frag.png (prep_fragments.py 标出的次级碎片) 在导出图里抹成背景")
    a = ap.parse_args()
    cv2.setNumThreads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    secs = sorted(int(p.stem.split("_")[1]) for p in Path(a.grids).glob("grid_*.npz"))
    print(f"导出 {len(secs)} 片 → {out} (画布 {a.size}px)", flush=True)
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for s, r in ex.map(lambda s: export_one(a.data, a.grids, out, s, a.work, a.size, a.blank_frag, a.safe_border), secs):
            if r:
                rows.append(r)
            if len(rows) % 40 == 0:
                print(f"  {len(rows)}/{len(secs)} {time.time()-t0:.0f}s", flush=True)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["sec", "scale", "off_x", "off_y", "native_w", "native_h", "canvas"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, canvas=a.size))
    print(f"完成 {len(rows)} 片, {time.time()-t0:.0f}s → {out}", flush=True)


if __name__ == "__main__":
    main()
