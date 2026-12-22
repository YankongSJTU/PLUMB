# -*- coding: utf-8 -*-
"""
brainB v3: 从已抽出的 704 个 stack 里挑出主序列 (每个物理切面的 "圆块" 主组织块), 排 z 序, 转成配准用格式.

brainB 的真实结构 (2026-12-11 凌晨查明, 见 diag_brainB_shape.py / diag_brainB_dup2.py / plan_diag.json):
  - 矢状面系列. 每张玻片上放 2 个切面 (全景图上 2 个 blob; 30 张玻片只有 1 个).
  - 每个切面 = 圆块主组织块 (皮层+海马+中脑; 近中线切面还连着小脑) [+ 细长的小脑块: 仅 1-42 号玻片, 侧位切面].
  - stack10000 = 全景; 其余每个 stack 扫一个块: aspect<1.6 的是圆块 (每玻片 1-3 个扫描),
    aspect≥1.6 的是细长小脑块 (仅 1-42 号玻片). 同一玻片两个圆块扫描在全景上落在不同 blob (142/158),
    是两个不同切面 (精细 NCC 不低只是因为相邻矢状面本来就几乎一样).
规则:
  - 主序列只取圆块: 每玻片最多 2 个 (面积最大的两个); 同玻片内按全景图上 x 从左到右 = z 序
    (与 brainA 同一约定; 两个扫描落在同一 blob 或定位不稳时退回 stack 编号序).
  - 细长小脑块暂不进序列 (另存清单 plan_long.csv).
  - 输出: runs/brainB/sections_v3/sec_XXXX_{gray,tissue,hole}.png (裁组织 bbox+pad; 来自 sections/ 的 5120 抽取)
          + plan.csv (sec, slide, old_sec, stack, w, h, order_src, in_slide, old_tissue_pct, area_px)
用法: python scripts/extract_brainB_v3.py select | extract
"""
import sys
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from vreg.imio import imread, imwrite

OLD = ROOT / "runs" / "brainB" / "sections"          # 旧抽取: sec_XXXX.png (RGB, ≤5120) + _masks.npz
OUT = ROOT / "runs" / "brainB" / "sections_v3"
SHAPE = ROOT / "runs" / "local_diag" / "brainB_shape.json"
DIAG = ROOT / "runs" / "brainB" / "sections_v2" / "plan_diag.json"
ASPECT_ROUND = 1.6
MIN_TISSUE = 12.0
MAX_TISSUE = 75.0          # 几乎充满视野的是局部放大扫描, 不是整块


def is_round(o):
    return MIN_TISSUE <= o["tissue_pct"] <= MAX_TISSUE and o["aspect"] < ASPECT_ROUND


def blob_pos(o, d):
    """该扫描 (簇代表) 在全景图上最佳 blob 的 (x, ncc, blob 序号); 定位不到给 (1e9, -1, -1)."""
    names = [c[0] for c in d.get("clusters", [])]
    N = d.get("N", [])
    if o["stack"] not in names or not N:
        return (1e9, -1.0, -1)
    ci = names.index(o["stack"])
    if not N[ci]:
        return (1e9, -1.0, -1)
    b = int(np.argmax(N[ci]))
    blobs = d.get("blobs", [])
    return (blobs[b][0], float(N[ci][b]), b) if blobs else (1e9, float(N[ci][b]), b)


def select():
    A = json.load(open(SHAPE))
    diags = json.load(open(DIAG, encoding="utf-8"))
    by = defaultdict(list)
    long_rows = []
    for o in A:
        if o["tissue_pct"] < MIN_TISSUE or o["tissue_pct"] > MAX_TISSUE:
            continue
        (long_rows if o["aspect"] >= ASPECT_ROUND else by[o["slide"]]).append(o)
    rows = []
    for sl in range(1, 201):
        rs = sorted(sorted(by[sl], key=lambda o: -o["area_px"])[:2], key=lambda o: o["sec"])
        src = "single"
        if len(rs) == 2:
            pos = [blob_pos(o, diags.get(str(sl), {})) for o in rs]
            if pos[0][2] != pos[1][2] and min(pos[0][1], pos[1][1]) >= 0.5:
                rs = [rs[i] for i in np.argsort([p[0] for p in pos])]
                src = "blob_x"
            else:
                src = "stack_no"
        for k, o in enumerate(rs):
            rows.append({"slide": sl, "old_sec": o["sec"], "stack": o["stack"], "w": o["w"], "h": o["h"],
                         "order_src": src, "in_slide": k, "old_tissue_pct": o["tissue_pct"],
                         "area_px": o["area_px"]})
    for i, r in enumerate(rows, 1):
        r["sec"] = i
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "plan.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["sec", "slide", "old_sec", "stack", "w", "h", "order_src", "in_slide",
                                          "old_tissue_pct", "area_px"])
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "plan_long.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["slide", "sec", "stack", "w", "h", "tissue_pct", "aspect", "area_px"])
        w.writeheader()
        for o in sorted(long_rows, key=lambda o: o["sec"]):
            w.writerow({"slide": o["slide"], "sec": o["sec"], "stack": o["stack"], "w": o["w"], "h": o["h"],
                        "tissue_pct": o["tissue_pct"], "aspect": o["aspect"], "area_px": o["area_px"]})
    per = Counter(Counter(r["slide"] for r in rows).values())
    how = Counter(r["order_src"] for r in rows)
    print(f"主序列 {len(rows)} 片: 每玻片片数分布 {dict(sorted(per.items()))}; 排序依据: "
          f"blob_x {how['blob_x'] // 2} 张玻片, stack_no {how['stack_no'] // 2} 张, single {how['single']} 片; "
          f"细长小脑块 {len(long_rows)} 个 → plan_long.csv")
    print("→", OUT / "plan.csv")


def extract_row(r):
    cv2.setNumThreads(2)
    sec = int(r["sec"])
    g1, t1, h1 = (OUT / f"sec_{sec:04d}_{k}.png" for k in ("gray", "tissue", "hole"))
    if g1.exists() and t1.exists() and h1.exists():
        return sec, "skip"
    old = int(r["old_sec"])
    bgr = imread(OLD / f"sec_{old:04d}.png")
    if bgr is None:
        return sec, "missing"
    z = np.load(str(OLD / f"sec_{old:04d}_masks.npz"))
    tis, hole = z["tissue"], z["hole"]
    if tis.shape != bgr.shape[:2]:          # masks 与图尺寸不一致时最近邻缩放
        tis = cv2.resize(tis, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        hole = cv2.resize(hole, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(tis)
    if len(ys) < 3000:
        return sec, "empty"
    H, W = bgr.shape[:2]
    x, y = xs.min(), ys.min()
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    pad = int(0.06 * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    opt = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    imwrite(g1, gray, ".png", opt)
    imwrite(t1, tis[y0:y1, x0:x1], ".png", opt)
    imwrite(h1, hole[y0:y1, x0:x1], ".png", opt)
    return sec, f"ok {x1 - x0}x{y1 - y0}"


def extract():
    rows = list(csv.DictReader(open(OUT / "plan.csv", encoding="utf-8-sig")))
    with Pool(6) as pool:
        res = list(pool.imap_unordered(extract_row, rows))
    print("抽取:", dict(Counter(m.split()[0] for _, m in res)), "→", OUT)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select()
    elif cmd == "extract":
        extract()
