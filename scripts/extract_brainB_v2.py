# -*- coding: utf-8 -*-
"""
brainB v2 抽取: 先弄清每张玻片上有哪些物理切面 (重复扫描聚类 + 全景图定位 + 排 z 序), 再抽高分辨率.

为什么要重抽 (2026-12-10 查明): 旧 extract_brainB.py 把每玻片的全部 stack (2-8 个, 200 玻片共 704 个)
都当成连续切片, 里面混着全景 (stack10000, 组织 ~7%)、碎片扫描 (~185 片组织 <10%) 和同一面的重复扫描
(玻片 150 的两个 stack: dice 0.95 / NCC 0.70). 所以一半相邻 "对" 的组织 mask 根本不重叠.

流程 (复用 extract_brainA_v2.py 的函数, 只改常量):
  thumbs: 每玻片的全景 stack10000 (.ets) → 缩略图 jpg (runs/brainB/thumbnails/图像_{slide}.jpg)
  plan:   每玻片读全部 stack (1536 画布) → 按配准残差聚类 (同面重复扫描并为一簇, 取面积最大者为代表)
          → 在全景图上给每个簇找位置 (组织 blob + 扫角度 NCC) → 按玻片上 x 序 = z 序
          → plan.csv + plan_diag.json (不设每玻片上限, 先看分布再定规则)
  extract: 读代表 stack 全分辨率 → 裁组织 bbox+pad → runs/brainB/sections_v2/sec_XXXX_{gray,tissue,hole}.png
用法: python scripts/extract_brainB_v2.py thumbs | plan [max_per_slide] | extract
"""
import sys
import csv
import time
import json
from collections import Counter
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vreg.imio import imread, imwrite
from vreg.ets import read_ets
import extract_brainA_v2 as X

SRC = Path(r"F:\mouse-brain-slides\HE staining")
THUMB = Path(r"E:\连续切片\runs\brainB\thumbnails")
OUT = Path(r"E:\连续切片\runs\brainB\sections_v2")
THUMB_SIDE = 3000


def make_thumbs():
    THUMB.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    for slide in range(1, 201):
        out = THUMB / f"图像_{slide}.jpg"
        if out.exists():
            n += 1
            continue
        sp = SRC / f"_图像_{slide}_" / "stack10000"
        ets = list(sp.glob("*.ets")) if sp.exists() else []
        img = read_ets(ets[0], max_side=THUMB_SIDE) if ets else None
        if img is None:
            print(f"slide {slide}: 无全景", flush=True)
            continue
        imwrite(out, cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 88])
        n += 1
        if slide % 20 == 0:
            print(f"[{slide}/200] {time.time()-t0:.0f}s", flush=True)
    print(f"缩略图 {n}/200 → {THUMB}", flush=True)


def plan(max_per_slide):
    import os
    os.environ["VREG_EXTRACT_DATASET"] = "brainB"                 # Pool 子进程 (spawn) 靠环境变量拿到 brainB 的常量
    os.environ["VREG_EXTRACT_MAX_PER_SLIDE"] = str(max_per_slide)
    os.environ["VREG_EXTRACT_MAX_BLOBS"] = "8"
    X.SRC, X.THUMB, X.OUT = SRC, THUMB, OUT
    X.MAX_PER_SLIDE, X.MAX_BLOBS = max_per_slide, 8
    X.build_plan()
    diags = json.loads((OUT / "plan_diag.json").read_text(encoding="utf-8"))
    n_st, n_cl, n_loc = [], [], []
    for sl, d in diags.items():
        if "err" in d:
            continue
        n_st.append(len(d.get("stacks", [])))
        n_cl.append(len(d.get("clusters", [])))
        n_loc.append(sum(1 for c in d.get("cand", []) if c.get("located")))
    print("每玻片 stack 数分布:", dict(sorted(Counter(n_st).items())))
    print("每玻片物理切面 (簇) 数分布:", dict(sorted(Counter(n_cl).items())))
    print("每玻片已在全景上定位的簇数:", dict(sorted(Counter(n_loc).items())))
    resid = [r for d in diags.values() for r in d.get("resid_min", []) if r is not None and r >= 0]
    print(f"簇内重复扫描的残差 (px): n={len(resid)} 分位", np.percentile(resid, [50, 80, 90, 100]).round(2).tolist() if resid else None)


def extract():
    X.OUT = OUT
    rows = list(csv.DictReader(open(OUT / "plan.csv", encoding="utf-8-sig")))
    X.extract(rows)
    print(f"→ {OUT}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "thumbs":
        make_thumbs()
    elif cmd == "plan":
        plan(int(sys.argv[2]) if len(sys.argv) > 2 else 99)
    elif cmd == "extract":
        extract()
    else:
        sys.exit(__doc__)
