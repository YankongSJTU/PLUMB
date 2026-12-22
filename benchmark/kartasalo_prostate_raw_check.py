# -*- coding: utf-8 -*-
"""前列腺基准: 直接从坐标文件算未配准的 TRE (相邻片对应点距离), 校验与论文 Table 1 的 Unregistered 行 (489.26 / 2392.19 µm) 是否一致,
并给出前 52 片子集 (51 对) 的值. 用法: python -I benchmark/kartasalo_prostate_raw_check.py [data_dir]
"""
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data" / "sota_bench" / "kartasalo_prostate"
MPP = 0.46


def read(txt):
    rows = {}
    with open(txt, encoding="utf-8-sig") as f:
        f.readline()
        for line in f:
            if not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            v = [float(x) for x in p[1:] if x.strip() != ""]
            rows[p[0].strip()] = np.array(v).reshape(-1, 2)   # 8 点: 前 4 在本片 (Y1,X1..), 后 4 在下一片
    return rows


def tre(rows, n_pairs):
    d = []
    for i in range(1, n_pairs + 1):
        r = rows[f"{i:03d}.tif"]
        d.append(np.linalg.norm(r[:4] - r[4:8], axis=1))
    d = np.concatenate(d) * MPP
    return {"mean": d.mean(), "median": np.median(d), "max": d.max(), "p90": np.percentile(d, 90), "n": len(d)}


for obs in (1, 2):
    rows = read(D / f"fiducialcoordinates_prostate_observer{obs}.txt")
    full = tre(rows, len(rows) - 1)
    sub = tre(rows, 51)
    print(f"obs{obs}: full ({len(rows) - 1} pairs) TRE um mean {full['mean']:.2f} median {full['median']:.2f} max {full['max']:.2f}  | "
          f"first 52 sections (51 pairs) mean {sub['mean']:.2f} median {sub['median']:.2f} max {sub['max']:.2f}")
