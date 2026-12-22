# -*- coding: utf-8 -*-
"""打印一个 bench 目录下所有 eval_*.json 的统一指标表 (同 eval_sota_unified.py 口径). 用法: python -I scripts/summarize_sota_one.py sota_bench/pancreas [names...]"""
import glob
import json
import sys

ds = sys.argv[1]
want = set(sys.argv[2:]) or None
rows = []
for f in sorted(glob.glob(f"{ds}/eval_*.json")):
    if "eval_lm_" in f:                      # landmark 评测 json, 不是统一指标
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if "name" not in d:
        continue
    v = d.get("vessel", {}) or {}
    rows.append((d["name"], d.get("adj_b10_2048"), d.get("skip2_b10_2048"), d.get("skip5_b20_2048"), d.get("ncc1536_b4"),
                 v.get("lumen_dice_adj_med"), v.get("lumen_dice_skip2_med"), v.get("n_tracks_ge10"), v.get("track_len_max")))
print(f"=== {ds} ===")
print(f"{'name':22s} {'adj_b1':>7s} {'skip2':>7s} {'k5_b2':>7s} {'1536b4':>7s} {'vD_adj':>7s} {'vD_k2':>7s} {'tr>=10':>6s} {'maxL':>5s}")
for r in rows:
    if want and r[0] not in want:
        continue
    print(f"{r[0]:22s} {r[1]:7.4f} {r[2]:7.4f} {r[3]:7.4f} {r[4]:7.4f} {r[5]:7.4f} {r[6]:7.4f} {str(r[7]):>6s} {str(r[8]):>5s}")
