# -*- coding: utf-8 -*-
"""原始切片蒙太奇: 每片缩到 px 宽, 一行 cols 片, 标签 = 片号 (+plan.csv 里的 slide).
用法: python -X utf8 -I scripts/analysis/diag_secs_montage.py --data runs/brainB/sections_v3 --secs 1-12,40 --out x.png [--px 400 --cols 6]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import cv2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg.imio import imread, imwrite


def parse_secs(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--secs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--px", type=int, default=400)
    ap.add_argument("--cols", type=int, default=6)
    a = ap.parse_args()
    cv2.setNumThreads(2)
    D = Path(a.data)
    plan = {}
    if (D / "plan.csv").exists():
        plan = {int(r["sec"]): r for r in csv.DictReader(open(D / "plan.csv", encoding="utf-8-sig"))}
    secs = parse_secs(a.secs)
    tiles = []
    for s in secs:
        g = imread(D / f"sec_{s:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((100, 100), 240, np.uint8)
        h = int(round(a.px * g.shape[0] / g.shape[1]))
        t = cv2.cvtColor(cv2.resize(g, (a.px, h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        sl = plan.get(s, {}).get("slide", "?")
        cv2.putText(t, f"{s} (sl {sl})", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(t, f"{g.shape[1]}x{g.shape[0]}", (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        tiles.append(t)
    rows = []
    for i in range(0, len(tiles), a.cols):
        row = tiles[i:i + a.cols]
        hmax = max(t.shape[0] for t in row)
        row = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in row]
        r = np.hstack(row)
        w = r.shape[1]
        rows.append(r)
        rows.append(np.full((4, w, 3), 255, np.uint8))
    out = np.vstack(rows[:-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imwrite(Path(a.out), out, ".png")
    print("saved", a.out, out.shape)


if __name__ == "__main__":
    main()
