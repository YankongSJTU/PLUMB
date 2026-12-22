# -*- coding: utf-8 -*-
"""
Section preparation from a directory of whole-slide images (.svs, OpenSlide): one working-resolution section per slide.
Output: <out>/sec_XXXX_gray.png + sec_XXXX_tissue.png + sec_XXXX_hole.png + manifest.csv
Sections are numbered by the numeric order of the file names (1.svs, 2.svs, ...).
Usage: python server_prep_pancreas.py --src <dir with *.svs> --out <section dir> [--target-um 4.0] [--mpp 0.46]
"""
import sys
import csv
import argparse
import re
from pathlib import Path

import numpy as np
import cv2
import openslide
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from vreg.imio import imwrite



def tissue_and_holes(gray, white_thresh=232, min_tissue_area=3000, min_hole_area=400):
    _, bg = cv2.threshold(gray, white_thresh, 255, cv2.THRESH_BINARY)
    rough = cv2.bitwise_not(bg)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(rough, cv2.MORPH_CLOSE, k, iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    tissue = np.zeros_like(closed)
    holes = np.zeros_like(closed)
    for lbl in range(1, n):
        if stats[lbl, cv2.CC_STAT_AREA] < min_tissue_area:
            continue
        comp = (labels == lbl).astype(np.uint8)
        tissue |= comp
        filled = ndimage.binary_fill_holes(comp).astype(np.uint8)
        holes |= (filled - comp)
    n2, l2, st2, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    hf = np.zeros_like(holes)
    for j in range(1, n2):
        if st2[j, cv2.CC_STAT_AREA] >= min_hole_area:
            hf[l2 == j] = 1
    return (tissue * 255).astype(np.uint8), (hf * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with the .svs files")
    ap.add_argument("--out", required=True, help="output section directory")
    ap.add_argument("--target-um", type=float, default=4.0,
                    help="目标工作分辨率 µm/px")
    a = ap.parse_args()
    out = Path(a.out)
    (out).mkdir(parents=True, exist_ok=True)

    files = sorted(Path(a.src).glob("*.svs"),
                   key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    print(f"{len(files)} svs 文件", flush=True)
    rows = []
    for k, p in enumerate(files, 1):
        num = int(re.search(r"(\d+)", p.stem).group(1))
        gray_out = out / f"sec_{k:04d}_gray.png"
        tis_out = out / f"sec_{k:04d}_tissue.png"
        ho_out = out / f"sec_{k:04d}_hole.png"
        row = {"sec": k, "svs": p.name, "svs_num": num}
        if gray_out.exists():
            rows.append(row)
            continue
        try:
            sl = openslide.OpenSlide(str(p))
            W0, H0 = sl.level_dimensions[0]
            mpp = float(sl.properties.get(openslide.PROPERTY_NAME_MPP_X, 0))
            if mpp <= 0:
                mpp = 0.5       # 40x 假设
            level, downsample = None, None
            best_err = 1e18
            for lv, (Wl, Hl) in enumerate(sl.level_dimensions):
                um = mpp * (W0 / Wl)
                err = abs(um - a.target_um)
                if err < best_err:
                    best_err, level, downsample = err, lv, W0 / Wl
            img = sl.read_region((0, 0), level, sl.level_dimensions[level])
            img = np.array(img.convert("L"))
            sl.close()
            if max(img.shape) > 4096:
                s = 4096 / max(img.shape)
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            tis, ho = tissue_and_holes(img)
            imwrite(gray_out, img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
            imwrite(tis_out, tis, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
            imwrite(ho_out, ho, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6])
            row.update(ok=1, w=img.shape[1], h=img.shape[0],
                       tissue_pct=round(100 * tis.mean() / 255, 2),
                       hole_pct=round(100 * ho.mean() / 255, 2))
            print(f"[{k}/{len(files)}] {p.name} um/px≈{downsample*mpp:.2f} "
                  f"tissue={row['tissue_pct']}%", flush=True)
        except Exception as e:
            row.update(ok=0, err=str(e)[:200])
            print(f"[{k}] ERROR {p.name}: {e}", flush=True)
        rows.append(row)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["sec", "svs", "svs_num", "ok", "w", "h",
                                          "tissue_pct", "hole_pct", "err"])
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in w.fieldnames})
    print("完成", flush=True)


if __name__ == "__main__":
    main()
