# -*- coding: utf-8 -*-
"""Kartasalo et al. 2018 (Bioinformatics) 3D 组织重建基准的 landmark 评测, Python 版 RegBenchmark.

数据集: 小鼠前列腺 260 片 (相邻片成对 landmark, 每对 4 个点, 两名标注者) 和小鼠肝 47 片 (4 个激光贯穿孔,
每片 4 个点). landmark 以 RGB 圆盘图存储: 红 (255,0,0) / 绿 (0,255,0) / 蓝 (0,0,255) / 黄 (255,255,0),
黑底. 配准算法的变换要同样作用到 landmark 图上 (与组织图同坐标系、同尺寸), 评测时按颜色检测圆盘质心.

用法 (读不可信数据, 用 -I 运行):
  python scripts/kartasalo_eval.py scan  <dir>                                  # 目录结构摘要
  python scripts/kartasalo_eval.py tre   --landmarks <dir> [--pattern "{i:03d}_{j:03d}.tif"] [--n N]
                                         [--ref-sections <dir>] [--out tre.json]   # 成对 landmark (前列腺)
  python scripts/kartasalo_eval.py atre --landmarks <dir> [--pattern "{i:03d}.tif"] [--n N]
                                         [--out atre.json]                        # 贯穿 landmark (肝)

指标 (与论文一致, 单位为像素; 用 --pixel-size-um 换算成 µm):
  TRE   相邻片对应点的欧氏距离, 对每个点、每对片统计 mean / median / max.
  ATRE  (贯穿型) 每种颜色的点在整栈里拟合一条 3D 直线 (x, y 各自对 z 做最小二乘), 点到直线的面内距离.
  ATRE  (成对型) 相邻片位移向量对 4 个点取均值, 沿栈累加, 取范数 (论文式 2).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0)}
HIGH, LOW = 180, 90      # 圆盘像素判定阈值: 主通道 >= HIGH, 其余 <= LOW (重采样插值后仍成立)


def read_rgb(p):
    im = Image.open(p)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return np.asarray(im)


LEVELS_A = [35, 60, 85, 110]        # scripts/kartasalo_prep.py 的灰度编码: 集合 a (本片作为配对 (i, i+1) 的第一张), 目录 lm_<obs>
LEVELS_B = [35, 60, 85, 110]        # 集合 b (本片作为配对 (i-1, i) 的第二张; 肝没有), 单独的目录 lm_<obs>b, 同样的灰度级


def detect_disks_gray(a, levels, tol=8, min_area=25, min_fill=0.4):
    """灰度编码圆盘图 (scripts/kartasalo_prep.py 产物, 经配准变换导出, 双线性插值后圆盘核心仍是精确灰度级):
    每个灰度级取 |v - level| <= tol 的连通块, 按像素数从大到小取第一个 "紧实" 的 (面积 >= min_area 且 占其包围盒 >= min_fill,
    排除组织边缘/别的圆盘边缘上插值出来的细长条) 的质心. 返回 {level: (y, x) 或 None}, 像素数."""
    a = a.astype(np.int16) if a.ndim == 2 else a[..., 0].astype(np.int16)
    out, area = {}, {}
    from scipy import ndimage
    for lv in levels:
        m = np.abs(a - lv) <= tol
        n = int(m.sum())
        area[int(lv)] = n
        out[int(lv)] = None
        if n < min_area:
            continue
        lab, k = ndimage.label(m)
        if k == 0:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        order = np.argsort(sizes)[::-1]
        for idx in order[:8]:
            if sizes[idx] < min_area:
                break
            comp = lab == (idx + 1)
            ys, xs = np.nonzero(comp)
            bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if len(ys) >= min_fill * bw * bh:
                area[f"{int(lv)}_cc"] = int(len(ys))
                out[int(lv)] = (float(ys.mean()), float(xs.mean()))
                break
    return out, area


def read_gray(p):
    im = Image.open(p)
    if im.mode != "L":
        im = im.convert("L")
    return np.asarray(im)


def detect_disks(a):
    """返回 {color: (y, x) 或 None}, 以及每个颜色的像素数 (质控用)."""
    a = a.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    masks = {
        "red": (r >= HIGH) & (g <= LOW) & (b <= LOW),
        "green": (g >= HIGH) & (r <= LOW) & (b <= LOW),
        "blue": (b >= HIGH) & (r <= LOW) & (g <= LOW),
        "yellow": (r >= HIGH) & (g >= HIGH) & (b <= LOW),
    }
    out, area = {}, {}
    for c, m in masks.items():
        ys, xs = np.nonzero(m)
        area[c] = int(len(ys))
        if len(ys) == 0:
            out[c] = None
            continue
        if len(ys) > 50:      # 取最大连通块, 去掉插值碎屑
            try:
                from scipy import ndimage
                lab, n = ndimage.label(m)
                if n > 1:
                    sizes = np.bincount(lab.ravel())[1:]
                    keep = lab == (int(np.argmax(sizes)) + 1)
                    ys, xs = np.nonzero(keep)
                    area[c + "_largest_cc"] = int(len(ys))
            except ImportError:
                pass
        out[c] = (float(ys.mean()), float(xs.mean()))
    return out, area


def stats(v):
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max()),
            "p90": float(np.percentile(v, 90)), "std": float(v.std())}


# ------------------------------------------------------------------ scan
def cmd_scan(a):
    root = Path(a.dir)
    print(f"== {root}")
    ext_count, ext_bytes = Counter(), Counter()
    n_files = 0
    for p in root.rglob("*"):
        if p.is_file():
            n_files += 1
            e = p.suffix.lower() or "(none)"
            ext_count[e] += 1
            try:
                ext_bytes[e] += p.stat().st_size
            except OSError:
                pass
    print(f"files: {n_files}")
    for e, c in ext_count.most_common():
        print(f"  {e:8s} {c:7d} files  {ext_bytes[e] / 1e9:9.3f} GB")
    print("-- tree (depth <= 3, first 60 entries):")
    k = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if len(rel.parts) <= 3 and k < 60:
            if p.is_dir():
                try:
                    m = sum(1 for _ in p.iterdir())
                except OSError:
                    m = -1
                print(f"  [D] {rel}  ({m} entries)")
            else:
                print(f"  [F] {rel}  {p.stat().st_size / 1e6:.2f} MB")
            k += 1


# ------------------------------------------------------------------ pairwise TRE (前列腺)
def cmd_tre(a):
    L = Path(a.landmarks)
    rows = []
    for i in range(1, a.n):
        fa, fb = L / a.pattern.format(i=i, j=i + 1), L / a.pattern.format(i=i + 1, j=i)
        if not (fa.exists() and fb.exists()):
            rows.append({"pair": [i, i + 1], "missing": True})
            continue
        pa, aa = detect_disks(read_rgb(fa))
        pb, ab = detect_disks(read_rgb(fb))
        d = {}
        for c in COLORS:
            if pa[c] is not None and pb[c] is not None:
                d[c] = float(np.hypot(pa[c][0] - pb[c][0], pa[c][1] - pb[c][1]))
        rows.append({"pair": [i, i + 1], "dist": d, "area_a": aa, "area_b": ab,
                     "pts_a": pa, "pts_b": pb})
    allv = [v for r in rows for v in r.get("dist", {}).values()]
    per_pair_mean = [float(np.mean(list(r["dist"].values()))) for r in rows if r.get("dist")]
    # Kartasalo 式 2: 相邻片位移向量 (对 4 个点取均值) 沿栈累加后的范数
    cum = np.zeros(2)
    atre = []
    for r in rows:
        if not r.get("dist"):
            atre.append(None)
            continue
        vec = np.mean([np.subtract(r["pts_a"][c], r["pts_b"][c]) for c in COLORS if c in r["dist"]], axis=0)
        cum = cum + vec
        atre.append(float(np.linalg.norm(cum)))
    atre_v = [v for v in atre if v is not None]
    res = {"landmarks": str(L), "pattern": a.pattern, "n_sections": a.n, "n_pairs": len(rows),
           "n_pairs_ok": int(sum(1 for r in rows if r.get("dist"))), "pixel_size_um": a.pixel_size_um,
           "TRE_px": stats(allv), "TRE_per_pair_mean_px": stats(per_pair_mean),
           "ATRE_px": stats(atre_v), "ATRE_last_section_px": atre_v[-1] if atre_v else None,
           "ATRE_along_stack_px": atre_v, "pairs": rows}
    scale = a.pixel_size_um if a.pixel_size_um else 1.0
    unit = "um" if a.pixel_size_um else "px"
    print(f"TRE  ({unit}): mean {res['TRE_px']['mean'] * scale:.2f}  median {res['TRE_px']['median'] * scale:.2f}  "
          f"max {res['TRE_px']['max'] * scale:.2f}  (n={res['TRE_px']['n']} points, {res['n_pairs_ok']}/{res['n_pairs']} pairs)")
    print(f"ATRE ({unit}): mean {res['ATRE_px']['mean'] * scale:.2f}  max {res['ATRE_px']['max'] * scale:.2f}  "
          f"last section {res['ATRE_last_section_px'] * scale:.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("wrote", a.out)


# ------------------------------------------------------------------ through-stack ATRE (肝)
def cmd_atre(a):
    L = Path(a.landmarks)
    pts = []          # [{color: (y, x)}], index = section
    areas = []
    for i in range(1, a.n + 1):
        f = L / a.pattern.format(i=i)
        if not f.exists():
            pts.append({}); areas.append({})
            continue
        p, ar = detect_disks(read_rgb(f))
        pts.append(p); areas.append(ar)
    z_all = np.arange(1, a.n + 1, dtype=float)
    res_lines, resid = {}, {}
    zs = {}
    for c in COLORS:
        have = np.array([c in p and p[c] is not None for p in pts])
        z = np.nonzero(have)[0] + 1          # 片序号 (从 1 起), 整数索引
        if len(z) < 3:
            res_lines[c] = None
            continue
        y = np.array([pts[int(i) - 1][c][0] for i in z])
        x = np.array([pts[i - 1][c][1] for i in z])
        cy = np.polyfit(z, y, 1)
        cx = np.polyfit(z, x, 1)
        dy, dx = y - np.polyval(cy, z), x - np.polyval(cx, z)
        resid[c] = np.hypot(dy, dx)
        zs[c] = z
        res_lines[c] = {"slope_yz": float(cy[0]), "intercept_y": float(cy[1]), "slope_xz": float(cx[0]),
                        "intercept_x": float(cx[1]), "n": int(len(z)), "z_range": [float(z.min()), float(z.max())],
                        "ATRE_px": stats(resid[c])}
    allv = np.concatenate([v for v in resid.values()]) if resid else np.array([])
    # 每片 4 孔的平均面内残差
    # 每片 4 孔的平均面内残差 (只取该片所有点都检测到的); resid[c] 按检测到的片压缩索引, 要用片号在 z 里的位置
    per_sec = []
    for k in range(a.n):
        if all(c in pts[k] and pts[k][c] is not None for c in resid):
            per_sec.append(float(np.mean([resid[c][int(np.searchsorted(zs[c], k + 1))] for c in resid])))
    res = {"landmarks": str(L), "pattern": a.pattern, "n_sections": a.n, "pixel_size_um": a.pixel_size_um,
           "ATRE_px": stats(allv), "ATRE_per_section_mean_px": stats(per_sec), "lines": res_lines,
           "points": pts, "areas": areas}
    scale = a.pixel_size_um if a.pixel_size_um else 1.0
    unit = "um" if a.pixel_size_um else "px"
    print(f"ATRE ({unit}): mean {res['ATRE_px']['mean'] * scale:.2f}  median {res['ATRE_px']['median'] * scale:.2f}  "
          f"max {res['ATRE_px']['max'] * scale:.2f}  (n={res['ATRE_px']['n']} points)")
    for c, r in res_lines.items():
        if r:
            print(f"  {c:6s} n={r['n']:3d}  mean {r['ATRE_px']['mean'] * scale:.2f}  max {r['ATRE_px']['max'] * scale:.2f}  "
                  f"slopes (px/section) y {r['slope_yz']:+.3f} x {r['slope_xz']:+.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("wrote", a.out)


# ------------------------------------------------------------------ 灰度编码 (本管线导出) 的 TRE / ATRE
def cmd_tre_gray(a):
    """前列腺成对 TRE, 灰度编码圆盘 (scripts/kartasalo_prep.py: 集合 a = 本片作为配对第一张的 4 点, 集合 b = 作为第二张的 4 点, 两张图).
    --landmarks = 集合 a 的目录 (第 i 片的点), --landmarks-b = 集合 b 的目录 (第 i+1 片的点); 文件 sec_{i:04d}.png
    (与组织图同变换导出, 任意画布尺寸), 同一对的第 j 个点 = a_j 与 b_j."""
    L = Path(a.landmarks)
    LB = Path(a.landmarks_b or a.landmarks)
    la = [int(v) for v in a.levels_a.split(",")]
    lb = [int(v) for v in a.levels_b.split(",")]
    rows = []
    for i in range(1, a.n):
        fa, fb = L / a.pattern.format(i=i), LB / a.pattern.format(i=i + 1)
        if not (fa.exists() and fb.exists()):
            rows.append({"pair": [i, i + 1], "missing": True})
            continue
        pa, aa = detect_disks_gray(read_gray(fa), la, a.tol)
        pb, ab = detect_disks_gray(read_gray(fb), lb, a.tol)
        d = {j: float(np.hypot(pa[la[j]][0] - pb[lb[j]][0], pa[la[j]][1] - pb[lb[j]][1]))
             for j in range(min(len(la), len(lb))) if pa[la[j]] is not None and pb[lb[j]] is not None}
        rows.append({"pair": [i, i + 1], "dist": d, "area_a": aa, "area_b": ab, "pts_a": pa, "pts_b": pb})
    allv = [v for r in rows for v in r.get("dist", {}).values()]
    per_pair = [float(np.mean(list(r["dist"].values()))) for r in rows if r.get("dist")]
    cum = np.zeros(2)
    atre = []
    for r in rows:
        if not r.get("dist"):
            atre.append(None)
            continue
        vec = np.mean([np.subtract(r["pts_a"][la[j]], r["pts_b"][lb[j]]) for j in r["dist"]], axis=0)
        cum = cum + vec
        atre.append(float(np.linalg.norm(cum)))
    av = [v for v in atre if v is not None]
    res = {"landmarks": str(L), "landmarks_b": str(LB), "pattern": a.pattern, "n_sections": a.n, "n_pairs": len(rows),
           "n_pairs_ok": int(sum(1 for r in rows if r.get("dist"))), "pixel_size_um": a.pixel_size_um,
           "coding": "gray", "TRE_px": stats(allv), "TRE_per_pair_mean_px": stats(per_pair),
           "ATRE_px": stats(av), "ATRE_last_section_px": av[-1] if av else None, "ATRE_along_stack_px": atre, "pairs": rows}
    sc = a.pixel_size_um or 1.0
    unit = "um" if a.pixel_size_um else "px"
    t, at = res["TRE_px"], res["ATRE_px"]
    print(f"TRE  ({unit}): mean {t['mean'] * sc:.2f}  median {t['median'] * sc:.2f}  p90 {t['p90'] * sc:.2f}  max {t['max'] * sc:.2f}  "
          f"(n={t['n']} points, {res['n_pairs_ok']}/{res['n_pairs']} pairs)")
    print(f"ATRE ({unit}): mean {at['mean'] * sc:.2f}  max {at['max'] * sc:.2f}  last section {res['ATRE_last_section_px'] * sc:.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("wrote", a.out)


def cmd_atre_gray(a):
    """肝贯穿孔 ATRE, 灰度编码圆盘 (每片 4 孔 = 集合 a 的 4 个灰度级). 文件 <dir>/sec_{i:04d}.png."""
    L = Path(a.landmarks)
    lv = [int(v) for v in a.levels_a.split(",")]
    pts, areas = [], []
    for i in range(1, a.n + 1):
        f = L / a.pattern.format(i=i)
        if not f.exists():
            pts.append({}); areas.append({})
            continue
        p, ar = detect_disks_gray(read_gray(f), lv, a.tol)
        pts.append(dict(p)); areas.append(ar)
    z_all = np.arange(1, a.n + 1)
    resid, lines = {}, {}
    zs = {}
    for c in lv:
        have = np.array([c in p and p[c] is not None for p in pts])
        z = z_all[have]
        if len(z) < 3:
            lines[c] = None
            continue
        y = np.array([pts[i - 1][c][0] for i in z])
        x = np.array([pts[i - 1][c][1] for i in z])
        cy, cx = np.polyfit(z, y, 1), np.polyfit(z, x, 1)
        dy, dx = y - np.polyval(cy, z), x - np.polyval(cx, z)
        resid[c] = np.hypot(dy, dx)
        zs[c] = z
        lines[c] = {"slope_yz": float(cy[0]), "intercept_y": float(cy[1]), "slope_xz": float(cx[0]), "intercept_x": float(cx[1]),
                    "n": int(len(z)), "ATRE_px": stats(resid[c])}
    allv = np.concatenate(list(resid.values())) if resid else np.array([])
    # 每片 4 孔的平均面内残差 (只取该片所有点都检测到的); resid[c] 按检测到的片压缩索引, 要用片号在 z 里的位置
    per_sec = []
    for k in range(a.n):
        if all(c in pts[k] and pts[k][c] is not None for c in resid):
            per_sec.append(float(np.mean([resid[c][int(np.searchsorted(zs[c], k + 1))] for c in resid])))
    res = {"landmarks": str(L), "pattern": a.pattern, "n_sections": a.n, "pixel_size_um": a.pixel_size_um, "coding": "gray",
           "ATRE_px": stats(allv), "ATRE_per_section_mean_px": stats(per_sec), "lines": lines, "points": pts, "areas": areas}
    sc = a.pixel_size_um or 1.0
    unit = "um" if a.pixel_size_um else "px"
    t = res["ATRE_px"]
    print(f"ATRE ({unit}): mean {t['mean'] * sc:.2f}  median {t['median'] * sc:.2f}  p90 {t['p90'] * sc:.2f}  max {t['max'] * sc:.2f}  (n={t['n']} points)")
    for c, r in lines.items():
        if r:
            print(f"  level {c:3d}: n={r['n']:3d}  mean {r['ATRE_px']['mean'] * sc:.2f}  max {r['ATRE_px']['max'] * sc:.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("dir"); s.set_defaults(fn=cmd_scan)
    g = sub.add_parser("tre_gray", help="成对 TRE, 灰度编码圆盘 (scripts/kartasalo_prep.py + export_stack / CODA apply)")
    g.add_argument("--landmarks", required=True, help="集合 a 的目录 (第 i 片的 4 个点)"); g.add_argument("--landmarks-b", default="", help="集合 b 的目录 (第 i+1 片的 4 个点; 默认同 --landmarks)")
    g.add_argument("--pattern", default="sec_{i:04d}.png"); g.add_argument("--n", type=int, required=True)
    g.add_argument("--levels-a", default="35,60,85,110"); g.add_argument("--levels-b", default="35,60,85,110"); g.add_argument("--tol", type=int, default=8)
    g.add_argument("--pixel-size-um", type=float, default=None); g.add_argument("--out", default=None); g.set_defaults(fn=cmd_tre_gray)
    g = sub.add_parser("atre_gray", help="贯穿孔 ATRE (肝), 灰度编码圆盘")
    g.add_argument("--landmarks", required=True); g.add_argument("--pattern", default="sec_{i:04d}.png"); g.add_argument("--n", type=int, required=True)
    g.add_argument("--levels-a", default="35,60,85,110"); g.add_argument("--tol", type=int, default=8)
    g.add_argument("--pixel-size-um", type=float, default=None); g.add_argument("--out", default=None); g.set_defaults(fn=cmd_atre_gray)
    t = sub.add_parser("tre"); t.add_argument("--landmarks", required=True); t.add_argument("--pattern", default="{i:03d}_{j:03d}.tif")
    t.add_argument("--n", type=int, required=True, help="切片数 N (文件 001..N)"); t.add_argument("--pixel-size-um", type=float, default=None)
    t.add_argument("--out", default=None); t.set_defaults(fn=cmd_tre)
    r = sub.add_parser("atre"); r.add_argument("--landmarks", required=True); r.add_argument("--pattern", default="{i:03d}.tif")
    r.add_argument("--n", type=int, required=True); r.add_argument("--pixel-size-um", type=float, default=None)
    r.add_argument("--out", default=None); r.set_defaults(fn=cmd_atre)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
