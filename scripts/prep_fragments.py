# -*- coding: utf-8 -*-
"""多块切片 → 只保留主组织块 (largest fragment): brainB 侧位切面的小脑块是单独摆放的, 位置/朝向逐片随机,
混在 tissue mask 里会带偏质心摆位、IoU 旋转扫描和 NCC; 碎片/异物同理.

主块判定: tissue mask 闭运算 (核 = close_frac × 长边, 把撕裂裂缝桥起来) → 连通域 → 面积最大的是主块;
其余连通域里面积 < keep_frac × 主块的算次级碎片 (从 tissue 里去掉, 另存 *_frag.png), ≥ keep_frac 的保留
(可能是同一张片子上被撕开的大块, 不敢丢). 最后按主块 bbox + pad 裁剪, 让主块占满工作画布.

用法:
  python scripts/prep_fragments.py stats --data <src>                      # 普查: 各片连通域面积比 (不写文件)
  python scripts/prep_fragments.py apply  --data <src> --out <dst> [--procs 8]
     → <dst>/sec_XXXX_{gray,tissue,hole}.png, sec_XXXX_frag.png (仅次级碎片, 无则不写), plan.csv (原 plan + frag 列)
  python scripts/prep_fragments.py contrast --data <src> [--blank-thr 2.5]  # 普查: 组织内高通对比度 (空白片 ≈0-2)
  python scripts/prep_fragments.py blank --data <src> --out <dst> --secs 14,197,217
     → 新目录: 空白片的 tissue/hole 置空 (run_pairs 自动跨接 i→i+2), 其余文件硬链接
"""
import os
import sys
import csv
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from vreg.imio import imread, imwrite


def frag_mask(tissue, close_frac=0.015, keep_frac=0.5):
    """返回 (main, secondary): 两个 bool mask. main = 主块的原始组织像素."""
    t = tissue > 0
    h, w = t.shape
    k = int(round(close_frac * max(h, w)))
    k = max(3, k | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_CLOSE, ker)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n <= 1:
        return t, np.zeros_like(t)
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)
    main_id = order[0] + 1
    a_main = areas[order[0]]
    keep_ids = [i + 1 for i in order if areas[i] >= keep_frac * a_main]
    keep = np.isin(lab, keep_ids)
    sec = np.isin(lab, [i + 1 for i in order if areas[i] < keep_frac * a_main])
    return t & keep, t & sec


def _paths(D, s):
    return (D / f"sec_{s:04d}_gray.png", D / f"sec_{s:04d}_tissue.png", D / f"sec_{s:04d}_hole.png")


def _secs(D):
    return sorted(int(p.stem.split("_")[1]) for p in D.glob("sec_*_gray.png"))


def stat_one(args):
    D, s, close_frac, keep_frac = args
    cv2.setNumThreads(2)
    g, t, h = _paths(D, s)
    tis = imread(t, cv2.IMREAD_GRAYSCALE)
    if tis is None:
        return None
    main, sec = frag_mask(tis, close_frac, keep_frac)
    return dict(sec=s, tissue=int((tis > 0).sum()), main=int(main.sum()), sec_px=int(sec.sum()),
                n_sec=int(cv2.connectedComponents(sec.astype(np.uint8))[0] - 1))


def stats_cmd(a):
    D = Path(a.data)
    secs = _secs(D)
    with Pool(a.procs) as pool:
        rows = [r for r in pool.imap_unordered(stat_one, [(D, s, a.close_frac, a.keep_frac) for s in secs]) if r]
    rows.sort(key=lambda r: r["sec"])
    print(" sec   tissue   main%   sec%  n_sec")
    for r in rows:
        if r["tissue"]:
            print(f"{r['sec']:4d} {r['tissue']:9d}  {100 * r['main'] / r['tissue']:5.1f}  {100 * r['sec_px'] / r['tissue']:5.1f}  {r['n_sec']}")
    fr = np.array([r["sec_px"] / r["tissue"] for r in rows if r["tissue"]])
    print(f"\n次级碎片占比: 中位 {100 * np.median(fr):.1f}%, >5% 的片 {(fr > 0.05).sum()}, >15% 的片 {(fr > 0.15).sum()} / {len(fr)}")


def apply_one(args):
    src, dst, s, close_frac, keep_frac, pad_frac = args
    cv2.setNumThreads(2)
    g, t, h = _paths(src, s)
    gray, tis, hole = imread(g, cv2.IMREAD_GRAYSCALE), imread(t, cv2.IMREAD_GRAYSCALE), imread(h, cv2.IMREAD_GRAYSCALE)
    if gray is None or tis is None:
        return s, "missing"
    if tis.shape != gray.shape[:2]:
        tis = cv2.resize(tis, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    if hole is None or hole.shape != gray.shape[:2]:
        hole = np.zeros_like(gray)
    main, sec = frag_mask(tis, close_frac, keep_frac)
    ys, xs = np.nonzero(main)
    if len(ys) < 3000:
        return s, "empty"
    H, W = gray.shape[:2]
    pad = int(pad_frac * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(W, xs.max() + 1 + pad), min(H, ys.max() + 1 + pad)
    opt = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    imwrite(dst / f"sec_{s:04d}_gray.png", gray[y0:y1, x0:x1], ".png", opt)
    imwrite(dst / f"sec_{s:04d}_tissue.png", (main[y0:y1, x0:x1].astype(np.uint8) * 255), ".png", opt)
    imwrite(dst / f"sec_{s:04d}_hole.png", hole[y0:y1, x0:x1], ".png", opt)
    fp = dst / f"sec_{s:04d}_frag.png"
    if fp.exists():
        fp.unlink()
    if sec.sum() > 0:
        imwrite(fp, sec[y0:y1, x0:x1].astype(np.uint8) * 255, ".png", opt)
    return s, f"ok main={100 * main.sum() / max((tis > 0).sum(), 1):.1f}% sec={100 * sec.sum() / max((tis > 0).sum(), 1):.1f}% {x1 - x0}x{y1 - y0}"


def tissue_contrast(gray, tissue):
    """组织内高通能量的稳健标准差 (1.4826·MAD, gray−Gaussian(σ=3)). 空白/几乎没染上的切片 ≈0-2 (sec 14: 1.0 的均匀灰,
    sec 217: 只有笔画圈, sec 197: 极淡 + 气泡), 正常组织 ≥5. mask 先腐蚀 1.5% 长边, 避开边界和笔迹."""
    m = (tissue > 0).astype(np.uint8)
    k = max(3, int(0.015 * max(m.shape)) | 1)
    me = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if me.sum() < 5000:
        me = m > 0
    g = gray.astype(np.float32)
    hp = (g - cv2.GaussianBlur(g, (0, 0), 3.0))[me]
    return float(1.4826 * np.median(np.abs(hp - np.median(hp))))


def contrast_one(args):
    src, s = args
    cv2.setNumThreads(2)
    g, t, h = _paths(Path(src), s)
    gray, tis = imread(g, cv2.IMREAD_GRAYSCALE), imread(t, cv2.IMREAD_GRAYSCALE)
    if gray is None or tis is None:
        return s, -1.0, 0.0, 0.0
    if tis.shape != gray.shape[:2]:
        tis = cv2.resize(tis, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = tis > 0
    return s, tissue_contrast(gray, tis), float(gray[m].mean()) if m.any() else 0.0, float(m.mean())


def contrast_cmd(a):
    """组织对比度普查: 按对比度升序列出最低的片."""
    src = Path(a.data)
    with Pool(a.procs) as pool:
        rows = pool.map(contrast_one, [(str(src), s) for s in _secs(src)])
    rows.sort(key=lambda r: r[1])
    c = np.array([r[1] for r in rows if r[1] >= 0])
    print(f"组织对比度 (高通稳健 std): 分位 1/5/10/25/50/75/95 = "
          + " ".join(f"{v:.2f}" for v in np.percentile(c, [1, 5, 10, 25, 50, 75, 95])))
    print(f"低于阈值 {a.blank_thr} 的片 ({(c < a.blank_thr).sum()}):")
    for s, v, gm, fr in rows:
        if 0 <= v < a.blank_thr * 3:
            print(f"  sec {s:4d}: 对比度 {v:5.2f}  组织内灰度均值 {gm:6.1f}  组织占画布 {100 * fr:5.1f}%"
                  + ("  ← 空白" if v < a.blank_thr else ""))


def blank_cmd(a):
    """把指定片标成空白: 新目录里它们的 tissue/hole 置空 (其余文件硬链接/复制), 下游 run_pairs 自动跨接 (i → i+2)."""
    import shutil
    src, dst = Path(a.data), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    blanks = sorted(int(x) for x in a.secs.split(",") if x)

    def link(s, name):
        f = src / name
        if not f.exists():
            return
        o = dst / name
        if o.exists():
            o.unlink()
        try:
            os.link(f, o)
        except OSError:
            shutil.copy2(f, o)
    secs = _secs(src)
    rows = []
    for s in secs:
        g, t, h = _paths(Path("."), s)
        link(s, g.name)
        link(s, h.name)
        link(s, f"sec_{s:04d}_frag.png")
        tis = imread(src / t.name, cv2.IMREAD_GRAYSCALE)
        if s in blanks:
            if tis is None:
                tis = np.zeros((100, 100), np.uint8)
            imwrite(dst / t.name, np.zeros_like(tis), ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            imwrite(dst / h.name, np.zeros_like(tis), ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            link(s, t.name)
        rows.append((s, s in blanks))
    for name in ("plan_long.csv", "plan_diag.json"):
        if (src / name).exists() and not (dst / name).exists():
            shutil.copy2(src / name, dst / name)
    plan = list(csv.DictReader(open(src / "plan.csv", encoding="utf-8-sig"))) if (src / "plan.csv").exists() \
        else [dict(sec=s) for s in secs]
    bl = dict(rows)
    cols = list(plan[0].keys()) if plan else ["sec"]
    if "blank" not in cols:
        cols.append("blank")
    with open(dst / "plan.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in plan:
            w.writerow(dict(r, blank=int(bl.get(int(r["sec"]), 0))))
    print(f"空白片 {blanks} → {dst} (其余 {len(secs) - len(blanks)} 片硬链接)")


def apply_cmd(a):
    src, dst = Path(a.data), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    secs = _secs(src)
    with Pool(a.procs) as pool:
        res = pool.map(apply_one, [(src, dst, s, a.close_frac, a.keep_frac, a.pad_frac) for s in secs])
    from collections import Counter
    print("处理:", dict(Counter(m.split()[0] for _, m in res)), "→", dst)
    plan = None
    if (src / "plan.csv").exists():
        plan = list(csv.DictReader(open(src / "plan.csv", encoding="utf-8-sig")))
    fr = {s: m for s, m in res}
    with open(dst / "plan.csv", "w", newline="", encoding="utf-8-sig") as f:
        cols = list(plan[0].keys()) if plan else ["sec"]
        cols = cols + [c for c in ("frag", "crop") if c not in cols]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        rows = plan if plan else [dict(sec=s) for s in secs]
        for r in rows:
            s = int(r["sec"])
            m = fr.get(s, "")
            r["frag"] = m.split("sec=")[1].split()[0] if "sec=" in m else ""
            r["crop"] = m.split()[-1] if m.startswith("ok") else ""
            w.writerow(r)
    for name in ("plan_long.csv", "plan_diag.json"):
        if (src / name).exists() and not (dst / name).exists():
            (dst / name).write_bytes((src / name).read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "apply", "contrast", "blank"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--blank-thr", type=float, default=2.5, help="组织对比度低于此值判为空白片 (contrast 子命令)")
    ap.add_argument("--secs", default="", help="blank 子命令: 标为空白的片号, 逗号分隔")
    ap.add_argument("--close-frac", type=float, default=0.015, help="闭运算核 / 长边 (桥接撕裂裂缝)")
    ap.add_argument("--keep-frac", type=float, default=0.5, help="面积 ≥ 该比例 × 主块的连通域保留")
    ap.add_argument("--pad-frac", type=float, default=0.06, help="主块 bbox 外扩比例")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    {"stats": stats_cmd, "apply": apply_cmd, "contrast": contrast_cmd, "blank": blank_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
