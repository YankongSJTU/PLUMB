# -*- coding: utf-8 -*-
"""
brainA 高分辨率重抽 v2: 从 .vsi/.ets 原始数据抽取 (v1 用缩略图, 血管信号不足).

数据结构 (实测, 见 diag_baA_resid.py):
  - 每玻片 1-2 个物理切面 (缩略图 blob 可见)
  - 高分辨率 stack 数量不定: 有的切面扫 2 次 (10002≡10008), 有的只扫 1 次;
    另有 stack1 (标签) / stack10000 (全景) / 碎片 stack 要排除
  - 同切面重复扫描: RANSAC 80%-中位残差 <1.5px (内点数百); 异切面: 5-12px
  - 脑片轮廓彼此相似, 缩略图 blob↔stack 的 mask IoU 区分度不足 (0.75 vs 0.87),
    v2 首版因此把两个 blob 都配给同一个 stack → 22 对重复片

流程 (每玻片):
  1. 缩略图组织 blob (v1 同款) → 期望切面 (最多 2 个, 按质心 x 排序 = z 序)
  2. 读该玻片全部 stack (.ets 低分辨率), 排除标签/全景/碎片
  3. 残差聚类: 同切面的 stack 合并为一个"物理切面", 取组织面积最大者为代表
  4. blob ↔ 切面: 面积归一后粗对齐 IoU 矩阵 → 一对一贪心分配 (阈值 0.5)
  5. 输出 plan.csv (slide, stack, thumb_iou, resid_min, ets, sec)
抽取阶段: 读代表 stack 全分辨率 → 裁组织 bbox+pad → sec_XXXX_{gray,tissue,hole}.png
用法: python scripts/extract_brainA_v2.py plan [start end] | extract [N]
"""
import sys
import csv
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vreg.imio import imread, imwrite
from vreg.ets import read_ets
from vreg.coarse import coarse_affine, coarse_pair, match_blobs

SRC = Path(r"F:\孔艳老师--第二次 (1)\病理染色")
THUMB = SRC / "thumbnails"
OUT = Path(r"E:\连续切片\runs\brainA\sections_v2")
MAX_SIDE = 5120          # 抽取阶段
PLAN_SIDE = 1536         # plan 阶段 (聚类/归属)
SAME_RESID = 3.5         # px @1536 画布, 同切面判定 (实测同 0.6-3.3, 异 ≥5.2)
MIN_NCC = 0.3           # 切面↔缩略图定位: 组织内 NCC 门槛 (正确切面实测 ≥0.6, 空白/碎片 <0.15)
TB_W = 1000              # 缩略图降采样后的目标宽度 px (8000 → ×0.125)
SKIP_STACKS = {"stack1", "stack10000"}
import os as _os
if _os.environ.get("VREG_EXTRACT_DATASET") == "brainB":   # extract_brainB_v2.py 复用本流程; Pool 子进程 (spawn) 靠环境变量继承
    SRC = Path(r"F:\mouse-brain-slides\HE staining")
    THUMB = Path(r"E:\连续切片\runs\brainB\thumbnails")
    OUT = Path(r"E:\连续切片\runs\brainB\sections_v2")
MAX_PER_SLIDE = int(_os.environ.get("VREG_EXTRACT_MAX_PER_SLIDE", "2"))   # 粘贴协议: 每玻片最多 2 个切面
MAX_BLOBS = int(_os.environ.get("VREG_EXTRACT_MAX_BLOBS", "3"))           # 缩略图上最多考虑的组织 blob 数


def tissue_mask_thumb(bgr):
    """缩略图组织 blob 检测 (v1 同款)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.int16) - 128
    m = ((sat > 40) & (a > 8)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return m


def tissue_and_holes(bgr, white_thresh=230, min_tissue_area=3000, min_hole_area=400):
    """全分辨率组织/空洞 mask (brainB 同款)."""
    from scipy import ndimage
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, bg = cv2.threshold(gray, white_thresh, 255, cv2.THRESH_BINARY)
    tissue_rough = cv2.bitwise_not(bg)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(tissue_rough, cv2.MORPH_CLOSE, k, iterations=2)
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
    holes_f = np.zeros_like(holes)
    for j in range(1, n2):
        if st2[j, cv2.CC_STAT_AREA] >= min_hole_area:
            holes_f[l2 == j] = 1
    return (tissue * 255).astype(np.uint8), (holes_f * 255).astype(np.uint8)


def load_stack_plan(sp, work=PLAN_SIDE):
    """plan 阶段: 低分辨率读 stack → 质心居中的 1536 画布 {gray, tissue, hole} + 原始组织 mask.
    碎片 (<5000 px @画布) 返回 None."""
    ets = list(sp.glob("*.ets"))
    if not ets:
        return None
    img = read_ets(ets[0], max_side=work)
    if img is None:
        return None
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = ((gray < 225) & (gray > 15)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    # 只保留主连通块 (去掉碎片/灰尘)
    n, l, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        keep = np.zeros_like(m)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= 0.05 * st[big, cv2.CC_STAT_AREA]:
                keep[l == i] = 1
        m = keep
    h, w = gray.shape
    s = work / max(h, w)
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    hh, ww = g.shape
    ys, xs = np.nonzero(t)
    if len(ys) < 5000:
        return None
    c = (ys.mean(), xs.mean())
    off = (int(work / 2 - c[1]), int(work / 2 - c[0]))
    og = np.full((work, work), 240, np.uint8)
    ot = np.zeros((work, work), np.uint8)
    x0, y0 = off
    x1, y1 = x0 + ww, y0 + hh
    og[max(0, y0):min(y1, work), max(0, x0):min(x1, work)] = \
        g[max(0, -y0):min(hh, work - y0), max(0, -x0):min(ww, work - x0)]
    ot[max(0, y0):min(y1, work), max(0, x0):min(x1, work)] = \
        t[max(0, -y0):min(hh, work - y0), max(0, -x0):min(ww, work - x0)]
    return {"gray": og, "tissue": ot * 255, "hole": np.zeros_like(ot),
            "mask": ot.astype(np.uint8) * 255, "ets": ets[0], "name": sp.name}


def pair_resid(a, b):
    """粗配准后 blob 匹配的 80%-中位残差 (px). 同切面 ≈0, 异切面 ≥5."""
    c = coarse_pair(a, b)
    pA, pB = c["pA"], c["pB"]
    ia, ib, _ = match_blobs(pA, pB, c["M"])
    if len(ia) < 5:
        return 99.0
    pBw = (c["M"][:, :2] @ pB[ib][:, :2].T + c["M"][:, 2:3]).T
    r = np.sort(np.linalg.norm(pA[ia][:, :2] - pBw, axis=1))
    return float(np.median(r[: max(1, int(0.8 * len(r)))]))


def cluster_sections(stacks):
    """同切面的 stack 聚成一组. 返回 [[stack_idx,...]], 每组按 tissue 面积降序."""
    clusters = []
    for i, s in enumerate(stacks):
        for cl in clusters:
            if pair_resid(s, stacks[cl[0]]) < SAME_RESID:
                cl.append(i)
                break
        else:
            clusters.append([i])
    return [sorted(cl, key=lambda i: -int(stacks[i]["mask"].sum())) for cl in clusters]


def _ncc(a, b, valid):
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 6)[valid]
    b = cv2.GaussianBlur(b, (0, 0), 6)[valid]
    if len(a) < 500:
        return 0.0
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def _place(rep, s, cx, cy, ang, shape, mirror=False):
    """rep (1536 画布, 组织居中) 以 (尺度 s, 角度 ang°, 中心 (cx,cy)) 仿射到 shape 帧. 返回 M."""
    a = np.deg2rad(ang)
    c = rep["gray"].shape[0] / 2
    M = np.float32([[s * np.cos(a), -s * np.sin(a), cx - s * (np.cos(a) * c - np.sin(a) * c)],
                    [s * np.sin(a), s * np.cos(a), cy - s * (np.sin(a) * c + np.cos(a) * c)]])
    if mirror:
        M = M @ np.float32([[-1, 0, rep["gray"].shape[1]], [0, 1, 0], [0, 0, 1]])
    return M


def ncc_at(rep, tb_s, tm_s, s, cx, cy, ang, blur=4.0, mirror=False):
    """把 rep 放到缩略图降采样帧的指定位姿, 返回 (组织内 NCC, 与缩略图组织 mask 的 IoU). 不搜索."""
    H, W = tb_s.shape
    M = _place(rep, s, cx, cy, ang, (W, H), mirror)
    g = cv2.warpAffine(rep["gray"].astype(np.float32), M, (W, H),
                       borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    m = cv2.warpAffine((rep["mask"] > 0).astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if m.sum() < 500:
        return -1.0, -1.0
    tb_hf = cv2.GaussianBlur(tb_s.astype(np.float32), (0, 0), blur)
    g = cv2.GaussianBlur(g, (0, 0), blur)
    valid = m & (g < 225)
    ncc = _ncc(tb_hf, g, valid)
    iou = (m & tm_s).sum() / max((m | tm_s).sum(), 1)
    return ncc, iou


def search_pose(rep, tb_s, tm_s, s, cx, cy):
    """固定中心, 扫角度 (±180°/30° → 最佳附近 ±15°/5° + 平移 ±4px). 返回 (ncc, iou, ang, dx, dy, mirror).
    宏观相机 vs 显微光路可能有镜像, 也搜一次镜像取更优."""
    best = (-1.0, -1.0, 0.0, 0, 0, False)
    for mirror in (False, True):
        b = (-1.0, -1.0, 0.0, 0, 0)
        for ang in range(-180, 180, 30):
            ncc, iou = ncc_at(rep, tb_s, tm_s, s, cx, cy, ang, mirror=mirror)
            if ncc > b[0]:
                b = (ncc, iou, float(ang), 0, 0)
        for ang in np.arange(b[2] - 15, b[2] + 15.1, 5):
            for dx in (-4, 0, 4):
                for dy in (-4, 0, 4):
                    ncc, iou = ncc_at(rep, tb_s, tm_s, s, cx + dx, cy + dy, ang, mirror=mirror)
                    if ncc > b[0]:
                        b = (ncc, iou, float(ang), dx, dy)
        if b[0] > best[0]:
            best = b + (mirror,)
    return best


def process_slide(slide):
    """[child] 返回 (slide, [section rows], diag dict).
    每个簇 = 玻片上一个物理切面. 缩略图组织 blob 给出候选位置 (已知), 在每个 blob 位置评估每个簇的
    NCC (扫角度), 一对一分配 → 得到各簇的 x 位置 (左右序 = z 序) 并校验簇确实是玻片上的切面."""
    tb = imread(str(THUMB / f"图像_{slide}.jpg"))
    if tb is None:
        return slide, [], {"err": "no thumb"}
    tb_gray = cv2.cvtColor(tb, cv2.COLOR_BGR2GRAY)
    H, W = tb.shape[:2]
    tm = tissue_mask_thumb(tb)
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(tm, connectivity=8)
    blobs = sorted([i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.005 * H * W],
                   key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:MAX_BLOBS]

    sdir = SRC / f"_图像_{slide}_"
    stacks = []
    for sp in sorted(sdir.iterdir()) if sdir.exists() else []:
        if not sp.is_dir() or sp.name in SKIP_STACKS:
            continue
        r = load_stack_plan(sp)
        if r is not None:
            stacks.append(r)
    diag = {"n_blob": len(blobs), "stacks": [s["name"] for s in stacks]}
    if not stacks:
        return slide, [], diag
    clusters = cluster_sections(stacks)
    reps = [stacks[cl[0]] for cl in clusters]
    a_rep = np.array([(r["mask"] > 0).sum() for r in reps], np.float64)
    resid_min = []
    for cl in clusters:
        rr = [pair_resid(stacks[i], stacks[cl[0]]) for i in cl[1:]]
        resid_min.append(min(rr) if rr else -1.0)

    s_tb = TB_W / W
    tb_s = cv2.resize(tb_gray, None, fx=s_tb, fy=s_tb, interpolation=cv2.INTER_AREA)
    tm_s = cv2.resize(tm, None, fx=s_tb, fy=s_tb, interpolation=cv2.INTER_NEAREST) > 0
    bpos = [(float(cents[i][0] * s_tb), float(cents[i][1] * s_tb)) for i in blobs]
    barea = [float(stats[i, cv2.CC_STAT_AREA] * s_tb * s_tb) for i in blobs]

    # N[ci][bi] = (ncc, iou, ang, dx, dy, mirror)
    N = [[None] * len(blobs) for _ in reps]
    for ci, rep in enumerate(reps):
        for bi, (bx, by) in enumerate(bpos):
            s = float(np.sqrt(barea[bi] / a_rep[ci]))
            N[ci][bi] = search_pose(rep, tb_s, tm_s, s, bx, by)
    # 一对一分配 (ncc 降序贪心)
    pairs = sorted([(N[ci][bi][0], ci, bi) for ci in range(len(reps)) for bi in range(len(blobs))],
                   reverse=True)
    used_c, used_b, asg = set(), set(), {}
    for ncc, ci, bi in pairs:
        if ncc < MIN_NCC or ci in used_c or bi in used_b:
            continue
        asg[ci] = bi
        used_c.add(ci)
        used_b.add(bi)

    cand = []
    for ci in range(len(reps)):
        scores = [N[ci][bi][0] for bi in range(len(blobs))]
        best_bi = int(np.argmax(scores)) if scores else -1
        ncc, iou, ang, dx, dy, mir = N[ci][best_bi] if best_bi >= 0 else (-1.0, -1.0, 0.0, 0, 0, False)
        located = ci in asg
        bx, by = bpos[asg[ci]] if located else (1e9, 0.0)
        cand.append({"ci": ci, "located": located, "plausible": False, "bi": asg.get(ci, -1),
                     "cx": bx, "cy": by, "ang": ang, "ncc": ncc, "iou": iou, "mirror": bool(mir),
                     "frac": float(a_rep[ci] / a_rep.max())})
    # 每玻片最多 2 个切面 (粘贴协议): 已定位的按 NCC 优先, 再用 面积≥50% 最大簇 且 ncc≥0.1 的
    # 未定位簇 (重叠/被遮挡的切面, 位置未知 → 排在该玻片已定位切面之后) 补足到 2
    accepted = sorted([c for c in cand if c["located"]], key=lambda c: -c["ncc"])[:MAX_PER_SLIDE]
    for c in sorted([c for c in cand if not c["located"] and c["frac"] >= 0.5 and c["ncc"] >= 0.1],
                    key=lambda c: -c["ncc"]):
        if len(accepted) >= MAX_PER_SLIDE:
            break
        c["plausible"] = True
        accepted.append(c)
    diag.update({"blobs": [(round(x, 1), round(y, 1)) for x, y in bpos],
                 "clusters": [[stacks[i]["name"] for i in cl] for cl in clusters],
                 "resid_min": [round(r, 2) for r in resid_min],
                 "N": [[round(N[ci][bi][0], 3) for bi in range(len(blobs))] for ci in range(len(reps))],
                 "cand": [{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in c.items()}
                          for c in cand]})
    keep = sorted(accepted, key=lambda c: (c["cx"], c["ci"]))
    out = []
    for c in keep:
        ci = c["ci"]
        out.append({"slide": slide, "stack": reps[ci]["name"],
                    "thumb_cx": round(c["cx"], 1), "thumb_ncc": round(c["ncc"], 3),
                    "thumb_iou": round(c["iou"], 3), "located": int(c["located"]),
                    "resid_min": round(resid_min[ci], 2), "n_dup": len(clusters[ci]) - 1,
                    "ets": str(reps[ci]["ets"])})
    return slide, out, diag


def extract_row(row):
    """[child] 读选定 ets 全分辨率 → 裁组织 bbox+pad → 存三联 png."""
    sec = int(row["sec"])
    g1 = OUT / f"sec_{sec:04d}_gray.png"
    t1 = OUT / f"sec_{sec:04d}_tissue.png"
    h1 = OUT / f"sec_{sec:04d}_hole.png"
    if g1.exists() and t1.exists() and h1.exists():
        return sec, "skip"
    img = read_ets(row["ets"], max_side=MAX_SIDE)
    if img is None:
        return sec, "ets_fail"
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    tis, hole = tissue_and_holes(bgr)
    if tis.sum() < 255 * 3000:
        return sec, "empty"
    ys, xs = np.nonzero(tis)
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
    return sec, "ok %dx%d tissue=%.1f%%" % (x1 - x0, y1 - y0, 100.0 * tis.mean() / 255)


def build_plan(start=None, end=None):
    OUT.mkdir(parents=True, exist_ok=True)
    slides_all = sorted(int(p.stem.replace("图像_", "")) for p in THUMB.glob("图像_*.jpg"))
    slides = [s for s in slides_all
              if (start is None or s >= start) and (end is None or s < end)]
    print(f"{len(slides)} slides (of {len(slides_all)})", flush=True)
    rows, diags = [], {}
    t0 = time.time()
    with Pool(6) as pool:
        for k, (slide, secs, diag) in enumerate(pool.imap_unordered(process_slide, slides), 1):
            rows.extend(secs)
            diags[slide] = diag
            if k % 20 == 0:
                print(f"[{k}/{len(slides)}] slide {slide}: {len(secs)} 切面, "
                      f"累计 {len(rows)}, {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["slide"])
    with open(OUT / "plan.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["slide", "stack", "thumb_cx", "thumb_ncc", "thumb_iou", "located",
                                          "resid_min", "n_dup", "ets", "sec"])
        w.writeheader()
        for sec, r in enumerate(rows, 1):
            r["sec"] = sec
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    import json
    (OUT / "plan_diag.json").write_text(json.dumps(diags, indent=1, ensure_ascii=False))
    nb = sum(d.get("n_blob", 0) for d in diags.values())
    nc = sum(len(d.get("clusters", [])) for d in diags.values())
    print(f"plan: {len(rows)} 切面 (blob {nb}, 物理切面 {nc}) → {OUT/'plan.csv'}", flush=True)


def extract(plan_rows):
    t0 = time.time()
    n_ok = 0
    with Pool(4) as pool:
        for k, (sec, msg) in enumerate(pool.imap_unordered(extract_row, plan_rows), 1):
            n_ok += msg.startswith(("ok", "skip"))
            if k % 20 == 0 or k == len(plan_rows):
                print(f"[{k}/{len(plan_rows)}] sec {sec}: {msg}, {time.time()-t0:.0f}s",
                      flush=True)
    print(f"抽取完成 ok={n_ok}/{len(plan_rows)}", flush=True)


def main():
    a = sys.argv[1:]
    if not a or a[0] == "plan":
        build_plan(int(a[1]) if len(a) > 1 else None,
                   int(a[2]) if len(a) > 2 else None)
    elif a[0] == "extract":
        with open(OUT / "plan.csv", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["sec"] = int(r["sec"])
        extract(rows[:int(a[1])] if len(a) > 1 and a[1].isdigit() else rows)


if __name__ == "__main__":
    main()
