# -*- coding: utf-8 -*-
"""高分辨率 (4096×4096) 全彩 RGB H&E 3D 对齐栈导出 (基于最终 stack_hr_vsal 采样网格).

几何约定 (与 export_stack.py / run_stack.load_gray 严格一致):
  导出像素中心 x_e → 工作画布坐标 x_w = (x_e + 0.5) / e - 0.5, e = size / 1536
  → grid_s(x_w) = 该片工作画布坐标 → 原图像素坐标 (gx - off + 0.5) / sc - 0.5 → cv2.remap.

Example of a native-resolution (4096 x 4096) full-colour RGB export driven by the final sampling grids
(stack_hr_vsal), reading the original whole-slide data of the three stacks used in the paper; the data-source
branches are dataset-specific and must be adapted to your own file layout (the geometry is generic).

Usage (example, .svs source):
  python -X utf8 -I export_hr_local.py --dataset pancreas --packed <packed_grids.npz> \n      --gray-dir <section dir> --svs-dir <dir with *.svs> --out <export dir> --size 4096 --workers 12
"""
import re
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
from vreg.grid_pack import PackedGrids

ROOT = Path(__file__).resolve().parent


def placement(shape_hw, tissue, work=1536):
    """与 export_stack.section_placement / run_stack.load_gray 100% 一致的摆位 (s, off)."""
    h, w = shape_hw
    s = work / max(h, w)
    t = cv2.resize(tissue, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(t)
    c = (ys.mean(), xs.mean()) if len(ys) else (h * s / 2, w * s / 2)
    return s, (int(work / 2 - c[1]), int(work / 2 - c[0]))


def build_index(dataset, args):
    """一次性加载数据集元数据映射, 避免线程重复读盘."""
    if dataset == "brainA":
        base = Path(args.gray_dir) if args.gray_dir else ROOT / "runs" / "brainA" / "sections_v2"
        plan = {}
        with open(base / "plan.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                plan[int(r["sec"])] = r
        return {"base": base, "plan": plan}

    if dataset == "brainB":
        v3_dir = ROOT / "runs" / "brainB" / "sections_v3"
        old_dir = ROOT / "runs" / "brainB" / "sections"
        plan = {}
        with open(v3_dir / "plan.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                plan[int(r["sec"])] = int(r["old_sec"])
        return {"old_dir": old_dir, "v3_dir": v3_dir, "plan": plan}

    if dataset == "pancreas":
        gdir = Path(args.gray_dir)
        sdir = Path(args.svs_dir)
        # 优先读 manifest.csv, 否则按与 server_prep_pancreas.py 完全一致的数字排序
        svs_map = {}
        mf = gdir / "manifest.csv"
        if mf.exists():
            with open(mf, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r.get("svs"):
                        svs_map[int(r["sec"])] = sdir / r["svs"]
        if not svs_map:
            files = sorted(sdir.glob("*.svs"),
                           key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
            for k, p in enumerate(files, 1):
                svs_map[k] = p
        return {"gray_dir": gdir, "svs_map": svs_map}

    sys.exit(f"未知数据集: {dataset}")


def load_rgb_and_meta(dataset, sec, idx):
    """返回 (bgr_src, ref_hw, tissue_ref, frag_ref)
    其中 ref_hw = (H_ref, W_ref) 是配准所用 sec_XXXX_gray.png 的精确尺寸,
    bgr_src 可以是与 ref_hw 同尺寸或更高分辨率的同视场原图 (按归一化像素坐标映射)."""
    if dataset == "brainA":
        from vreg.ets import read_ets
        import extract_brainA_v2 as EA
        base = idx["base"]
        row = idx["plan"].get(sec)
        if row is None:
            return None, None, None, None
        tis_ref = imread(base / f"sec_{sec:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
        gray_ref = imread(base / f"sec_{sec:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
        if gray_ref is None or tis_ref is None:
            return None, None, None, None
        img = read_ets(row["ets"], max_side=EA.MAX_SIDE)
        if img is None:
            return None, None, None, None
        bgr_full = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        tis_full, _ = EA.tissue_and_holes(bgr_full)
        ys, xs = np.nonzero(tis_full)
        if len(ys) < 3000:
            return None, None, None, None
        H, W = bgr_full.shape[:2]
        x, y = xs.min(), ys.min()
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        pad = int(0.06 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        bgr = bgr_full[y0:y1, x0:x1]
        if bgr.shape[:2] != gray_ref.shape[:2]:
            raise RuntimeError(f"brainA sec {sec}: RGB 裁剪尺寸 {bgr.shape[:2]} != gray {gray_ref.shape[:2]}")
        return bgr, gray_ref.shape[:2], tis_ref, None

    if dataset == "brainB":
        from prep_fragments import frag_mask
        old = idx["plan"].get(sec)
        if old is None:
            return None, None, None, None
        bgr = imread(idx["old_dir"] / f"sec_{old:04d}.png", cv2.IMREAD_COLOR)
        if bgr is None:
            return None, None, None, None
        z = np.load(str(idx["old_dir"] / f"sec_{old:04d}_masks.npz"))
        tis = z["tissue"]
        if tis.shape != bgr.shape[:2]:
            tis = cv2.resize(tis, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        # 1) 复现 extract_brainB_v3 裁剪
        ys, xs = np.nonzero(tis)
        if len(ys) < 3000:
            return None, None, None, None
        H, W = bgr.shape[:2]
        x, y = xs.min(), ys.min()
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        pad = int(0.06 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        bgr, tis = bgr[y0:y1, x0:x1], tis[y0:y1, x0:x1]
        # 校验与本地 sections_v3 灰度尺寸精确一致
        g_v3 = imread(idx["v3_dir"] / f"sec_{sec:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
        if g_v3 is not None and bgr.shape[:2] != g_v3.shape[:2]:
            raise RuntimeError(f"brainB sec {sec}: v3 裁剪尺寸 {bgr.shape[:2]} != {g_v3.shape[:2]}")
        # 2) 复现 prep_fragments.apply (sections_v4/v5) 主块裁剪
        main, sec_frag = frag_mask(tis, 0.015, 0.5)
        ys, xs = np.nonzero(main)
        if len(ys) < 3000:
            return None, None, None, None
        H, W = bgr.shape[:2]
        pad = int(0.06 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(W, xs.max() + 1 + pad), min(H, ys.max() + 1 + pad)
        bgr_v5 = bgr[y0:y1, x0:x1]
        tis_v5 = (main[y0:y1, x0:x1].astype(np.uint8) * 255)
        frag_v5 = (sec_frag[y0:y1, x0:x1].astype(np.uint8) * 255)
        return bgr_v5, bgr_v5.shape[:2], tis_v5, (frag_v5 if frag_v5.any() else None)

    if dataset == "pancreas":
        import openslide
        gdir = idx["gray_dir"]
        svs_path = idx["svs_map"].get(sec)
        if svs_path is None or not svs_path.exists():
            return None, None, None, None
        tis_ref = imread(gdir / f"sec_{sec:04d}_tissue.png", cv2.IMREAD_GRAYSCALE)
        gray_ref = imread(gdir / f"sec_{sec:04d}_gray.png", cv2.IMREAD_GRAYSCALE)
        if gray_ref is None or tis_ref is None:
            return None, None, None, None
        H_ref, W_ref = gray_ref.shape[:2]
        sl = openslide.OpenSlide(str(svs_path))
        # 选择边长 >= max(H_ref, W_ref) 且最小的金字塔层 (如 6710x7007), 直接高清单次重采样无二次模糊
        lv = len(sl.level_dimensions) - 1
        for i, (Wl, Hl) in enumerate(sl.level_dimensions):
            if max(Wl, Hl) >= max(W_ref, H_ref):
                lv = i
        img = np.array(sl.read_region((0, 0), lv, sl.level_dimensions[lv]).convert("RGB"))
        sl.close()
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return bgr, (H_ref, W_ref), tis_ref, None

    return None, None, None, None


def export_one(dataset, sec, pg, size, idx, out_dir, fmt="png", quality=95):
    ext = ".jpg" if fmt == "jpg" else ".png"
    out_p = Path(out_dir) / f"sec_{sec:04d}{ext}"
    if out_p.exists() and out_p.stat().st_size > 10000:
        return sec, {"sec": sec, "status": "skip"}

    grid = pg.get(sec)
    bgr, ref_hw, tis, frag = load_rgb_and_meta(dataset, sec, idx)
    if bgr is None:
        return sec, None
    H_ref, W_ref = ref_hw
    if tis is None:
        tis = np.full(ref_hw, 255, np.uint8)

    sc, off = placement(ref_hw, tis, work=1536)
    e = size / 1536.0
    u = (np.arange(size, dtype=np.float32) + 0.5) / e - 0.5
    mx, my = np.meshgrid(u, u)
    gx = cv2.remap(grid[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gy = cv2.remap(grid[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 工作画布坐标 → ref 原图坐标
    nat_x = (gx - off[0] + 0.5) / sc - 0.5
    nat_y = (gy - off[1] + 0.5) / sc - 0.5

    # 若 bgr_src 比 ref_hw 分辨率更高 (如 pancreas 7000px SVS 金字塔层), 精确按像素中心缩放采样坐标
    H_src, W_src = bgr.shape[:2]
    sx_ratio = W_src / float(W_ref)
    sy_ratio = H_src / float(H_ref)
    src_x = (nat_x + 0.5) * sx_ratio - 0.5 if W_src != W_ref else nat_x
    src_y = (nat_y + 0.5) * sy_ratio - 0.5 if H_src != H_ref else nat_y

    # 降采样时抗混叠低通 (用源图相对导出画布的实际缩小比)
    r = sx_ratio / (e * sc)
    src = bgr
    if r > 1.15:
        sig = 0.55 * np.sqrt(r * r - 1.0)
        src = cv2.GaussianBlur(bgr, (0, 0), sig)

    img = cv2.remap(src, src_x, src_y, cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(240, 240, 240))
    if frag is not None:
        fm = cv2.remap(frag, nat_x, nat_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img[fm > 0] = (240, 240, 240)

    if fmt == "jpg":
        imwrite(out_p, img, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        imwrite(out_p, img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return sec, {"sec": sec, "status": "ok", "scale": round(sc, 6), "off_x": off[0], "off_y": off[1],
                 "ref_w": W_ref, "ref_h": H_ref, "src_w": W_src, "src_h": H_src}


def make_rgb_qc(out_dir: Path, secs, ext: str, out_png: Path):
    """生成全彩 H&E 校验拼图: 4 个代表性相邻片对的左右对照 + 2 个 512×512 放大细节 + 全彩矢状正交切面."""
    avail = [s for s in secs if (out_dir / f"sec_{s:04d}{ext}").exists()]
    if len(avail) < 4:
        return
    # 1) 全彩矢状正交切面 (缩到 1024 宽抽中央列)
    H_s = 1024
    col_c = H_s // 2
    sag = np.full((H_s, len(avail), 3), 240, np.uint8)
    for k, s in enumerate(avail):
        im = imread(out_dir / f"sec_{s:04d}{ext}", cv2.IMREAD_COLOR)
        if im is None:
            continue
        im_s = cv2.resize(im, (H_s, H_s), interpolation=cv2.INTER_AREA)
        sag[:, k, :] = im_s[:, col_c, :]
    zx = max(1, int(round(600 / max(1, len(avail)))))
    sag_vis = cv2.resize(sag, (len(avail) * zx, H_s), interpolation=cv2.INTER_NEAREST)
    imwrite(out_dir / "qc_rgb_sagittal.png", sag_vis, ".png")

    # 2) 4 张代表性切片全图缩略 (1024) 拼 2×2
    picks = [avail[i] for i in np.linspace(0, len(avail) - 1, 4).astype(int)]
    tiles = []
    for s in picks:
        im = imread(out_dir / f"sec_{s:04d}{ext}", cv2.IMREAD_COLOR)
        t = cv2.resize(im, (768, 768), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (260, 32), (20, 20, 20), -1)
        cv2.putText(t, f"sec {s:04d} (RGB 4096)", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2)
        tiles.append(t)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    imwrite(out_png, grid, ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["brainA", "brainB", "pancreas"])
    ap.add_argument("--packed", required=True, help="vreg/grid_pack.py pack 的产物 (.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--fmt", default="png", choices=["png", "jpg"])
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--gray-dir", default=None, help="原 sec_XXXX_{gray,tissue}.png 目录")
    ap.add_argument("--svs-dir", default=None, help="directory with the .svs files (dataset pancreas)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    a = ap.parse_args()

    cv2.setNumThreads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pg = PackedGrids(a.packed)
    idx = build_index(a.dataset, a)
    secs = [s for s in pg.secs if (a.start is None or s >= a.start) and (a.end is None or s <= a.end)]
    print(f"=== 导出 {a.dataset} RGB {a.size}px ({a.fmt}): {len(secs)} 片 → {out} (workers={a.workers}) ===", flush=True)
    t0 = time.time()
    rows = []
    n_skip = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(export_one, a.dataset, s, pg, a.size, idx, out, a.fmt, a.quality) for s in secs]
        for k, fu in enumerate(futs, 1):
            s, r = fu.result()
            if r:
                if r.get("status") == "skip":
                    n_skip += 1
                rows.append(r)
            if k % 20 == 0 or k == len(secs):
                print(f"  [{time.time()-t0:5.0f}s] {k}/{len(secs)} (skip={n_skip})", flush=True)
    rows.sort(key=lambda r: r["sec"])
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["sec", "status", "scale", "off_x", "off_y", "ref_w", "ref_h", "src_w", "src_h", "canvas"])
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, a.size if c == "canvas" else "") for c in w.fieldnames})
    ext = ".jpg" if a.fmt == "jpg" else ".png"
    make_rgb_qc(out, secs, ext, out / "qc_rgb_montage.png")
    print(f"完成 {len(rows)} 片 (skip={n_skip}), {time.time()-t0:.0f}s → {out}", flush=True)


if __name__ == "__main__":
    main()
