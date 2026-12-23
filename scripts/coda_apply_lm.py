# -*- coding: utf-8 -*-
"""把 CODA 的每片变换 (coda_work/<name>/sec_XXXX.npz) 作用到同帧的 landmark 圆盘图 (raw_2048_lm_<obs>/), 供 scripts/kartasalo_eval.py 评测.

用法: python -I scripts/coda_apply_lm.py --bench sota_bench/kartasalo_liver --lm raw_2048_lm_1 --work coda_work/coda_2048 --out coda_2048_lm_1 [--in-scale 1.0]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vreg import coda_reg as CR           # noqa: E402
from vreg.imio import imread, imwrite     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--lm", required=True, help="相对 --bench 的 landmark 原始图目录 (raw_2048_lm_<obs>)")
    ap.add_argument("--work", required=True, help="相对 --bench 的变换目录 (coda_work/coda_2048)")
    ap.add_argument("--out", required=True, help="相对 --bench 的输出目录")
    ap.add_argument("--in-scale", type=float, default=1.0)
    a = ap.parse_args()
    cv2.setNumThreads(4)
    bench = Path(a.bench)
    lm_dir, work, out = bench / a.lm, bench / a.work, bench / a.out
    out.mkdir(parents=True, exist_ok=True)
    k = 1.0 / a.in_scale
    n = 0
    for p in sorted(work.glob("sec_[0-9][0-9][0-9][0-9].npz")):
        s = p.stem
        img = imread(lm_dir / f"{s}.png", cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        T = CR.CodaTransform.from_npz(str(p))
        if k != 1.0:
            T = CR.scale_transform(T, k, img.shape[:2])
        fill = int(CR.mode_val(img))
        res = CR.apply_to_image(T, img, fill, cv2.INTER_NEAREST)     # 与组织图同样的两次 nearest 重采样
        imwrite(out / f"{s}.png", res, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
        n += 1
    print(f"coda_apply_lm: {n} 片 → {out}")


if __name__ == "__main__":
    main()
