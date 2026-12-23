# -*- coding: utf-8 -*-
"""已知真值实验 (known-answer benchmark) 的输入生成 (集群 CPU):

以本方法已配准的 2048 px 栈为 "参考栈", 给每片施加已知的随机相似变换 (旋转 U(-180°,180°), 尺度 U(0.94,1.06),
平移 ±60 px, 外加 0.78 的整体预缩放以保证任意旋转下组织不出画) + 平滑随机弹性场 (控制点 7×7, σ=12 px),
得到 "未配准" 的合成序列. 所有方法从同一份合成序列出发做端到端配准, 之后再与参考栈逐片比较, 得到有真值的
旋转 / 位置误差 (scripts/analysis/synth_eval.py).

输出:
  synth/<ds>/sec_XXXX_gray.png|_tissue.png|_hole.png   (3072 px, 供本方法管线使用)
  synth/<ds>/truth_2048/sec_XXXX.png                   (参考栈, 供评测)
  synth/<ds>/perturbed_2048/sec_XXXX.png               (合成输入, 供评测)
  synth/<ds>/truth.json                                (每片的真值位姿参数)
  sota_bench/synth_<ds>/{raw_2048,raw_2048_tif}/...    (供 VALIS / DeeperHistReg / itk-elastix 使用) + bench_meta.json
用法: python -I scripts/analysis/synth_make.py
"""
import sys
import json
from pathlib import Path

import numpy as np
import cv2
import tifffile

ROOT = Path("/export/home/kongyan/vesselreg")
sys.path.insert(0, str(ROOT))
from vreg.imio import imread, imwrite   # noqa: E402

NATIVE = 3072
CANVAS = 2048
PRESCALE = 0.78          # 参考栈整体预缩放 (关于画布中心), 给旋转留边
TRANS = 60.0             # 平移幅度 (px @2048)
E_SIGMA = 12.0           # 弹性场控制点位移标准差 (px @2048)
E_GRID = 7
SEED = 20261214

DATASETS = {"pancreas": "pancreas", "brainA": "brainA", "brainB": "brainB/sections_v5"}


def make_tissue(g):
    m = ((g < 228) & (g > 10)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == keep).astype(np.uint8)
    return m


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)
    c = CANVAS / 2.0 - 0.5
    for ds, rel in DATASETS.items():
        src = ROOT / rel / "export_hr_vsal_2048"
        secs = sorted(int(p.stem.split("_")[1]) for p in src.glob("sec_[0-9][0-9][0-9][0-9].png"))
        out = ROOT / "synth" / ds
        bench = ROOT / "sota_bench" / f"synth_{ds}"
        for d in (out, out / "truth_2048", out / "perturbed_2048", bench / "raw_2048", bench / "raw_2048_tif"):
            d.mkdir(parents=True, exist_ok=True)
        ref = secs[len(secs) // 2]
        truth = {}
        for i, s in enumerate(secs, 1):
            g0 = imread(src / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE)
            # 预缩放 (关于画布中心): A'(x) = A(c + (x - c) / PRESCALE)
            sc = np.array([[1.0 / PRESCALE, 0.0, c - c / PRESCALE], [0.0, 1.0 / PRESCALE, c - c / PRESCALE]], np.float32)
            a = cv2.warpAffine(g0, sc, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
            imwrite(out / "truth_2048" / f"sec_{i:04d}.png", a, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            # 已知随机相似变换: 先绕中心转 θ、缩 s, 再平移 t   → x_out = R(s θ)(x_in - c) + c + t
            th = float(rng.uniform(-180.0, 180.0))
            sc2 = float(rng.uniform(0.94, 1.06))
            t = rng.uniform(-TRANS, TRANS, 2).astype(np.float32)
            R = sc2 * np.array([[np.cos(np.deg2rad(th)), -np.sin(np.deg2rad(th))],
                                [np.sin(np.deg2rad(th)), np.cos(np.deg2rad(th))]], np.float32)
            # 逆映射: x_in = R^{-1} (x_out - c - t) + c
            Rinv = np.linalg.inv(R)
            u = (Rinv[0, 0] * (xx - c - t[0]) + Rinv[0, 1] * (yy - c - t[1]) + c).astype(np.float32)
            v = (Rinv[1, 0] * (xx - c - t[0]) + Rinv[1, 1] * (yy - c - t[1]) + c).astype(np.float32)
            # 平滑随机弹性场 (定义在输出画布上)
            ctrl = rng.normal(0.0, E_SIGMA, (E_GRID, E_GRID, 2)).astype(np.float32)
            e = cv2.resize(ctrl, (CANVAS, CANVAS), interpolation=cv2.INTER_CUBIC)
            o = cv2.remap(a, u + e[..., 0], v + e[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
            imwrite(out / "perturbed_2048" / f"sec_{i:04d}.png", o, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            # 3072 px 供本方法管线
            # 管线要求 gray / tissue / hole 同尺寸 (load_work 按同一比例缩放后叠放)
            o3 = cv2.resize(o, (NATIVE, NATIVE), interpolation=cv2.INTER_CUBIC)
            imwrite(out / f"sec_{i:04d}_gray.png", o3, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            t3 = cv2.resize(make_tissue(o), (NATIVE, NATIVE), interpolation=cv2.INTER_NEAREST)
            imwrite(out / f"sec_{i:04d}_tissue.png", (t3 * 255).astype(np.uint8), ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            imwrite(out / f"sec_{i:04d}_hole.png", np.zeros((NATIVE, NATIVE), np.uint8), ".png")
            # 供基线
            imwrite(bench / "raw_2048" / f"sec_{i:04d}.png", o, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
            tifffile.imwrite(str(bench / "raw_2048_tif" / f"sec_{i:04d}.tif"), np.stack([o] * 3, -1), photometric="rgb")
            truth[i] = {"src_sec": int(s), "rot_deg": round(th, 3), "scale": round(sc2, 4),
                        "tx": round(float(t[0]), 2), "ty": round(float(t[1]), 2),
                        "elastic_max": round(float(np.hypot(e[..., 0], e[..., 1]).max()), 2)}
            if i % 50 == 0 or i == len(secs):
                print(f"  [{ds}] {i}/{len(secs)}", flush=True)
        (out / "truth.json").write_text(json.dumps({"prescale": PRESCALE, "n": len(secs), "ref_idx": secs.index(ref) + 1,
                                                    "sections": truth}, indent=1))
        (bench / "bench_meta.json").write_text(json.dumps({"data": f"synth/{ds}", "secs": list(range(1, len(secs) + 1)),
                                                           "ref": secs.index(ref) + 1, "blank_frag": False}, indent=1))
        print(f"[{ds}] done: {len(secs)} sections, ref idx {secs.index(ref) + 1}", flush=True)


if __name__ == "__main__":
    main()
