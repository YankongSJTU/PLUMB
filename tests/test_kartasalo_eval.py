# -*- coding: utf-8 -*-
"""kartasalo_eval.py 的合成数据自检: 生成 6 片 200x300 的 landmark 圆盘图 (贯穿型 + 成对型), 已知位移 → 检查 TRE/ATRE 数值."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "paper" / "kartasalo_eval.py"
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]


def disk(img, y, x, color, r=4):
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    m = (yy - y) ** 2 + (xx - x) ** 2 <= r * r
    img[m] = color


def make(kind, root, drift_px_per_section):
    root.mkdir(parents=True, exist_ok=True)
    base = [(30, 40), (30, 250), (160, 40), (160, 250)]
    rng = np.random.default_rng(0)
    for i in range(1, 7):
        img = np.zeros((200, 300, 3), np.uint8)
        off = np.array([0.0, drift_px_per_section * i])
        noise = rng.normal(0, 0.5, (4, 2))
        for k, c in enumerate(COLORS):
            y, x = np.array(base[k]) + off + noise[k]
            disk(img, y, x, c)
        Image.fromarray(img).save(root / (f"{i:03d}.tif" if kind == "through" else f"{i:03d}_{i + 1:03d}.tif"))
        if kind == "pair":
            # 对应片 (i+1) 的同名点: 位移 1.0 px
            img2 = np.zeros_like(img)
            for k, c in enumerate(COLORS):
                y, x = np.array(base[k]) + off + noise[k] + np.array([1.0, 0.0])
                disk(img2, y, x, c)
            Image.fromarray(img2).save(root / f"{i + 1:03d}_{i:03d}.tif")


def run(args):
    r = subprocess.run([sys.executable, "-I", str(SCRIPT)] + args, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr); sys.exit(1)


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    make("through", td / "through", 2.0)      # 每片沿 x 漂 2 px, 加 0.5 px 噪声 → 直线拟合残差 ≈ 0.5
    make("pair", td / "pair", 2.0)            # 相邻片同名点差 1 px → TRE ≈ 1.0
    run(["scan", str(td)])
    run(["tre", "--landmarks", str(td / "pair"), "--n", "6", "--out", str(td / "tre.json")])
    run(["atre", "--landmarks", str(td / "through"), "--n", "6", "--out", str(td / "atre.json")])
    tre = json.loads((td / "tre.json").read_text()); atre = json.loads((td / "atre.json").read_text())
    assert 0.85 < tre["TRE_px"]["mean"] < 1.15, tre["TRE_px"]
    assert abs(tre["ATRE_last_section_px"] - 5.0) < 0.6, tre["ATRE_last_section_px"]   # 每对一致的 1 px 偏差沿栈累加 → 5 px
    assert atre["ATRE_px"]["mean"] < 0.8, atre["ATRE_px"]                      # 2 px/片的线性漂移被直线吸收
    assert abs(atre["lines"]["red"]["slope_xz"] - 2.0) < 0.3, atre["lines"]["red"]   # 6 个点 + 0.5 px 噪声, 拟合误差约 0.1–0.2
    print("ALL ASSERTS PASSED")
