# -*- coding: utf-8 -*-
"""汇总三数据集全部 SOTA 对比 (Table 1A 端到端全栈 + Table 1B 同位姿单挑弹性引擎) 为 Markdown 与 JSON."""
import sys
import json
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/export/home/kongyan/vesselreg/sota_bench")
ORDER = [
    ("raw",         "Raw (Unregistered)"),
    ("elastix_e2e", "itk-elastix (E2E Chain)"),
    ("dhr_e2e",     "DeeperHistReg 2024 (E2E Chain)"),
    ("valis",       "VALIS NatCommun'23 (E2E)"),
    ("pose",        "Ours PoseGraph Only (Affine)"),
    ("stack_gw",    "Pose + SimpleITK MI (1536)"),
    ("elastix_gw",  "Pose + itk-elastix BSpline"),
    ("ants_gw",     "Pose + ANTs SyNCC (Diff.)"),
    ("dhr_gw",      "Pose + DeeperHistReg NonRigid"),
    ("stack_hr",    "Ours 3072 SVF-LNCC (2-pass)"),
    ("ours",        "Ours Full hr_vsal (4-pass)"),
]

all_out = {}
for ds in ("pancreas", "brainA", "brainB"):
    ddir = ROOT / ds
    if not ddir.exists():
        continue
    print(f"\n================ {ds} (Unified 2048 Benchmark) ================")
    print(f"{'Method':32s} | {'adj_b1':>6s} | {'k2_b1':>6s} | {'k5_b2':>6s} | {'1536b4':>6s} | {'vDice adj/k2':>13s} | {'tr10/maxL':>9s} | {'jit/sres':>11s} | {'time':>7s}")
    print("-" * 120)
    ds_rows = {}
    for key, label in ORDER:
        ef = ddir / f"eval_{key}.json"
        if not ef.exists():
            continue
        r = json.loads(ef.read_text())
        v = r["vessel"]
        mf = ddir / f"{key}_2048" / "run_meta.json"
        t_str = ""
        if mf.exists():
            sec = json.loads(mf.read_text()).get("total_sec", 0)
            t_str = f"{sec/60:.1f}m" if sec >= 120 else f"{sec:.0f}s"
        ds_rows[key] = r
        print(f"{label:32s} | {r['adj_b10_2048']:6.4f} | {r['skip2_b10_2048']:6.4f} | "
              f"{r['skip5_b20_2048']:6.4f} | {r['ncc1536_b4']:6.4f} | "
              f"{v['lumen_dice_adj_med']:.4f}/{v['lumen_dice_skip2_med']:.4f} | "
              f"{v['n_tracks_ge10']:4d}/{v['track_len_max']:4d} | "
              f"{v['sigma_lat_med_ge10']:5.2f}/{v['smooth_res_med_ge10']:5.2f} | {t_str:>7s}")
    all_out[ds] = ds_rows

out_json = ROOT / "sota_summary_all.json"
out_json.write_text(json.dumps(all_out, indent=2, default=float))
print(f"\nSaved summary → {out_json}")
