#!/bin/bash
# 实验 B: 在 pancreas (92 片) 上快速验证:
#   B1a: 放宽弯曲正则 (reg_bend=0.04) + 32->16->12px SVF (2 passes from stack_hr_vsal)
#   B1b: 进一步细化至 8px SVF (reg_bend=0.015, 24->12->8px, 2 passes from stack_hr_vsal)
#   B2 : 锐度匹配对照 (验证多轮重采样模糊对 eval_sota_unified 指标的水分) + dhr_gw pass_1 评测
# 全部严格用同一 eval_sota_unified.py 同口径评测, 检查折叠率与锐度 lap_std!
set -euo pipefail
ROOT=${VREG_ROOT:-/export/home/kongyan/vesselreg}
PY=${VREG_PY:-$ROOT/venv/bin/python -I}
W=${W:-16}
cd "$ROOT"

echo "=== [B1a] pancreas reg_bend=0.04 + 32->16->12px SVF (2 passes) ==="
$PY run_refine_gpu.py --data pancreas --start 1 --end 92 \
    --init grids --init-grids pancreas/stack_hr_vsal/grids --passes 2 \
    --out-subdir stack_exp_b1a \
    --stages "1:32:60:25+45:0.7,1:16:80:15+31:0.5,1:12:80:11+23:0.35" \
    --reg-bend 0.04 --reg-grad 0.02 --reg-disp 0.001 --reg-jac 2.0 --reg-mask 0.0 \
    --vessel-weight 3.0 --io-workers "$W" --force-restart

$PY export_stack.py --data pancreas --grids pancreas/stack_exp_b1a/grids \
    --out sota_bench/pancreas/ours_exp_b1a_2048 --size 2048 --workers "$W"

$PY eval_sota_unified.py --name ours_b1a \
    --stack-dir sota_bench/pancreas/ours_exp_b1a_2048 \
    --ref-export pancreas/export_hr_vsal_2048 \
    --out sota_bench/pancreas/eval_ours_b1a.json \
    --sagittal sota_bench/pancreas/sag_ours_b1a.png --workers "$W"

echo "=== [B1b] pancreas reg_bend=0.015 + 24->12->8px SVF (2 passes) ==="
$PY run_refine_gpu.py --data pancreas --start 1 --end 92 \
    --init grids --init-grids pancreas/stack_hr_vsal/grids --passes 2 \
    --out-subdir stack_exp_b1b \
    --stages "1:24:60:19+39:0.6,1:12:80:11+23:0.4,1:8:80:9+19:0.25" \
    --reg-bend 0.015 --reg-grad 0.01 --reg-disp 0.0005 --reg-jac 2.0 --reg-mask 0.0 \
    --vessel-weight 3.0 --io-workers "$W" --force-restart

$PY export_stack.py --data pancreas --grids pancreas/stack_exp_b1b/grids \
    --out sota_bench/pancreas/ours_exp_b1b_2048 --size 2048 --workers "$W"

$PY eval_sota_unified.py --name ours_b1b \
    --stack-dir sota_bench/pancreas/ours_exp_b1b_2048 \
    --ref-export pancreas/export_hr_vsal_2048 \
    --out sota_bench/pancreas/eval_ours_b1b.json \
    --sagittal sota_bench/pancreas/sag_ours_b1b.png --workers "$W"

echo "=== [B2] 锐度匹配对照 (blur Ours 到 lap_std~11) + DHR GW pass_1 ==="
$PY - << 'PY'
import json, cv2, numpy as np
from pathlib import Path
import eval_sota_unified as EV

root = Path("/export/home/kongyan/vesselreg")
src_dir = root / "pancreas/export_hr_vsal_2048"
blur_dir = root / "sota_bench/pancreas/ours_blurmatch_2048"
blur_dir.mkdir(parents=True, exist_ok=True)
secs = sorted(int(p.stem.split("_")[1]) for p in src_dir.glob("sec_[0-9][0-9][0-9][0-9].png"))
ref = secs[len(secs)//2]

# 找到使 lap_std ≈ 10.8 (匹配 dhr_gw) 的高斯 sigma
test_im = cv2.imread(str(src_dir / f"sec_{ref:04d}.png"), cv2.IMREAD_GRAYSCALE)
m = (test_im < 225) & (test_im > 10)
best_sig = 0.85
for sig in [0.6, 0.75, 0.85, 0.95, 1.05, 1.2]:
    b = cv2.GaussianBlur(test_im, (0, 0), sig)
    ls = float(cv2.Laplacian(b.astype(np.float32), cv2.CV_32F)[m].std())
    print(f"  sigma={sig:.2f} -> lap_std={ls:.2f}", flush=True)
    if abs(ls - 10.8) < abs(float(cv2.Laplacian(cv2.GaussianBlur(test_im, (0,0), best_sig).astype(np.float32), cv2.CV_32F)[m].std()) - 10.8):
        best_sig = sig
print(f"Selected blur-match sigma={best_sig:.2f}", flush=True)

for s in secs:
    im = cv2.imread(str(src_dir / f"sec_{s:04d}.png"), cv2.IMREAD_GRAYSCALE)
    b = cv2.GaussianBlur(im, (0, 0), best_sig)
    cv2.imwrite(str(blur_dir / f"sec_{s:04d}.png"), b, [cv2.IMWRITE_PNG_COMPRESSION, 3])

res_blur = EV.eval_stack("ours_blurmatch", blur_dir, secs, ref, workers=16)
(root / "sota_bench/pancreas/eval_ours_blurmatch.json").write_text(json.dumps(res_blur, indent=2, default=float))

p1_dir = root / "sota_bench/pancreas/dhr_gw_2048/pass_1"
if p1_dir.exists():
    res_p1 = EV.eval_stack("dhr_gw_pass1", p1_dir, secs, ref, workers=16)
    (root / "sota_bench/pancreas/eval_dhr_gw_pass1.json").write_text(json.dumps(res_p1, indent=2, default=float))
    im1 = cv2.imread(str(p1_dir / f"sec_{ref:04d}.png"), cv2.IMREAD_GRAYSCALE)
    m1 = (im1 < 225) & (im1 > 10)
    print(f"  dhr_gw_pass1 lap_std={float(cv2.Laplacian(im1.astype(np.float32), cv2.CV_32F)[m1].std()):.2f}", flush=True)

for tag, d in [("ours_b1a", root / "sota_bench/pancreas/ours_exp_b1a_2048"),
               ("ours_b1b", root / "sota_bench/pancreas/ours_exp_b1b_2048")]:
    im = cv2.imread(str(d / f"sec_{ref:04d}.png"), cv2.IMREAD_GRAYSCALE)
    mm = (im < 225) & (im > 10)
    ls = float(cv2.Laplacian(im.astype(np.float32), cv2.CV_32F)[mm].std())
    st = json.load(open(root / f"pancreas/stack_exp_{tag.split('_')[1]}/stats.json"))
    h = st["history"][-1]
    print(f"  {tag}: lap_std={ls:.2f} | cum_u_med={h.get('cum_u_med',-1):.2f} p99={h.get('cum_u_p99_med',-1):.1f} | inc_jac_min={h.get('inc_jac_min_worst',-1):.4f} cum_fold={h.get('cum_fold_max',-1):.6f}", flush=True)
PY
echo "=== DONE EXP B ==="
