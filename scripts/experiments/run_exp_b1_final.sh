#!/bin/bash
# 实验 B1a 推广: 放宽弯曲正则 (0.30→0.04) + 32->16->12px SVF 细尺度精化 (从 stack_hr_vsal 续跑 2 轮)
# + 2048 导出 + 统一 eval_sota_unified 评测 + 同锐度对照 (B2)
# 用法:
#   bash scripts/experiments/run_exp_b1_final.sh brainA brainA 1 392
#   bash scripts/experiments/run_exp_b1_final.sh brainB brainB/sections_v5 1 370 --blank-frag
set -euo pipefail
ROOT=${VREG_ROOT:-/export/home/kongyan/vesselreg}
PY=${VREG_PY:-$ROOT/venv/bin/python -I}
W=${W:-24}
DS=$1
D=$2
S=$3
E=$4
shift 4
EXTRA_EXPORT="$*"
B="sota_bench/$DS"
cd "$ROOT"

echo "=== [1/4] B1a: $DS ($D $S..$E) reg_bend=0.04 + 32->16->12px SVF, 2 passes from stack_hr_vsal ==="
$PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
    --init grids --init-grids "$D/stack_hr_vsal/grids" --passes 2 \
    --out-subdir stack_b1a \
    --stages "1:32:60:25+45:0.7,1:16:80:15+31:0.5,1:12:80:11+23:0.35" \
    --reg-bend 0.04 --reg-grad 0.02 --reg-disp 0.001 --reg-jac 2.0 --reg-mask 0.0 \
    --vessel-weight 3.0 --io-workers "$W" --force-restart

echo "=== [2/4] 导出 2048: $B/ours_b1a_2048 ==="
$PY export_stack.py --data "$D" --grids "$D/stack_b1a/grids" \
    --out "$B/ours_b1a_2048" --size 2048 --workers "$W" $EXTRA_EXPORT

echo "=== [3/4] 统一同口径评测 ==="
$PY eval_sota_unified.py --name ours_b1a \
    --stack-dir "$B/ours_b1a_2048" \
    --ref-export "$D/export_hr_vsal_2048" \
    --out "$B/eval_ours_b1a.json" \
    --sagittal "$B/sag_ours_b1a.png" --workers "$W"

echo "=== [4/4] 同锐度对照 (B2): 匹配 $DS dhr_gw 的 lap_std ==="
$PY - << PY
import json, cv2, numpy as np, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "$ROOT")
import eval_sota_unified as EV

root = Path("$ROOT")
ds = "$DS"
target_lap = {"pancreas": 10.80, "brainA": 8.68, "brainB": 18.33}[ds]
src_dir = root / "sota_bench" / ds / "ours_b1a_2048"
secs = sorted(int(p.stem.split("_")[1]) for p in src_dir.glob("sec_[0-9][0-9][0-9][0-9].png"))
ref = secs[len(secs)//2]
im0 = cv2.imread(str(src_dir / f"sec_{ref:04d}.png"), cv2.IMREAD_GRAYSCALE)
m = (im0 < 225) & (im0 > 10)
raw_ls = float(cv2.Laplacian(im0.astype(np.float32), cv2.CV_32F)[m].std())
best_sig, best_d, best_ls = 0.6, 1e9, raw_ls
for sig in np.linspace(0.40, 1.10, 15):
    b = cv2.GaussianBlur(im0, (0, 0), float(sig))
    ls = float(cv2.Laplacian(b.astype(np.float32), cv2.CV_32F)[m].std())
    if abs(ls - target_lap) < best_d:
        best_d, best_sig, best_ls = abs(ls - target_lap), float(sig), ls
print(f"[B2 blurmatch {ds}] raw_lap={raw_ls:.2f} -> target={target_lap:.2f}, sigma={best_sig:.2f} (lap={best_ls:.2f})", flush=True)
blur_dir = root / "sota_bench" / ds / "ours_b1a_blurmatch_2048"
blur_dir.mkdir(parents=True, exist_ok=True)
def _one(s):
    im = cv2.imread(str(src_dir / f"sec_{s:04d}.png"), cv2.IMREAD_GRAYSCALE)
    b = cv2.GaussianBlur(im, (0, 0), best_sig)
    cv2.imwrite(str(blur_dir / f"sec_{s:04d}.png"), b, [cv2.IMWRITE_PNG_COMPRESSION, 3])
with ThreadPoolExecutor(max_workers=16) as ex:
    list(ex.map(_one, secs))
res = EV.eval_stack("ours_b1a_blurmatch", blur_dir, secs, ref, workers=24)
res["blur_sigma"] = round(best_sig, 3)
res["lap_std_raw"] = round(raw_ls, 2)
res["lap_std_matched"] = round(best_ls, 2)
(root / "sota_bench" / ds / "eval_ours_b1a_blurmatch.json").write_text(json.dumps(res, indent=2, default=float))
PY

echo "=== DONE B1a FINAL: $DS ==="
