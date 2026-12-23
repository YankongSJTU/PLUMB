#!/bin/bash
# 续跑 pancreas B1b (8px SVF, reg_bend=0.015) Pass 2 剩余切片 + 2048 导出 + 统一评测
set -euo pipefail
ROOT=${VREG_ROOT:-/export/home/kongyan/vesselreg}
PY=${VREG_PY:-$ROOT/venv/bin/python -I}
W=${W:-16}
cd "$ROOT"

echo "=== [B1b resume] pancreas reg_bend=0.015 + 24->12->8px SVF ==="
$PY run_refine_gpu.py --data pancreas --start 1 --end 92 \
    --init grids --init-grids pancreas/stack_hr_vsal/grids --passes 2 \
    --out-subdir stack_exp_b1b \
    --stages "1:24:60:19+39:0.6,1:12:80:11+23:0.4,1:8:80:9+19:0.25" \
    --reg-bend 0.015 --reg-grad 0.01 --reg-disp 0.0005 --reg-jac 2.0 --reg-mask 0.0 \
    --vessel-weight 3.0 --io-workers "$W"

$PY export_stack.py --data pancreas --grids pancreas/stack_exp_b1b/grids \
    --out sota_bench/pancreas/ours_exp_b1b_2048 --size 2048 --workers "$W"

$PY eval_sota_unified.py --name ours_b1b \
    --stack-dir sota_bench/pancreas/ours_exp_b1b_2048 \
    --ref-export pancreas/export_hr_vsal_2048 \
    --out sota_bench/pancreas/eval_ours_b1b.json \
    --sagittal sota_bench/pancreas/sag_ours_b1b.png --workers "$W"

echo "=== DONE B1b RESUME ==="
