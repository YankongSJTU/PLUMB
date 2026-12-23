#!/bin/bash
# 严密 80/20 留出血管消融对照 (pancreas 92 片, 同一起点 stack_hr/grids):
#   1) v000: reg_vessel=0.00 (纯 LNCC 多跑 1 轮对照, 消除"多迭代 1 轮"混淆)
#   2) v030: reg_vessel=0.03 (显式 3D 血管平滑约束)
#   3) v080: reg_vessel=0.08 (更强血管平滑约束)
set -euo pipefail
ROOT=${VREG_ROOT:-/export/home/kongyan/vesselreg}
PY=${VREG_PY:-$ROOT/venv/bin/python -I}
W=${W:-16}
cd "$ROOT"

for cfg in "0.00:stack_hr_v000" "0.03:stack_hr_v030" "0.08:stack_hr_v080"; do
    lam=${cfg%%:*}
    sub=${cfg#*:}
    echo "============================================================"
    echo ">>> ABLATION pancreas reg_vessel=$lam -> $sub <<<"
    echo "============================================================"
    $PY run_vessel_refine.py --data pancreas --start 1 --end 92 \
        --init-grids pancreas/stack_hr/grids --out-subdir "$sub" \
        --reg-vessel "$lam" --holdout-frac 0.2 --passes 1 --io-workers "$W"
done
