#!/bin/bash
# Table 3 细尺度弹性补齐消融:
#   mode=pure16: 补齐 2×2 因子表 ({pure, vw3} × {24, 16}) 缺失的 pure_16
#   mode=svf:    从纯仿射 pose 起点直接跑 3072 大形变弹性, 对比 nosvf_nojac vs nosvf_jac vs svf_full
# 用法:
#   bash scripts/experiments/run_paper_t3_elastic.sh pure16 <data> <start> <end>
#   bash scripts/experiments/run_paper_t3_elastic.sh svf    <data> <start> <end> <pairs_subdir>
set -euo pipefail
ROOT=${VREG_ROOT:-/export/home/kongyan/vesselreg}
PY=${VREG_PY:-$ROOT/venv/bin/python -I}
W=${W:-16}
MODE=$1
D=$2
S=$3
E=$4
cd "$ROOT"

if [ "$MODE" = "pure16" ]; then
    echo "============================================================"
    echo ">>> [Table 3a] $D ($S..$E) pure_16 (vessel_weight=0.0, 48->24->16) <<<"
    echo "============================================================"
    $PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
        --init grids --init-grids "$D/stack_hr/grids" --passes 2 \
        --out-subdir stack_abl_pure16 \
        --stages "1:48:45:35:0.6,1:24:50:19+39:0.45,1:16:50:15+31:0.35" \
        --reg-bend 0.30 --vessel-weight 0.0 --eval-vessels --io-workers "$W" --force-restart
elif [ "$MODE" = "svf" ]; then
    PSUB=${5:-pairs_g}
    STAGES="2:64:60:25:1.0,1:48:60:35:0.8,1:24:60:19+39:0.5"
    echo "============================================================"
    echo ">>> [Table 3b 1/3] $D ($S..$E) from pose: nosvf_nojac (svf=0, jac=0) <<<"
    echo "============================================================"
    $PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
        --init affine --pairs-subdir "$PSUB" --passes 2 \
        --out-subdir stack_abl_nosvf_nojac \
        --stages "$STAGES" --reg-bend 0.05 --reg-grad 0.01 --reg-jac 0.0 --svf-steps 0 \
        --max-fold-accept 1.0 --eval-vessels --io-workers "$W" --force-restart

    echo "============================================================"
    echo ">>> [Table 3b 2/3] $D ($S..$E) from pose: nosvf_reg (svf=0, bend=0.25, jac=2.0) <<<"
    echo "============================================================"
    $PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
        --init affine --pairs-subdir "$PSUB" --passes 2 \
        --out-subdir stack_abl_nosvf_reg \
        --stages "$STAGES" --reg-bend 0.25 --reg-grad 0.05 --reg-jac 2.0 --svf-steps 0 \
        --max-fold-accept 1.0 --eval-vessels --io-workers "$W" --force-restart

    echo "============================================================"
    echo ">>> [Table 3b 3/3] $D ($S..$E) from pose: svf_full (svf=6, bend=0.25, jac=2.0, Ours) <<<"
    echo "============================================================"
    $PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
        --init affine --pairs-subdir "$PSUB" --passes 2 \
        --out-subdir stack_abl_svf_full \
        --stages "$STAGES" --reg-bend 0.25 --reg-grad 0.05 --reg-jac 2.0 --svf-steps 6 \
        --eval-vessels --io-workers "$W" --force-restart
else
    echo "未知模式: $MODE" >&2
    exit 1
fi
