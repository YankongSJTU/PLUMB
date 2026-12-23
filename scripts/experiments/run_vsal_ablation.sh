#!/bin/bash
# 3072 细尺度上限与模板管腔显著性加权 LNCC 消融 (从 stack_hr 2轮起点再跑 2 轮 → 总 4 轮):
#   1) pure_24: 纯均权 LNCC (stride 48->24), 收敛基线
#   2) vw3_24:  模板管腔显著性加权 LNCC (vessel_weight=3.0, 同 stride 48->24)
#   3) vw3_16:  模板管腔显著性加权 LNCC + 16px 超细控制点 (stride 48->24->16)
# 用法: bash scripts/experiments/run_vsal_ablation.sh <data> <start> <end>
set -euo pipefail
ROOT=${VREG_ROOT:-/export/home/kongyan/vesselreg}
PY=${VREG_PY:-$ROOT/venv/bin/python -I}
W=${W:-16}
D=$1
S=$2
E=$3
cd "$ROOT"

echo "============================================================"
echo ">>> [1/3] $D ($S..$E) pure_24 (vessel_weight=0.0, 48->24) <<<"
echo "============================================================"
$PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
    --init grids --init-grids "$D/stack_hr/grids" --passes 2 \
    --out-subdir stack_abl_pure24 \
    --stages "1:48:50:35:0.6,1:24:60:19+39:0.45" \
    --reg-bend 0.25 --vessel-weight 0.0 --eval-vessels --io-workers "$W" --force-restart

echo "============================================================"
echo ">>> [2/3] $D ($S..$E) vw3_24 (vessel_weight=3.0, 48->24) <<<"
echo "============================================================"
$PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
    --init grids --init-grids "$D/stack_hr/grids" --passes 2 \
    --out-subdir stack_abl_vw3_24 \
    --stages "1:48:50:35:0.6,1:24:60:19+39:0.45" \
    --reg-bend 0.25 --vessel-weight 3.0 --eval-vessels --io-workers "$W" --force-restart

echo "============================================================"
echo ">>> [3/3] $D ($S..$E) vw3_16 (vessel_weight=3.0, 48->24->16) <<<"
echo "============================================================"
$PY run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
    --init grids --init-grids "$D/stack_hr/grids" --passes 2 \
    --out-subdir stack_abl_vw3_16 \
    --stages "1:48:45:35:0.6,1:24:50:19+39:0.45,1:16:50:15+31:0.35" \
    --reg-bend 0.30 --vessel-weight 3.0 --eval-vessels --io-workers "$W" --force-restart
