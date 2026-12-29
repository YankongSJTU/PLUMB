#!/bin/bash
# Fine-grid native-resolution GPU block on top of stack_hr (control spacing 48 -> 24 -> 16 px, two rounds, plain
# local NCC): PLUMB's final stage. Runs a 2048-px export and the stage-wise 3D vessel-continuity evaluation.
# Usage:
#   bash scripts/run_hires_fine.sh <section directory> <first section> <last section> <vessel-eval output dir> [extra scripts/export_stack.py args]
#   sbatch --partition=gpu --gres=gpu:2 --cpus-per-task=16 --time=3:00:00 slurm/vreg_job.sh bash scripts/run_hires_fine.sh data/stack 1 92 vessel_eval/stack
set -euo pipefail
ROOT=${VREG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${VREG_PY:-python}
W=${W:-24}
D=$1
S=$2
E=$3
EVOUT=$4
shift 4
EXTRA_EXPORT="$*"

cd "$ROOT"
echo "=== [1/3] 模板管腔4x加权 + 16px 超细精化 (vw3_16, 2 轮): $D ($S..$E) ==="
$PY scripts/run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
    --init grids --init-grids "$D/stack_hr/grids" --passes 2 \
    --out-subdir stack_hr_fine \
    --stages "1:48:45:35:0.6,1:24:50:19+39:0.45,1:16:50:15+31:0.35" \
    --reg-bend 0.30 --reg-grad 0.05 --reg-disp 0.002 --reg-jac 2.0 --reg-mask 0.0 \
    --vessel-weight 0.0 --io-workers "$W"

echo "=== [2/3] 导出 2048 高清对齐栈: $D/export_hr_fine_2048 ==="
$PY scripts/export_stack.py --data "$D" --grids "$D/stack_hr_fine/grids" \
    --out "$D/export_hr_fine_2048" --size 2048 --workers "$W" $EXTRA_EXPORT

echo "=== [3/3] 5 阶段 3D 血管连续性全量评测: $EVOUT ==="
VREG_FINAL_DIR=export_hr_fine_2048 VREG_FINAL_NAME=hr_fine $PY scripts/run_vessel_eval.py --data "$D" --out "$EVOUT" --workers "$W" $EXTRA_EXPORT

echo "=== 全部完成: $D/stack_hr_fine + $D/export_hr_fine_2048 + $EVOUT ==="
