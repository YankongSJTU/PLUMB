#!/bin/bash
# Native-resolution (up to 3072 px) groupwise GPU refinement: two rounds of B-spline stationary-velocity-field
# increments (scaling-and-squaring, fold-free acceptance), followed by a 2048-px export of the aligned stack.
# Requires scripts/run_fresh.sh (stack_gw/grids) to have been run.
# Usage:
#   bash scripts/run_hires_gpu.sh <section directory> <first section> <last section> [extra scripts/export_stack.py args]
#   sbatch --partition=gpu --gres=gpu:2 --cpus-per-task=16 --time=2:00:00 slurm/vreg_job.sh bash scripts/run_hires_gpu.sh data/stack 1 92
set -euo pipefail
ROOT=${VREG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${VREG_PY:-python}
W=${W:-16}
D=$1
S=$2
E=$3
shift 3
EXTRA_EXPORT="$*"

cd "$ROOT"
echo "=== [1/2] GPU 3072 细尺度精化: $D ($S..$E) ==="
$PY scripts/run_refine_gpu.py --data "$D" --start "$S" --end "$E" \
    --init grids --passes 2 --out-subdir stack_hr --io-workers "$W"

echo "=== [2/2] 导出 2048 高清对齐栈: $D/export_hr_2048 ==="
$PY scripts/export_stack.py --data "$D" --grids "$D/stack_hr/grids" \
    --out "$D/export_hr_2048" --size 2048 --workers "$W" $EXTRA_EXPORT

echo "=== 完成: $D/stack_hr + $D/export_hr_2048 ==="
