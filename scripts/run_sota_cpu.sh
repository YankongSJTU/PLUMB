#!/bin/bash
# CPU SOTA 基线运行与统一评测 (itk-elastix E2E / itk-elastix BSpline GW / ANTsPy SyNCC GW)
# 用法: bash scripts/run_sota_cpu.sh <ds_name> <data_rel> <mode: elastix|ants|all>
set -euo pipefail
ROOT=${VREG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${VREG_PY:-python}
W=${W:-24}
NM=$1
REL=$2
MODE=${3:-all}
BENCH="$ROOT/sota_bench/$NM"
REF="$ROOT/$REL/export_hr_vsal_2048"
cd "$ROOT"

# 每子进程 2 线程 -> 并发数 = W / 2
WORKERS=$(( W / 2 ))
[ "$WORKERS" -lt 4 ] && WORKERS=4

if [ "$MODE" = "elastix" ] || [ "$MODE" = "all" ]; then
    echo "=== [$NM] itk-elastix E2E Chain ==="
    $PY -I scripts/run_sota_bench.py elastix_e2e --bench "$BENCH"
    $PY -I scripts/eval_sota_unified.py --name elastix_e2e --stack-dir "$BENCH/elastix_e2e_2048" \
        --ref-export "$REF" --out "$BENCH/eval_elastix_e2e.json" --sagittal "$BENCH/sag_elastix_e2e.png" --workers "$W"

    echo "=== [$NM] itk-elastix BSpline Groupwise (from pose_2048, 2 passes) ==="
    $PY -I scripts/run_sota_bench.py elastix_gw --bench "$BENCH" --passes 2 --workers "$WORKERS" --grid-sp 48
    $PY -I scripts/eval_sota_unified.py --name elastix_gw --stack-dir "$BENCH/elastix_gw_2048" \
        --ref-export "$REF" --out "$BENCH/eval_elastix_gw.json" --sagittal "$BENCH/sag_elastix_gw.png" --workers "$W"
fi

if [ "$MODE" = "ants" ] || [ "$MODE" = "all" ]; then
    FORCE_FLAG=""
    [ "${FORCE_ANTS:-0}" = "1" ] && FORCE_FLAG="--force"
    echo "=== [$NM] ANTsPy SyNCC Groupwise (from pose_2048, 2 passes) ==="
    $PY -I scripts/run_sota_bench.py ants_gw --bench "$BENCH" --passes 2 --workers "$WORKERS" --syn-iters "60,40,20" $FORCE_FLAG
    $PY -I scripts/eval_sota_unified.py --name ants_gw --stack-dir "$BENCH/ants_gw_2048" \
        --ref-export "$REF" --out "$BENCH/eval_ants_gw.json" --sagittal "$BENCH/sag_ants_gw.png" --workers "$W"
fi
echo "=== DONE CPU SOTA: $NM ($MODE) ==="
