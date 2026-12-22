#!/bin/bash
# GPU SOTA 基线运行与统一评测 (VALIS / DeeperHistReg E2E / DeeperHistReg Non-Rigid GW)
# 用法: bash scripts/run_sota_gpu.sh <ds_name> <data_rel> <mode: valis|dhr|all>
set -euo pipefail
ROOT=${VREG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${VREG_PY:-python}
W=${W:-16}
NM=$1
REL=$2
MODE=${3:-all}
BENCH="$ROOT/sota_bench/$NM"
REF="$ROOT/$REL/export_hr_vsal_2048"
cd "$ROOT"

if [ "$MODE" = "valis" ] || [ "$MODE" = "all" ]; then
    echo "=== [$NM] VALIS v1.2.0 (SuperPoint+SuperGlue + OpticalFlow) ==="
    $PY -I scripts/run_sota_bench.py valis --bench "$BENCH" --rigid-dim 512 --nr-dim 2048 ${VALIS_EXTRA:-}
    $PY -I scripts/eval_sota_unified.py --name valis --stack-dir "$BENCH/valis_2048" \
        --ref-export "$REF" --out "$BENCH/eval_valis.json" --sagittal "$BENCH/sag_valis.png" --workers "$W"
fi

if [ "$MODE" = "dhr" ] || [ "$MODE" = "all" ]; then
    FORCE_FLAG=""
    [ "${FORCE_DHR:-0}" = "1" ] && FORCE_FLAG="--force"
    echo "=== [$NM] DeeperHistReg E2E Chain (2024) ==="
    $PY -I scripts/run_sota_bench.py dhr_e2e --bench "$BENCH" --preset default_initial_nonrigid $FORCE_FLAG
    $PY -I scripts/eval_sota_unified.py --name dhr_e2e --stack-dir "$BENCH/dhr_e2e_2048" \
        --ref-export "$REF" --out "$BENCH/eval_dhr_e2e.json" --sagittal "$BENCH/sag_dhr_e2e.png" --workers "$W"

    echo "=== [$NM] DeeperHistReg Non-Rigid Groupwise (from pose_2048, 2 passes) ==="
    $PY -I scripts/run_sota_bench.py dhr_gw --bench "$BENCH" --passes 2 --preset default_nonrigid_high_resolution $FORCE_FLAG
    $PY -I scripts/eval_sota_unified.py --name dhr_gw --stack-dir "$BENCH/dhr_gw_2048" \
        --ref-export "$REF" --out "$BENCH/eval_dhr_gw.json" --sagittal "$BENCH/sag_dhr_gw.png" --workers "$W"
fi

if [ "$MODE" = "dhr_gw" ]; then
    FORCE_FLAG=""
    [ "${FORCE_DHR:-0}" = "1" ] && FORCE_FLAG="--force"
    echo "=== [$NM] DeeperHistReg Non-Rigid Groupwise ONLY (from pose_2048, 2 passes) ==="
    $PY -I scripts/run_sota_bench.py dhr_gw --bench "$BENCH" --passes 2 --preset default_nonrigid_high_resolution $FORCE_FLAG
    $PY -I scripts/eval_sota_unified.py --name dhr_gw --stack-dir "$BENCH/dhr_gw_2048" \
        --ref-export "$REF" --out "$BENCH/eval_dhr_gw.json" --sagittal "$BENCH/sag_dhr_gw.png" --workers "$W"
fi
echo "=== DONE GPU SOTA: $NM ($MODE) ==="
