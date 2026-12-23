#!/bin/bash
# 已知真值 (合成扰动栈) 上的 CODA 基线: 两个尺度配准 + synth_eval (自动只补新方法). 纯 CPU.
# 用法: sbatch --job-name=coda_sy_panc --cpus-per-task=16 --time=12:00:00 slurm/vreg_job.sh bash scripts/experiments/run_coda_synth.sh pancreas
set -u
DS=${1:?pancreas|brainA}
T=${2:-${SLURM_CPUS_PER_TASK:-16}}
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
PY=${VREG_PY:-"venv/bin/python -I"}
B=sota_bench/synth_$DS
echo "[coda_synth] $DS threads=$T start $(date)"
$PY run_sota_bench.py coda --bench $B --threads $T --out-name coda_2048 2>&1 | tail -2
$PY run_sota_bench.py coda --bench $B --threads $T --in-scale 0.5 --out-name coda_half_2048 2>&1 | tail -2
echo "[coda_synth] synth_eval $(date)"
$PY -I scripts/analysis/synth_eval.py --workers $T 2>&1 | tail -5
echo "[coda_synth] done $(date)"
