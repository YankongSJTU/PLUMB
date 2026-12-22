#!/bin/bash
#SBATCH --job-name=vreg
#SBATCH --partition=cpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=48
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
# Generic Slurm wrapper: runs the given command inside the repository root with the pipeline's environment variables set.
# Usage (from the repository root):
#   sbatch --job-name=stackA slurm/vreg_job.sh bash scripts/run_fresh.sh data/stackA 392
# Defaults to the cpu partition (the registration pipeline is CPU-only); for the GPU stage override on the command line,
# e.g. --partition=gpu --gres=gpu:2 --cpus-per-task=16. Override the interpreter with VREG_PY if needed.
ROOT=${VREG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT" || exit 1
export VREG_ROOT="$ROOT"
export VREG_PY=${VREG_PY:-python}
export VREG_PYC=${VREG_PYC:-python}
export W=${W:-${SLURM_CPUS_PER_TASK:-48}}
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1
echo "[vreg_job] job ${SLURM_JOB_ID:-$$} on $(hostname): cpus=$SLURM_CPUS_PER_TASK W=$W start $(date)"
"$@"
rc=$?
echo "[vreg_job] job ${SLURM_JOB_ID:-$$} exit=$rc end $(date)"
exit $rc
