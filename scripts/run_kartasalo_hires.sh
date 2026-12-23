#!/bin/bash
# Kartasalo 公开基准上跑完整 PLUMB (含 3072 SVF 精化): 在 scripts/run_kartasalo.sh 之后.
#   scripts/run_hires_gpu.sh (stack_hr) → scripts/run_hires_vsal.sh (stack_hr_vsal + export_hr_vsal_2048) → landmark 图同网格导出 → 图像指标 + ATRE
# 用法: sbatch --job-name=kata_liver_hr --partition=gpu --gres=gpu:2 --cpus-per-task=16 --time=3:00:00 slurm/vreg_job.sh bash scripts/run_kartasalo_hires.sh liver 47 "1 2"
set -u
SET=${1:?liver|prostate}
N=${2:?片数}
OBS=${3:-$([ "$SET" = prostate ] && echo "1 1b 2 2b" || echo "1 2")}
OBS_REAL=$(for o in $OBS; do echo ${o%b}; done | sort -u)
W=${SLURM_CPUS_PER_TASK:-16}
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
PY=${VREG_PY:-"venv/bin/python -I"}
D=kartasalo/$SET
B=sota_bench/kartasalo_$SET
LMCMD=$([ "$SET" = liver ] && echo atre_gray || echo tre_gray)
PX=$($PY - "$D/landmarks_scaled_obs1.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); s0 = m["sections"][0]
print(f"{m['mpp'] / s0['scale'] * max(s0['shape']) / 2048:.4f}")
EOF
)
echo "[kata_hr] $SET N=$N start $(date)"
[ -d $D/stack_hr/grids ] || W=$W bash scripts/run_hires_gpu.sh $D 1 $N 2>&1 | grep -vE "^\s+\[" | tail -4
[ -d $D/stack_hr_vsal/grids ] || W=$W bash scripts/run_hires_vsal.sh $D 1 $N vessel_eval/kartasalo_${SET}_vsal 2>&1 | grep -vE "^\s+\[" | tail -6
echo "[kata_hr] landmark 图同网格导出 (PLUMB full) $(date)"
for obs in $OBS; do
  $PY -I scripts/export_stack.py --data $D/lm_$obs --grids $D/stack_hr_vsal/grids --out $D/export_hr_vsal_2048_lm$obs --size 2048 --workers $W --safe-border 2>&1 | tail -1
done
echo "[kata_hr] 图像指标 + ATRE (PLUMB full) $(date)"
$PY -I scripts/eval_sota_unified.py --name ours_full --stack-dir $D/export_hr_vsal_2048 --ref-export $D/export_2048 --out $B/eval_ours_full.json --workers $W --sagittal $D/export_hr_vsal_2048/sagittal_ours_full.png
lm_eval() {  # $1 = json 名, $2 = 集合 a 目录, $3 = 集合 b 目录 (前列腺; 肝留空)
  if [ "$SET" = prostate ]; then
    $PY -I scripts/kartasalo_eval.py tre_gray --landmarks $2 --landmarks-b $3 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -3
  else
    $PY -I scripts/kartasalo_eval.py atre_gray --landmarks $2 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -2
  fi
}
for obs in $OBS_REAL; do
  echo "--- observer $obs [PLUMB full]"; lm_eval ours_full $D/export_hr_vsal_2048_lm$obs $D/export_hr_vsal_2048_lm${obs}b
done
$PY -I scripts/summarize_sota_one.py $B raw coda coda_half ours ours_full
echo "[kata_hr] done $(date)"
