#!/bin/bash
# 只重做 Kartasalo 的 landmark 链 (切片与配准结果不变): prep 圆盘图 (坐标 x/y 修正后) → bench 的 raw_2048_lm_<obs> →
# PLUMB lm 导出 (1536 groupwise + 3072 full) → CODA lm (1.0/0.5) → VALIS lm (有 post_nonrigid.pickle 时 --lm-only) → 评测 + 汇总.
# 用法: sbatch --job-name=kata_liver_lm --cpus-per-task=16 --time=1:00:00 slurm/vreg_job.sh bash scripts/run_kartasalo_lm.sh liver 47 "1 2"
set -u
SET=${1:?liver|prostate}
N=${2:?片数}
OBS=${3:-$([ "$SET" = prostate ] && echo "1 1b 2 2b" || echo "1 2")}
OBS_REAL=$(for o in $OBS; do echo ${o%b}; done | sort -u)
W=${SLURM_CPUS_PER_TASK:-16}
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
PY=${VREG_PY:-"venv/bin/python -I"}
PYS=env_sota/bin/python
SRC=${SRC:-public_data/kartasalo2018/extracted_run2/Data_to_IDA}
D=${D:-kartasalo/$SET}
B=${B:-sota_bench/kartasalo_$SET}
LMCMD=$([ "$SET" = liver ] && echo atre_gray || echo tre_gray)
LMD=$(for o in $OBS; do printf "lm_%s," $o; done | sed 's/,$//')
echo "[kata_lm] $SET N=$N W=$W SRC=$SRC start $(date)"
echo "[kata_lm] 1. prep 圆盘图 (两名标注者) $(date)"
for obs in $OBS_REAL; do
  $PY -I scripts/kartasalo_prep.py --src $SRC --set $SET --out $D --observer $obs --workers $W 2>&1 | tail -2
done
PX=$($PY -I - "$D/landmarks_scaled_obs1.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); s0 = m["sections"][0]
print(f"{m['mpp'] / s0['scale'] * max(s0['shape']) / 2048:.4f}")
EOF
)
echo "[kata_lm] 2. bench 的 landmark 原始图 raw_2048_lm_<obs> (像素尺寸 $PX µm/px) $(date)"
$PY -I scripts/run_sota_bench.py prep --data $D --out $B --lm-dirs $LMD --workers $W 2>&1 | tail -1
echo "[kata_lm] 3. PLUMB / CODA 的 landmark 图同变换导出 $(date)"
for obs in $OBS; do
  rm -rf $D/export_2048_lm$obs $D/export_hr_vsal_2048_lm$obs $B/coda_2048_lm$obs $B/coda_half_2048_lm$obs
  [ -d $D/stack_gw/grids ] && $PY -I scripts/export_stack.py --data $D/lm_$obs --grids $D/stack_gw/grids --out $D/export_2048_lm$obs --size 2048 --workers $W --safe-border 2>&1 | tail -1
  [ -d $D/stack_hr_vsal/grids ] && $PY -I scripts/export_stack.py --data $D/lm_$obs --grids $D/stack_hr_vsal/grids --out $D/export_hr_vsal_2048_lm$obs --size 2048 --workers $W --safe-border 2>&1 | tail -1
  [ -d $B/coda_work/coda_2048 ] && $PY -I scripts/coda_apply_lm.py --bench $B --lm raw_2048_lm_$obs --work coda_work/coda_2048 --out coda_2048_lm$obs --in-scale 1.0
  [ -d $B/coda_work/coda_half_2048 ] && $PY -I scripts/coda_apply_lm.py --bench $B --lm raw_2048_lm_$obs --work coda_work/coda_half_2048 --out coda_half_2048_lm$obs --in-scale 0.5
done
echo "[kata_lm] 4. VALIS landmark 图 (需要 valis_work/post_nonrigid.pickle) $(date)"
if [ -f $B/valis_work/post_nonrigid.pickle ]; then
  rm -rf $B/valis_2048_lm_*
  $PYS -I scripts/run_sota_bench.py valis --bench $B --lm-dirs $LMD --lm-only 2>&1 | grep -vE "^\s*$" | tail -4
else
  echo "[kata_lm] 没有 $B/valis_work/post_nonrigid.pickle, 跳过 VALIS landmark"
fi
echo "[kata_lm] 5. landmark 评测 ($LMCMD) $(date)"
lm_eval() {  # $1 = json 名, $2 = 集合 a 目录, $3 = 集合 b 目录 (前列腺; 肝留空)
  if [ "$SET" = prostate ]; then
    $PY -I scripts/kartasalo_eval.py tre_gray --landmarks $2 --landmarks-b $3 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -3
  else
    $PY -I scripts/kartasalo_eval.py atre_gray --landmarks $2 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -2
  fi
}
for obs in $OBS_REAL; do
  for m in raw:$B/raw_2048_lm_$obs ours:$D/export_2048_lm$obs ours_full:$D/export_hr_vsal_2048_lm$obs coda:$B/coda_2048_lm$obs coda_half:$B/coda_half_2048_lm$obs valis:$B/valis_2048_lm_$obs; do
    name=${m%%:*}; dir=${m#*:}
    [ -d $dir ] || continue
    echo "--- $name obs$obs"; lm_eval $name $dir ${dir}b
  done
done
$PY -I scripts/summarize_sota_one.py $B raw coda coda_half ours ours_full valis elastix_e2e
echo "[kata_lm] done $(date)"
