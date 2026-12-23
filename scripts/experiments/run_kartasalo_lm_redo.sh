#!/bin/bash
# 前列腺 landmark 链重做 (2026-12-22: 坐标文件里 y 在前 (与肝相反) + 同片两个集合分两张圆盘图 + 圆盘检测加紧实度判据):
# 旧的 landmark 产物挪到 _old_lm_wrongcoords/ 后跑 scripts/run_kartasalo_lm.sh. 切片与配准结果 (pairs/poses/stack/export/coda_work/valis_work) 不动.
# 用法: sbatch --job-name=kata_p52_lm --cpus-per-task=16 --time=2:00:00 slurm/vreg_job.sh bash scripts/experiments/run_kartasalo_lm_redo.sh
set -u
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
SET=${1:-prostate}; N=${2:-52}
D=kartasalo/$SET; B=sota_bench/kartasalo_$SET
mkdir -p $D/_old_lm_wrongcoords $B/_old_lm_wrongcoords/eval
for x in lm_1 lm_2 lm_1b lm_2b export_2048_lm1 export_2048_lm2 export_2048_lm1b export_2048_lm2b export_hr_vsal_2048_lm1 export_hr_vsal_2048_lm2 export_hr_vsal_2048_lm1b export_hr_vsal_2048_lm2b; do
  [ -e $D/$x ] && mv $D/$x $D/_old_lm_wrongcoords/
done
for x in raw_2048_lm_1 raw_2048_lm_2 raw_2048_lm_1b raw_2048_lm_2b coda_2048_lm1 coda_2048_lm2 coda_2048_lm1b coda_2048_lm2b coda_half_2048_lm1 coda_half_2048_lm2 coda_half_2048_lm1b coda_half_2048_lm2b valis_2048_lm_1 valis_2048_lm_2 valis_2048_lm_1b valis_2048_lm_2b; do
  [ -e $B/$x ] && mv $B/$x $B/_old_lm_wrongcoords/
done
mv $B/eval_lm_*_obs*.json $B/_old_lm_wrongcoords/eval/ 2>/dev/null
echo "[kata_lm_redo] $SET N=$N: 旧 landmark 产物已挪到 _old_lm_wrongcoords/, 开跑 $(date)"
SRC=${SRC:-public_data/kartasalo2018/extracted_run2b/Data_to_IDA} bash scripts/run_kartasalo_lm.sh $SET $N
echo "[kata_lm_redo] done $(date)"
