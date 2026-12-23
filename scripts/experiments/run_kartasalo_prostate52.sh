#!/bin/bash
# Kartasalo 前列腺 52 片子集 (整包下载 4 次断流失败; keep_run_2.zip 残包里完整的是 001–052):
#   从残包解出前列腺 → scripts/run_kartasalo.sh (prep 两标注者 / PLUMB 1536 / bench prep / CODA 1.0+0.5 / landmark 导出 / tre_gray).
# 之后: scripts/run_kartasalo_hires.sh prostate 52 (GPU, PLUMB 3072) 与 scripts/run_kartasalo_valis.sh prostate 52 (CPU, VALIS + elastix).
# 用法: sbatch --job-name=kata_prost52 --cpus-per-task=32 --time=1-00:00:00 slurm/vreg_job.sh bash scripts/experiments/run_kartasalo_prostate52.sh
set -u
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
W=${SLURM_CPUS_PER_TASK:-32}
R=public_data/kartasalo2018
SRC=$R/extracted_run2b/Data_to_IDA
mkdir -p $SRC
if [ ! -f $SRC/prostate/052.tif ]; then
  echo "[kata_p52] 从残包解出前列腺 $(date)"
  venv/bin/python -I scripts/zip_partial_extract.py $R/keep_run_2.zip $R/extracted_run2b --prefix Data_to_IDA/prostate/ 2>&1 | tail -3
fi
cp -n $R/extracted_run2/Data_to_IDA/fiducialcoordinates_prostate_observer*.txt $SRC/ 2>/dev/null
echo "[kata_p52] prostate tif: $(ls $SRC/prostate | wc -l)  txt: $(ls $SRC/*.txt | wc -l)"
SRC=$SRC bash scripts/run_kartasalo.sh prostate 52 $W
echo "[kata_p52] done $(date)"
