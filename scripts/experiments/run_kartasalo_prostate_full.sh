#!/bin/bash
# Kartasalo 整包 (前列腺 260 片) 下载完成后的全链. 用 slurm 依赖挂在 4 路下载 (fd_dl5..8) 之后:
#   sbatch --job-name=kata_p260 --partition=cpu --cpus-per-task=32 --time=1-00:00:00 \
#     --dependency=afterany:<fd_dl5>:<fd_dl6>:<fd_dl7>:<fd_dl8> slurm/vreg_job.sh bash scripts/experiments/run_kartasalo_prostate_full.sh
# 成功的那一路会取消其它路, 所以 afterany 在全部结束时触发. 有 DONE.flag 才继续, 否则列出残包退出.
# 流程: 整包流式解压 (scripts/zip_partial_extract.py, --verify-crc) → scripts/run_kartasalo.sh prostate 260 (prep / PLUMB / bench / CODA / landmark 评测)
#       → 提交 scripts/run_kartasalo_hires.sh (GPU, PLUMB 3072) 与 scripts/run_kartasalo_valis.sh (VALIS + elastix) 两个作业.
set -u
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
R=public_data/kartasalo2018
W=${SLURM_CPUS_PER_TASK:-32}
if ! grep -q "^run" $R/DONE.flag 2>/dev/null; then
  echo "[kata_p260] $(date) 没有 DONE.flag: 4 路下载都没成功. 残包:"
  ls -la $R/partial_*.zip 2>/dev/null
  exit 1
fi
ZIP=$(ls $R/c76335fa-*_dszblz1l.zip $R/done_*.zip 2>/dev/null | head -1)
echo "[kata_p260] 整包: $ZIP ($(stat -c %s "$ZIP") bytes, 期望 63791584499) $(date)"
SRC=$R/extracted_full/Data_to_IDA
mkdir -p $SRC
if [ ! -f $SRC/prostate/260.tif ]; then
  echo "[kata_p260] 流式解压 → $SRC $(date)"
  venv/bin/python -I scripts/zip_partial_extract.py "$ZIP" $R/extracted_full --verify-crc 2>&1 | tail -4
fi
echo "[kata_p260] 解压后: prostate $(ls $SRC/prostate 2>/dev/null | wc -l) tif, liver $(ls $SRC/liver 2>/dev/null | wc -l) tif, txt $(ls $SRC/*.txt 2>/dev/null | wc -l) $(date)"
[ -f $SRC/prostate/260.tif ] || { echo "[kata_p260] 前列腺不完整, 停止"; exit 1; }
SRC=$SRC bash scripts/run_kartasalo.sh prostate 260 $W
echo "[kata_p260] scripts/run_kartasalo.sh 结束 $(date), 提交 hires / valis"
J1=$(sbatch --partition=gpu --gres=gpu:2 --job-name=kata_p260_hr --cpus-per-task=8 --mem=80G --time=8:00:00 \
       slurm/vreg_job.sh bash scripts/run_kartasalo_hires.sh prostate 260 | tail -1 | awk '{print $4}')
J2=$(sbatch --partition=cpu --job-name=kata_p260_valis --cpus-per-task=16 --mem=200G --time=1-00:00:00 \
       slurm/vreg_job.sh bash scripts/run_kartasalo_valis.sh prostate 260 | tail -1 | awk '{print $4}')
echo "[kata_p260] hires job $J1 (GPU), valis job $J2 (CPU) $(date)"
echo "[kata_p260] done $(date)"
