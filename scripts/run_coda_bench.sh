#!/bin/bash
# CODA (Kiemen et al., Nat. Methods 2022) 配准核心 Python 复现 (vreg/coda_reg.py) 基线: 自测 -> 配准 -> 统一评测.
# 纯 CPU. 用法 (登录节点 ~/vesselreg):
#   sbatch --job-name=coda_panc  --cpus-per-task=16 --time=12:00:00 slurm/vreg_job.sh bash scripts/run_coda_bench.sh pancreas 16
#   sbatch --job-name=coda_brainA --cpus-per-task=16 --time=1-00:00:00 slurm/vreg_job.sh bash scripts/run_coda_bench.sh brainA 16
#   第 3 个参数 in_scale (默认 1.0): 0.5 = 配准前把输入缩小一半 (CODA 设计的 ~10 µm/px 1x 尺度), 变换再作用到 2048 原图 → coda_half_*
# 产物: sota_bench/<ds>/coda[_half]_2048/ (全流程) + _globalonly/ + coda_work/<name>/sec_XXXX.npz (每片变换, 含 int16 位移场)
#       + eval_coda[_half].json / eval_coda[_half]_global.json (+ 矢状图). 可续跑 (按 npz + png 存在判已完成).
set -u
DS=${1:?dataset: pancreas | brainA}
T=${2:-${SLURM_CPUS_PER_TASK:-16}}
SC=${3:-1.0}
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
PY=${VREG_PY:-"venv/bin/python -I"}
B=sota_bench/$DS
REF=$DS/export_hr_vsal_2048
if [ "$SC" = "1.0" ]; then NAME=coda; else NAME=coda_half; fi
echo "[coda] $DS in_scale=$SC threads=$T host=$(hostname) start $(date)"
echo "[coda] 自测 (合成数据, 全局配准 9 例)"
$PY scripts/test_coda_reg.py --size 768 --fast 2>&1 | grep -E "OK|FAIL|ALL|Error" | tail -12 || true
echo "[coda] 配准 $DS ($NAME)"
$PY scripts/run_sota_bench.py coda --bench $B --threads $T --in-scale $SC --out-name ${NAME}_2048 || exit 1
echo "[coda] 统一评测"
$PY scripts/eval_sota_unified.py --name $NAME --stack-dir $B/${NAME}_2048 --ref-export $REF --out $B/eval_${NAME}.json --workers $T \
    --sagittal $B/${NAME}_2048/sagittal_${NAME}.png
$PY scripts/eval_sota_unified.py --name ${NAME}_global --stack-dir $B/${NAME}_2048_globalonly --ref-export $REF --out $B/eval_${NAME}_global.json \
    --workers $T --sagittal $B/${NAME}_2048_globalonly/sagittal_${NAME}_global.png
echo "[coda] done $(date)"
