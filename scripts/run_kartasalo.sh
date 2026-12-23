#!/bin/bash
# Kartasalo 2018 公开基准 (Bioinformatics) 全流程: 解压目录就绪后, prep → PLUMB → 统一 bench 输入 → CODA → landmark 导出 → TRE/ATRE 评测.
# 用法 (登录节点 ~/vesselreg):
#   sbatch --job-name=kata_liver --cpus-per-task=32 --time=1-00:00:00 slurm/vreg_job.sh bash scripts/run_kartasalo.sh liver 47
#   sbatch --job-name=kata_prost --cpus-per-task=32 --time=1-00:00:00 slurm/vreg_job.sh bash scripts/run_kartasalo.sh prostate 260
# 环境变量: SRC = 解压出的 Data_to_IDA 目录 (默认 public_data/kartasalo2018/extracted/Data_to_IDA); OBS = 标注者列表 (默认 "1 2")
# 产物: kartasalo/<set>/ (切片 + lm_<obs>/ + run_fresh 的 pairs/poses/stack_gw/export_2048), sota_bench/kartasalo_<set>/ (raw_2048 + raw_2048_lm_<obs>
#       + coda_2048 + coda_2048_lm_<obs> + eval_*.json). 每步有产物即跳过 (可续跑).
set -u
SET=${1:?liver|prostate}
N=${2:?片数}
W=${3:-${SLURM_CPUS_PER_TASK:-32}}
OBS=${OBS:-$([ "$SET" = prostate ] && echo "1 1b 2 2b" || echo "1 2")}   # 前列腺每片两张圆盘图: lm_<obs> (集合 a) + lm_<obs>b (集合 b)
OBS_REAL=$(for o in $OBS; do echo ${o%b}; done | sort -u)
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
PY=${VREG_PY:-"venv/bin/python -I"}
SRC=${SRC:-public_data/kartasalo2018/extracted/Data_to_IDA}
D=${D:-kartasalo/$SET}                       # 可用环境变量 D / B 指向测试目录
B=${B:-sota_bench/kartasalo_$SET}
LMCMD=$([ "$SET" = liver ] && echo atre_gray || echo tre_gray)
echo "[kata] $SET N=$N W=$W SRC=$SRC start $(date)"
[ -d "$SRC/$SET" ] || { echo "[kata] 找不到 $SRC/$SET"; exit 1; }

echo "[kata] 1. prep (landmark 圆盘图 + 4 µm/px 切片)"
for obs in $OBS_REAL; do
  n_have=$($PY -I -c "import json,sys; print(len(json.load(open(sys.argv[1]))['sections']))" $D/landmarks_scaled_obs$obs.json 2>/dev/null || echo 0)
  [ "$n_have" -eq "$N" ] || $PY -I scripts/kartasalo_prep.py --src $SRC --set $SET --out $D --observer $obs --workers $W 2>&1 | tail -2
done
PX=$($PY -I - "$D/landmarks_scaled_obs1.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
sc = m["sections"][0]["scale"]; shp = m["sections"][0]["shape"]
print(f"{m['mpp'] / sc * max(shp) / 2048:.4f}")      # 2048 导出画布的 µm/px
EOF
)
echo "[kata] 2048 画布像素尺寸: $PX µm/px"

echo "[kata] 2. PLUMB (run_fresh: 片对 → 全局长程边 → 位姿图 → groupwise → 导出) $(date)"
bash scripts/run_fresh.sh $D $N 2>&1 | tail -8
[ -f $D/export_2048/manifest.csv ] || { echo "[kata] run_fresh 没有产出 export_2048"; exit 1; }

echo "[kata] 3. 统一 bench 输入 (raw_2048 + landmark 原始图) $(date)"
[ -f $B/bench_meta.json ] || $PY -I scripts/run_sota_bench.py prep --data $D --out $B --lm-dirs $(for o in $OBS; do printf "lm_%s," $o; done | sed 's/,$//') --workers $W

echo "[kata] 4. CODA 基线 (全尺度 + 0.5 尺度) + 统一图像指标 $(date)"
for SC in 1.0 0.5; do
  if [ "$SC" = "1.0" ]; then NAME=coda; else NAME=coda_half; fi
  $PY -I scripts/run_sota_bench.py coda --bench $B --threads $W --in-scale $SC --out-name ${NAME}_2048 2>&1 | tail -2
  $PY -I scripts/eval_sota_unified.py --name $NAME --stack-dir $B/${NAME}_2048 --ref-export $D/export_2048 --out $B/eval_${NAME}.json --workers $W \
      --sagittal $B/${NAME}_2048/sagittal_${NAME}.png
  $PY -I scripts/eval_sota_unified.py --name ours --stack-dir $D/export_2048 --ref-export $D/export_2048 --out $B/eval_ours.json --workers $W \
      --sagittal $B/sagittal_ours.png
  $PY -I scripts/eval_sota_unified.py --name raw --stack-dir $B/raw_2048 --ref-export $D/export_2048 --out $B/eval_raw.json --workers $W
done

echo "[kata] 5. landmark 图同变换导出 (PLUMB: 同一采样网格; CODA: apply_to_image) $(date)"
for obs in $OBS; do
  [ -f $D/export_2048_lm$obs/manifest.csv ] || $PY -I scripts/export_stack.py --data $D/lm_$obs --grids $D/stack_gw/grids --out $D/export_2048_lm$obs --size 2048 --workers $W --safe-border 2>&1 | tail -1
  $PY -I scripts/coda_apply_lm.py --bench $B --lm raw_2048_lm_$obs --work coda_work/coda_2048 --out coda_2048_lm$obs --in-scale 1.0
  $PY -I scripts/coda_apply_lm.py --bench $B --lm raw_2048_lm_$obs --work coda_work/coda_half_2048 --out coda_half_2048_lm$obs --in-scale 0.5
done

echo "[kata] 6. landmark 评测 ($LMCMD, 像素尺寸 $PX µm/px) $(date)"
lm_eval() {  # $1 = json 名, $2 = 集合 a 目录, $3 = 集合 b 目录 (前列腺; 肝留空)
  if [ "$SET" = prostate ]; then
    $PY -I scripts/kartasalo_eval.py tre_gray --landmarks $2 --landmarks-b $3 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -3
  else
    $PY -I scripts/kartasalo_eval.py atre_gray --landmarks $2 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -2
  fi
}
for obs in $OBS_REAL; do
  echo "--- observer $obs"
  echo "  [raw 未配准]"; lm_eval raw       $B/raw_2048_lm_$obs             $B/raw_2048_lm_${obs}b
  echo "  [PLUMB]";     lm_eval ours      $D/export_2048_lm$obs           $D/export_2048_lm${obs}b
  echo "  [CODA]";      lm_eval coda      $B/coda_2048_lm$obs             $B/coda_2048_lm${obs}b
  echo "  [CODA 0.5x]"; lm_eval coda_half $B/coda_half_2048_lm$obs        $B/coda_half_2048_lm${obs}b
done
echo "[kata] done $(date)"
