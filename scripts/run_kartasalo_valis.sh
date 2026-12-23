#!/bin/bash
# Kartasalo 公开基准上的其它基线 (在 scripts/run_kartasalo.sh 之后跑, 需要 bench prep 的 raw_2048_tif / raw_2048_lm_<obs>):
#   VALIS (env_sota, 含 landmark 图 warp) → 统一图像指标 + landmark 评测; itk-elastix 链 (仅图像指标, 适配器不保留变换).
# 用法: sbatch --job-name=kata_liver_valis --cpus-per-task=16 --time=1-00:00:00 slurm/vreg_job.sh bash scripts/run_kartasalo_valis.sh liver 47 "1 2"
set -u
SET=${1:?liver|prostate}
N=${2:?片数}
OBS=${3:-$([ "$SET" = prostate ] && echo "1 1b 2 2b" || echo "1 2")}
OBS_REAL=$(for o in $OBS; do echo ${o%b}; done | sort -u)
W=${SLURM_CPUS_PER_TASK:-16}
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
PY=${VREG_PY:-"venv/bin/python -I"}
PYS=env_sota/bin/python
D=kartasalo/$SET
B=sota_bench/kartasalo_$SET
LMCMD=$([ "$SET" = liver ] && echo atre_gray || echo tre_gray)
[ -f $B/bench_meta.json ] || { echo "[kata_valis] 先跑 scripts/run_kartasalo.sh (需要 $B/raw_2048_tif)"; exit 1; }
PX=$($PY - "$D/landmarks_scaled_obs1.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); s0 = m["sections"][0]
print(f"{m['mpp'] / s0['scale'] * max(s0['shape']) / 2048:.4f}")
EOF
)
echo "[kata_valis] $SET N=$N W=$W PX=$PX start $(date)"
echo "[kata_valis] VALIS $(date)"
LM=$(for o in $OBS; do printf "lm_%s," $o; done | sed 's/,$//')
if [ -f $B/valis_work/post_nonrigid.pickle ]; then   # 已配准过: 只补 landmark 图 (slide_dict 键 bug 修前没有产出)
  $PYS -I scripts/run_sota_bench.py valis --bench $B --lm-dirs $LM --lm-only 2>&1 | grep -vE "^\s*$" | tail -4
else
  $PYS -I scripts/run_sota_bench.py valis --bench $B --lm-dirs $LM --rescue-rigid 2>&1 | grep -vE "^\s*$" | tail -6
fi
$PY -I scripts/eval_sota_unified.py --name valis --stack-dir $B/valis_2048 --ref-export $D/export_2048 --out $B/eval_valis.json --workers $W --sagittal $B/valis_2048/sagittal_valis.png
echo "[kata_valis] itk-elastix chain (图像指标) $(date)"
[ -d $B/elastix_e2e_2048 ] || $PYS -I scripts/run_sota_bench.py elastix_e2e --bench $B 2>&1 | tail -2
$PY -I scripts/eval_sota_unified.py --name elastix_e2e --stack-dir $B/elastix_e2e_2048 --ref-export $D/export_2048 --out $B/eval_elastix_e2e.json --workers $W --sagittal $B/elastix_e2e_2048/sagittal_elastix.png
echo "[kata_valis] landmark 评测 (VALIS) $(date)"
lm_eval() {  # $1 = json 名, $2 = 集合 a 目录, $3 = 集合 b 目录 (前列腺; 肝留空)
  if [ "$SET" = prostate ]; then
    $PY -I scripts/kartasalo_eval.py tre_gray --landmarks $2 --landmarks-b $3 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -3
  else
    $PY -I scripts/kartasalo_eval.py atre_gray --landmarks $2 --n $N --pixel-size-um $PX --out $B/eval_lm_$1_obs$obs.json | head -2
  fi
}
for obs in $OBS_REAL; do
  if [ -d $B/valis_2048_lm_$obs ]; then
    echo "--- observer $obs [VALIS]"; lm_eval valis $B/valis_2048_lm_$obs $B/valis_2048_lm_${obs}b
  fi
done
$PY -I scripts/summarize_sota_one.py $B raw coda coda_half ours valis elastix_e2e
echo "[kata_valis] done $(date)"
