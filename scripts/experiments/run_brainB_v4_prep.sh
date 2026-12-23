#!/bin/bash
# brainB v4 (服务器): 主块提取 (去次级碎片) → 片对 (只做仿射, 弹性交给 groupwise) → 360° 全局搜索长程边 →
# 旋转优先求解 → groupwise 2 轮 → 导出. 每步已有产物自动跳过 (断点续跑).
# 用法: bash scripts/experiments/run_brainB_v4_prep.sh <stage> [src=brainB/sections_v3] [dst=brainB/sections_v4]
#   stage: prep | pairs | edges | solve | refine | export | all
# 环境变量: W=并发数 (默认 32), PS=片对目录 (默认 pairs_mc = 多候选精化), KS=长程边跨度
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
STAGE=${1:-all}
SRC=${2:-brainB/sections_v3}
D=${3:-brainB/sections_v4}
LOG=$(dirname $D)/$(basename $D)_logs; mkdir -p $LOG
N=370
W=${W:-32}
KS=${KS:-2,4,8,16,32}
export PYTHONIOENCODING=utf-8
want(){ [ "$STAGE" = "all" ] || [ "$STAGE" = "$1" ]; }

if want prep && [ ! -f $D/plan.csv ]; then
  $PY prep_fragments.py apply --data $SRC --out $D --procs 8 > $LOG/prep.log 2>&1
  echo "prep done $(date)"
fi
if want pairs && [ "$(ls $D/pairs 2>/dev/null | grep -c pair_)" -lt $((N-1)) ]; then
  $PY run_pairs.py --data $D --start 1 --end $N --workers $W --threads 1 --no-elastic --python-cmd "$PYC" > $LOG/pairs.log 2>&1
  echo "pairs done $(date): $(ls $D/pairs | grep -c pair_)"
fi
if want edges; then
  $PY run_pose.py edges --data $D --start 1 --end $N --ks $KS --init global --sub pairs_g_lr \
      --workers $W --threads 1 --python-cmd "$PYC" > $LOG/edges_g.log 2>&1
  echo "edges (global) done $(date): $(ls $D/pairs_g_lr | grep -c edge)"
fi
if want solve; then
  $PY run_pose.py solve --data $D --start 1 --end $N --ks $KS --sub pairs_g_lr --pairs-subdir ${PS:-pairs_mc} --solver rot --show 12 > $LOG/solve_g.log 2>&1
  echo "solve done $(date)"
fi
if want refine; then
  # 位姿图在 pairs_g_lr/poses.npz (--pairs-subdir pairs_g: run_refine 读 <pairs_subdir>_lr/poses.npz)
  $PY run_refine.py --data $D --start 1 --end $N --init affine --passes 2 --out-subdir stack_gw --pairs-subdir pairs_g \
      --workers $W --threads 1 --python-cmd "$PYC" > $LOG/refine.log 2>&1
  echo "groupwise done $(date)"
fi
if want export; then
  $PY export_stack.py --data $D --grids $D/stack_gw/grids --out $D/export_2048 --size 2048 --workers 8 --blank-frag > $LOG/export.log 2>&1
  echo "export done $(date)"
fi
echo "STAGE $STAGE FINISHED $(date)"
