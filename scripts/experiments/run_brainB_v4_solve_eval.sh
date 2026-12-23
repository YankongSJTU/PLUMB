#!/bin/bash
# brainB v4: 求解 + 留出验证 + 仅位姿图仿射的 QC (相邻 NCC/矢状图) + 位姿蒙太奇. 可重复运行 (每次覆盖).
# 用法: bash scripts/experiments/run_brainB_v4_solve_eval.sh [tag] [ks] [pairs_subdir]   (默认 k32 / 2,4,8,16,32 / pairs_mc)
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
TAG=${1:-k32}
KS=${2:-2,4,8,16,32}
PS=${3:-pairs_mc}
D=brainB/sections_v4
LOG=brainB/sections_v4_logs
export PYTHONIOENCODING=utf-8
$PY run_pose.py solve --data $D --start 1 --end 370 --ks $KS --sub pairs_g_lr --pairs-subdir $PS --solver rot --show 10 > $LOG/solve_g_$TAG.log 2>&1
cp $D/pairs_g_lr/poses.npz $LOG/poses_g_$TAG.npz
echo "solve[$TAG] done $(date)"
$PY scripts/diag_pose_val.py $D pairs_g_lr_val $LOG/poses_g_$TAG.npz --min-ncc=0.4 > $LOG/val_$TAG.log 2>&1
echo "val[$TAG] done $(date)"
rm -rf $D/stack_pose_eval_$TAG
$PY run_refine.py --data $D --start 1 --end 370 --init affine --passes 0 --out-subdir stack_pose_eval_$TAG --pairs-subdir pairs_g > $LOG/eval_pose_$TAG.log 2>&1
echo "eval[$TAG] done $(date)"
$PY scripts/analysis/diag_pose_montage.py $D $LOG/poses_g_$TAG.npz $LOG/pose_far_$TAG.png 186,1,40,80,120,280,320,370,200,250,300,330 > /dev/null 2>&1
echo "SOLVE_EVAL[$TAG] ALL DONE $(date)"
