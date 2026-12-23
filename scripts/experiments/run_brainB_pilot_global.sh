#!/bin/bash
# brainB 试点 (服务器, 2026-12-11): 现有 v3 片对 (轻量副本 pairs_light) + 360° 全局搜索的长程边 (k=2,4)
# + 旋转优先求解器 → 仅位姿图仿射的 QC (相邻 NCC / 矢状图). 验证 "全局搜索长程边 + 新求解器" 是否解决断点偏转.
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
D=brainB/sections_v3
LOG=brainB/logs_v3; mkdir -p $LOG
N=370
export PYTHONIOENCODING=utf-8
$PY run_pose.py edges --data $D --start 1 --end $N --ks 2,4 --init global --sub pairs_g_lr --pairs-subdir pairs_light \
    --workers 32 --threads 1 --python-cmd "$PYC" > $LOG/edges_g24.log 2>&1
echo "edges done $(date): $(ls $D/pairs_g_lr | grep -c edge)"
$PY run_pose.py solve --data $D --start 1 --end $N --ks 2,4 --sub pairs_g_lr --pairs-subdir pairs_light --solver rot --show 10 > $LOG/solve_g24.log 2>&1
echo "solve done $(date)"
$PY run_refine.py --data $D --start 1 --end $N --init affine --passes 0 --out-subdir stack_pose_g24 --pairs-subdir pairs_g --workers 8 --threads 1 > $LOG/eval_g24.log 2>&1
echo "ALL DONE pilot $(date)"
