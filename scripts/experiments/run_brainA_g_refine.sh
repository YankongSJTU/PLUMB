#!/bin/bash
# brainA: 用 "全局搜索长程边 + rot 求解器" 的位姿 (v2_new_20261210/pairs_ncc_g_lr/poses.npz) 重做 groupwise + 导出.
# 12-10 的旧位姿图用了链初值 ±45° 的长程边, 其中 ~25% 在 180°/几十度外锁错 → 整块切片被多转了几十度
# (scripts/analysis/diag_edge_families.py, scripts/diag_pose_val.py: 旧解在全局验证边上的 p90 误差 ~870px, 新解 18-29px).
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
A=v2_new_20261210
export PYTHONIOENCODING=utf-8
$PY run_refine.py --data brainA --start 1 --end 392 --init affine --passes 2 --out-subdir $A/stack_gw \
    --pairs-subdir $A/pairs_ncc_g --workers ${W:-32} --threads 1 --python-cmd "$PYC" > brainA/$A/refine_g.log 2>&1
echo "groupwise done $(date)"
$PY export_stack.py --data brainA --grids brainA/$A/stack_gw/grids --out brainA/$A/export_2048 --size 2048 --workers 8 \
    > brainA/$A/export_g.log 2>&1
echo "BRAINA_G_REFINE_EXPORT_DONE $(date)"
