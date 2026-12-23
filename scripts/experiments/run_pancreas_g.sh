#!/bin/bash
# pancreas: 全局搜索长程边 + rot 求解器, 与旧解 (链初值边 + lin 求解器) 对比.
# 全局验证边 (k=6,12,24) 上比两个解; 两族长程边不一致处比 NCC (判定谁对).
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
D=pancreas
export PYTHONIOENCODING=utf-8
W=${W:-28}
$PY run_pose.py edges --data $D --start 1 --end 92 --ks 2,4,8,16,32 --init global --sub pairs_g_lr --pairs-subdir pairs \
    --workers $W --threads 1 --python-cmd "$PYC" > $D/edges_g.log 2>&1
echo "edges (global) done $(date): $(ls $D/pairs_g_lr | grep -c edge)"
$PY run_pose.py edges --data $D --start 1 --end 92 --ks 6,12,24 --step 2 --init global --sub pairs_g_lr_val --pairs-subdir pairs \
    --workers $W --threads 1 --python-cmd "$PYC" > $D/edges_g_val.log 2>&1
echo "val edges done $(date): $(ls $D/pairs_g_lr_val | grep -c edge)"
cp $D/pairs_lr/poses.npz $D/poses_old.npz
$PY run_pose.py solve --data $D --start 1 --end 92 --ks 2,4,8,16,32 --sub pairs_g_lr --pairs-subdir pairs --solver rot --show 6 > $D/solve_g.log 2>&1
echo "solve (global edges) done $(date)"
echo "=== 全局搜索验证边: 旧解 / 新解 ===" > $D/val_g.txt
$PY scripts/diag_pose_val.py $D pairs_g_lr_val $D/poses_old.npz $D/pairs_g_lr/poses.npz --min-ncc=0.3 >> $D/val_g.txt 2>&1
echo "=== 链初值验证边? 无 (pancreas 没算过) ===" >> $D/val_g.txt
$PY scripts/analysis/diag_edge_families.py --data $D --chain-sub pairs_lr --global-sub pairs_g_lr --show 20 --procs 16 > $D/families.txt 2>&1
$PY scripts/analysis/check_poses_diff.py $D/poses_old.npz $D/pairs_g_lr/poses.npz >> $D/families.txt 2>&1
echo "PANCREAS_G_ALL_DONE $(date)"
