#!/bin/bash
# brainA: 全局搜索长程边 + rot 求解器的求解 (带相邻边) 与留出验证. 在 scripts/experiments/run_brainA_val_chain.sh 之后运行.
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
A=v2_new_20261210
export PYTHONIOENCODING=utf-8
until grep -q "BRAINA_G_VAL_DONE" brainA/$A/chain_g_val.out 2>/dev/null; do sleep 30; done
$PY run_pose.py solve --data brainA --start 1 --end 392 --ks 2,4,8,16,32 --sub $A/pairs_ncc_g_lr \
    --pairs-subdir $A/pairs_ncc_light --solver rot --show 6 > brainA/$A/solve_g.log 2>&1
echo "solve_g done $(date)"
echo "=== 全局搜索验证边 (k=6,12,24) ===" > brainA/$A/val_g.txt
$PY scripts/diag_pose_val.py brainA $A/pairs_ncc_g_lr_val $A/pairs_ncc_lr/poses.npz $A/pairs_ncc_rot_lr/poses.npz \
    $A/pairs_ncc_g_lr/poses.npz --min-ncc=0.3 >> brainA/$A/val_g.txt 2>&1
echo "=== 链初值验证边 (旧, k=6,12,24) ===" >> brainA/$A/val_g.txt
$PY scripts/diag_pose_val.py brainA $A/pairs_ncc_lr_val $A/pairs_ncc_lr/poses.npz $A/pairs_ncc_rot_lr/poses.npz \
    $A/pairs_ncc_g_lr/poses.npz --min-ncc=0.3 >> brainA/$A/val_g.txt 2>&1
echo "BRAINA_G_SOLVE_VAL_DONE $(date)"
