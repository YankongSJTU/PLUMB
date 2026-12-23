#!/bin/bash
# brainA: 全局搜索长程边的留出验证 (在 run 脚本的 "全局边 + rot 求解" 之后): 挪正边目录 → 验证边 (k=6,12,24, 全局搜索)
# → 三个解在同一批验证边上的对比 (lin+链初值边 / rot+链初值边 / rot+全局边).
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
A=v2_new_20261210
export PYTHONIOENCODING=utf-8
until grep -q "BRAINA_G_ALL_DONE" brainA/$A/chain_g.out 2>/dev/null; do sleep 30; done
if [ -d brainA/brainA/$A/pairs_ncc_g_lr ]; then          # --sub 相对 --data, 之前误写到了 brainA/brainA/...
  mkdir -p brainA/$A && mv brainA/brainA/$A/pairs_ncc_g_lr brainA/$A/ && rm -rf brainA/brainA
fi
$PY run_pose.py edges --data brainA --start 1 --end 392 --ks 6,12,24 --step 3 --init global \
    --sub $A/pairs_ncc_g_lr_val --pairs-subdir $A/pairs_ncc_light --workers 32 --threads 1 --python-cmd "$PYC" \
    > brainA/$A/edges_g_val.log 2>&1
echo "val edges done $(date)"
$PY scripts/diag_pose_val.py brainA $A/pairs_ncc_g_lr_val $A/pairs_ncc_lr/poses.npz $A/pairs_ncc_rot_lr/poses.npz \
    $A/pairs_ncc_g_lr/poses.npz --min-ncc=0.3 > brainA/$A/val_g_edges.log 2>&1
echo "BRAINA_G_VAL_DONE $(date)"
