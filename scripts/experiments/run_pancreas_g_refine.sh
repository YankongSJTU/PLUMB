#!/bin/bash
# pancreas: 用 "全局搜索长程边 + rot 求解器" 的位姿 (pancreas/pairs_g_lr/poses.npz) 重做 groupwise + 导出.
# 旧的链初值长程边 NCC 只有 0.06-0.4 且 ~27% 与全局边差 >30° (scripts/analysis/diag_edge_families.py); 全局验证边 (k=6/12/24)
# 上旧解 31.5/74.5/91.5 px (p90 220-234), 新解 14.6/18.3/9.3 px (p90 69-100).
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
D=pancreas
export PYTHONIOENCODING=utf-8
$PY run_refine.py --data $D --start 1 --end 92 --init affine --passes 2 --out-subdir stack_gw_g --pairs-subdir pairs_g \
    --workers ${W:-28} --threads 1 --python-cmd "$PYC" > $D/refine_g.log 2>&1
echo "groupwise done $(date)"
$PY export_stack.py --data $D --grids $D/stack_gw_g/grids --out $D/export_2048_g --size 2048 --workers 8 \
    > $D/export_g.log 2>&1
echo "PANCREAS_G_REFINE_EXPORT_DONE $(date)"
