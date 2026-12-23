#!/bin/bash
# 服务器端 (faceba-gpu6): 用 12-10 的新流程重跑 pancreas (旧片对粗旋转有 ~15-40% 是错的, 全部作废).
# 先把本地代码同步过去 (本地执行):
#   scp -r run_pairs.py run_pose.py run_stack.py run_refine.py export_stack.py vreg faceba-gpu6:/data1/TumorGroup/DATA/vesselreg/
# 服务器上: nohup bash scripts/experiments/run_server_pancreas.sh > vesselreg/pancreas_new.log 2>&1 &
# GPU6 是共享机器: 先 uptime / nproc 看空闲核, workers+threads 别超.
set -u
cd /data1/TumorGroup/DATA/vesselreg || exit 1
PY="$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"
CH="$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"
export PYTHONIOENCODING=utf-8
W=${WORKERS:-16}; T=${THREADS:-2}
[ -d pancreas/_old_pairs_20261209 ] || mv pancreas/pairs pancreas/_old_pairs_20261209
$PY -I run_pairs.py --data pancreas --start 1 --end 92 --workers $W --threads $T --python-cmd "$CH"
$PY -I run_pose.py edges --data pancreas --start 1 --end 92 --ks 2,4,8,16,32 --workers $W --threads $T --python-cmd "$CH"
$PY -I run_pose.py solve --data pancreas --start 1 --end 92 --ks 2,4,8,16,32
$PY -I run_stack.py --data pancreas --start 1 --end 92 --out-subdir stack_new
$PY -I run_refine.py --data pancreas --init affine --passes 2 --out-subdir stack_gw_aff --workers $W --threads $T --python-cmd "$CH"
$PY -I export_stack.py --data pancreas --grids pancreas/stack_gw_aff/grids --out pancreas/export_2048 --size 2048
echo "PANCREAS DONE $(date)"
