#!/bin/bash
# brainB v3 主序列 (370 片, runs/brainB/sections_v3): 片对 → 长程边 → 位姿图 → groupwise (纯仿射起点, 2 轮) → 导出
cd "E:/连续切片" || exit 1
D=runs/brainB/sections_v3
LOG=runs/local_diag
N=370
python -X utf8 -I run_pairs.py --data $D --start 1 --end $N --workers 24 --threads 1 > $LOG/pairs_brainB_v3.log 2>&1
echo "pairs done $(date): $(ls $D/pairs | wc -l)"
python -X utf8 -I run_pose.py edges --data $D --start 1 --end $N --ks 2,4,8,16,32 --workers 24 --threads 1 > $LOG/edges_brainB_v3.log 2>&1
echo "edges done $(date): $(ls $D/pairs_lr | grep -c edge)"
python -X utf8 -I run_pose.py solve --data $D --start 1 --end $N --ks 2,4,8,16,32 --show 8 > $LOG/solve_brainB_v3.log 2>&1
echo "solve done $(date)"
python -X utf8 -I run_refine.py --data $D --init affine --passes 2 --out-subdir stack_gw_aff --workers 24 --threads 1 > $LOG/refine_brainB_v3.log 2>&1
echo "groupwise done $(date)"
python -X utf8 -I export_stack.py --data $D --grids $D/stack_gw_aff/grids --out $D/export_2048 --size 2048 --workers 16 > $LOG/export_brainB_v3.log 2>&1
echo "ALL BRAINB V3 DONE $(date)"
