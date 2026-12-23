#!/bin/bash
# 本地 brainB (续跑): 长程边 (k=2,4,8,16; 已有的跳过) → 位姿图 → 栈 QC → groupwise (纯仿射起点, 1 轮) → 导出.
# brainB 一半的相邻对是 IDENTITY 兜底 (组织 mask 都不重叠), 预期只是 "全局一致的仿射", 弹性只在少数好段有效.
cd "E:/连续切片" || exit 1
B=runs/brainB/upload
LOG=runs/local_diag
python -X utf8 -I run_pose.py edges --data $B --start 1 --end 704 --ks 2,4,8 --workers 24 --threads 1 > $LOG/edges_brainB.log 2>&1
echo "edges k<=8 done $(date): $(ls $B/pairs_lr | grep -c edge)"
python -X utf8 -I run_pose.py edges --data $B --start 1 --end 704 --ks 16 --step 2 --workers 24 --threads 1 > $LOG/edges_brainB16.log 2>&1
echo "edges k=16 done $(date): $(ls $B/pairs_lr | grep -c edge)"
python -X utf8 -I run_pose.py solve --data $B --start 1 --end 704 --ks 2,4,8,16 --show 15 > $LOG/solve_brainB.log 2>&1
echo "solve done $(date)"
python -X utf8 -I run_stack.py --data $B --start 1 --end 704 > $LOG/stack_brainB.log 2>&1
echo "stack qc done $(date)"
python -X utf8 -I run_refine.py --data $B --init affine --passes 1 --out-subdir stack_gw_aff --workers 24 --threads 1 > $LOG/refine_brainB.log 2>&1
echo "groupwise done $(date)"
python -X utf8 -I export_stack.py --data $B --grids $B/stack_gw_aff/grids --out $B/export_2048 --size 2048 --workers 16 > $LOG/export_brainB.log 2>&1
echo "ALL BRAINB DONE $(date)"
