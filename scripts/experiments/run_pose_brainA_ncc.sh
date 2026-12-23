#!/bin/bash
# 本地 brainA (新粗对齐 + 相邻对精化, pairs_ncc): 等片对跑完 → 长程边 → 位姿图 → 栈 QC → 留出验证
# → groupwise (纯仿射起点, 2 轮) → 导出 2048. 日志在 runs/local_diag/*_ncc.log
cd "E:/连续切片" || exit 1
D=runs/brainA/sections_v2
LOG=runs/local_diag
PS=pairs_ncc
until grep -q "^完成" $LOG/pairs_brainA_ncc.log 2>/dev/null; do sleep 30; done
echo "pairs_ncc done: $(ls $D/$PS | wc -l)  $(date)"
python -X utf8 -I run_pose.py edges --data $D --pairs-subdir $PS --start 1 --end 392 --ks 2,4,8,16,32 --workers 24 --threads 1 > $LOG/edges_ncc.log 2>&1
echo "edges done $(date): $(ls $D/${PS}_lr | grep -c edge)"
python -X utf8 -I run_pose.py solve --data $D --pairs-subdir $PS --start 1 --end 392 --ks 2,4,8,16,32 --show 20 > $LOG/solve_ncc.log 2>&1
echo "solve done $(date)"
python -X utf8 -I run_stack.py --data $D --pairs-subdir $PS --start 1 --end 392 --out-subdir stack_ncc > $LOG/stack_ncc.log 2>&1
echo "stack qc done $(date)"
python -X utf8 -I run_pose.py edges --data $D --pairs-subdir $PS --start 1 --end 392 --ks 6,12,24 --sub ${PS}_lr_val --workers 24 --threads 1 > $LOG/edges_val_ncc.log 2>&1
python -X utf8 -I scripts/analysis/diag_pose_check.py $D ${PS}_lr_val $PS > $LOG/pose_check_ncc.txt 2>&1
echo "val done $(date)"
python -X utf8 -I run_refine.py --data $D --pairs-subdir $PS --init affine --passes 2 --out-subdir stack_gw_ncc_aff --workers 24 --threads 1 > $LOG/refine_ncc_aff.log 2>&1
echo "groupwise done $(date)"
python -X utf8 -I export_stack.py --data $D --grids $D/stack_gw_ncc_aff/grids --out $D/export_ncc_2048 --size 2048 --workers 16 > $LOG/export_ncc.log 2>&1
echo "ALL NCC DONE $(date)"
