#!/bin/bash
# 本地 brainA: 等基线片对跑完 → 长程边 → 位姿图求解 → 留出验证边 → 验证报告 (顺序执行, 日志在 runs/local_diag)
cd "E:/连续切片" || exit 1
D=runs/brainA/sections_v2
LOG=runs/local_diag
until grep -q "^完成" $LOG/pairs_brainA_baseline.log; do sleep 20; done
echo "pairs done: $(ls $D/pairs | wc -l)  $(date)"
python -X utf8 -I run_pose.py edges --data $D --start 1 --end 392 --ks 2,4,8,16,32 --workers 24 --threads 1 > $LOG/edges_brainA.log 2>&1
echo "edges done $(date): $(ls $D/pairs_lr | grep -c edge)"
python -X utf8 -I run_pose.py solve --data $D --start 1 --end 392 --ks 2,4,8,16,32 --show 20 > $LOG/solve_brainA.log 2>&1
echo "solve done $(date)"
python -X utf8 -I run_pose.py edges --data $D --start 1 --end 392 --ks 6,12,24 --sub pairs_lr_val --workers 24 --threads 1 > $LOG/edges_val_brainA.log 2>&1
echo "val edges done $(date): $(ls $D/pairs_lr_val | grep -c edge)"
python -X utf8 -I scripts/analysis/diag_pose_check.py $D pairs_lr_val > $LOG/pose_check_brainA.txt 2>&1
echo "ALL DONE $(date)"
