#!/bin/bash
# Table 2 全局位姿图 2×2 因子消融: 先补算三数据集的链初值长程边 (pairs_chain_lr), 再统一跑 6 方案留出验证评测
set -euo pipefail
ROOT=${VREG_ROOT:-/export/home/kongyan/vesselreg}
PY=${VREG_PY:-$ROOT/venv/bin/python -I}
PYC=${VREG_PYC:-$ROOT/venv/bin/python}
W=${W:-24}
cd "$ROOT"

echo "=== [1/4] 补算 pancreas pairs_chain_lr (init=chain) ==="
$PY run_pose.py edges --data pancreas --start 1 --end 92 --ks 2,4,8,16,32 \
    --init chain --sub pairs_chain_lr --pairs-subdir pairs_mc --workers "$W" --threads 1 --python-cmd "$PYC"

echo "=== [2/4] 补算 brainA pairs_chain_lr (init=chain) ==="
$PY run_pose.py edges --data brainA --start 1 --end 392 --ks 2,4,8,16,32 \
    --init chain --sub pairs_chain_lr --pairs-subdir pairs_mc --workers "$W" --threads 1 --python-cmd "$PYC"

echo "=== [3/4] 补算 brainB/sections_v5 pairs_chain_lr (init=chain) ==="
$PY run_pose.py edges --data brainB/sections_v5 --start 1 --end 370 --ks 2,4,8,16,32 \
    --init chain --sub pairs_chain_lr --pairs-subdir pairs_mc --workers "$W" --threads 1 --python-cmd "$PYC"

echo "=== [4/4] 统一运行 3 数据集 × 6 方案 Table 2 评测 ==="
$PY scripts/analysis/run_paper_pose_ablation.py --root "$ROOT" --out "$ROOT/paper_ablation/table2_pose_ablation.json" --min-ncc 0.4
