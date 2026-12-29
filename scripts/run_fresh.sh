#!/bin/bash
# 一个数据集从 "切片已就绪" 到导出的一条龙 (全新环境 / 服务器迁移后重算用):
#   片对 (多候选精化, 只做仿射) → 360° 全局搜索长程边 + 独立验证边 → 旋转优先求解 → 留出验证
#   → groupwise 2 轮 → 导出 (--blank-frag: 有 sec_XXXX_frag.png 时抹掉次级碎片). 每步已有产物自动跳过.
# Usage: bash scripts/run_fresh.sh <section directory> <number of sections N>   (env W = workers, KS = long-range spans)
# Sections must already be prepared (sec_XXXX_gray.png / _tissue.png, see README). Every step is skipped if its output exists.
ROOT=${VREG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${VREG_PY:-python}
PYC=${VREG_PYC:-python}
cd "$ROOT" || exit 1
D=${1:?数据目录}
N=${2:?片数}
W=${W:-32}
KS=${KS:-2,4,8,16,32}
LOG=$D/logs; mkdir -p $LOG
export PYTHONIOENCODING=utf-8
echo "fresh run: D=$D N=$N W=$W KS=$KS  $(date)"

n_pairs=$(ls $D/pairs_mc 2>/dev/null | grep -c pair_)
if [ "$n_pairs" -lt $((N - 2)) ]; then
  $PY scripts/run_pairs.py --data $D --start 1 --end $N --pairs-subdir pairs_mc --no-elastic --n-cand 3 \
      --workers $W --threads 1 --python-cmd "$PYC" > $LOG/pairs_mc.log 2>&1
  echo "pairs_mc done $(date): $(ls $D/pairs_mc | grep -c pair_) / $((N - 1))"
fi
n_edges=$(ls $D/pairs_g_lr 2>/dev/null | grep -c edge_)
n_exp=0; for k in ${KS//,/ }; do [ "$N" -gt "$k" ] && n_exp=$((n_exp + N - k)); done
if [ "$n_edges" -lt $((n_exp / 2)) ]; then
  $PY scripts/run_pose.py edges --data $D --start 1 --end $N --ks $KS --init global --sub pairs_g_lr --pairs-subdir pairs_mc \
      --workers $W --threads 1 --python-cmd "$PYC" > $LOG/edges_g.log 2>&1
  echo "edges (global) done $(date): $(ls $D/pairs_g_lr | grep -c edge_)"
fi
n_val=$(ls $D/pairs_g_lr_val 2>/dev/null | grep -c edge_)
n_exp_val=0; for k in 6 12 24; do [ "$N" -gt "$k" ] && n_exp_val=$((n_exp_val + (N - k + 2) / 3)); done
if [ "$n_val" -lt $((n_exp_val / 2)) ]; then
  $PY scripts/run_pose.py edges --data $D --start 1 --end $N --ks 6,12,24 --step 3 --init global --sub pairs_g_lr_val \
      --pairs-subdir pairs_mc --workers $W --threads 1 --python-cmd "$PYC" > $LOG/edges_g_val.log 2>&1
  echo "val edges done $(date): $(ls $D/pairs_g_lr_val | grep -c edge_)"
fi
# 长程边平移的跨度系统偏差校准 (2026-12-28): 边−链 偏移向量按跨度取二维中位数 b_k, 同向占比 ≥75% 的跨度整段扣除 (gate),
# 否则不动 (前列腺 k≥8 触发 → landmark ATRE 1119→435 µm; 脑/胰/合成栈同向占比 0.5–0.65 不触发, 按构造无影响).
# 留出验证边用同一偏差模型校准 (同一估计器, 偏差相同). 校准后的解仍写到 pairs_g_lr/poses.npz (下游自动识别). CALIB=0 关闭.
CALIB=${CALIB:-1}
if [ "$CALIB" = "1" ]; then
  $PY scripts/calibrate_edges.py $D --sub pairs_g_lr --out pairs_g_cgate --alpha gate --pairs-subdir pairs_mc > $LOG/calib.log 2>&1
  $PY scripts/calibrate_edges.py $D --sub pairs_g_lr_val --out pairs_g_lr_val_cal --apply-model $D/pairs_g_cgate/bias_model.json >> $LOG/calib.log 2>&1
  cat $LOG/calib.log
fi
SOLVE_SUB=$([ "$CALIB" = "1" ] && echo pairs_g_cgate || echo pairs_g_lr)
$PY scripts/run_pose.py solve --data $D --start 1 --end $N --ks $KS --sub $SOLVE_SUB --pairs-subdir pairs_mc --solver rot --show 12 \
    > $LOG/solve_g.log 2>&1
cp $D/$SOLVE_SUB/poses.npz $D/pairs_g_lr/poses.npz
cp $D/$SOLVE_SUB/edges_summary.csv $D/pairs_g_lr/edges_summary.csv 2>/dev/null
cp $D/$SOLVE_SUB/poses_meta.json $D/pairs_g_lr/poses_meta.json 2>/dev/null
echo "solve done $(date)"
VAL_SUB=$([ "$CALIB" = "1" ] && echo pairs_g_lr_val_cal || echo pairs_g_lr_val)
$PY scripts/diag_pose_val.py $D $VAL_SUB $D/$SOLVE_SUB/poses.npz --min-ncc=0.4 > $LOG/val_g.log 2>&1
cat $LOG/val_g.log
[ -f $D/stack_gw/stats.json ] || \
$PY scripts/run_refine.py --data $D --start 1 --end $N --init affine --passes 2 --out-subdir stack_gw --pairs-subdir pairs_mc \
    --workers $W --threads 1 --python-cmd "$PYC" > $LOG/refine.log 2>&1
echo "groupwise done $(date)"
grep "\[pass" $LOG/refine.log
[ -f $D/export_2048/manifest.csv ] || \
$PY scripts/export_stack.py --data $D --grids $D/stack_gw/grids --out $D/export_2048 --size 2048 --workers 8 --blank-frag \
    > $LOG/export.log 2>&1
echo "export done $(date): $(ls $D/export_2048 | grep -c '^sec_[0-9]*\.png$') 片"
echo "FRESH_RUN_DONE $D $(date)"
