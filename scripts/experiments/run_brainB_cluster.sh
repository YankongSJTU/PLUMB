#!/bin/bash
# brainB 在全新机器上的一条龙: v3 切片 (已上传) → 主块提取 (v4) → 空白片跨接 (v5) → scripts/run_fresh.sh (片对 → 全局长程边
# → 求解 → groupwise → 导出). 环境变量: BL=空白片号 (默认 14,217), W=并发数.
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
B=brainB
LOG=$B/sections_v5_logs; mkdir -p $LOG
export PYTHONIOENCODING=utf-8
[ -f $B/sections_v4/plan.csv ] || \
  $PY prep_fragments.py apply --data $B/sections_v3 --out $B/sections_v4 --procs 8 > $LOG/prep4.log 2>&1
echo "prep v4 done $(date)"
[ -f $B/sections_v5/plan.csv ] || \
  $PY prep_fragments.py blank --data $B/sections_v4 --out $B/sections_v5 --secs "${BL:-14,217}" > $LOG/prep5.log 2>&1
echo "prep v5 done $(date)"
bash scripts/run_fresh.sh $B/sections_v5 370
