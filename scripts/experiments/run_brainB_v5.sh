#!/bin/bash
# brainB v5 = v4 + 空白片处理: 空白片 (组织对比度 ≈0: sec 14 均匀灰, 217 只有笔画圈, 197 极淡+气泡) 的 tissue 置空 →
# run_pairs 自动跨接 (i → i+2), 位姿图/groupwise/导出都不再碰它们. 长程边复用 v4 的 (不碰空白片的边测量不变).
# 用法: bash scripts/experiments/run_brainB_v5.sh "<空白片号,逗号分隔>"   (环境变量 W=并发数, 默认 32)
# VREG_ROOT / VREG_PY / VREG_PYC 可用环境变量覆盖 (A800 集群: 见 slurm/vreg_job.sh)
ROOT=${VREG_ROOT:-/data1/TumorGroup/DATA/vesselreg}
PY=${VREG_PY:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python -I"}
PYC=${VREG_PYC:-"$HOME/run-with-glibc.sh /export/home/kongyan/miniconda3/bin/python"}
cd "$ROOT" || exit 1
BL=${1:?空白片号列表}
S=brainB/sections_v4
D=brainB/sections_v5
LOG=brainB/sections_v5_logs; mkdir -p $LOG
N=370
W=${W:-32}
KS=2,4,8,16,32
export PYTHONIOENCODING=utf-8
if [ ! -f $D/plan.csv ]; then
  $PY prep_fragments.py blank --data $S --out $D --secs "$BL" > $LOG/prep.log 2>&1
  echo "prep blank done $(date)"
fi
if [ "$(ls $D/pairs_mc 2>/dev/null | grep -c pair_)" -lt $((N-1-2*$(echo $BL | tr ',' '\n' | wc -l))) ]; then
  $PY run_pairs.py --data $D --start 1 --end $N --pairs-subdir pairs_mc --no-elastic --n-cand 3 --workers $W --threads 1 \
      --python-cmd "$PYC" > $LOG/pairs_mc.log 2>&1
  echo "pairs_mc done $(date): $(ls $D/pairs_mc | grep -c pair_)"
fi
if [ ! -d $D/pairs_g_lr ]; then
  mkdir -p $D/pairs_g_lr $D/pairs_g_lr_val
  $PY - "$S" "$D" "$BL" << 'PYEOF'
import sys, os
from pathlib import Path
S, D, BL = Path(sys.argv[1]), Path(sys.argv[2]), {int(x) for x in sys.argv[3].split(",") if x}
for sub in ("pairs_g_lr", "pairs_g_lr_val"):
    n = 0
    for f in (S / sub).glob("edge_*.npz"):
        i, j = (int(x) for x in f.stem.split("_")[1:3])
        if i in BL or j in BL:
            continue
        o = D / sub / f.name
        if not o.exists():
            os.link(f, o)
        n += 1
    print(sub, n)
PYEOF
  echo "edges linked $(date)"
fi
$PY run_pose.py solve --data $D --start 1 --end $N --ks $KS --sub pairs_g_lr --pairs-subdir pairs_mc --solver rot --show 10 > $LOG/solve_g.log 2>&1
echo "solve done $(date)"
$PY scripts/diag_pose_val.py $D pairs_g_lr_val $D/pairs_g_lr/poses.npz --min-ncc=0.4 > $LOG/val_g.log 2>&1
$PY run_refine.py --data $D --start 1 --end $N --init affine --passes 2 --out-subdir stack_gw --pairs-subdir pairs_g \
    --workers $W --threads 1 --python-cmd "$PYC" > $LOG/refine.log 2>&1
echo "groupwise done $(date)"
$PY export_stack.py --data $D --grids $D/stack_gw/grids --out $D/export_2048 --size 2048 --workers 8 --blank-frag > $LOG/export.log 2>&1
echo "BRAINB_V5_DONE $(date)"
