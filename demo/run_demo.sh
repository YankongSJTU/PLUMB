#!/bin/bash
# PLUMB demo: 12 consecutive public mouse-liver sections (Kartasalo et al. 2018) registered end to end on the CPU.
# Runtime: about 5-10 minutes with 8 workers. Everything is written under demo/liver_demo/.
# Usage (from the repository root): bash demo/run_demo.sh [workers]      (set PYTHON=/path/to/python to select the interpreter)
set -u
D=demo/liver_demo; N=12; W=${1:-8}
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.." || exit 1

echo "[demo] 1/5  pairwise registration over the full rotation range, adjacent sections (multi-candidate refinement)"
$PY run_pairs.py --data $D --start 1 --end $N --pairs-subdir pairs_mc --no-elastic --n-cand 3 --workers $W --threads 1

echo "[demo] 2/5  long-range edges 2, 4 and 8 sections apart, full-rotation search without chain initialization"
$PY run_pose.py edges --data $D --start 1 --end $N --ks 2,4,8 --init global --sub pairs_g_lr --pairs-subdir pairs_mc --workers $W --threads 1

echo "[demo] 3/5  held-out edges 6 apart, then the rotation-first pose graph and its validation"
$PY run_pose.py edges --data $D --start 1 --end $N --ks 6 --step 3 --init global --sub pairs_g_lr_val --pairs-subdir pairs_mc --workers $W --threads 1
$PY run_pose.py solve --data $D --start 1 --end $N --ks 2,4,8 --sub pairs_g_lr --pairs-subdir pairs_mc --solver rot --show 6
$PY scripts/diag_pose_val.py $D pairs_g_lr_val $D/pairs_g_lr/poses.npz --min-ncc=0.4

echo "[demo] 4/5  groupwise refinement: two passes, Mattes mutual-information B-spline at 1536 px"
$PY run_refine.py --data $D --start 1 --end $N --init affine --passes 2 --out-subdir stack_gw --pairs-subdir pairs_g --workers $W --threads 1

echo "[demo] 5/5  export at 2048 px and landmark error of the four laser holes"
$PY export_stack.py --data $D --grids $D/stack_gw/grids --out $D/export_2048 --size 2048 --workers $W
$PY export_stack.py --data $D/lm_1 --grids $D/stack_gw/grids --out $D/export_2048_lm1 --size 2048 --workers $W --safe-border
$PY benchmark/kartasalo_eval.py atre_gray --landmarks $D/export_2048_lm1 --n $N --pixel-size-um 4.7734

echo "[demo] done."
echo "  registered sections : $D/export_2048/sec_XXXX.png"
echo "  global poses        : $D/pairs_g_lr/poses.npz   (per-section similarity transforms, 2x3)"
echo "  deformation grids   : $D/stack_gw/grids/          (sampling grids on the 1536-px working canvas)"
