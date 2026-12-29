#!/bin/bash
# PLUMB one-click pipeline (CPU by default; add --gpu for the native-resolution GPU stage).
#
#   bash run.sh                                   # demo: 12 public mouse-liver sections in demo/liver_demo, ~5 min on 8 cores
#   bash run.sh <section_dir> [N] [options]        # your own sections: sec_0001_gray.png / sec_0001_tissue.png [/ _hole.png], numbered from 1
#
# Options
#   --gpu                 add the native-resolution GPU refinement (run_refine_gpu.py, needs torch + CUDA) before the export
#   --workers W           worker processes (default: number of CPUs); each worker is single-threaded
#   --size S              export canvas size in px (default 2048)
#   --ks a,b,c            spans of the long-range edges (default 2,4,8,16,32; spans >= N are dropped)
#   --python PATH         interpreter (default: python, or $PYTHON)
#   --mpp X               pixel size of the input sections in µm (only for the landmark evaluation; also read from <section_dir>/meta.json)
#   --clean               remove previous outputs (pairs_*, stack_*, export_*) and start from scratch
#
# Stages (each is skipped if its output already exists, so the script can be re-run after an interruption):
#   1 pairwise registration of adjacent sections over the full rotation range        -> <dir>/pairs_mc/
#   2 long-range edges (full-rotation search, no chain initialization)                -> <dir>/pairs_g_lr/
#   3 held-out edges (6/12/24 apart), span-wise translation-bias check of the long-range
#     edges (scripts/calibrate_edges.py), rotation-first pose graph + validation      -> <dir>/pairs_g_lr/poses.npz
#   4 groupwise refinement: two passes, Mattes-MI B-spline at 1536 px (CPU)           -> <dir>/stack_gw/
#   5 (optional, --gpu) native-resolution GPU refinement: 64/48/24 px, then the
#     fine-grid 48/24/16 px block (PLUMB's final stage; vessel weighting is an
#     option in scripts/run_hires_vsal.sh)                                            -> <dir>/stack_hr_fine/
#   6 export of the aligned stack (single resampling)                                -> <dir>/export_<size>/
#   7 (if <dir>/lm_1/ exists) landmark error of the public benchmark                  -> printed on screen
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
shopt -s nullglob
count() { echo $#; }   # count the (already glob-expanded) file arguments

DATA=""; N=""; GPU=0; SIZE=2048; KS="2,4,8,16,32"; PY=${PYTHON:-python}; MPP=""; CLEAN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=1 ;;
    --workers) W=$2; shift ;;
    --size) SIZE=$2; shift ;;
    --ks) KS=$2; shift ;;
    --python) PY=$2; shift ;;
    --mpp) MPP=$2; shift ;;
    --clean) CLEAN=1 ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) if [ -z "$DATA" ]; then DATA=$1; elif [ -z "$N" ]; then N=$1; else echo "unknown argument: $1"; exit 1; fi ;;
  esac
  shift
done
DATA=${DATA:-demo/liver_demo}
[ -d "$DATA" ] || { echo "section directory not found: $DATA"; exit 1; }
if [ -z "$N" ]; then N=$(count "$DATA"/sec_*_gray.png); fi
[ "$N" -ge 3 ] || { echo "need at least 3 sections in $DATA (found $N)"; exit 1; }
if [ -z "${W:-}" ]; then
  if command -v nproc >/dev/null 2>&1; then W=$(nproc); elif [ -n "${NUMBER_OF_PROCESSORS:-}" ]; then W=$NUMBER_OF_PROCESSORS; else W=8; fi
fi
KS=$("$PY" -c "import sys; n=int(sys.argv[1]); print(','.join(k for k in sys.argv[2].split(',') if int(k) < n))" "$N" "$KS" 2>/dev/null || echo "$KS")
VALKS=$("$PY" -c "import sys; n=int(sys.argv[1]); print(','.join(k for k in ('6','12','24') if int(k) < n))" "$N" 2>/dev/null || echo "")
export PYTHONIOENCODING=utf-8
mkdir -p "$DATA/logs"
log() { echo "[PLUMB] $(date '+%H:%M:%S') $*"; }
run() {  # run <logname> <command...>: stream to a log file, stop on failure
  local name=$1; shift
  "$@" > "$DATA/logs/$name.log" 2>&1 || { echo "stage $name failed (exit $?):"; tail -20 "$DATA/logs/$name.log"; exit 1; }
}
if [ "$CLEAN" = 1 ]; then
  log "cleaning previous outputs in $DATA"
  rm -rf "$DATA"/pairs_* "$DATA"/stack_* "$DATA"/export_* "$DATA"/logs "$DATA"/lm_*/export_* "$DATA"/_old_*
fi
log "data=$DATA  N=$N  workers=$W  long-range spans=$KS  held-out spans=${VALKS:-none}  gpu=$GPU"

# 1. adjacent pairs ---------------------------------------------------------------------------------------------
nP=$(count "$DATA"/pairs_mc/pair_*.npz)
if [ "$nP" -lt $((N - 1)) ]; then
  log "1/7 pairwise registration of adjacent sections (full rotation range, multi-candidate refinement)"
  run pairs "$PY" -I scripts/run_pairs.py --data "$DATA" --start 1 --end "$N" --pairs-subdir pairs_mc --no-elastic --n-cand 3 --workers "$W" --threads 1
  grep -c "pair_" "$DATA/logs/pairs.log" >/dev/null || true
fi
log "    adjacent pairs: $(count "$DATA"/pairs_mc/pair_*.npz) / $((N - 1))"

# 2. long-range edges -------------------------------------------------------------------------------------------
nE=$(count "$DATA"/pairs_g_lr/edge_*.npz)
if [ "$nE" -lt 1 ]; then
  log "2/7 long-range edges (spans $KS), full-rotation search without chain initialization"
  run edges "$PY" -I scripts/run_pose.py edges --data "$DATA" --start 1 --end "$N" --ks "$KS" --init global --sub pairs_g_lr --pairs-subdir pairs_mc --workers "$W" --threads 1
fi
log "    long-range edges: $(count "$DATA"/pairs_g_lr/edge_*.npz)"

# 3. held-out edges, pose graph, validation --------------------------------------------------------------------
if [ -n "$VALKS" ] && [ "$(count "$DATA"/pairs_g_lr_val/edge_*.npz)" -lt 1 ]; then
  log "3/7 held-out edges (spans $VALKS)"
  run edges_val "$PY" -I scripts/run_pose.py edges --data "$DATA" --start 1 --end "$N" --ks "$VALKS" --step 3 --init global --sub pairs_g_lr_val --pairs-subdir pairs_mc --workers "$W" --threads 1
fi
log "3/7 span-wise translation bias check of long-range edges, then rotation-first pose graph"
# The candidate translation of a long-range edge is seeded by the tissue outline, so all edges of one span can share a
# translation bias relative to the local content that adjacent sections track. The adjacent chain is unbiased in the mean
# but drifts (variance grows with distance); the long-range edges have bounded variance but may carry such a bias. So the
# chain is used only to estimate the mean offset of each span (median of edge minus chain), and the offset is subtracted
# from the span's edges only when the offsets of that span agree in direction (at least 75% of them within 90 degrees of
# their median): a systematic bias of the estimator produces agreeing offsets, the chain's own drift does not. On the
# public prostate stacks spans >= 8 and on the liver spans >= 16 pass, on the brain/pancreas stacks none (agreement
# 0.50-0.70); any threshold between 0.70 and 0.83 gives the same decisions. Held-out edges are never corrected.
# CALIB=0 disables the check.
SOLVE_SUB=pairs_g_lr
VAL_SUB=pairs_g_lr_val
if [ "${CALIB:-1}" = "1" ] && [ ! -f "$DATA/pairs_g_cgate/bias_model.json" ]; then
  run calibrate "$PY" -I scripts/calibrate_edges.py "$DATA" --sub pairs_g_lr --out pairs_g_cgate --alpha gate --thr 0.75 --pairs-subdir pairs_mc
  grep -E "^ +[0-9]+ +[0-9]+ " "$DATA/logs/calibrate.log" | sed 's/^/    span: k n bx by |b| agree theory snr alpha /' || true
fi
if [ "${CALIB:-1}" = "1" ] && [ -f "$DATA/pairs_g_cgate/bias_model.json" ]; then SOLVE_SUB=pairs_g_cgate; fi
run solve "$PY" -I scripts/run_pose.py solve --data "$DATA" --start 1 --end "$N" --ks "$KS" --sub "$SOLVE_SUB" --pairs-subdir pairs_mc --solver rot --show 6
cp "$DATA/$SOLVE_SUB/poses.npz" "$DATA/pairs_g_lr/poses.npz"
grep -E "^  k=|角度残差|→" "$DATA/logs/solve.log" | sed 's/^/    /' || true
if [ -n "$VALKS" ] && [ -d "$DATA/$VAL_SUB" ]; then
  run validate "$PY" -I scripts/diag_pose_val.py "$DATA" "$VAL_SUB" "$DATA/$SOLVE_SUB/poses.npz" --min-ncc=0.4
  grep -E "k=|k =" "$DATA/logs/validate.log" | tail -4 | sed 's/^/    held-out /' || true
fi

# 4. groupwise refinement (CPU) ---------------------------------------------------------------------------------
if [ ! -f "$DATA/stack_gw/stats.json" ]; then
  log "4/7 groupwise refinement: two passes, Mattes-MI B-spline at 1536 px"
  run refine "$PY" -I scripts/run_refine.py --data "$DATA" --start 1 --end "$N" --init affine --passes 2 --out-subdir stack_gw --pairs-subdir pairs_g --workers "$W" --threads 1
fi
grep -E "\[pass" "$DATA/logs/refine.log" 2>/dev/null | tail -2 | sed 's/^/    /' || true
GRIDS="$DATA/stack_gw/grids"

# 5. optional native-resolution GPU stage ----------------------------------------------------------------------
if [ "$GPU" = 1 ]; then
  if [ ! -d "$DATA/stack_hr/grids" ]; then
    log "5/7 native-resolution GPU refinement (two rounds, B-spline stationary velocity field)"
    run refine_gpu "$PY" -I scripts/run_refine_gpu.py --data "$DATA" --start 1 --end "$N" --init grids --init-grids "$GRIDS" --passes 2 --out-subdir stack_hr --io-workers "$W"
  fi
  if [ ! -d "$DATA/stack_hr_fine/grids" ]; then
    log "5/7 fine-grid GPU block (control spacing 48 -> 24 -> 16 px, two rounds, plain local NCC: PLUMB's final stage)"
    run refine_gpu_fine "$PY" -I scripts/run_refine_gpu.py --data "$DATA" --start 1 --end "$N" --init grids --init-grids "$DATA/stack_hr/grids" --passes 2         --stages "1:48:45:35:0.6,1:24:50:19+39:0.45,1:16:50:15+31:0.35" --reg-bend 0.30 --reg-grad 0.05 --reg-disp 0.002 --reg-jac 2.0 --reg-mask 0.0         --vessel-weight 0.0 --out-subdir stack_hr_fine --io-workers "$W"
  fi
  GRIDS="$DATA/stack_hr_fine/grids"
else
  log "5/7 GPU stage skipped (use --gpu to enable)"
fi

# 6. export ----------------------------------------------------------------------------------------------------
if [ ! -f "$DATA/export_$SIZE/manifest.csv" ]; then
  log "6/7 export at $SIZE px (single resampling of the original sections)"
  run export "$PY" -I scripts/export_stack.py --data "$DATA" --grids "$GRIDS" --out "$DATA/export_$SIZE" --size "$SIZE" --workers "$W"
fi
log "    aligned sections: $DATA/export_$SIZE/ ($(count "$DATA"/export_$SIZE/sec_[0-9]*.png) files)"

# 7. landmark evaluation (public benchmark layout) ------------------------------------------------------------
if [ -d "$DATA/lm_1" ]; then
  if [ ! -f "$DATA/export_${SIZE}_lm1/manifest.csv" ]; then
    log "7/7 landmark images through the same grid + landmark error"
    run export_lm "$PY" -I scripts/export_stack.py --data "$DATA/lm_1" --grids "$GRIDS" --out "$DATA/export_${SIZE}_lm1" --size "$SIZE" --workers "$W" --safe-border
  fi
  if [ -z "$MPP" ] && [ -f "$DATA/meta.json" ]; then MPP=$("$PY" -c "import json; print(json.load(open('$DATA/meta.json'))['mpp'])" 2>/dev/null || echo ""); fi
  PXARG=""
  if [ -n "$MPP" ]; then
    PX=$("$PY" -c "
import sys, cv2; sys.path.insert(0, 'scripts')
import export_stack as ES
g = cv2.imread('$DATA/sec_0001_gray.png', 0); t = cv2.imread('$DATA/sec_0001_tissue.png', 0)
sc, off = ES.section_placement(g, t, 1536); print('%.4f' % (float(sys.argv[1]) / (sc * $SIZE / 1536)))" "$MPP")
    PXARG="--pixel-size-um $PX"
    log "    export pixel size: $PX µm/px (input $MPP µm/px)"
  fi
  "$PY" -I scripts/kartasalo_eval.py atre_gray --landmarks "$DATA/export_${SIZE}_lm1" --n "$N" $PXARG | grep "ATRE" | sed 's/^/    /' || true
fi
log "done. poses: $DATA/pairs_g_lr/poses.npz  grids: $GRIDS  export: $DATA/export_$SIZE/"
