#!/bin/bash
# Demo wrapper: runs the one-click pipeline (run.sh at the repository root) on the 12 public mouse-liver sections in demo/liver_demo.
# Usage (from anywhere): bash demo/run_demo.sh [workers] [extra run.sh options, e.g. --gpu]
W=""; [ $# -gt 0 ] && [ "${1#--}" = "$1" ] && { W=$1; shift; }
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
if [ -n "$W" ]; then exec bash run.sh demo/liver_demo 12 --workers "$W" "$@"; else exec bash run.sh demo/liver_demo 12 "$@"; fi
