#!/bin/bash
# 服务器端: 网格对比测试 (nohup)
cd /data1/TumorGroup/DATA/vesselreg
PY=~/run-with-glibc.sh
PYTHON=/export/home/kongyan/miniconda3/bin/python
$PY $PYTHON -I scripts/analysis/diag_mesh.py pancreas 1,2,3,4,5,6,7,8 4,6,10 > diag/mesh_pancreas.txt 2>&1 &
$PY $PYTHON -I scripts/analysis/diag_mesh.py brainA 151,152,153,154,155,156,157,158 4,6,10 > diag/mesh_brainA.txt 2>&1 &
wait
echo DONE > diag/mesh_done.txt
