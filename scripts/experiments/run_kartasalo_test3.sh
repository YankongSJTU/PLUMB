#!/bin/bash
# Kartasalo 2018 接入冒烟测试: 用残包里已解出的 3 片肝 (extracted_partial) 走 prep → run_fresh (N=3) → landmark 图同网格导出 → 灰度级检测质心.
# 目的只是在下载完成前暴露尺寸/路径/格式问题. 用法: sbatch --job-name=kata_t3 --cpus-per-task=8 --time=0:30:00 slurm/vreg_job.sh bash scripts/experiments/run_kartasalo_test3.sh
set -u
cd "${VREG_ROOT:-$HOME/vesselreg}" || exit 1
PY=${VREG_PY:-"venv/bin/python -I"}
SRC=public_data/kartasalo2018/extracted_partial/Data_to_IDA
D=kartasalo/liver_test3
echo "[kata_t3] start $(date)"
$PY -I scripts/kartasalo_prep.py --src $SRC --set liver --out $D --observer 1 --workers 3 --limit 3 2>&1 | tail -5 || exit 1
ls $D | head; ls $D/lm_1
echo "[kata_t3] run_fresh N=3 (W=$W)"
W=4 bash scripts/run_fresh.sh $D 3 2>&1 | tail -15
echo "[kata_t3] export done? $(ls $D/export_2048 2>/dev/null | grep -c '^sec_[0-9]*\.png$') 片; grids: $(ls $D/stack_gw/grids 2>/dev/null | wc -l)"
echo "[kata_t3] landmark 图同网格导出"
$PY -I export_stack.py --data $D/lm_1 --grids $D/stack_gw/grids --out $D/export_2048_lm1 --size 2048 --workers 4 2>&1 | tail -3
ls $D/export_2048_lm1 2>/dev/null | head
echo "[kata_t3] 导出的 landmark 图灰度级检查"
$PY -I - <<'EOF'
import numpy as np, cv2, glob
for p in sorted(glob.glob("kartasalo/liver_test3/export_2048_lm1/sec_*.png")):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        print(p, "READ FAIL"); continue
    v, c = np.unique(im, return_counts=True)
    top = sorted(zip(c.tolist(), v.tolist()), reverse=True)[:8]
    lv = [x for x in (35, 60, 85, 110, 135, 160, 185, 210) if ((im.astype(int) - x).__abs__() <= 6).sum() > 20]
    print(p.split("/")[-1], im.shape, "levels present:", lv, "top values:", [(int(a), int(b)) for a, b in top])
EOF
echo "[kata_t3] done $(date)"
