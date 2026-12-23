#!/bin/bash
# Fairdata 单文件包下载, 第 $1 路 (token 一次性, 一个 token 只能一条活跃连接; 不支持 Range, 不能续传).
# 用法: sbatch ... slurm/fairdata_dl_n.sh <n>   读 public_data/kartasalo2018/token_<n>.txt → run_<n>.zip
# v2 (2026-12-21 17:00): 失败时保留残包 partial_<n>_<时间>.zip (用 scripts/zip_partial_extract.py 解出完整条目), 不再删除.
#   4 次完整尝试全部在 13 min – 2 h 内被服务器干净断流, 残包里可能有完整的肝 47 片 (~16 GB 在内层 zip 前部).
n=${1:?need run index}
cd ~/vesselreg/public_data/kartasalo2018 || exit 1
URL="$(cat token_$n.txt)"
OUT="run_$n.zip"
# 2026-12-23: 外层 zip 实际 63804636610 字节 (元数据里的 63791584499 是内层 zip 的解压大小), 改为结构校验而不是字节数
EXPECTED=63804636610
PY=${VREG_PY:-$HOME/vesselreg/venv/bin/python}
echo "start run $n $(date '+%F %T') on $(hostname)"
wget --tries=1 --timeout=180 -O "$OUT" "$URL" > wget_$n.log 2>&1 &
WPID=$!
sleep 60
while kill -0 $WPID 2>/dev/null; do
  sz=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
  echo "$(date '+%F %T') run=$n $sz bytes ($(( sz * 1000 / EXPECTED )) permille)" >> progress.log
  sleep 600
done
wait $WPID; rc=$?
sz=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
echo "end run $n $(date '+%F %T') rc=$rc size=$sz expected=$EXPECTED"
tail -2 wget_$n.log
zip_ok() { $PY -I -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); i = z.infolist(); assert i and all(x.compress_type in (0, 8) for x in i); print('zip entries', len(i), 'first', i[0].filename, i[0].compress_size, i[0].file_size)" "$1" 2>&1; }
if [ "$rc" -eq 0 ] && [ "$sz" -eq "$EXPECTED" -o "$sz" -gt 63000000000 ] && zip_ok "$OUT"; then
  echo "run $n $(date '+%F %T')" >> DONE.flag
  mv "$OUT" "c76335fa-cdcf-4ddc-ab1c-1882bad82861_dszblz1l.zip" 2>/dev/null || mv "$OUT" "done_$n.zip"
  md5sum c76335fa-cdcf-4ddc-ab1c-1882bad82861_dszblz1l.zip done_$n.zip 2>/dev/null > md5.txt
  # 成功后取消其它各路, 释放节点
  for j in $(squeue -u kongyan -h -n fd_dl -o "%i"); do [ "$j" != "$SLURM_JOB_ID" ] && scancel "$j"; done
else
  echo "run $n rc=$rc size=$sz $(date '+%F %T')" >> FAILED.flag
  # 保留残包 (流式解压工具按完整条目解出)
  mv -f "$OUT" "partial_${n}_$(date '+%m%d_%H%M').zip"
fi
