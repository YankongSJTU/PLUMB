#!/bin/bash
# 为每个已有的 token_<n>.txt 提交一路下载 (cpu 分区 1 核, 3 天时限; 时限要一次给足, 运行中不能改).
# 用法 (登录节点 ~/vesselreg): bash slurm/fairdata_launch.sh 4 5 6 7
# token 文件: public_data/kartasalo2018/token_<n>.txt (一行 URL). 先检查文件存在且非空, 再提交.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
for n in "$@"; do
  f=public_data/kartasalo2018/token_$n.txt
  if [ ! -s "$f" ] || ! grep -q "^https://download.fairdata.fi" "$f"; then
    echo "token_$n.txt 缺失或不是 fairdata 下载链接, 跳过"; continue
  fi
  if squeue -u kongyan -h -n "fd_dl$n" -o %i | grep -q .; then
    echo "run $n 已在队列"; continue
  fi
  sbatch --job-name="fd_dl$n" --partition=cpu --cpus-per-task=1 --time=3-00:00:00 \
      --output=logs/%x-%j.out --error=logs/%x-%j.err \
      slurm/fairdata_dl_n.sh "$n"
done
sleep 2
squeue -u kongyan -h -o "%i %j %T %M %R" | grep fd_dl
