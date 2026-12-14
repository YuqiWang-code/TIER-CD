#!/usr/bin/env bash
# Run1 阶段二/三的真实 R0 对照（train.py 默认配方 = concat TFM + basic aug + hinge）。
#
# 背景：2026-12-13 的 launch_parallel_gpu1.sh 把五个 run 命名为 R0，却传了
# --tfm-mode diff_mean（C1 配方）。那些 run 已用 tools/run1_relabel.py 改名为 C1_*；
# 真正的 R0 对照（阶段二 SYSU seed43/44、阶段三 LEVIR/WHU/CDD seed42）由本脚本补齐。
#
# 不传任何配方参数，确保与任务书 `bash train_one.sh R0 <DS> <seed> --resume none` 一致。
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd

ROOT=/home/yqwang/projects/TIER-CD
OUT=/home/yqwang/outputs/TIER-CD/v0_baseline
LOGDIR="$OUT/parallel_logs"
mkdir -p "$LOGDIR"
cd "$ROOT"

start() {
  local name=$1 gpu=$2 port=$3
  shift 3
  if [ -d "$OUT/$name" ]; then
    echo "skip  $name (exists)"
    return 0
  fi
  PORT="$port" GPUS="$gpu" NPROC=1 setsid nohup bash train_scripts/v0_baseline/Run1/train_one.sh "$@" \
    > "$LOGDIR/$name.log" 2>&1 &
  echo "start $name gpu=$gpu pid=$! port=$port"
}

# GPU0：SYSU43（最慢）+ LEVIR + WHU
start Run1_R0_sysu_seed43_strict 0 29611 R0 SYSU 43 --resume none
start Run1_R0_levir_seed42_strict 0 29612 R0 LEVIR 42 --resume none
start Run1_R0_whu_seed42_strict   0 29613 R0 WHU   42 --resume none

# GPU1：SYSU44 + CDD
start Run1_R0_sysu_seed44_strict 1 29614 R0 SYSU 44 --resume none
start Run1_R0_cdd_seed42_strict  1 29615 R0 CDD  42 --resume none

echo "all launches submitted; logs: $LOGDIR"
