#!/usr/bin/env bash
# 在 GPU1 上并行启动互不依赖的 baseline 训练（不做 test）。
#
# 阶段一 B1/B2/B3 有决策依赖，必须串行；这里并行的是后续阶段无论如何都需要的
# 对照实验：
#   - SYSU R0 seed43/44（阶段二配对用）
#   - LEVIR/WHU/CDD R0 seed42（阶段三 strict 对照用）
#
# 每个 job 独立端口、独立 run 目录；已存在目录则跳过，避免覆盖。
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd

ROOT=/home/yqwang/projects/TIER-CD
OUT=/home/yqwang/outputs/TIER-CD/v0_baseline
LOGDIR="$OUT/parallel_logs"
mkdir -p "$LOGDIR"
cd "$ROOT"

start() {
  local name=$1 port=$2
  shift 2
  if [ -d "$OUT/$name" ]; then
    echo "skip  $name (exists)"
    return 0
  fi
  PORT="$port" GPUS=1 NPROC=1 setsid nohup bash train_scripts/v0_baseline/Run1/train_one.sh "$@" \
    > "$LOGDIR/$name.log" 2>&1 &
  echo "start $name pid=$! port=$port"
}

# 阶段二：SYSU 对照 seed43/44（R0 配方）
start Run1_R0_sysu_seed43_strict 29601 R0 SYSU 43 --tfm-mode diff_mean --aug basic --loss-type hinge --resume none
start Run1_R0_sysu_seed44_strict 29602 R0 SYSU 44 --tfm-mode diff_mean --aug basic --loss-type hinge --resume none

# 阶段三：三数据集 R0 对照 seed42（strict val）
start Run1_R0_levir_seed42_strict 29603 R0 LEVIR 42 --tfm-mode diff_mean --aug basic --loss-type hinge --resume none
start Run1_R0_whu_seed42_strict   29604 R0 WHU   42 --tfm-mode diff_mean --aug basic --loss-type hinge --resume none
start Run1_R0_cdd_seed42_strict   29605 R0 CDD   42 --tfm-mode diff_mean --aug basic --loss-type hinge --resume none

echo "all launches submitted; logs: $LOGDIR"
