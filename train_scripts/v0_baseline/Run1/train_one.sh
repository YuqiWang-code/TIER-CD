#!/usr/bin/env bash
# 单个 Run1 实验：bash train_one.sh <EXP> <DATASET> [SEED] [额外 train.py 参数...]
# 输出：outputs/v0_baseline/Run1_<exp>_<dataset>_seed<seed>_strict/<DATASET>/
# 权重：checkpoints/v0_baseline/Run1_<exp>_<dataset>_seed<seed>_strict/<DATASET>/
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd

EXP=${1:?EXP, e.g. L1}
DATASET=${2:?DATASET: LEVIR | WHU | SYSU | CDD}
SEED=${3:-42}
PORT=${PORT:-29521}
# 单卡/多卡可配：NPROC 进程数，GPUS 可见卡号（如 1 = 只用 GPU1，单卡 batch16）。
# 默认保持任务书双卡协议；显式单卡时 world_size=1，BN 统计与 2x8 略有差异。
NPROC=${NPROC:-2}
if [ -n "${GPUS:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

ROOT=/home/yqwang/projects/TIER-CD
LOWER=$(printf '%s' "$DATASET" | tr '[:upper:]' '[:lower:]')
RUN="Run1_${EXP}_${LOWER}_seed${SEED}_strict"

cd "$ROOT"
exec torchrun --nproc_per_node="$NPROC" --master_port="$PORT" -- models/train.py \
  --dataset "$DATASET" \
  --version v0_baseline \
  --run "$RUN" \
  --protocol strict \
  --seed "$SEED" \
  --workers 8 \
  --eval-workers 4 \
  --eval-batch-size 8 \
  "${@:4}"
