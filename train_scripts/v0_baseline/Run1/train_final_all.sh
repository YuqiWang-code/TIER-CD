#!/usr/bin/env bash
# Run1 定稿组合 C1：四个数据集顺序训练（strict，seed 42）。
# 组合由 P0 结果决定，通过 C1_FLAGS 覆盖：
#   C1_FLAGS="--loss-type softmax --aug strong --tfm-mode diff_mean --deep-supervision --cutmix-prob 0"
set -euo pipefail
cd "$(dirname "$0")"
ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline
EXP=${EXP:-C1}
SEED=${SEED:-42}
FLAGS=${C1_FLAGS:---loss-type softmax --aug strong --tfm-mode diff_mean --deep-supervision}

port=29531
for ds in LEVIR WHU SYSU CDD; do
  lower=$(printf '%s' "$ds" | tr '[:upper:]' '[:lower:]')
  out="$ROOT/Run1_${EXP}_${lower}_seed${SEED}_strict/$ds"
  mkdir -p "$out"
  echo "===== $(date '+%F %T') start $ds ($EXP, port $port) ====="
  PORT="$port" bash train_one.sh "$EXP" "$ds" "$SEED" $FLAGS 2>&1 | tee "$out/console.log"
  port=$((port + 1))
  echo "===== $(date '+%F %T') done $ds ====="
done
echo "[all done] $(date '+%F %T')"
