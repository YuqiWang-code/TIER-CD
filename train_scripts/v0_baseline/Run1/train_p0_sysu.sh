#!/usr/bin/env bash
# Run1 P0：在 SYSU 上依次跑 R0 / L1 / A1 / T1（strict，seed 42）
# 每个实验 200 epochs（train.py 默认），按顺序串行，避免抢显存。
set -euo pipefail
cd "$(dirname "$0")"
ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline

run() {
  local exp=$1; shift
  local port=$1; shift
  local out="$ROOT/Run1_${exp}_sysu_seed42_strict/SYSU"
  mkdir -p "$out"
  echo "===== $(date '+%F %T') start $exp (port $port) ====="
  PORT="$port" bash train_one.sh "$exp" SYSU 42 "$@" 2>&1 | tee "$out/console.log"
  echo "===== $(date '+%F %T') done $exp ====="
}

run R0 29521
run L1 29522 --loss-type softmax
run A1 29523 --aug strong
run T1 29524 --tfm-mode diff_mean

echo "[all done] $(date '+%F %T')"
