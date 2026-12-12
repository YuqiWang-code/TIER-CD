#!/usr/bin/env bash
# Run1 定稿测试：对冻结 checkpoint 在 test 上只跑一次（strict 协议），并核验部署权重。
# 用法：bash test_final_all.sh [EXP] [SEED]   默认 EXP=C1 SEED=42
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd "$(dirname "$0")"
ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline
EXP=${1:-C1}
SEED=${2:-42}

port=29551
for ds in LEVIR WHU SYSU CDD; do
  lower=$(printf '%s' "$ds" | tr '[:upper:]' '[:lower:]')
  run="Run1_${EXP}_${lower}_seed${SEED}_strict"
  out="$ROOT/$run/$ds"
  mkdir -p "$out"
  echo "===== $(date '+%F %T') test $ds ($run) ====="
  torchrun --nproc_per_node=2 --master_port="$port" -- models/test.py \
    --dataset "$ds" --version v0_baseline --run "$run" \
    --split test --verify-deploy --eval-batch-size 8 \
    --output "$out/test_metrics.json" 2>&1 | tee "$out/test_console.log"
  port=$((port + 1))
  echo "===== $(date '+%F %T') done $ds ====="
done
echo "[all done] $(date '+%F %T')"
