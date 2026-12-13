#!/usr/bin/env bash
# Run1 阶段三：用冻结配方在 LEVIR/WHU/CDD 上各补一次 strict C1（seed42）。
# SYSU seed42 复用阶段二/阶段一已完成的 C1 run，不重训。
#
# 用法（C1_FLAGS 必须显式给出，禁止默认四项全开）：
#   C1_FLAGS="--tfm-mode diff_mean --aug strong --loss-type hinge" \
#     bash train_scripts/v0_baseline/Run1/train_final_all.sh
#   C1_FLAGS="--tfm-mode diff_mean --aug strong --loss-type softmax --deep-supervision" ...
# 说明：脚本只跑训练，每轮内部评估 val；不生成 test_metrics.json。
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd "$(dirname "$0")"
REPO_ROOT=$(cd ../../.. && pwd)
cd "$REPO_ROOT"

if [ -z "${C1_FLAGS:-}" ]; then
  echo "ERROR: C1_FLAGS 未设置。阶段三必须显式传入阶段二冻结的配方。" >&2
  echo "  例：C1_FLAGS=\"--tfm-mode diff_mean --aug strong --loss-type hinge\"" >&2
  exit 2
fi
if printf '%s' "$C1_FLAGS" | grep -q '^--loss-type softmax.*--deep-supervision\|^--deep-supervision.*--loss-type softmax'; then
  echo "NOTE: 请再次核对：只有 B2/B3 通过才允许 softmax / deep-supervision。" >&2
fi

ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline
EXP=${EXP:-C1}
SEED=${SEED:-42}
port=29531

for ds in LEVIR WHU CDD; do
  lower=$(printf '%s' "$ds" | tr '[:upper:]' '[:lower:]')
  run="Run1_${EXP}_${lower}_seed${SEED}_strict"
  if [ -f "$ROOT/$run/$ds-CD-256/summary.json" ]; then
    echo "===== skip $ds: $run 已完成 ====="
    continue
  fi
  if [ -d "$ROOT/$run/$ds-CD-256" ] || [ -d "/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/$run/$ds-CD-256" ]; then
    echo "ERROR: $run 目录已存在但未完成；拒绝覆盖旧 run，请换 run 名或人工核查。" >&2
    exit 3
  fi
  echo "===== $(date '+%F %T') start $ds ($EXP, port $port) ====="
  PORT="$port" bash train_scripts/v0_baseline/Run1/train_one.sh "$EXP" "$ds" "$SEED" $C1_FLAGS --resume none
  port=$((port + 1))
  echo "===== $(date '+%F %T') done $ds ====="
done
echo "[all done] $(date '+%F %T')"
