#!/usr/bin/env bash
# Run1 正式 test：只读取已提交的冻结清单，对每个冻结 best checkpoint 在 test 上跑一次。
# 默认只测 role=C1；ROLE=R0 可测同协议 R0 对照。已存在且非空的 test_metrics.json 默认复用。
#
# 用法：
#   bash train_scripts/v0_baseline/Run1/test_final_all.sh
#   ROLE=R0 GPU=1 bash .../test_final_all.sh
#   FORCE=1 bash .../test_final_all.sh          # 显式重测（谨慎，可能改变已公开 test）
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd "$(dirname "$0")"
REPO_ROOT=$(cd ../../.. && pwd)
cd "$REPO_ROOT"

FREEZE=${FREEZE_JSON:-docs/v0_baseline/Run1_C1_freeze.json}
ROLE=${ROLE:-C1}
GPU=${GPU:-0}
ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline

if [ ! -f "$FREEZE" ]; then
  echo "ERROR: 冻结清单不存在：$FREEZE（先完成并提交 Run1_C1_freeze.json，再测 test）" >&2
  exit 2
fi
if [ "$ROLE" = "C1" ] && [ ! -f docs/v0_baseline/Run1_C1_freeze.json ]; then
  echo "ERROR: 禁止在冻结清单缺失时测 C1。" >&2
  exit 2
fi

mapfile -t ROWS < <(python - "$FREEZE" "$ROLE" <<'PY'
import json
import sys

freeze_path, role = sys.argv[1], sys.argv[2]
with open(freeze_path, encoding="utf-8") as f:
    d = json.load(f)
if d.get("protocol") != "strict" or int(d.get("input_size", 0)) != 256:
    raise SystemExit("freeze manifest must record protocol=strict and input_size=256")
rows = [e for e in d.get("checkpoints", []) if e.get("role", "C1") == role]
if not rows:
    raise SystemExit(f"no checkpoints with role={role} in {freeze_path}")
for e in rows:
    print("|".join([e["run"], e["dataset"], e["checkpoint"]]))
PY
)

if [ "${#ROWS[@]}" -eq 0 ]; then
  echo "ERROR: 冻结清单中没有 role=$ROLE 的条目。" >&2
  exit 2
fi

port=29551
for row in "${ROWS[@]}"; do
  IFS='|' read -r run ds ckpt <<< "$row"
  if [ ! -f "$ckpt" ]; then
    echo "ERROR: checkpoint 不存在：$ckpt" >&2
    exit 4
  fi
  out="$ROOT/$run/$ds/test_metrics.json"
  if [ -s "$out" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "===== skip $run [$ds]: test_metrics.json 已存在（FORCE=1 可重测）====="
    continue
  fi
  mkdir -p "$(dirname "$out")"
  echo "===== $(date '+%F %T') test $ds ($run) ====="
  CUDA_VISIBLE_DEVICES="$GPU" python models/test.py \
    --dataset "$ds" --checkpoint "$ckpt" --split test \
    --verify-deploy --eval-batch-size 8 --output "$out" \
    2>&1 | tee "$(dirname "$out")/test_console_single.log"
  port=$((port + 1))
  echo "===== $(date '+%F %T') done $ds ====="
done
echo "[all done] $(date '+%F %T')"
