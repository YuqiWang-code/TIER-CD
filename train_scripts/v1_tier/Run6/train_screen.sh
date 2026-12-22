#!/usr/bin/env bash
# train_screen.sh
#
# Manual Run6 stage driver on the plan's physical GPU (serial equivalent of
# tools/queue_run6.py):
#   - requires APPROVED=1 and plan[/stages/<STAGE>/approved] == true
#   - serializes on the per-GPU lock and runs arms in plan order
#   - per arm: train_one.sh <arm_id> <seed> -> diagnose_one.sh <arm_id> all <seed>
#   - then summarize.sh -> $OUTPUT_ROOT/v1_tier/Run6_<STAGE>_report.json
# Fails fast: the first failing step is appended to
#   $OUTPUT_ROOT/v1_tier/Run6_logs/Run6_<STAGE>_failures.log and exits nonzero.
# STAGE defaults to main (the only Run6 stage; all 8 arms train after approval).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

stage="${STAGE:-main}"
if [[ ! "$stage" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid STAGE (expected A-Za-z0-9_-): '$stage'" >&2
  exit 2
fi
if [[ "${APPROVED:-0}" != "1" ]]; then
  echo "${stage} stage not approved: set APPROVED=1 after plan approval" >&2
  exit 2
fi
require_stage_approved "$stage" "$PLAN" || exit 7

SEED="${SEED:-42}"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer: $SEED" >&2
  exit 2
fi

lock_gpu1

LOG_DIR="$OUTPUT_ROOT/$VERSION/Run6_logs"
FAILURE_LOG="$LOG_DIR/Run6_${stage}_failures.log"
mkdir -p "$LOG_DIR"

record_failure() {
  local step="$1" detail="$2" rc="$3"
  printf '[%s] FAILED step=%s rc=%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$step" "$rc" "$detail" >> "$FAILURE_LOG"
  echo "ERROR: Run6 ${stage} failed at step=$step rc=$rc ($detail); see $FAILURE_LOG" >&2
}

if ! arm_lines="$(run_python - "$PLAN" "$stage" "$GPU" <<'PY'
import json
import sys

plan_path, stage, gpu_expected = sys.argv[1:4]
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("schema") != "run6-plan-1":
    print(f"ERROR: plan schema={plan.get('schema')!r} != run6-plan-1", file=sys.stderr)
    sys.exit(1)
if str(plan.get("gpu")) != gpu_expected:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != GPU={gpu_expected}", file=sys.stderr)
    sys.exit(1)
entry = (plan.get("stages") or {}).get(stage)
if not isinstance(entry, dict) or entry.get("approved") is not True:
    print(f"ERROR: plan stage {stage!r} is not approved", file=sys.stderr)
    sys.exit(1)
arms = entry.get("arms") or []
if not arms:
    print(f"ERROR: plan stage {stage!r} has no arms", file=sys.stderr)
    sys.exit(1)
ids = {str(a.get("id")) for a in plan.get("arms") or [] if isinstance(a, dict)}
arm_ids = []
for item in arms:
    aid = item.get("id") if isinstance(item, dict) else item
    if not str(aid) or str(aid) not in ids:
        print(f"ERROR: invalid arm id {aid!r} in stage {stage}", file=sys.stderr)
        sys.exit(1)
    arm_ids.append(str(aid))
# Per dataset train baseline B first: diagnose_one.sh needs B best as the shared
# reference checkpoint, so ALL/E/I cannot run before B in the same dataset.
rank = {"B": 0, "I": 1, "E": 2, "ALL": 3}
dataset_order = []
for aid in arm_ids:
    dataset = aid.rsplit("_", 1)[1] if "_" in aid else ""
    if dataset not in dataset_order:
        dataset_order.append(dataset)
arm_ids = sorted(
    arm_ids,
    key=lambda aid: (
        dataset_order.index(aid.rsplit("_", 1)[1] if "_" in aid else ""),
        rank.get(aid.split("_", 1)[0], 99),
    ),
)
for aid in arm_ids:
    print(aid)
PY
)"; then
  echo "ERROR: failed to read ${stage} arm ids from plan: $PLAN" >&2
  exit 7
fi
if [[ -z "$arm_lines" ]]; then
  echo "ERROR: plan stage '${stage}' has no arms: $PLAN" >&2
  exit 7
fi
mapfile -t ARM_IDS <<< "$arm_lines"

log "[${stage}] start seed=$SEED plan=$PLAN lock=$LOCK"
log "[${stage}] output_root=$OUTPUT_ROOT ckpt_root=$CKPT_ROOT gpu=$GPU CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

for arm_id in "${ARM_IDS[@]}"; do
  arm_config "$arm_id" || { record_failure "arm_config" "arm_id=$arm_id" 2; exit 2; }
  log "[${stage}] arm_id=$arm_id arm=$ARM_NAME dataset=$CLI_DATASET ictpd=$ICTPD ecsr=$ECSR"
  log "[${stage}] arm_id=$arm_id stage=train start"
  rc=0
  bash "$SCRIPT_DIR/train_one.sh" "$arm_id" "$SEED" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "train_one" "arm_id=$arm_id seed=$SEED" "$rc"
    exit "$rc"
  fi
  log "[${stage}] arm_id=$arm_id stage=train done"
  log "[${stage}] arm_id=$arm_id stage=diagnose start"
  rc=0
  bash "$SCRIPT_DIR/diagnose_one.sh" "$arm_id" all "$SEED" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "diagnose_one" "arm_id=$arm_id seed=$SEED" "$rc"
    exit "$rc"
  fi
  log "[${stage}] arm_id=$arm_id stage=diagnose done"
done

log "[${stage}] all arms done; stage=summarize start"
rc=0
STAGE="$stage" bash "$SCRIPT_DIR/summarize.sh" || rc=$?
if [[ "$rc" -ne 0 ]]; then
  record_failure "summarize" "stage=${stage}" "$rc"
  exit "$rc"
fi
report="$OUTPUT_ROOT/$VERSION/Run6_${stage}_report.json"
log "[${stage}] DONE stage=$stage seed=$SEED report=$report"
exit 0
