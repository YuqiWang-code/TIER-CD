#!/usr/bin/env bash
# train_screen.sh
#
# Manual Run5 stage driver on GPU1 (equivalent to tools/queue_run5.py run):
#   - requires APPROVED=1 and plan[/stages/<STAGE>/approved] == true
#   - serializes on the GPU1 lock and runs arms in plan order
#   - per arm: train_one.sh <arm> <seed> -> diagnose_one.sh <arm> <seed>
#     (best, last, and diagnostic epoch checkpoints if present)
#   - then summarize.sh -> $OUTPUT_ROOT/v1_tier/Run5_<STAGE>_report.json
# Fails fast: the first failing step is appended to
#   $OUTPUT_ROOT/v1_tier/Run5_logs/Run5_<STAGE>_failures.log and exits nonzero.
# STAGE defaults to screen; module/controls stages can be run the same way
# after their plan stages are approved.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

stage="${STAGE:-screen}"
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

LOG_DIR="$OUTPUT_ROOT/$VERSION/Run5_logs"
FAILURE_LOG="$LOG_DIR/Run5_${stage}_failures.log"
mkdir -p "$LOG_DIR"

record_failure() {
  local step="$1" detail="$2" rc="$3"
  printf '[%s] FAILED step=%s rc=%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$step" "$rc" "$detail" >> "$FAILURE_LOG"
  echo "ERROR: Run5 ${stage} failed at step=$step rc=$rc ($detail); see $FAILURE_LOG" >&2
}

if ! arm_lines="$(run_python - "$PLAN" "$stage" "$SEED" <<'PY'
import json
import sys

plan_path, stage, default_seed = sys.argv[1:4]
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("schema") != "run5-plan-1":
    print(f"ERROR: plan schema={plan.get('schema')!r} != run5-plan-1", file=sys.stderr)
    sys.exit(1)
if plan.get("gpu") != 1:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != 1", file=sys.stderr)
    sys.exit(1)
entry = (plan.get("stages") or {}).get(stage)
if not isinstance(entry, dict) or entry.get("approved") is not True:
    print(f"ERROR: plan stage {stage!r} is not approved", file=sys.stderr)
    sys.exit(1)
arms = entry.get("arms") or []
if not arms:
    print(f"ERROR: plan stage {stage!r} has no arms", file=sys.stderr)
    sys.exit(1)
for item in arms:
    if not isinstance(item, dict):
        print(f"ERROR: invalid {stage} arm entry: {item!r}", file=sys.stderr)
        sys.exit(1)
    arm = str(item.get("arm") or "").strip()
    if not arm:
        print(f"ERROR: empty arm name in {stage}: {item!r}", file=sys.stderr)
        sys.exit(1)
    seed = int(item.get("seed", default_seed))
    print(f"{arm}\t{seed}")
PY
)"; then
  echo "ERROR: failed to read ${stage} arms from plan: $PLAN" >&2
  exit 7
fi
if [[ -z "$arm_lines" ]]; then
  echo "ERROR: plan stage '${stage}' has no arms: $PLAN" >&2
  exit 7
fi
mapfile -t ARM_LINES <<< "$arm_lines"

log "[${stage}] start seed=$SEED plan=$PLAN lock=$LOCK"
log "[${stage}] output_root=$OUTPUT_ROOT ckpt_root=$CKPT_ROOT gpu=1 CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

for line in "${ARM_LINES[@]}"; do
  arm="${line%%$'\t'*}"
  arm_seed="${line#*$'\t'}"
  rc=0
  arm_config "$arm" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "arm_config" "arm=$arm" "$rc"
    exit "$rc"
  fi
  log "[${stage}] arm=$arm seed=$arm_seed flags router=$ROUTER ictpd=$ICTPD ecsr=$ECSR need_bank=$NEED_BANK"
  log "[${stage}] arm=$arm stage=train start"
  rc=0
  bash "$SCRIPT_DIR/train_one.sh" "$arm" "$arm_seed" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "train_one" "arm=$arm seed=$arm_seed" "$rc"
    exit "$rc"
  fi
  log "[${stage}] arm=$arm stage=train done"
  log "[${stage}] arm=$arm stage=diagnose start"
  rc=0
  bash "$SCRIPT_DIR/diagnose_one.sh" "$arm" "$arm_seed" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "diagnose_one" "arm=$arm seed=$arm_seed" "$rc"
    exit "$rc"
  fi
  log "[${stage}] arm=$arm stage=diagnose done"
done

log "[${stage}] all arms done; stage=summarize start"
rc=0
STAGE="$stage" bash "$SCRIPT_DIR/summarize.sh" || rc=$?
if [[ "$rc" -ne 0 ]]; then
  record_failure "summarize" "stage=${stage}" "$rc"
  exit "$rc"
fi
report="$OUTPUT_ROOT/$VERSION/Run5_${stage}_report.json"
log "[${stage}] DONE stage=$stage seed=$SEED report=$report"
exit 0
