#!/usr/bin/env bash
# train_screen.sh
#
# Manual Run4 screen driver on GPU1 (equivalent to tools/queue_run4.py run):
#   - requires APPROVED=1 and plan[/stages/screen/approved] == true
#   - serializes on the GPU1 lock and runs arms in plan order (screen: B A I4 E4_POINT E4)
#   - per arm: train_one.sh <arm> <seed> -> diagnose_one.sh <arm> <seed> (best, last)
#   - then summarize.sh -> $OUTPUT_ROOT/v1_tier/Run4_screen_report.json
# Fails fast: the first failing step is appended to
#   $OUTPUT_ROOT/v1_tier/Run4_logs/Run4_screen_failures.log and the script exits nonzero.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ "${APPROVED:-0}" != "1" ]]; then
  echo "screen stage not approved: set APPROVED=1 after plan approval" >&2
  exit 2
fi
require_stage_approved screen "$PLAN" || exit 7

SEED="${SEED:-42}"
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer: $SEED" >&2
  exit 2
fi

lock_gpu1

LOG_DIR="$OUTPUT_ROOT/$VERSION/Run4_logs"
FAILURE_LOG="$LOG_DIR/Run4_screen_failures.log"
mkdir -p "$LOG_DIR"

record_failure() {
  local step="$1" detail="$2" rc="$3"
  printf '[%s] FAILED step=%s rc=%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$step" "$rc" "$detail" >> "$FAILURE_LOG"
  echo "ERROR: Run4 screen failed at step=$step rc=$rc ($detail); see $FAILURE_LOG" >&2
}

if ! arm_lines="$(run_python - "$PLAN" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("gpu") != 1:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != 1", file=sys.stderr)
    sys.exit(1)
entry = (plan.get("stages") or {}).get("screen")
if not isinstance(entry, dict) or entry.get("approved") is not True:
    print("ERROR: plan stage 'screen' is not approved", file=sys.stderr)
    sys.exit(1)
arms = entry.get("arms") or []
if not arms:
    print("ERROR: plan stage 'screen' has no arms", file=sys.stderr)
    sys.exit(1)
for item in arms:
    arm = item.get("arm") if isinstance(item, dict) else item
    if not isinstance(arm, str) or not arm.strip():
        print(f"ERROR: invalid screen arm entry: {item!r}", file=sys.stderr)
        sys.exit(1)
    print(arm.strip())
PY
)"; then
  echo "ERROR: failed to read screen arms from plan: $PLAN" >&2
  exit 7
fi
if [[ -z "$arm_lines" ]]; then
  echo "ERROR: plan stage 'screen' has no arms: $PLAN" >&2
  exit 7
fi
mapfile -t ARMS <<< "$arm_lines"

log "[screen] start seed=$SEED arms=${ARMS[*]} plan=$PLAN lock=$LOCK"
log "[screen] output_root=$OUTPUT_ROOT ckpt_root=$CKPT_ROOT gpu=1 CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

for arm in "${ARMS[@]}"; do
  rc=0
  arm_config "$arm" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "arm_config" "arm=$arm" "$rc"
    exit "$rc"
  fi
  log "[screen] arm=$arm seed=$SEED flags router=$ROUTER ictpd=$ICTPD ecsr=$ECSR need_bank=$NEED_BANK need_stats=$NEED_STATS"
  log "[screen] arm=$arm stage=train start"
  rc=0
  bash "$SCRIPT_DIR/train_one.sh" "$arm" "$SEED" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "train_one" "arm=$arm seed=$SEED" "$rc"
    exit "$rc"
  fi
  log "[screen] arm=$arm stage=train done"
  log "[screen] arm=$arm stage=diagnose start"
  rc=0
  bash "$SCRIPT_DIR/diagnose_one.sh" "$arm" "$SEED" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    record_failure "diagnose_one" "arm=$arm seed=$SEED" "$rc"
    exit "$rc"
  fi
  log "[screen] arm=$arm stage=diagnose done"
done

log "[screen] all arms done; stage=summarize start"
rc=0
bash "$SCRIPT_DIR/summarize.sh" || rc=$?
if [[ "$rc" -ne 0 ]]; then
  record_failure "summarize" "stage=${STAGE:-screen}" "$rc"
  exit "$rc"
fi
report="$OUTPUT_ROOT/$VERSION/Run4_${STAGE:-screen}_report.json"
log "[screen] DONE arms=${ARMS[*]} seed=$SEED report=$report"
exit 0
