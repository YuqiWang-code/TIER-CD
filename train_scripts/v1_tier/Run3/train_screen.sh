#!/usr/bin/env bash
# train_screen.sh: Run3 pre-registered screen on SYSU seed 42:
# B -> I3_ARCH -> E3_WEIGHT -> I3 -> E3, each followed by diagnostics (best,
# last, epoch010, epoch030, epoch059) and the screen report.
# Requires APPROVED=1 and plan screen.approved=true.  Per-arm failures are
# recorded in Run3_screen_failures.log and the loop continues with independent
# arms; a report emit is attempted at the end and the script exits nonzero if
# anything failed.  Use the GPU1 queue controller instead for scheduled runs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ ${APPROVED:-0} == 1 ]] || { echo "Refused: set APPROVED=1 for Run3 screen training" >&2; exit 2; }
require_stage_approved screen "$PLAN" Run3 || exit 7
require_queue_gpu1 || exit 2
bash "$D/prepare_bank.sh" SYSU --check-only

FAIL_LOG="$OUTROOT/_reports/v1_tier/Run3_screen_failures.log"
mkdir -p "$(dirname "$FAIL_LOG")" "$REPORT_DIR"
failed=0
record_failure() {
  local msg=$1
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$msg" | tee -a "$FAIL_LOG" >&2
  failed=1
}

for arm in B I3_ARCH E3_WEIGHT I3 E3; do
  run=$(run_name "$arm" SYSU 42)
  echo "[screen] === arm=$arm run=$run ==="
  if ! bash "$D/train_one.sh" "$arm" SYSU 42; then
    record_failure "train_failed arm=$arm run=$run"
    continue
  fi
  for kind in best last epoch010 epoch030 epoch059; do
    if ! bash "$D/diagnose_one.sh" "$arm" SYSU 42 "$kind"; then
      record_failure "diagnose_failed arm=$arm run=$run kind=$kind"
    fi
  done
done

report="$REPORT_DIR/Run3_screen_report.json"
if ! python tools/summarize_v3_val.py --stage screen --output-root "$OUTROOT" --plan "$PLAN" --report "$report"; then
  record_failure "summarize_failed stage=screen report=$report"
fi
echo "[screen] report=$report failures_log=$FAIL_LOG failed=$failed"
exit "$failed"
