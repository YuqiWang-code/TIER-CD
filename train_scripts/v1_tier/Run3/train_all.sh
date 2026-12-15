#!/usr/bin/env bash
# train_all.sh: approved cross-dataset runs only (requires cross stage approval
# and evidence; requires APPROVED=1).  Uses the GPU1 queue for parallel runs if
# desired, or runs serially here.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ ${APPROVED:-0} == 1 ]] || { echo "Refused: set APPROVED=1 after approving the Run3 cross stage" >&2; exit 2; }
require_stage_approved cross "$PLAN" Run3 || exit 7
require_queue_gpu1 || exit 2
items=$(python tools/summarize_v3_val.py --plan "$PLAN" --emit-stage cross)
if [[ -z "${items//[$'\t\r\n ']/}" ]]; then
  echo "[cross] No approved pending cross-dataset runs" >&2
  exit 0
fi
while IFS=$'\t' read -r arm ds seed; do
  [[ -z "$arm" ]] && continue
  arm_config "$arm" || exit 2
  if needs_bank; then
    bash "$D/prepare_bank.sh" "$ds" --check-only
  fi
  bash "$D/train_one.sh" "$arm" "$ds" "$seed"
  bash "$D/diagnose_one.sh" "$arm" "$ds" "$seed" all
done <<< "$items"

report="$REPORT_DIR/Run3_cross_report.json"
python tools/summarize_v3_val.py --stage cross --output-root "$OUTROOT" --plan "$PLAN" --report "$report"
echo "[cross] report=$report"
