#!/usr/bin/env bash
# train_confirm.sh <controls|seeds|joint>
# Runs only the approved pending runs emitted by the Run3 plan tool for the
# stage; the stage must be approved and carry evidence.  Requires APPROVED=1.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ ${APPROVED:-0} == 1 ]] || { echo "Refused: set APPROVED=1 after approving the Run3 validation stage" >&2; exit 2; }
stage=${1:?controls|seeds|joint}
case "$stage" in controls|seeds|joint) ;; *) echo "stage must be controls, seeds or joint: $stage" >&2; exit 2 ;; esac
require_stage_approved "$stage" "$PLAN" Run3 || exit 7
require_queue_gpu1 || exit 2

# TSV: arm, dataset key, seed; only approved pending runs.
items=$(python tools/summarize_v3_val.py --plan "$PLAN" --emit-stage "$stage")
if [[ -z "${items//[$'\t\r\n ']/}" ]]; then
  echo "[confirm] No approved pending $stage runs" >&2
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

report="$REPORT_DIR/Run3_${stage}_report.json"
python tools/summarize_v3_val.py --stage "$stage" --output-root "$OUTROOT" --plan "$PLAN" --report "$report"
echo "[confirm] stage=$stage report=$report"
