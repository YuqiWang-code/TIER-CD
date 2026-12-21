#!/usr/bin/env bash
# summarize.sh
#
# Emit the Run5 stage report (default STAGE=screen) on CPU:
#   $OUTPUT_ROOT/v1_tier/Run5_<STAGE>_report.json
# Uses the plan gates: performance (F1 +0.50pp vs B, IoU positive, Tail20 >= B-0.30pp),
# vs_control (+0.20pp vs max control; joint arm uses per-arm -0.10pp tolerance) and
# delivery_six_metrics_all_positive.  Never requires or touches test.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

stage="${STAGE:-screen}"
if [[ ! "$stage" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid STAGE (expected A-Za-z0-9_-): '$stage'" >&2
  exit 2
fi
report="${REPORT:-$OUTPUT_ROOT/$VERSION/Run5_${stage}_report.json}"

log "[summary] stage=$stage plan=$PLAN report=$report"
"$PY" "$PROJECT_ROOT/tools/summarize_v5_val.py" \
  --plan "$PLAN" \
  --output-root "$OUTPUT_ROOT" \
  --stage "$stage" \
  --report "$report" \
  --emit-stage
exit 0
