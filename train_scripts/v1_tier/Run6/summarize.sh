#!/usr/bin/env bash
# summarize.sh
#
# Emit the Run6 stage report on CPU (default STAGE=main):
#   $OUTPUT_ROOT/v1_tier/Run6_<STAGE>_report.json
# Uses the Run6 plan gates (performance per dataset, six-metric all-positive,
# per-dataset module contribution I-B / E-B / ALL-E / ALL-I + interaction).
# Never requires or touches the test split.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

stage="${STAGE:-main}"
if [[ ! "$stage" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid STAGE (expected A-Za-z0-9_-): '$stage'" >&2
  exit 2
fi
report="${REPORT:-$OUTPUT_ROOT/$VERSION/Run6_${stage}_report.json}"

log "[summary] stage=$stage plan=$PLAN report=$report"
"$PY" "$PROJECT_ROOT/tools/summarize_v6_val.py" \
  --plan "$PLAN" \
  --output-root "$OUTPUT_ROOT" \
  --stage "$stage" \
  --report "$report" \
  --emit-stage
exit 0
