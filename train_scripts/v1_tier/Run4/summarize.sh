#!/usr/bin/env bash
# summarize.sh
#
# Emit the Run4 stage report (default STAGE=screen) on CPU:
#   $OUTPUT_ROOT/v1_tier/Run4_<STAGE>_report.json
# Calls tools/summarize_v4_val.py with --output-root = parent tier root and
# --emit-stage (store_true flag) so the candidate next-stage decision is printed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

stage="${STAGE:-screen}"
if [[ -z "$stage" ]] || [[ "$stage" =~ [^A-Za-z0-9_-] ]]; then
  echo "Invalid STAGE (expected A-Za-z0-9_-): '$stage'" >&2
  exit 2
fi

report="$OUTPUT_ROOT/$VERSION/Run4_${stage}_report.json"
tool="$PROJECT_ROOT/tools/summarize_v4_val.py"
if [[ ! -f "$tool" ]]; then
  echo "ERROR: missing tool: $tool" >&2
  exit 4
fi
mkdir -p "$(dirname "$report")"

log "[summarize] plan=$PLAN output_root=$OUTPUT_ROOT stage=$stage report=$report"
if ! "$PY" "$tool" \
    --plan "$PLAN" \
    --output-root "$OUTPUT_ROOT" \
    --stage "$stage" \
    --report "$report" \
    --emit-stage; then
  echo "ERROR: summarize_v4_val.py failed (stage=$stage)" >&2
  exit 5
fi
if [[ ! -f "$report" ]]; then
  echo "ERROR: report not written: $report" >&2
  exit 5
fi
log "[summarize] report written: $report"
exit 0
