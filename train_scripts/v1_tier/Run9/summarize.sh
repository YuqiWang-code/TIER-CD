#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
stage="${STAGE:-main}"
if [[ "${1:-}" == main ]]; then stage="$1"; shift; fi
exec "$PY" "$PROJECT_ROOT/tools/summarize_v9_val.py" --plan "$PLAN" --stage "$stage" \
    --output-root "$OUTPUT_ROOT" --report "$OUTPUT_ROOT/v1_tier/Run9_main_report.json" --emit-stage "$@"
