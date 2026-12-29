#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
case "${1:-}" in
    main|extension|raw) STAGE="$1"; shift ;;
esac
exec "$PY" "$PROJECT_ROOT/tools/summarize_v10_val.py" --plan "$PLAN" --stage "$STAGE" \
    --output-root "$OUTPUT_ROOT" --report "$OUTPUT_ROOT/v1_tier/Run10_${STAGE}_report.json" --emit-stage "$@"
