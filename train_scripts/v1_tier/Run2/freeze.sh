#!/usr/bin/env bash
# freeze.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Requires explicit freeze approval' >&2; exit 2; }
python tools/build_v2_freeze.py --plan "$PLAN" --manifest "$MANIFEST" \
  --output-root "$OUTROOT" --ckpt-root "$CKROOT" --data-root "$DATAROOT" --apply
