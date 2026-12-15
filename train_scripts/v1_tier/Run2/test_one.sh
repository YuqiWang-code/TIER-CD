#!/usr/bin/env bash
# test_one.sh <RUN> <DATASET> <CKPT> <SHA256>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run=${1:?RUN}; ds=${2:?DATASET}; ck=${3:?CKPT}; hash=${4:?SHA256}
canonical=$(canonical_ds "$ds")
python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-entry "$run" "$ds" "$ck" "$hash"
printf '%s  %s\n' "$hash" "$ck" | sha256sum -c -
out="$OUTROOT/v1_tier/$run/$canonical/test_metrics.json"
lock_gpu
if [[ -f "$out" ]]; then
  python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$out"
  exit 0
fi
# Keep an interrupted test artifact for investigation, rather than silently overwrite.
tmp="${out%.json}.pending.json"
[[ ! -e "$tmp" ]] || { echo "Pending test needs validation: $tmp" >&2; exit 3; }
python models/test.py --dataset "$ds" --version v1_tier --checkpoint "$ck" \
  --split test --data-root "$DATAROOT" --eval-batch-size 8 --workers 4 --crop-size 256 \
  --verify-deploy --output "$tmp"
python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$tmp"
mv "$tmp" "$out"
python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$out" --apply
