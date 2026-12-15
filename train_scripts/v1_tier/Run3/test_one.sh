#!/usr/bin/env bash
# test_one.sh <RUN> <DATASET> <CKPT> <SHA256>
# Runs strict test-split evaluation for one frozen checkpoint on physical GPU1.
# Refuses checkpoints not in the frozen manifest or with a wrong sha256; never
# overwrites an existing test_metrics.json (validated instead); keeps pending
# artifacts for investigation.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

run=${1:?RUN}; ds=${2:?DATASET}; ck=${3:?CKPT}; hash=${4:?SHA256}
canonical=$(canonical_ds "$ds")
case "$ck$OUTROOT/v1_tier/$run/$canonical" in *_smoke*) echo "Refused: test_one.sh never runs on _smoke paths" >&2; exit 2 ;; esac
[[ -f "$MANIFEST" ]] || { echo "Refused: frozen manifest missing: $MANIFEST (run freeze.sh after approval)" >&2; exit 7; }
[[ -f "$ck" ]] || { echo "Refused: checkpoint missing: $ck" >&2; exit 4; }

python tools/build_v3_freeze.py --manifest "$MANIFEST" --check-entry "$run" "$ds" "$ck" "$hash" || exit 7
printf '%s  %s\n' "$hash" "$ck" | sha256sum -c - || exit 7

out="$OUTROOT/v1_tier/$run/$canonical/test_metrics.json"
mkdir -p "$(dirname "$out")"
lock_run "$run"
lock_gpu

if [[ -f "$out" ]]; then
  python tools/build_v3_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$out"
  echo "[test] existing test_metrics.json validated: $out"
  exit 0
fi
tmp="${out%.json}.pending.json"
[[ ! -e "$tmp" ]] || { echo "Refused: pending test artifact exists, inspect manually: $tmp" >&2; exit 3; }

python models/test.py --dataset "$ds" --version v1_tier --checkpoint "$ck" \
  --split test --data-root "$DATAROOT" --eval-batch-size 8 --workers 4 --crop-size 256 \
  --verify-deploy --output "$tmp"
python tools/build_v3_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$tmp"
mv "$tmp" "$out"
python tools/build_v3_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$out" --apply
echo "[test] done run=$run dataset=$canonical output=$out"
