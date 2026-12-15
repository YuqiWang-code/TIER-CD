#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
arm=${1:?ARM}; ds=${2:?DATASET}; seed=${3:-42}; kind=${4:-best}
canonical=$(canonical_ds "$ds"); run=$(run_name "$arm" "$ds" "$seed")
out="$OUTROOT/v1_tier/$run/$canonical"
case "$kind" in
  best) ck=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$out/summary.json") ;;
  last) ck="$CKROOT/v1_tier/$run/$canonical/last.pth" ;;
  *) echo "kind must be best or last: $kind" >&2; exit 2 ;;
esac
[[ -f "$ck" ]] || { echo "Missing checkpoint: $ck" >&2; exit 4; }
lock_gpu
python tools/diagnose_v2.py --dataset "$ds" --run "$run" --checkpoint "$ck" \
  --split val --data-root "$DATAROOT" --batch-size 8 --workers 4 --seed 2026 \
  --output "$out/diagnostics_val_${kind}.json"
