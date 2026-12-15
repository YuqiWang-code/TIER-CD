#!/usr/bin/env bash
# train_confirm.sh: takes stage=controls or seeds or joint
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Requires approved validation plan' >&2; exit 2; }
stage=${1:?controls/seeds/joint}
case "$stage" in controls|seeds|joint) ;; *) exit 2 ;; esac
# The tool emits TSV: arm, dataset key, seed; only explicitly approved pending runs.
items=$(python tools/summarize_v2_val.py --plan "$PLAN" --emit-stage "$stage")
[[ -n "$items" ]] || { echo 'No approved pending runs'; exit 0; }
while IFS=$'\t' read -r arm ds seed; do
  [ -z "$arm" ] && continue
  arm_modes "$arm"
  if needs_bank "$im"; then bash "$D/prepare_bank.sh" "$ds"; fi
  bash "$D/train_one.sh" "$arm" "$ds" "$seed"
  bash "$D/diagnose_one.sh" "$arm" "$ds" "$seed" best
  bash "$D/diagnose_one.sh" "$arm" "$ds" "$seed" last
done <<< "$items"
python tools/summarize_v2_val.py --stage "$stage" --output-root "$OUTROOT" --plan "$PLAN"
