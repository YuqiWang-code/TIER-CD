#!/usr/bin/env bash
# train_all.sh: only after SYSU mechanism + seed gates
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Requires cross-dataset approval' >&2; exit 2; }
items=$(python tools/summarize_v2_val.py --plan "$PLAN" --emit-stage cross)
[[ -n "$items" ]] || { echo 'No approved pending cross-dataset runs'; exit 0; }
while IFS=$'\t' read -r arm ds seed; do
  [ -z "$arm" ] && continue
  arm_modes "$arm"
  if needs_bank "$im"; then bash "$D/prepare_bank.sh" "$ds"; fi
  bash "$D/train_one.sh" "$arm" "$ds" "$seed"
  bash "$D/diagnose_one.sh" "$arm" "$ds" "$seed" best
done <<< "$items"
python tools/summarize_v2_val.py --stage cross --output-root "$OUTROOT" --plan "$PLAN"
