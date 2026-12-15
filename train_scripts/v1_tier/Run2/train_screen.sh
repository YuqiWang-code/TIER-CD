#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Set APPROVED=1 after smoke and Run1 diagnostics' >&2; exit 2; }
bash "$D/prepare_bank.sh" SYSU
for arm in B I2 E2; do
  bash "$D/train_one.sh" "$arm" SYSU 42
  bash "$D/diagnose_one.sh" "$arm" SYSU 42 best
  bash "$D/diagnose_one.sh" "$arm" SYSU 42 last
done
python tools/summarize_v2_val.py --stage screen --output-root "$OUTROOT" --plan "$PLAN"
