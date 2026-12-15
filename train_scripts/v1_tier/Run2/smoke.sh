#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bash "$D/prepare_bank.sh" SYSU
lock_gpu
python tools/smoke_run2.py --dataset SYSU --device cuda --data-root "$DATAROOT" \
  --encoder-weights "$ENC" --bank "$(bank_path SYSU-CD-256)" \
  --output "$OUTROOT/_smoke/v1_tier/Run2_$(date +%Y%m%d_%H%M%S)"
