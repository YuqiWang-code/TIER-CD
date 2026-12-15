#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
arm=${1:?ARM}; ds=${2:?DATASET}; seed=${3:-42}
[[ $# -le 3 && "$seed" =~ ^(42|43|44)$ ]] || { echo 'Formal seeds: 42/43/44; no extra flags' >&2; exit 2; }
canonical=$(canonical_ds "$ds")
arm_modes "$arm"
run=$(run_name "$arm" "$ds" "$seed")
out="$OUTROOT/v1_tier/$run/$canonical"
ck="$CKROOT/v1_tier/$run/$canonical"
resume=${RESUME:-none}
case "$resume" in
  none) [[ ! -e "$out" && ! -e "$ck" ]] || { echo "Existing run: $run" >&2; exit 3; } ;;
  auto) [[ -f "$ck/last.pth" && -f "$out/config.json" && -f "$out/train_log.csv" ]] || { echo 'Cannot resume: missing files' >&2; exit 3; } ;;
  *) echo 'RESUME must be none or auto' >&2; exit 2 ;;
esac
# First screen is pre-registered; every later run needs explicit val-only plan.
if [[ "$ds:$seed:$arm" != SYSU:42:B && "$ds:$seed:$arm" != SYSU:42:I2 && "$ds:$seed:$arm" != SYSU:42:E2 ]]; then
  python tools/summarize_v2_val.py --plan "$PLAN" --check-run "$run"
fi
extra=()
if needs_bank "$im"; then
  asset=$(bank_path "$canonical")
  [[ -f "$asset" ]] || { echo "Missing $asset; run prepare_bank.sh first" >&2; exit 4; }
  hash=$(sha256sum "$asset" | cut -d' ' -f1)
  extra+=(--ictpd-bank "$asset" --ictpd-bank-sha "$hash")
fi
lock_gpu
exec torchrun --nproc_per_node=1 --master_port="$PORT" -- models/train.py \
  --dataset "$ds" --version v1_tier --run "$run" --protocol strict --seed "$seed" \
  --data-root "$DATAROOT" --output-root "$OUTROOT" --ckpt-root "$CKROOT" --encoder-weights "$ENC" \
  --epochs 200 --batch-size 16 --crop-size 256 --workers 8 --eval-workers 4 --eval-batch-size 8 \
  --lr-backbone 0.0001 --lr-head 0.0003 --weight-decay 0.0005 --warmup-epochs 5 --min-lr 0.000001 \
  --clip-grad 1.0 --eval-every 1 --tfm-mode diff_mean --aug basic --loss-type hinge --lovasz-weight 2.0 \
  --cutmix-prob 0 --ictpd-mode "$im" --ecsr-mode "$em" --ictpd-weight .05 --ecsr-weight .05 \
  --innovation-policy pulse --innovation-start 5 --innovation-ramp 5 \
  --innovation-decay-start 30 --innovation-end 60 --ecsr-student-start 10 \
  --resume "$resume" "${extra[@]}"
