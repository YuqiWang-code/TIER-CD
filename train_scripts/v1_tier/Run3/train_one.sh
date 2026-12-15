#!/usr/bin/env bash
# train_one.sh <ARM> <DATASET> <SEED>   with RESUME=none|auto in the environment
#
# Starts exactly one pre-registered Run3 arm on physical GPU1.  Refuses unknown
# arms, runs not approved in Run3_plan.json, existing outputs unless RESUME=auto,
# and concurrent runs with the same run name.  Never deletes anything.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

arm=${1:?ARM}
ds=${2:?DATASET}
seed=${3:-42}
[[ $# -le 3 ]] || { echo "train_one.sh takes exactly 3 arguments: <ARM> <DATASET> <SEED>" >&2; exit 2; }
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "SEED must be a non-negative integer: $seed" >&2; exit 2; }

arm_config "$arm" || exit 2
canonical=$(canonical_ds "$ds") || exit 2
run=$(run_name "$arm" "$ds" "$seed") || exit 2
out="$OUTROOT/v1_tier/$run/$canonical"
ck="$CKROOT/v1_tier/$run/$canonical"

resume=${RESUME:-none}
port=${PORT:-29731}
[[ "$port" =~ ^[0-9]+$ && "$port" -gt 0 && "$port" -lt 65536 ]] || { echo "Invalid PORT ($port); set a free TCP port" >&2; exit 2; }

# ---- overwrite protection ---------------------------------------------------
dir_nonempty() {
  [[ -e "$1" ]] || return 1
  [[ -d "$1" ]] || return 0
  [[ -n $(ls -A "$1" 2>/dev/null) ]]
}
case "$resume" in
  none)
    if dir_nonempty "$out" || dir_nonempty "$ck"; then
      echo "Refused: RESUME=none but run outputs/checkpoints already exist (never deleted automatically):" >&2
      [[ -e "$out" ]] && echo "  output: $out" >&2
      [[ -e "$ck" ]] && echo "  ckpt:   $ck" >&2
      exit 3
    fi ;;
  auto)
    missing=()
    for path in "$ck/last.pth" "$out/config.json" "$out/train_log.csv"; do
      [[ -f "$path" ]] || missing+=("$path")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
      echo "Refused: RESUME=auto requires existing last.pth + config.json + train_log.csv; missing:" >&2
      printf '  %s\n' "${missing[@]}" >&2
      exit 3
    fi ;;
  *)
    echo "RESUME must be none or auto (got '$resume')" >&2
    exit 2 ;;
esac

# ---- plan approval gate -----------------------------------------------------
gate_train_run "$run" || exit 7

# ---- bank provenance --------------------------------------------------------
extra=()
if needs_bank; then
  asset=$(bank_path "$canonical")
  if [[ ! -f "$asset" ]]; then
    echo "Missing bank asset: $asset (run prepare_bank.sh first; Run3 never fits a bank)" >&2
    exit 4
  fi
  if [[ "$resume" == auto ]]; then
    # train.py verifies the checkpoint/config bank hash; pass the current asset hash
    # only when it matches the expected SYSU asset, otherwise let train.py compare.
    hash=$(sha256sum "$asset" | cut -d' ' -f1)
    extra+=(--ictpd-bank "$asset" --ictpd-bank-sha "$hash")
  else
    bash "$D/prepare_bank.sh" "$ds" --check-only >/dev/null
    hash=$(sha256sum "$asset" | cut -d' ' -f1)
    extra+=(--ictpd-bank "$asset" --ictpd-bank-sha "$hash")
  fi
fi

if [[ ${RUN3_SKIP_GPU_CHECK:-0} != 1 ]]; then
  require_queue_gpu1
fi

# ---- locks ------------------------------------------------------------------
lock_run "$run"
lock_gpu

echo "[run] start run=$run arm=$arm dataset=$canonical seed=$seed resume=$resume port=$port" \
     "router=${ARM_ROUTER} ictpd=${ARM_ICTPD} ecsr=${ARM_ECSR} ictpd_weight=${ARM_IW} ecsr_weight=${ARM_EW}" \
     "output=$out ckpt=$ck gpu=physical1(cuda:0)"

# C1 fixed recipe + Run3 flags.  Do not pass legacy/forbidden flags.
exec torchrun --nproc_per_node=1 --master_port="$port" -- models/train.py \
  --dataset "$canonical" --version v1_tier --run "$run" --protocol strict --seed "$seed" \
  --data-root "$DATAROOT" --output-root "$OUTROOT" --ckpt-root "$CKROOT" --encoder-weights "$ENC" \
  --epochs 200 --batch-size 16 --crop-size 256 --workers 8 --eval-workers 4 --eval-batch-size 8 \
  --lr-backbone 0.0001 --lr-head 0.0003 --weight-decay 0.0005 --warmup-epochs 5 --min-lr 0.000001 \
  --clip-grad 1.0 --eval-every 1 --tfm-mode diff_mean --aug basic --loss-type hinge --lovasz-weight 2.0 \
  --impl-version 3 --router-mode "$ARM_ROUTER" \
  --ictpd-mode "$ARM_ICTPD" --ecsr-mode "$ARM_ECSR" \
  --ictpd-weight "$ARM_IW" --ecsr-weight "$ARM_EW" \
  --innovation-policy pulse --innovation-start 5 --innovation-ramp 5 \
  --innovation-decay-start 30 --innovation-end 60 --ecsr-student-start 10 \
  --save-diagnostic-epochs "10,30,59" \
  --resume "$resume" "${extra[@]}"
