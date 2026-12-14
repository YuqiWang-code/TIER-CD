#!/usr/bin/env bash
# v1_tier Run1: one strict training run (single GPU, global batch 16).
#
# Usage:
#   GPUS=0 PORT=29581 bash train_scripts/v1_tier/Run1/train_one.sh <ARM> <DATASET> [SEED]
#   GPUS=0 PORT=29581 RESUME=auto bash train_scripts/v1_tier/Run1/train_one.sh I SYSU 42
#
# ARM: B | I | E | IE | I_NOPRED | I_NOINTERV | E_WEIGHT | E_NOCF
# DATASET: LEVIR | WHU | SYSU | CDD
# Outputs:    /home/yqwang/outputs/TIER-CD/v1_tier/<RUN>/<canonical>/
# Checkpoints:/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/<RUN>/<canonical>/
#
# Refuses to overwrite an existing run unless RESUME=auto (continue the same run).
# Exploration / smoke runs must use a different entry point, never this script.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD

ARM=${1:?B/I/E/IE/I_NOPRED/I_NOINTERV/E_WEIGHT/E_NOCF}
DS=${2:?LEVIR/WHU/SYSU/CDD}
SEED=${3:-42}
RESUME=${RESUME:-none}
export CUDA_VISIBLE_DEVICES=${GPUS:-0}
PORT=${PORT:-29581}

[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "SEED must be numeric: $SEED" >&2; exit 2; }
case "$DS" in
  LEVIR) canonical=LEVIR-CD-256 ;;
  WHU)   canonical=WHU-CD-256 ;;
  SYSU)  canonical=SYSU-CD-256 ;;
  CDD)   canonical=CDD-CD-256 ;;
  *)     echo "unknown dataset: $DS" >&2; exit 2 ;;
esac
case "$ARM" in
  B)          im=off;       em=off ;;
  I)          im=full;      em=off ;;
  E)          im=off;       em=full ;;
  IE)         im=full;      em=full ;;
  I_NOPRED)   im=no_pred;   em=off ;;
  I_NOINTERV) im=no_interv; em=off ;;
  E_WEIGHT)   im=off;       em=weight ;;
  E_NOCF)     im=off;       em=no_cf ;;
  *)          echo "unknown arm: $ARM" >&2; exit 2 ;;
esac

RUN="Run1_${ARM}_${DS,,}_seed${SEED}_strict"
OUTROOT=/home/yqwang/outputs/TIER-CD
CKROOT=/share_datasets/yqwang/checkpoints/TIER-CD
out="$OUTROOT/v1_tier/$RUN/$canonical"
ck="$CKROOT/v1_tier/$RUN/$canonical"

if [[ "$RESUME" == none && ( -e "$out/config.json" || -e "$ck/last.pth" ) ]]; then
  echo "Refusing overwrite: $RUN; use RESUME=auto only to continue same run" >&2
  exit 3
fi

extra=()
if [[ "$im" != off && "$RESUME" == none ]]; then
  bank="$CKROOT/v1_tier/assets/$canonical/ictpd_bank_k16.pth"
  [[ -f "$bank" ]] || { echo "Missing bank: $bank (run prepare_bank.sh $DS first)" >&2; exit 4; }
  extra+=(--ictpd-bank "$bank")
elif [[ "$im" != off ]]; then
  # Same path metadata for resume; the actual buffers are restored from the checkpoint.
  extra+=(--ictpd-bank "$CKROOT/v1_tier/assets/$canonical/ictpd_bank_k16.pth")
fi

echo "[train] run=$RUN ictpd=$im ecsr=$em seed=$SEED resume=$RESUME gpu=${CUDA_VISIBLE_DEVICES} port=$PORT"
exec torchrun --nproc_per_node=1 --master_port="$PORT" -- models/train.py \
  --dataset "$DS" --version v1_tier --run "$RUN" --protocol strict --seed "$SEED" \
  --data-root /share_datasets/CD --output-root "$OUTROOT" --ckpt-root "$CKROOT" \
  --epochs 200 --batch-size 16 --crop-size 256 --workers 8 --eval-workers 4 \
  --eval-batch-size 8 --lr-backbone 0.0001 --lr-head 0.0003 --weight-decay 0.0005 \
  --warmup-epochs 5 --min-lr 0.000001 --clip-grad 1.0 --eval-every 1 \
  --tfm-mode diff_mean --aug basic --loss-type hinge --lovasz-weight 2.0 --cutmix-prob 0 \
  --ictpd-mode "$im" --ecsr-mode "$em" --ictpd-weight .10 --ecsr-weight .10 \
  --innovation-start 5 --innovation-ramp 5 --resume "$RESUME" "${extra[@]}"
