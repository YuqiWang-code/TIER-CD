#!/usr/bin/env bash
# v1_tier Run1: build the fixed semantic prototype anchors for ICTPD.
#
# The bank is fitted on the *train* split only (no mask / val / test), with a
# seed that is independent of the training seed, so every arm and every seed of
# one dataset reuses the same anchors.
#
# Usage: bash train_scripts/v1_tier/Run1/prepare_bank.sh LEVIR|WHU|SYSU|CDD
# Output: /share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/<canonical>/ictpd_bank_k16.pth
#
# tools/build_ictpd_bank.py must refuse to overwrite a semantically different
# existing asset (dataset / train-list hash / encoder hash / K / seed / algo
# version mismatch => hard failure, re-use only when everything matches).
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
export CUDA_VISIBLE_DEVICES=${GPUS:-0}

ds=${1:?dataset LEVIR/WHU/SYSU/CDD}
case "$ds" in
  LEVIR) canonical=LEVIR-CD-256 ;;
  WHU)   canonical=WHU-CD-256 ;;
  SYSU)  canonical=SYSU-CD-256 ;;
  CDD)   canonical=CDD-CD-256 ;;
  *)     echo "unknown dataset: $ds" >&2; exit 2 ;;
esac

asset="/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/$canonical/ictpd_bank_k16.pth"
mkdir -p "$(dirname "$asset")"

# The default encoder path is imported from models.backbones.mobilenetv2.DEFAULT_WEIGHTS;
# it is passed explicitly so the produced meta can be traced from the command line.
enc="/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth"
python tools/build_ictpd_bank.py \
  --dataset "$ds" \
  --data-root /share_datasets/CD \
  --encoder-weights "$enc" \
  --seed 2026 \
  --output "$asset"

echo "[bank] $ds -> $asset"
sha256sum "$asset"
