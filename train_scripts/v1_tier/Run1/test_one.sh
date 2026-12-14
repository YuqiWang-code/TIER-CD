#!/usr/bin/env bash
# v1_tier Run1: final test for one checkpoint listed in the freeze manifest.
#
# Usage: bash train_scripts/v1_tier/Run1/test_one.sh <RUN> <DATASET> <CKPT> <SHA256>
#
# The manifest entry is the registration; the checkpoint hash is checked before
# inference and every produced test_metrics.json is validated afterwards. A
# mismatch is a hard error, never a silent overwrite.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
export CUDA_VISIBLE_DEVICES=${GPUS:-0}

run=$1
ds=$2
ck=$3
hash=$4
manifest=docs/experiments/v1_tier/Run1_freeze.json

python tools/build_v1_freeze.py --manifest "$manifest" --check-entry "$run" "$ds" "$ck" "$hash"
case "$ds" in
  LEVIR) canonical=LEVIR-CD-256 ;;
  WHU)   canonical=WHU-CD-256 ;;
  SYSU)  canonical=SYSU-CD-256 ;;
  CDD)   canonical=CDD-CD-256 ;;
  *)     echo "unknown dataset: $ds" >&2; exit 2 ;;
esac
printf '%s  %s\n' "$hash" "$ck" | sha256sum -c -

out="/home/yqwang/outputs/TIER-CD/v1_tier/$run/$canonical/test_metrics.json"
if [[ -f "$out" ]]; then
  python tools/build_v1_freeze.py --manifest "$manifest" --check-test "$run" "$ds" "$out"
  exit 0
fi
mkdir -p "$(dirname "$out")"
python models/test.py --dataset "$ds" --version v1_tier --checkpoint "$ck" \
  --split test --eval-batch-size 8 --workers 4 --crop-size 256 \
  --verify-deploy --output "$out"
python tools/build_v1_freeze.py --manifest "$manifest" --check-test "$run" "$ds" "$out"
