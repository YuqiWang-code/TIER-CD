#!/usr/bin/env bash
# Run 0 / LEVIR-CD-256, baseline v0 (2x RTX 5090, global batch 16, 200 epochs).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd ~/projects/TIER-CD

torchrun --nproc_per_node=2 --master_port=29521 -- models/train.py \
  --dataset LEVIR --version v0_baseline --run Run0_levir_seed42 --seed 42 \
  --epochs 200 --batch-size 16 --workers 8 --eval-workers 4 --eval-batch-size 8 \
  --output-root /home/yqwang/outputs/TIER-CD \
  --ckpt-root /share_datasets/yqwang/checkpoints/TIER-CD \
  --resume auto
