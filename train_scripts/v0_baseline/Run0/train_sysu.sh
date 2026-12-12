#!/usr/bin/env bash
# Run 0 / SYSU-CD-256, baseline v0.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd ~/projects/TIER-CD

torchrun --nproc_per_node=2 --master_port=29523 -- models/train.py \
  --dataset SYSU --version v0_baseline --run Run0_sysu_seed42 --seed 42 \
  --epochs 200 --batch-size 16 --workers 8 --eval-workers 4 --eval-batch-size 8 \
  --output-root /home/yqwang/outputs/TIER-CD \
  --ckpt-root /share_datasets/yqwang/checkpoints/TIER-CD \
  --resume auto
