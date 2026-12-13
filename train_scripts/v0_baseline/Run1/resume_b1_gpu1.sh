#!/usr/bin/env bash
# 续训 B1（GPU1 单卡）：last.pth 存在时从断点继续，不覆盖已有 CSV/最佳权重。
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD

PORT=29571 GPUS=1 NPROC=1 exec bash train_scripts/v0_baseline/Run1/train_one.sh \
  B1 SYSU 42 \
  --tfm-mode diff_mean --aug strong --loss-type hinge
