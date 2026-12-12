#!/usr/bin/env bash
# Test the best v0 checkpoints on the test split (single process is enough;
# use two processes to halve wall time when both GPUs are free).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd ~/projects/TIER-CD

declare -A RUNS=( [LEVIR]=Run0_levir_seed42 [WHU]=Run0_whu_seed42 [SYSU]=Run0_sysu_seed42 [CDD]=Run0_cdd_seed42 )
for ds in LEVIR WHU SYSU CDD; do
  echo "=== test $ds ${RUNS[$ds]} ==="
  torchrun --nproc_per_node=2 --master_port=29531 -- models/test.py \
    --dataset "$ds" --version v0_baseline --run "${RUNS[$ds]}" \
    --ckpt-root /share_datasets/yqwang/checkpoints/TIER-CD \
    --data-root /share_datasets/CD --workers 4
done
