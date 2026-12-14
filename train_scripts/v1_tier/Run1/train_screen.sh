#!/usr/bin/env bash
# v1_tier Run1 stage A: SYSU single-seed screening (B/I/E, then IE).
#
# Keep GROUPS sequential: three runs on one GPU back-to-back; never run them
# concurrently (memory and run-name collisions).
#
# After these finish, read best val F1 + tail-20 mean from train_log.csv and run
# `python tools/diagnose_v1.py --run <name> --dataset SYSU --checkpoint <best.pth>`
# before spending the next stage. If I has no positive direction, IE is not
# allowed to start.
set -euo pipefail
D=/home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run1
bash "$D/prepare_bank.sh" SYSU
for arm in B I E; do
  bash "$D/train_one.sh" "$arm" SYSU 42
done
# Only if both I and E look positive (diagnostics reviewed):
# bash "$D/train_one.sh" IE SYSU 42
