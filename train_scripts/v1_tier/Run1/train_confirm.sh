#!/usr/bin/env bash
# v1_tier Run1 stage B: SYSU seed confirmation, only after the user's explicit APPROVED=1.
#
# The first seed (42) was screened in stage A; these runs test whether a positive
# direction survives a seed change. Exploratory variants must also be registered
# explicitly here (never launched ad hoc):
#
#   APPROVED=1 bash train_scripts/v1_tier/Run1/train_confirm.sh B I E IE
#   APPROVED=1 bash train_scripts/v1_tier/Run1/train_confirm.sh B I I_NOPRED I_NOINTERV
#   APPROVED=1 bash train_scripts/v1_tier/Run1/train_confirm.sh B E E_WEIGHT E_NOCF
set -euo pipefail
D=/home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run1
[[ ${APPROVED:-0} == 1 ]] || { echo "Needs explicit approval: APPROVED=1" >&2; exit 2; }
[[ $# -gt 0 ]] || { echo "usage: APPROVED=1 bash $0 ARM [ARM ...]" >&2; exit 2; }
for seed in 43 44; do
  for arm in "$@"; do
    bash "$D/train_one.sh" "$arm" SYSU "$seed"
  done
done
