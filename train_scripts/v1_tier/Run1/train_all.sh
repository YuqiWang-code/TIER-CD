#!/usr/bin/env bash
# v1_tier Run1 stage C: cross-dataset seed-42 runs, only after explicit APPROVED=1.
#
# The arm list is human-confirmed the same way as the SYSU stages; do not widen
# it here to rescue a weak result. The ICTPD bank is fitted per dataset (train
# split only, seed 2026) before the first arm that needs it.
#
#   APPROVED=1 bash train_scripts/v1_tier/Run1/train_all.sh B I E IE
set -euo pipefail
D=/home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run1
[[ ${APPROVED:-0} == 1 && $# -gt 0 ]] || {
  echo "Needs explicit approval and arm list: APPROVED=1 bash $0 B I E IE" >&2
  exit 2
}
for ds in LEVIR WHU CDD; do
  for arm in "$@"; do
    case "$arm" in
      I|IE|I_NOPRED|I_NOINTERV) bash "$D/prepare_bank.sh" "$ds"; break ;;
    esac
  done
  for arm in "$@"; do
    bash "$D/train_one.sh" "$arm" "$ds" 42
  done
done
