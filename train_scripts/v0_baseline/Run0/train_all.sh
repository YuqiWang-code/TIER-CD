#!/usr/bin/env bash
# Run 0: train the v0 baseline on all four datasets sequentially.
# Usage (inside tmux on the server):
#   bash train_scripts/v0_baseline/Run0/train_all.sh
set -uo pipefail          # do not abort the queue if one dataset fails
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline/Run0
mkdir -p "$LOG_ROOT"
STAMP="$(date +%Y%m%d_%H%M%S)"

for ds in levir whu sysu cdd; do
  echo "=========== [$(date '+%F %T')] start $ds ==========="
  bash "$HERE/train_${ds}.sh" 2>&1 | tee "$LOG_ROOT/train_${ds}_${STAMP}.log"
  code=${PIPESTATUS[0]}
  echo "=========== [$(date '+%F %T')] finish $ds exit=$code ==========="
done

echo "ALL DONE $(date '+%F %T')"
