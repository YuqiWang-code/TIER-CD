#!/usr/bin/env bash
# v1_tier Run1 stage A launcher that waits for a genuinely idle GPU.
#
# The server is shared with other projects (CASA-CD Run7 was running on both
# cards when v1_tier was ready).  Rather than competing blindly, poll until one
# card has at least FREE_MB free and below-peak utilisation for two consecutive
# checks, then run B -> I -> E sequentially on that card.  IE stays a manual
# decision after the three results are reviewed (design doc §4).
#
# Usage:
#   nohup bash train_scripts/v1_tier/Run1/launch_screen_when_idle.sh > /tmp/v1_screen.log 2>&1 &
#
# Env: FREE_MB (default 20000), UTIL_MAX (default 25), POLL (default 120s),
#      ARMS (default "B I E"), DS (default SYSU), SEED (default 42).
set -uo pipefail
D=/home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run1
FREE_MB=${FREE_MB:-20000}
UTIL_MAX=${UTIL_MAX:-25}
POLL=${POLL:-120}
ARMS=${ARMS:-"B I E"}
DS=${DS:-SYSU}
SEED=${SEED:-42}

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
  awk -F', *' -v free="$FREE_MB" -v util="$UTIL_MAX" '$2 >= free && $3 <= util {print $1; exit}'
}

echo "[wait] need one GPU with free>=${FREE_MB}MiB and util<=${UTIL_MAX}% (poll ${POLL}s)"
while true; do
  gpu=$(pick_gpu)
  if [[ -n "${gpu:-}" ]]; then
    sleep 60
    again=$(pick_gpu)
    if [[ "$again" == "$gpu" ]]; then
      echo "[wait] GPU $gpu idle at $(date '+%F %T'); starting $ARMS on $DS seed $SEED"
      export GPUS="$gpu"
      export PORT=${PORT:-29651}
      for arm in $ARMS; do
        echo "[run ] $(date '+%F %T') arm=$arm"
        bash "$D/train_one.sh" "$arm" "$DS" "$SEED" || { echo "[fail] arm=$arm"; exit 1; }
      done
      echo "[done] $(date '+%F %T') all arms finished; review val F1 then decide IE"
      exit 0
    fi
  fi
  sleep "$POLL"
done
