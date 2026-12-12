#!/usr/bin/env bash
# 等用户自己的 CASA 训练结束、且两张卡空闲到可容纳 Run1 后，自动启动 Run1 P0。
# 用法（服务器，tmux 内）：bash launch_when_free.sh [--max-wait-hours 6]
set -euo pipefail
cd "$(dirname "$0")"
ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/run1_p0_launch.log"
MAX_H=${1:-6}

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "waiter started; waiting for train_CASA.py to exit (max ${MAX_H}h)"
deadline=$(( $(date +%s) + MAX_H * 3600 ))
while pgrep -u "$USER" -f "train_CASA.py" >/dev/null 2>&1; do
  if [ "$(date +%s)" -ge "$deadline" ]; then log "timeout waiting CASA; starting anyway"; break; fi
  sleep 60
done

log "CASA finished (or timeout); waiting for GPU memory >= 14GiB free on both cards"
while true; do
  free0=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
  free1=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits)
  log "gpu free MiB: 0=$free0 1=$free1"
  if [ "$free0" -ge 14000 ] && [ "$free1" -ge 14000 ]; then break; fi
  if [ "$(date +%s)" -ge "$deadline" ]; then log "timeout waiting GPU; starting anyway"; break; fi
  sleep 60
done

log "starting Run1 P0"
bash train_p0_sysu.sh 2>&1 | tee -a "$LOG"
log "Run1 P0 script exited"
