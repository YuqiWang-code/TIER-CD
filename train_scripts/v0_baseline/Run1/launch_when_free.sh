#!/usr/bin/env bash
# 等用户自己的 CASA 训练结束、且两张卡空闲到可容纳 Run1 后，自动启动 Run1 P0。
# 用法（服务器，tmux 内）：bash launch_when_free.sh [max_wait_hours]
# 只等待、不强启：显存不足时一直等，避免把 P0 挤 OOM。
set -euo pipefail
cd "$(dirname "$0")"
ROOT=/home/yqwang/outputs/TIER-CD/v0_baseline
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/run1_p0_launch.log"
LOCK="$ROOT/logs/run1_p0.lock"
MAX_H=${1:-16}

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

if [ -f "$LOCK" ]; then
  log "lock exists ($LOCK); another P0/waiter may be active, exit"
  exit 0
fi
touch "$LOCK"
trap 'rm -f "$LOCK"' EXIT

log "waiter started (pid $$); waiting for train_CASA.py to exit (log deadline ${MAX_H}h, no forced start)"
deadline=$(( $(date +%s) + MAX_H * 3600 ))
while pgrep -u "$USER" -f "train_CASA.py" >/dev/null 2>&1; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    log "still waiting for CASA after ${MAX_H}h; keep waiting (no forced start)"
    deadline=$(( $(date +%s) + 3600 ))
  fi
  sleep 60
done

log "CASA finished; waiting for GPU memory >= 14GiB free on both cards"
while true; do
  free0=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  free1=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  log "gpu free MiB: 0=$free0 1=$free1"
  if [ "$free0" -ge 14000 ] && [ "$free1" -ge 14000 ]; then break; fi
  sleep 60
done

log "starting Run1 P0"
bash train_p0_sysu.sh 2>&1 | tee -a "$LOG"
log "Run1 P0 script exited"
