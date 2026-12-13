#!/usr/bin/env bash
# 等待 CASA-CD 的全部 train_CASA.py 退出、两卡显存空闲后，自动启动 Run1 阶段一
# (B1 -> B2 -> B3, SYSU seed42, strict val-only)。CASA 作业通常数百 GB / 数万 step，
# 本脚本不会抢占 GPU，只会排队。
#
# 启动：tmux new-session -d -s tiercd_phase1 \
#   "bash /home/yqwang/projects/TIER-CD/train_scripts/v0_baseline/Run1/wait_and_run_phase1.sh"
set -uo pipefail

REPO=/home/yqwang/projects/TIER-CD
OUT=/home/yqwang/outputs/TIER-CD/v0_baseline
LOG="$OUT/Run1_phase1_waiter.log"
LOCK=/tmp/tiercd_phase1_waiter.lock

mkdir -p "$OUT"
exec >> "$LOG" 2>&1
ts() { date '+%Y-%m-%d %H:%M:%S'; }
echo "===== $(ts) waiter start (pid $$) ====="

if ! mkdir "$LOCK" 2>/dev/null; then
  echo "another waiter holds $LOCK; exiting"
  exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd "$REPO"

DEADLINE=$(( $(date +%s) + 48*3600 ))
while true; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "$(ts) 48h deadline reached while waiting for CASA; abort without preempting"
    exit 2
  fi
  if pgrep -f "train_CASA.py" >/dev/null 2>&1; then
    sleep 120
    continue
  fi
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' ' ')
  f0=$(echo "$free" | awk '{print $1+0}')
  f1=$(echo "$free" | awk '{print $2+0}')
  if [ "$f0" -ge 14000 ] && [ "$f1" -ge 14000 ]; then
    echo "$(ts) GPUs free (${f0}/${f1} MiB), starting phase1"
    break
  fi
  echo "$(ts) waiting: CASA gone but free MiB=${free:-unknown}"
  sleep 120
done

python tools/run_phase1.py --outputs-root "$OUT" --repo "$REPO"
code=$?
echo "===== $(ts) phase1 driver exited code=$code ====="
exit "$code"
