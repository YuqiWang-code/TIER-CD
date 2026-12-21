#!/usr/bin/env bash
# wait_then_queue_gpu1.sh
#
# Hold the Run5 GPU1 queue behind another GPU1 pipeline (by default the CASA-CD
# DualStream Run5 pipeline with its 8 SYSU/LEVIR experiments) and start our
# queue only after that pipeline exits and physical GPU1 is idle.
#
# Wait target environment:
#   WAIT_PID_FILE=/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/pipeline.pid
#   WAIT_STATUS_FILE=/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/pipeline_status.json
#   WAIT_PROTOCOL=casa_dualstream_run5_v1
#   WAIT_EXPECTED=8
#   WAIT_GPU_IDLE_MIB=30000    required free MiB on GPU1 before starting the queue
#   WAIT_LOG=/tmp/v1_run5_wait.log
#   WAIT_BACKGROUND=1          default: detach with setsid nohup; 0 = foreground worker
# Queue environment (inherited by queue_gpu1.sh):
#   APPROVED=1 STAGE=screen SEED=42 LOG=... STATE=... LOG_DIR=... MIN_FREE_MIB=...
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ "${1:-}" != "--worker" && "${WAIT_BACKGROUND:-1}" == "1" ]]; then
  wait_log="${WAIT_LOG:-/tmp/v1_run5_wait.log}"
  wait_lock="${WAIT_LOCK:-/tmp/tiercd_v1_run5_wait.lock}"
  mkdir -p "$(dirname "$wait_log")"
  if ! command -v flock >/dev/null 2>&1; then
    echo "ERROR: flock command not found (required for the Run5 waiter lock)" >&2
    exit 4
  fi
  if ! flock -n -E 5 "$wait_lock" true; then
    echo "ERROR: another Run5 waiter holds $wait_lock" >&2
    exit 5
  fi
  setsid nohup flock -n -E 5 "$wait_lock" bash "$0" --worker \
    >> "$wait_log" 2>&1 < /dev/null &
  pid=$!
  log "[wait] launched pid=$pid log=$wait_log"
  echo "PID=$pid"
  echo "LOG=$wait_log"
  exit 0
fi

stage="${STAGE:-screen}"
require_stage_approved "$stage" "$PLAN"

wait_pid_file="${WAIT_PID_FILE:-/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/pipeline.pid}"
wait_status_file="${WAIT_STATUS_FILE:-/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/pipeline_status.json}"
wait_protocol="${WAIT_PROTOCOL:-casa_dualstream_run5_v1}"
wait_expected="${WAIT_EXPECTED:-8}"
wait_idle_mib="${WAIT_GPU_IDLE_MIB:-30000}"
poll_seconds="${POLL_SECONDS:-30}"

log "[wait] armed for stage=$stage; waiting for external pipeline pid_file=$wait_pid_file status_file=$wait_status_file"
while :; do
  pid="$(cat "$wait_pid_file" 2>/dev/null | tr -d '[:space:]' || true)"
  alive=0
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    alive=1
  fi
  summary="$(run_python - "$wait_status_file" "$wait_protocol" "$wait_expected" <<'PY' 2>/dev/null || true
import json
import sys

path, protocol, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
except Exception as exc:  # noqa: BLE001 - status is diagnostic only
    print(f"status_file_unreadable={exc}")
    raise SystemExit(0)
print(
    "protocol={} status={} completed={}/{} failed={} stopped={} active={}".format(
        data.get("protocol"),
        data.get("status"),
        len(data.get("completed") or []),
        expected,
        len(data.get("failed") or []),
        len(data.get("stopped") or []),
        len(data.get("active") or {}),
    )
)
PY
)"
  if [[ "$alive" == "1" ]]; then
    log "[wait] external pipeline pid=$pid still running ($summary)"
    sleep "$poll_seconds"
    continue
  fi
  if [[ -f "$wait_status_file" ]]; then
    log "[wait] external pipeline pid=${pid:-unknown} is not running; $summary"
    break
  fi
  log "[wait] external pipeline pid=${pid:-unknown} not running and no status file yet; waiting"
  sleep "$poll_seconds"
done

while :; do
  busy="$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -v '^$' || true)"
  free="$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
  if [[ -z "$busy" && "${free:-0}" -ge "$wait_idle_mib" ]]; then
    log "[wait] GPU1 idle (free=${free}MiB >= ${wait_idle_mib}MiB); launching Run5 queue stage=$stage"
    break
  fi
  log "[wait] GPU1 not idle yet (free=${free:-?}MiB busy=${busy:-none})"
  sleep "${WAIT_POLL_SECONDS:-15}"
done

export APPROVED=1
export STAGE="$stage"
exec bash "$SCRIPT_DIR/queue_gpu1.sh"
