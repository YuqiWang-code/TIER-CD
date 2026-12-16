#!/usr/bin/env bash
# queue_gpu1.sh
#
# Launch (background by default) the GPU1-only Run4 queue controller:
#   tools/queue_run4.py run ... --gpu 1 --stage screen
#
# Requirements:
#   APPROVED=1                 plan approval gate (also checks Run4_plan.json stage approved)
#   plan stage 'screen' approved true and plan gpu == 1
# GPU1 only: common.sh refuses GPU != 1 and forces CUDA_VISIBLE_DEVICES=1.
# A non-blocking flock on $LOCK prevents a second controller.
#
# Env overrides:
#   STAGE=screen               stage to run (default screen)
#   LOG=/tmp/v1_run4_screen_queue.log   controller stdout/stderr log
#   STATE=$OUTPUT_ROOT/v1_tier/Run4_queue_state.json
#   LOG_DIR=$OUTPUT_ROOT/v1_tier/Run4_queue_logs
#   BACKGROUND=1               background with setsid nohup (default); 0 = foreground
#   MIN_FREE_MIB=12000         required free memory on GPU1 before launching a GPU task
#   POLL_SECONDS=120           GPU1 busy wait poll interval
# Additional trailing args are forwarded to tools/queue_run4.py run (e.g. --once, --dry-run).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ "${APPROVED:-0}" != "1" ]]; then
  echo "Refused: set APPROVED=1 for the Run4 GPU1 queue (plan stage must be approved)" >&2
  exit 2
fi

stage="${STAGE:-screen}"
require_stage_approved "$stage" "$PLAN" || exit 7

queue_tool="$PROJECT_ROOT/tools/queue_run4.py"
if [[ ! -f "$queue_tool" ]]; then
  echo "ERROR: missing queue tool: $queue_tool" >&2
  exit 4
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock command not found (required for GPU1 serialization)" >&2
  exit 4
fi

state="${STATE:-$OUTPUT_ROOT/$VERSION/Run4_queue_state.json}"
log_dir="${LOG_DIR:-$OUTPUT_ROOT/$VERSION/Run4_queue_logs}"
log="${LOG:-/tmp/v1_run4_screen_queue.log}"
min_free_mib="${MIN_FREE_MIB:-12000}"
poll_seconds="${POLL_SECONDS:-120}"

python_bin="$PY"
if [[ ! -x "$python_bin" ]]; then
  python_bin="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$python_bin" ]]; then
  echo "ERROR: no python interpreter found (expected $PY)" >&2
  exit 2
fi

mkdir -p "$(dirname "$state")" "$log_dir" "$(dirname "$log")"

python_args=(
  run
  --plan "$PLAN"
  --project-root "$PROJECT_ROOT"
  --output-root "$OUTPUT_ROOT"
  --ckpt-root "$CKPT_ROOT"
  --data-root "$DATA_ROOT"
  --stage "$stage"
  --gpu 1
  --state "$state"
  --log-dir "$log_dir"
  --python "$PY"
  --torchrun "$TORCHRUN"
  --min-free-mib "$min_free_mib"
  --poll-seconds "$poll_seconds"
  "$@"
)

# Fail fast (before detaching) if another Run4 GPU1 controller holds the lock.
if ! flock -n -E 5 "$LOCK" true; then
  echo "ERROR: GPU1 lock is busy: $LOCK (another Run4 controller/driver is running)" >&2
  exit 5
fi

if [[ "${BACKGROUND:-1}" == "1" ]]; then
  setsid nohup flock -n -E 5 "$LOCK" "$python_bin" "$queue_tool" "${python_args[@]}" \
    >> "$log" 2>&1 < /dev/null &
  pid=$!
  log "[queue] launched pid=$pid (background) stage=$stage gpu=1 state=$state log_dir=$log_dir log=$log"
  echo "PID=$pid"
  echo "LOG=$log"
  echo "STATE=$state"
  echo "LOG_DIR=$log_dir"
  echo "STATUS_CMD=$python_bin $queue_tool status --state $state"
  echo "RESET_CMD=$python_bin $queue_tool reset-failed --state $state"
  exit 0
fi

log "[queue] running in foreground stage=$stage gpu=1 state=$state log_dir=$log_dir"
exec flock -n -E 5 "$LOCK" "$python_bin" "$queue_tool" "${python_args[@]}"
