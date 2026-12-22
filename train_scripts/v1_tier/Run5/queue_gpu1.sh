#!/usr/bin/env bash
# queue_gpu1.sh
#
# Launch (background by default) the GPU1-only Run5 queue controller:
#   tools/queue_run5.py run ... --gpu 1 --stage <STAGE>
#
# Requirements:
#   APPROVED=1                 plan approval gate (also checks Run5_plan.json stage approved)
#   plan stage approved true and plan gpu == 1
# GPU1 only: common.sh refuses GPU != 1 and forces CUDA_VISIBLE_DEVICES=1.
# A non-blocking flock on $LOCK prevents a second controller.
#
# Env overrides:
#   STAGE=screen               stage to run (default screen)
#   SEED=42                    base seed forwarded to tools/queue_run5.py run
#   LOG=/tmp/v1_run5_<STAGE>_queue.log   controller stdout/stderr log
#   STATE=$OUTPUT_ROOT/v1_tier/Run5_queue_state.json
#   LOG_DIR=$OUTPUT_ROOT/v1_tier/Run5_queue_logs
#   BACKGROUND=1               background with setsid nohup (default); 0 = foreground
#   MIN_FREE_MIB=12000         required free memory on GPU1 before launching a GPU task
#   POLL_SECONDS=20            memory wait poll interval (forwarded as --memory-poll-seconds)
#   MAX_PARALLEL=4             max concurrent tasks (forwarded as --max-parallel)
# Additional trailing args are forwarded to tools/queue_run5.py run (e.g. --dry-run).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ "${APPROVED:-0}" != "1" ]]; then
  echo "Refused: set APPROVED=1 for the Run5 GPU1 queue (plan stage must be approved)" >&2
  exit 2
fi

stage="${STAGE:-screen}"
if [[ ! "$stage" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid STAGE (expected A-Za-z0-9_-): '$stage'" >&2
  exit 2
fi
require_stage_approved "$stage" "$PLAN" || exit 7

queue_tool="$PROJECT_ROOT/tools/queue_run5.py"
if [[ ! -f "$queue_tool" ]]; then
  echo "ERROR: missing queue tool: $queue_tool" >&2
  exit 4
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock command not found (required for GPU1 serialization)" >&2
  exit 4
fi

seed="${SEED:-42}"
state="${STATE:-$OUTPUT_ROOT/$VERSION/Run5_queue_state.json}"
log_dir="${LOG_DIR:-$OUTPUT_ROOT/$VERSION/Run5_queue_logs}"
log="${LOG:-/tmp/v1_run5_${stage}_queue.log}"
min_free_mib="${MIN_FREE_MIB:-12000}"
poll_seconds="${POLL_SECONDS:-20}"
max_parallel="${MAX_PARALLEL:-4}"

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
  --seed "$seed"
  --gpu 1
  --state "$state"
  --log-dir "$log_dir"
  --python "$PY"
  --torchrun "$TORCHRUN"
  --version "$VERSION"
  --min-free-mib "$min_free_mib"
  --memory-poll-seconds "$poll_seconds"
  --max-parallel "$max_parallel"
  "$@"
)

# Fail fast (before detaching) if another Run5 GPU1 controller holds the lock.
if ! flock -n -E 5 "$LOCK" true; then
  echo "ERROR: GPU1 lock is busy: $LOCK (another Run5 controller/driver is running)" >&2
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
  echo "STATUS_CMD=$python_bin $queue_tool status --state $state --output-root $OUTPUT_ROOT"
  echo "RESET_CMD=$python_bin $queue_tool reset-failed --state $state --output-root $OUTPUT_ROOT"
  exit 0
fi

log "[queue] running in foreground stage=$stage gpu=1 state=$state log_dir=$log_dir"
exec flock -n -E 5 "$LOCK" "$python_bin" "$queue_tool" "${python_args[@]}"
