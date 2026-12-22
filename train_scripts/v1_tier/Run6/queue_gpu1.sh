#!/usr/bin/env bash
# queue_gpu1.sh
#
# Launch (background by default) the Run6 queue controller on the plan's
# physical GPU:
#   tools/queue_run6.py --plan ... --stage <STAGE> --gpu "$GPU"
#
# Requirements:
#   APPROVED=1  for actual runs (queue_run6 also requires plan stage approved)
#   --dry-run / --status are allowed without APPROVED=1.
# GPU policy: common.sh forces CUDA_VISIBLE_DEVICES=$GPU and plan["gpu"] must
# match GPU.  The queue waits until the GPU has MIN_FREE_MIB free memory, then
# launches up to MAX_PARALLEL train/diagnose/bank tasks (at least
# PER_TASK_MIB free per additional launch) and builds missing LEVIR banks.
# A non-blocking flock on the per-GPU $LOCK prevents overlapping controllers.
#
# Env overrides:
#   STAGE=main                  stage to run (default main)
#   SEED=42                     forwarded as --seed
#   LOG=/tmp/v1_run6_<STAGE>_queue.log
#   STATE=$OUTPUT_ROOT/v1_tier/Run6_queue_state.json
#   BACKGROUND=1                background with setsid nohup; 0 = foreground
#   MIN_FREE_MIB=20000          required free memory gap before the first launch
#   PER_TASK_MIB=10000          free memory required per additional parallel task
#   MAX_PARALLEL=3              maximum concurrent GPU tasks
#   LAUNCH_GRACE_SECONDS=15     wait after launch so nvidia-smi sees the allocation
#   POLL_SECONDS=60             memory wait poll interval
#   MAX_WAIT_SECONDS=0          0 = wait forever
# Trailing args are forwarded to tools/queue_run6.py (e.g. --dry-run, --status).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

stage="${STAGE:-main}"
if [[ ! "$stage" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid STAGE (expected A-Za-z0-9_-): '$stage'" >&2
  exit 2
fi

mode="run"
for arg in "$@"; do
  case "$arg" in
    --dry-run) mode="dry-run" ;;
    --status) mode="status" ;;
    --reset-failed-only) mode="reset" ;;
  esac
done

if [[ "$mode" == "run" || "$mode" == "reset" ]]; then
  if [[ "${APPROVED:-0}" != "1" ]]; then
    echo "Refused: set APPROVED=1 for the Run6 queue (plan stage must be approved)" >&2
    exit 2
  fi
fi
if [[ "$mode" == "run" ]]; then
  require_stage_approved "$stage" "$PLAN" || exit 7
fi

queue_tool="$PROJECT_ROOT/tools/queue_run6.py"
if [[ ! -f "$queue_tool" ]]; then
  echo "ERROR: missing queue tool: $queue_tool" >&2
  exit 4
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock command not found (required for per-GPU serialization)" >&2
  exit 4
fi

seed="${SEED:-42}"
state="${STATE:-$OUTPUT_ROOT/$VERSION/Run6_queue_state.json}"
log="${LOG:-/tmp/v1_run6_${stage}_queue.log}"
min_free_mib="${MIN_FREE_MIB:-20000}"
per_task_mib="${PER_TASK_MIB:-10000}"
max_parallel="${MAX_PARALLEL:-3}"
launch_grace_seconds="${LAUNCH_GRACE_SECONDS:-15}"
poll_seconds="${POLL_SECONDS:-60}"
max_wait_seconds="${MAX_WAIT_SECONDS:-0}"

python_bin="$PY"
if [[ ! -x "$python_bin" ]]; then
  python_bin="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$python_bin" ]]; then
  echo "ERROR: no python interpreter found (expected $PY)" >&2
  exit 2
fi

python_args=(
  --plan "$PLAN"
  --project-root "$PROJECT_ROOT"
  --output-root "$OUTPUT_ROOT"
  --ckpt-root "$CKPT_ROOT"
  --data-root "$DATA_ROOT"
  --stage "$stage"
  --seed "$seed"
  --gpu "$GPU"
  --state "$state"
  --python "$PY"
  --torchrun "$TORCHRUN"
  --min-free-mib "$min_free_mib"
  --per-task-mib "$per_task_mib"
  --max-parallel "$max_parallel"
  --launch-grace-seconds "$launch_grace_seconds"
  --poll-seconds "$poll_seconds"
  --max-wait-seconds "$max_wait_seconds"
  "$@"
)

mkdir -p "$(dirname "$state")" "$(dirname "$log")"

if [[ "$mode" == "dry-run" || "$mode" == "status" || "$mode" == "reset" ]]; then
  exec "$python_bin" "$queue_tool" "${python_args[@]}"
fi

if ! flock -n -E 5 "$LOCK" true; then
  echo "ERROR: GPU$GPU lock is busy: $LOCK (another v1_tier controller/driver is running on GPU$GPU)" >&2
  exit 5
fi

if [[ "${BACKGROUND:-1}" == "1" ]]; then
  setsid nohup flock -n -E 5 "$LOCK" "$python_bin" "$queue_tool" "${python_args[@]}" \
    >> "$log" 2>&1 < /dev/null &
  pid=$!
  log "[queue] launched pid=$pid (background) stage=$stage gpu=$GPU state=$state log=$log max_parallel=$max_parallel min_free_mib=$min_free_mib per_task_mib=$per_task_mib"
  echo "PID=$pid"
  echo "LOG=$log"
  echo "STATE=$state"
  echo "STATUS_CMD=$python_bin $queue_tool --status --state $state"
  echo "RESET_CMD=$python_bin $queue_tool --reset-failed-only --state $state --output-root $OUTPUT_ROOT"
  exit 0
fi

log "[queue] running in foreground stage=$stage gpu=$GPU state=$state log=$log"
exec flock -n -E 5 "$LOCK" "$python_bin" "$queue_tool" "${python_args[@]}"
