#!/usr/bin/env bash
# queue_gpu1.sh: launch the GPU1-only Run3 queue controller.
# Requires GPUS=1 (or unset; common.sh enforces GPU1-only), APPROVED=1, and
# plan screen.approved=true.  The controller owns GPU1 scheduling and launches
# its children with QUEUE_ALLOW_CONCURRENT=1 + TIERCD_QUEUE_DIR/TASK (bypassing
# the manual exclusive GPU1 flock); each run still takes its own run lock.
# MAX_JOBS default 2; the memory gate usually limits actual concurrency to 1.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ ${APPROVED:-0} == 1 ]] || { echo "Refused: set APPROVED=1 for the GPU1 Run3 queue controller" >&2; exit 2; }
require_stage_approved screen "$PLAN" Run3 || exit 7
require_queue_gpu1 || exit 2
[[ -f "$ROOT/tools/queue_gpu1.py" ]] || { echo "Missing tools/queue_gpu1.py" >&2; exit 2; }

queue_dir=${QUEUE_DIR:-$OUTROOT/_queue/Run3}
echo "[queue] queue_dir=$queue_dir max_jobs=${MAX_JOBS:-2} gpu=physical1(cuda:0)"
exec python tools/queue_gpu1.py \
  --queue-dir "$queue_dir" \
  --output-root "$OUTROOT/v1_tier" \
  --plan "$PLAN" \
  --max-jobs "${MAX_JOBS:-2}" \
  --poll-seconds "${POLL_SECONDS:-60}" \
  --sample-seconds "${SAMPLE_SECONDS:-45}" \
  --gpu 1 \
  --report-dir "$REPORT_DIR" \
  "$@"
