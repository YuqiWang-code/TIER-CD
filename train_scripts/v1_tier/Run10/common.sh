#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-/share_datasets/CD}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/yqwang/outputs/TIER-CD}"
CKPT_ROOT="${CKPT_ROOT:-/share_datasets/yqwang/checkpoints/TIER-CD}"
PLAN="${PLAN:-$PROJECT_ROOT/docs/experiments/v1_tier/Run10_plan.json}"
PY="${PY:-/home/yqwang/miniforge3/envs/tiercd/bin/python}"
TORCHRUN="${TORCHRUN:-/home/yqwang/miniforge3/envs/tiercd/bin/torchrun}"
GPU="${GPU:-0}"
STAGE="${STAGE:-main}"
export GPU STAGE CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

queue=("$PY" "$PROJECT_ROOT/tools/queue_run10.py" --plan "$PLAN"
       --python "$PY" --torchrun "$TORCHRUN" --project-root "$PROJECT_ROOT"
       --data-root "$DATA_ROOT" --ckpt-root "$CKPT_ROOT" --output-root "$OUTPUT_ROOT"
       --stage "$STAGE" --seed "${SEED:-42}" --gpu "$GPU"
       --min-free-mib "${MIN_FREE_MIB:-0}" --max-parallel "${MAX_PARALLEL:-8}" --poll-seconds "${POLL_SECONDS:-15}"
       --max-wait-seconds "${MAX_WAIT_SECONDS:-0}")
if [[ -n "${STATE:-}" ]]; then queue+=(--state "$STATE"); fi
