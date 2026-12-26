#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-/share_datasets/CD}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/yqwang/outputs/TIER-CD}"
CKPT_ROOT="${CKPT_ROOT:-/share_datasets/yqwang/checkpoints/TIER-CD}"
PLAN="${PLAN:-$PROJECT_ROOT/docs/experiments/v1_tier/Run7_plan.json}"
PY="${PY:-/home/yqwang/miniforge3/envs/tiercd/bin/python}"
TORCHRUN="${TORCHRUN:-/home/yqwang/miniforge3/envs/tiercd/bin/torchrun}"
GPU="${GPU:-1}"
export GPU CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

queue=("$PY" "$PROJECT_ROOT/tools/queue_run7.py" --plan "$PLAN"
       --python "$PY" --torchrun "$TORCHRUN" --project-root "$PROJECT_ROOT"
       --data-root "$DATA_ROOT" --ckpt-root "$CKPT_ROOT" --output-root "$OUTPUT_ROOT"
       --state "${STATE:-$OUTPUT_ROOT/v1_tier/Run7_queue_state.json}"
       --stage "${STAGE:-main}" --seed "${SEED:-42}" --gpu "$GPU"
       --min-free-mib "${MIN_FREE_MIB:-20000}" --max-parallel "${MAX_PARALLEL:-1}"
       --poll-seconds "${POLL_SECONDS:-60}" --max-wait-seconds "${MAX_WAIT_SECONDS:-0}")
