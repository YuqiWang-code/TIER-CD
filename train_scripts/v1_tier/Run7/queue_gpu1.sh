#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
for arg in "$@"; do
    case "$arg" in
        --dry-run|--status|--reset-failed-only|--check-assets) exec "${queue[@]}" "$@" ;;
    esac
done
if [[ "${BACKGROUND:-0}" == 1 ]]; then
    [[ "${APPROVED:-0}" == 1 ]] || { echo "Run7 requires APPROVED=1" >&2; exit 2; }
    "$PY" -c 'from pathlib import Path
from tools.queue_run7 import load_plan, stage_arms, gpu_policy_check
import os, sys
plan = load_plan(Path(sys.argv[1]))
stage_arms(plan, "main")
gpu_policy_check(int(os.environ["GPU"]), plan["gpu"], os.environ["CUDA_VISIBLE_DEVICES"])' "$PLAN"
    log="${LOG:-/tmp/v1_run7_main_queue_gpu$GPU.log}"
    setsid nohup "${queue[@]}" "$@" </dev/null >>"$log" 2>&1 &
    printf 'Run7 queue pid=%s log=%s\n' "$!" "$log"
else
    exec "${queue[@]}" "$@"
fi
