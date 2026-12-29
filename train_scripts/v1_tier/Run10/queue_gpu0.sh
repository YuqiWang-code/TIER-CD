#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
for arg in "$@"; do
    case "$arg" in
        --dry-run|--status|--reset-failed-only|--check-assets) exec "${queue[@]}" "$@" ;;
    esac
done
if [[ "${BACKGROUND:-0}" == 1 ]]; then
    [[ "${APPROVED:-0}" == 1 ]] || { echo "Run10 requires APPROVED=1" >&2; exit 2; }
    stage="$("$PY" -c 'import os
from tools.queue_run10 import build_parser, load_plan, stage_arms, gpu_policy_check
args = build_parser().parse_args()
plan = load_plan(args.plan)
stage_arms(plan, args.stage)
gpu_policy_check(args.gpu, plan["gpu"], os.environ["CUDA_VISIBLE_DEVICES"])
print(args.stage)' "${queue[@]:2}" "$@")"
    log="${LOG:-/tmp/v1_run10_${stage}_queue_gpu$GPU.log}"
    setsid nohup "${queue[@]}" "$@" </dev/null >>"$log" 2>&1 &
    printf 'Run10 queue pid=%s log=%s\n' "$!" "$log"
else
    exec "${queue[@]}" "$@"
fi
