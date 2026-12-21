#!/usr/bin/env bash
# diagnose_one.sh <ARM> [SEED=42]
#
# Run tools/diagnose_v5.py on the val split for the best and last checkpoints of
# one completed Run5 arm, plus any preserved diagnostic checkpoints
# (diagnostic_epoch_010/030/059.pth -> diagnostics_val_epoch_010/030/059.json).
# GPU1 only (common.sh forces CUDA_VISIBLE_DEVICES=1; --device cuda:0 is the
# single visible logical GPU).  Never touches the test split.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash train_scripts/v1_tier/Run5/diagnose_one.sh <ARM> [SEED=42]" >&2
  exit 2
fi
arm="$1"
seed="${2:-42}"
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer: $seed" >&2
  exit 2
fi
arm_config "$arm" || exit 2
require_arm_stage_approved "$arm" "$seed" "$ROUTER" "$ICTPD" "$ECSR"

RUN="Run5_${arm}_sysu_seed${seed}_strict"
RUN_DIR="$(run_dir "$arm" "$seed")"
CKPT_DIR="$(ckpt_dir "$arm" "$seed")"
CONFIG="$RUN_DIR/config.json"
TOOL="$PROJECT_ROOT/tools/diagnose_v5.py"

if [[ ! -f "$TOOL" ]]; then
  echo "ERROR: missing tool: $TOOL" >&2
  exit 4
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: run config missing (training not finished?): $CONFIG" >&2
  exit 4
fi

# Resolve best/last checkpoint path (stdout); messages go to stderr.
resolve_ckpt() {
  local kind="$1"
  run_python - "$RUN_DIR" "$CKPT_DIR" "$kind" <<'PY'
import glob
import json
import os
import sys

out_dir, ckpt_dir, kind = sys.argv[1:4]
summary_path = os.path.join(out_dir, "summary.json")
summary = None
if os.path.isfile(summary_path):
    try:
        with open(summary_path, encoding="utf-8") as fh:
            summary = json.load(fh)
    except Exception as exc:
        print(f"[diag] warning: cannot parse {summary_path}: {exc}", file=sys.stderr)
        summary = None


def try_summary_key(key):
    if not isinstance(summary, dict):
        return None
    value = summary.get(key)
    if not value:
        return None
    value = str(value)
    for cand in (
        value,
        os.path.join(ckpt_dir, value),
        os.path.join(ckpt_dir, os.path.basename(value)),
        os.path.join(out_dir, value),
        os.path.join(out_dir, os.path.basename(value)),
    ):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


if kind == "best":
    found = None
    for key in ("best_checkpoint", "best_ckpt", "best"):
        found = try_summary_key(key)
        if found:
            break
    if not found:
        candidates = sorted(glob.glob(os.path.join(ckpt_dir, "*_best_F1=*.pth")))
        if not candidates:
            candidates = sorted(glob.glob(os.path.join(ckpt_dir, "*best*.pth")))
        if len(candidates) == 1:
            found = os.path.abspath(candidates[0])
        elif len(candidates) > 1:
            print(f"ERROR: ambiguous best checkpoint candidates under {ckpt_dir}: {candidates}", file=sys.stderr)
            sys.exit(4)
    if not found:
        print(f"ERROR: cannot locate best checkpoint under {ckpt_dir} (summary={summary_path})", file=sys.stderr)
        sys.exit(4)
    print(found)
elif kind == "last":
    found = None
    for key in ("last_checkpoint", "last_ckpt", "last"):
        found = try_summary_key(key)
        if found:
            break
    if not found:
        direct = os.path.join(ckpt_dir, "last.pth")
        if os.path.isfile(direct):
            found = os.path.abspath(direct)
    if not found:
        candidates = sorted(glob.glob(os.path.join(ckpt_dir, "*_last*.pth")))
        if not candidates:
            candidates = sorted(
                p for p in glob.glob(os.path.join(ckpt_dir, "*last*.pth"))
                if "best" not in os.path.basename(p).lower()
            )
        if len(candidates) == 1:
            found = os.path.abspath(candidates[0])
        elif len(candidates) > 1:
            print(f"ERROR: ambiguous last checkpoint candidates under {ckpt_dir}: {candidates}", file=sys.stderr)
            sys.exit(4)
    if not found:
        print(f"ERROR: cannot locate last checkpoint under {ckpt_dir} (summary={summary_path})", file=sys.stderr)
        sys.exit(4)
    print(found)
else:
    print(f"ERROR: unknown checkpoint kind: {kind}", file=sys.stderr)
    sys.exit(4)
PY
}

run_diag() {
  local kind="$1" ckpt="$2" out="$3"
  log "[diag] arm=$arm seed=$seed kind=$kind run=$RUN device=cuda:0 (physical GPU1) ckpt=$ckpt"
  log "[diag] output=$out"
  if ! "$PY" "$TOOL" \
      --checkpoint "$ckpt" \
      --dataset SYSU \
      --run "$RUN" \
      --split val \
      --output "$out" \
      --device cuda:0 \
      --config "$CONFIG" \
      --data-root "$DATA_ROOT" \
      --output-root "$OUTPUT_ROOT" \
      --project-root "$PROJECT_ROOT" \
      --batch-size 8 \
      --workers 4; then
    echo "ERROR: diagnose_v5.py failed (arm=$arm seed=$seed kind=$kind)" >&2
    return 5
  fi
  if [[ ! -s "$out" ]]; then
    echo "ERROR: diagnose_v5.py did not produce output: $out" >&2
    return 5
  fi
  log "[diag] wrote $out"
  return 0
}

for kind in best last; do
  if ! ckpt="$(resolve_ckpt "$kind")"; then
    echo "ERROR: could not resolve $kind checkpoint for arm=$arm seed=$seed" >&2
    exit 4
  fi
  run_diag "$kind" "$ckpt" "$RUN_DIR/diagnostics_val_${kind}.json" || exit $?
done

# Preserve the Run5 §6 diagnostic epochs when train.py saved them (0-based
# epochs 10, 30, 59 -> diagnostic_epoch_010/030/059.pth).
shopt -s nullglob
diag_ckpts=("$CKPT_DIR"/diagnostic_epoch_*.pth)
for ckpt in "${diag_ckpts[@]}"; do
  base="$(basename "$ckpt")"
  eee="${base#diagnostic_epoch_}"
  eee="${eee%.pth}"
  kind="epoch_${eee}"
  run_diag "$kind" "$ckpt" "$RUN_DIR/diagnostics_val_${kind}.json" || exit $?
done
shopt -u nullglob

log "[diag] DONE arm=$arm seed=$seed run=$RUN (best, last, and diagnostic epochs if present)"
exit 0
