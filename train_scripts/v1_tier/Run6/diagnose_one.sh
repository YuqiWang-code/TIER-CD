#!/usr/bin/env bash
# diagnose_one.sh <ARM_ID> <KIND> [SEED=42]
#
# Run tools/diagnose_v6.py on the val split for one completed Run6 arm.
#   KIND = best | last | epoch_010 | epoch_030 | epoch_059 | all
#   best/last resolve the summary checkpoint or glob fallback; epoch_* resolve
#   $CKPT_DIR/diagnostic_epoch_<NNN>.pth.  Output:
#     $RUN_DIR/diagnostics_val_<KIND>.json
# GPU1 only (common.sh forces CUDA_VISIBLE_DEVICES=1; cuda:0 is the single
# visible logical GPU).  Never touches the test split.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash train_scripts/v1_tier/Run6/diagnose_one.sh <ARM_ID> <best|last|epoch_010|epoch_030|epoch_059|all> [SEED=42]" >&2
  exit 2
fi
arm_id="$1"
kind="$2"
seed="${3:-42}"
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer: $seed" >&2
  exit 2
fi
case "$kind" in
  best|last|epoch_010|epoch_030|epoch_059|all) ;;
  *)
    echo "Unknown KIND: $kind (expected best|last|epoch_010|epoch_030|epoch_059|all)" >&2
    exit 2
    ;;
esac

arm_config "$arm_id" || exit 2
require_arm_approved "$ARM_ID" "$seed" || exit 7

RUN_DIR="$OUTPUT_ROOT/$VERSION/$RUN_NAME/$DATASET_DIR"
CKPT_DIR="$CKPT_ROOT/$VERSION/$RUN_NAME/$DATASET_DIR"
CONFIG="$RUN_DIR/config.json"
TOOL="$PROJECT_ROOT/tools/diagnose_v6.py"
# Run6 diagnostics always use the baseline-B arm of the same dataset/seed as the
# shared reference (windows, photometric view, local replays).  The queue trains
# B before I/E/ALL; if B is not finished yet this script fails instead of falling
# back to the candidate's own windows.
REF_RUN_NAME="Run6_B_${LABEL}_seed${seed}_strict"
REF_RUN_DIR="$OUTPUT_ROOT/$VERSION/$REF_RUN_NAME/$DATASET_DIR"
REF_CKPT_DIR="$CKPT_ROOT/$VERSION/$REF_RUN_NAME/$DATASET_DIR"
REF_CONFIG="$REF_RUN_DIR/config.json"

if [[ ! -f "$TOOL" ]]; then
  echo "ERROR: missing tool: $TOOL" >&2
  exit 4
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: run config missing (training not finished?): $CONFIG" >&2
  exit 4
fi

resolve_ckpt_from() {
  local out_dir="$1" ckpt_dir="$2" kind="$3"
  run_python - "$out_dir" "$ckpt_dir" "$kind" <<'PY'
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
elif kind.startswith("epoch_"):
    path = os.path.join(ckpt_dir, f"diagnostic_epoch_{kind.split('_', 1)[1]}.pth")
    if not os.path.isfile(path):
        print(f"ERROR: diagnostic checkpoint missing: {path}", file=sys.stderr)
        sys.exit(4)
    print(os.path.abspath(path))
else:
    print(f"ERROR: unknown checkpoint kind: {kind}", file=sys.stderr)
    sys.exit(4)
PY
}

resolve_ckpt() {
  local kind="$1"
  resolve_ckpt_from "$RUN_DIR" "$CKPT_DIR" "$kind"
}

if [[ ! -f "$REF_CONFIG" ]]; then
  echo "ERROR: reference B run config missing (train B first?): $REF_CONFIG" >&2
  exit 4
fi
if ! REF_CKPT="$(resolve_ckpt_from "$REF_RUN_DIR" "$REF_CKPT_DIR" best)"; then
  echo "ERROR: cannot resolve reference B best checkpoint under $REF_CKPT_DIR (run=$REF_RUN_NAME)" >&2
  exit 4
fi

run_diag() {
  local kind="$1" ckpt="$2" out="$3"
  log "[diag] arm_id=$arm_id dataset=$CLI_DATASET kind=$kind run=$RUN_NAME device=cuda:0 (physical GPU$GPU) ckpt=$ckpt reference_B=$REF_CKPT"
  log "[diag] output=$out"
  if ! "$PY" "$TOOL" \
      --checkpoint "$ckpt" \
      --reference-checkpoint "$REF_CKPT" \
      --reference-config "$REF_CONFIG" \
      --dataset "$CLI_DATASET" \
      --run "$RUN_NAME" \
      --split val \
      --output "$out" \
      --device cuda:0 \
      --config "$CONFIG" \
      --data-root "$DATA_ROOT" \
      --output-root "$OUTPUT_ROOT" \
      --project-root "$PROJECT_ROOT" \
      --batch-size 8 \
      --workers 4; then
    echo "ERROR: diagnose_v6.py failed (arm_id=$arm_id run=$RUN_NAME kind=$kind)" >&2
    return 5
  fi
  if [[ ! -s "$out" ]]; then
    echo "ERROR: diagnose_v6.py did not produce output: $out" >&2
    return 5
  fi
  log "[diag] wrote $out"
  return 0
}

if [[ "$kind" == "all" ]]; then
  missing_epoch=0
  for k in best last; do
    ckpt="$(resolve_ckpt "$k")" || exit 4
    run_diag "$k" "$ckpt" "$RUN_DIR/diagnostics_val_${k}.json" || exit $?
  done
  for k in epoch_010 epoch_030 epoch_059; do
    if ckpt="$(resolve_ckpt "$k" 2>/dev/null)"; then
      run_diag "$k" "$ckpt" "$RUN_DIR/diagnostics_val_${k}.json" || exit $?
    else
      log "[diag] ERROR: $k checkpoint absent for $arm_id ($DATASET_DIR)"
      missing_epoch=1
    fi
  done
  if [[ "$missing_epoch" -ne 0 ]]; then
    echo "ERROR: kind=all requires diagnostic epoch checkpoints 010/030/059; run incomplete" >&2
    exit 4
  fi
else
  ckpt="$(resolve_ckpt "$kind")" || exit 4
  run_diag "$kind" "$ckpt" "$RUN_DIR/diagnostics_val_${kind}.json" || exit $?
fi

log "[diag] DONE arm_id=$arm_id dataset=$CLI_DATASET run=$RUN_NAME kind=$kind"
exit 0
