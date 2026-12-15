#!/usr/bin/env bash
# diagnose_one.sh <ARM> <DATASET> <SEED> [KIND] [--full-epoch N]
# KIND: best (default) | last | epoch010 | epoch030 | epoch059 | all
# Runs tools/diagnose_v3.py (val split only) on physical GPU1.  `all` runs
# best, last, epoch010, epoch030, epoch059 (all diagnostics required by the plan
# validator); epoch059 is the only one that runs the full-val pass by default.
# Existing diagnostics are never overwritten unless DIAG_OVERWRITE=1, in which
# case the old file is preserved with a .prev_<timestamp>.json suffix.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

usage() {
  echo "Usage: diagnose_one.sh <ARM> <DATASET> <SEED> [best|last|epoch010|epoch030|epoch059|all] [--full-epoch N]" >&2
}
if [[ $# -lt 3 ]]; then usage; exit 2; fi
arm=$1; ds=$2; seed=$3; shift 3
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "SEED must be a non-negative integer: $seed" >&2; exit 2; }
arm_config "$arm" || exit 2
canonical=$(canonical_ds "$ds") || exit 2
run=$(run_name "$arm" "$ds" "$seed") || exit 2

kind=best
if [[ $# -gt 0 && $1 != --* ]]; then kind=$1; shift; fi
full_override=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --full-epoch) [[ $# -ge 2 ]] || { echo "--full-epoch requires an integer" >&2; exit 2; }; full_override=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown diagnose_one.sh argument: $1" >&2; usage; exit 2 ;;
  esac
done
if [[ -n "$full_override" && ! "$full_override" =~ ^-?[0-9]+$ ]]; then
  echo "--full-epoch must be an integer (or -1 to disable): $full_override" >&2; exit 2
fi
case "$kind" in
  best|last|epoch010|epoch030|epoch059) kinds=("$kind") ;;
  all) kinds=(best last epoch010 epoch030 epoch059) ;;
  *) echo "kind must be best, last, epoch010, epoch030, epoch059 or all: $kind" >&2; exit 2 ;;
esac

out="$OUTROOT/v1_tier/$run/$canonical"
ck="$CKROOT/v1_tier/$run/$canonical"
case "$out$ck" in *_smoke*) echo "Refused: diagnosis never writes to _smoke directories ($out)" >&2; exit 2 ;; esac

# Plan approval gate (run must be listed in an approved Run3 stage).
gate_diag_run Run3 "$run" || exit 7

# Resolve all checkpoints before touching the GPU so failures are clean.
declare -A CKPT=()
for k in "${kinds[@]}"; do
  case "$k" in
    best)
      ckpt=$(python - "$out" "$ck" "$canonical" <<'PY'
import glob
import json
import os
import sys

out, ck, canonical = sys.argv[1:4]
summary_path = os.path.join(out, "summary.json")
candidates = []
if os.path.isfile(summary_path):
    try:
        with open(summary_path, encoding="utf-8") as fh:
            summary = json.load(fh)
    except Exception:  # noqa: BLE001
        summary = None
    if isinstance(summary, dict) and summary.get("best_checkpoint"):
        value = str(summary["best_checkpoint"])
        for cand in (
            value,
            os.path.join(ck, value),
            os.path.join(ck, os.path.basename(value)),
            os.path.join(out, os.path.basename(value)),
        ):
            if os.path.isfile(cand):
                candidates.append(os.path.abspath(cand))
                break
        else:
            print(
                f"ERROR: summary.json best_checkpoint={value!r} not found under {ck}",
                file=sys.stderr,
            )
            sys.exit(4)
if not candidates:
    found = sorted(glob.glob(os.path.join(ck, f"{canonical}_best_F1=*.pth")))
    if len(found) == 1:
        candidates = [os.path.abspath(found[0])]
    elif len(found) == 0:
        print(
            f"ERROR: cannot locate best checkpoint: no summary.json best_checkpoint and no "
            f"{ck}/{canonical}_best_F1=*.pth",
            file=sys.stderr,
        )
        sys.exit(4)
    else:
        print(
            f"ERROR: ambiguous best checkpoint candidates: {found}; summary.json missing/invalid",
            file=sys.stderr,
        )
        sys.exit(4)
print(candidates[0])
PY
) || exit 4
      ;;
    last) ckpt="$ck/last.pth" ;;
    epoch010) ckpt="$ck/diagnostic_epoch_010.pth" ;;
    epoch030) ckpt="$ck/diagnostic_epoch_030.pth" ;;
    epoch059) ckpt="$ck/diagnostic_epoch_059.pth" ;;
  esac
  if [[ ! -f "$ckpt" ]]; then
    echo "Missing checkpoint for kind=$k: $ckpt" >&2
    exit 4
  fi
  CKPT[$k]=$ckpt
done

[[ -f "$ROOT/tools/diagnose_v3.py" ]] || { echo "Missing tools/diagnose_v3.py" >&2; exit 4; }
mkdir -p "$out"

lock_run "$run"
lock_gpu

for k in "${kinds[@]}"; do
  ckpt=${CKPT[$k]}
  case "$k" in
    best) tag=best ;;
    last) tag=last ;;
    epoch010) tag=10 ;;
    epoch030) tag=30 ;;
    epoch059) tag=59 ;;
  esac
  if [[ -n "$full_override" ]]; then
    full_epoch=$full_override
  elif [[ "$k" == epoch059 ]]; then
    full_epoch=59
  else
    full_epoch=-1
  fi
  final="$out/diagnostics_val_${k}.json"
  if [[ -f "$final" ]]; then
    if [[ ${DIAG_OVERWRITE:-0} == 1 ]]; then
      prev="$out/diagnostics_val_${k}.prev_$(date +%Y%m%d_%H%M%S).json"
      mv "$final" "$prev"
      echo "[diag] preserved previous diagnostics as $prev" >&2
    else
      echo "Refused: diagnostics already exists: $final (set DIAG_OVERWRITE=1 to rerun; old file is preserved)" >&2
      exit 3
    fi
  fi
  tmp="$out/diagnostics_val_${k}.pending.json"
  if [[ -e "$tmp" ]]; then
    echo "Refused: pending diagnostics artifact exists (inspect/remove manually): $tmp" >&2
    exit 3
  fi
  echo "[diag] start run=$run kind=$k checkpoint=$ckpt full_epoch=$full_epoch output=$final"
  python tools/diagnose_v3.py \
    --checkpoint "$ckpt" --dataset "$canonical" --run "$run" --split val \
    --data-root "$DATAROOT" --batch-size 8 --workers 4 --seed 42 --device cuda \
    --epoch-tag "$tag" --full-epoch "$full_epoch" --output "$tmp"
  [[ -s "$tmp" ]] || { echo "diagnose_v3.py did not produce a non-empty file: $tmp" >&2; exit 5; }
  mv "$tmp" "$final"
  echo "[diag] done run=$run kind=$k output=$final"
done
