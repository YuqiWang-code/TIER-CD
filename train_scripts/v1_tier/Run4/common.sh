#!/usr/bin/env bash
# Run4 (TIER-CD, v1_tier) shared environment, paths, arm table and GPU1-only policy.
# Source this file from every Run4 script; never execute it directly.
#
# Run4 training/diagnostics are allowed ONLY on physical GPU 1:
#   - GPU env (if set) must be 1, otherwise exit 2.
#   - CUDA_VISIBLE_DEVICES is forced to 1; Run4 never touches GPU 0 and never
#     switches cards when GPU 1 is busy (it waits instead).
set -euo pipefail

# ---- project / data / output roots -----------------------------------------
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${PROJECT_ROOT:-}" ]]; then
  PROJECT_ROOT="$(cd "$_COMMON_DIR/../../.." 2>/dev/null && pwd || true)"
  if [[ -z "$PROJECT_ROOT" ]]; then
    PROJECT_ROOT=/home/yqwang/projects/TIER-CD
  fi
fi
export PROJECT_ROOT

DATA_ROOT="${DATA_ROOT:-/share_datasets/CD}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/yqwang/outputs/TIER-CD}"
CKPT_ROOT="${CKPT_ROOT:-/share_datasets/yqwang/checkpoints/TIER-CD}"
VERSION=v1_tier
DATASET_DIR=SYSU-CD-256
PLAN="${PLAN:-$PROJECT_ROOT/docs/experiments/v1_tier/Run4_plan.json}"
PY="${PY:-/home/yqwang/miniforge3/envs/tiercd/bin/python}"
TORCHRUN="${TORCHRUN:-/home/yqwang/miniforge3/envs/tiercd/bin/torchrun}"
export DATA_ROOT OUTPUT_ROOT CKPT_ROOT VERSION DATASET_DIR PLAN PY TORCHRUN

# ---- python environment ----------------------------------------------------
if [[ ! -x "$PY" && -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  conda activate tiercd || true
fi
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Python used for small JSON/plan checks (falls back to system python locally).
run_python() {
  if [[ -x "$PY" ]]; then
    "$PY" "$@"
  elif command -v python3 >/dev/null 2>&1; then
    python3 "$@"
  elif command -v python >/dev/null 2>&1; then
    python "$@"
  else
    echo "ERROR: no python interpreter found (expected $PY)" >&2
    return 127
  fi
}

# ---- GPU1-only enforcement -------------------------------------------------
GPU="${GPU:-1}"
if [[ "$GPU" != "1" ]]; then
  echo "Run4 training only uses GPU 1 (CUDA_VISIBLE_DEVICES=1); refusing GPU=$GPU" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && "${CUDA_VISIBLE_DEVICES}" != "1" ]]; then
  echo "Run4 training only uses GPU 1 (CUDA_VISIBLE_DEVICES=1); refusing CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
export GPU=1
export CUDA_VISIBLE_DEVICES=1

# Serializes GPU1 work between the queue controller and manual drivers.
LOCK="${LOCK:-/tmp/tiercd_v1_gpu1.lock}"

# ---- frozen Run4 assets ----------------------------------------------------
BANK_PATH="$CKPT_ROOT/$VERSION/assets/$DATASET_DIR/ictpd_bank_k16.pth"
BANK_SHA=fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c
STATS_PATH="$CKPT_ROOT/$VERSION/assets/$DATASET_DIR/ictpd_v4_center_stats.json"
STATS_SHA=e30ba7af3857251f9a51f640e592bc2d7ebac723991a9e1ef887952290f5534a
LOCAL_STATS="$PROJECT_ROOT/docs/experiments/v1_tier/Run4_ictpd_v4_center_stats.json"
export BANK_PATH BANK_SHA STATS_PATH STATS_SHA LOCAL_STATS

# ---- helpers ---------------------------------------------------------------
log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit "${DIE_CODE:-1}"
}

# run_dir ARM SEED -> $OUTPUT_ROOT/v1_tier/Run4_<ARM>_sysu_seed<SEED>_strict/SYSU-CD-256
run_dir() {
  printf '%s/%s/Run4_%s_sysu_seed%s_strict/%s' "$OUTPUT_ROOT" "$VERSION" "$1" "$2" "$DATASET_DIR"
}

# ckpt_dir ARM SEED -> same relative layout under CKPT_ROOT
ckpt_dir() {
  printf '%s/%s/Run4_%s_sysu_seed%s_strict/%s' "$CKPT_ROOT" "$VERSION" "$1" "$2" "$DATASET_DIR"
}

# expect_asset PATH SHA256 -> 0 when file exists and sha256sum matches, 1 otherwise.
expect_asset() {
  local path="${1:?expect_asset requires path}"
  local want="${2:?expect_asset requires sha256}"
  local got
  if [[ ! -f "$path" ]]; then
    echo "[asset] missing: $path" >&2
    return 1
  fi
  got="$(sha256sum "$path" | awk '{print $1}')"
  if [[ "$got" != "$want" ]]; then
    echo "[asset] sha256 mismatch: $path got=$got expected=$want" >&2
    return 1
  fi
  echo "[asset] verified $path sha256=$got"
  return 0
}

# ALLOWED_ARMS: pre-registered Run4 arms (B/A/I4/E4_POINT/E4 + future controls).
ALLOWED_ARMS="B A I4 E4_POINT E4 I4_SIGN I4_NOINTERV E4_PAIR A_E4 I4_E4"

# arm_config ARM: sets ROUTER ICTPD ECSR NEED_BANK NEED_STATS; returns 2 on unknown arm.
arm_config() {
  local arm="${1:-}"
  ROUTER=off
  ICTPD=off
  ECSR=off
  NEED_BANK=0
  NEED_STATS=0
  case "$arm" in
    B)
      ROUTER=off; ICTPD=off; ECSR=off; NEED_BANK=0; NEED_STATS=0
      ;;
    A)
      ROUTER=v3; ICTPD=off; ECSR=off; NEED_BANK=0; NEED_STATS=0
      ;;
    I4)
      ROUTER=v3; ICTPD=v4_full; ECSR=off; NEED_BANK=1; NEED_STATS=1
      ;;
    E4_POINT)
      ROUTER=off; ICTPD=off; ECSR=v4_point; NEED_BANK=0; NEED_STATS=0
      ;;
    E4)
      ROUTER=off; ICTPD=off; ECSR=v4_full; NEED_BANK=0; NEED_STATS=0
      ;;
    I4_SIGN)
      ROUTER=v3; ICTPD=v4_sign; ECSR=off; NEED_BANK=0; NEED_STATS=0
      ;;
    I4_NOINTERV)
      ROUTER=v3; ICTPD=v4_no_interv; ECSR=off; NEED_BANK=1; NEED_STATS=1
      ;;
    E4_PAIR)
      ROUTER=off; ICTPD=off; ECSR=v4_pair; NEED_BANK=0; NEED_STATS=0
      ;;
    A_E4)
      ROUTER=v3; ICTPD=off; ECSR=v4_full; NEED_BANK=0; NEED_STATS=0
      ;;
    I4_E4)
      ROUTER=v3; ICTPD=v4_full; ECSR=v4_full; NEED_BANK=1; NEED_STATS=1
      ;;
    *)
      echo "Unknown Run4 arm: '${arm}' (allowed: $ALLOWED_ARMS)" >&2
      return 2
      ;;
  esac
  return 0
}

# require_stage_approved STAGE [PLAN]: require plan gpu==1, stage exists, approved is true, arms non-empty.
require_stage_approved() {
  local stage="${1:-screen}"
  local plan_path="${2:-$PLAN}"
  if [[ ! -f "$plan_path" ]]; then
    echo "ERROR: plan file missing: $plan_path" >&2
    return 1
  fi
  run_python - "$plan_path" "$stage" <<'PY'
import json
import sys

plan_path, stage = sys.argv[1:3]
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("gpu") != 1:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != 1 ({plan_path})", file=sys.stderr)
    sys.exit(1)
entry = (plan.get("stages") or {}).get(stage)
if not isinstance(entry, dict):
    print(f"ERROR: plan stage missing: {stage}", file=sys.stderr)
    sys.exit(1)
if entry.get("approved") is not True:
    print(f"ERROR: plan stage '{stage}' is not approved (approved={entry.get('approved')!r})", file=sys.stderr)
    sys.exit(1)
arms = entry.get("arms") or []
if not arms:
    print(f"ERROR: plan stage '{stage}' has no arms", file=sys.stderr)
    sys.exit(1)
print(f"[plan] stage '{stage}' approved ({len(arms)} arms)")
PY
}

# lock_gpu1: take a non-blocking exclusive flock on fd 9 for this process tree.
lock_gpu1() {
  mkdir -p "$(dirname "$LOCK")"
  exec 9>"$LOCK"
  if ! flock -n 9; then
    echo "ERROR: GPU1 lock is busy: $LOCK (another Run4 controller/driver is running)" >&2
    exit 5
  fi
}
