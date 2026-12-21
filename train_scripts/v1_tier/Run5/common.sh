#!/usr/bin/env bash
# Run5 (TIER-CD, v1_tier) shared environment, paths, arm table and GPU1-only policy.
# Source this file from every Run5 script; never execute it directly.
#
# Run5 training/diagnostics are allowed ONLY on physical GPU 1:
#   - GPU env (if set) must be 1, otherwise exit 2.
#   - CUDA_VISIBLE_DEVICES is forced to 1; Run5 never touches GPU 0 and never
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
VERSION="${VERSION:-v1_tier}"
DATASET_DIR="${DATASET_DIR:-SYSU-CD-256}"
PLAN="${PLAN:-$PROJECT_ROOT/docs/experiments/v1_tier/Run5_plan.json}"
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
  echo "Run5 training only uses GPU 1 (CUDA_VISIBLE_DEVICES=1); refusing GPU=$GPU" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && "${CUDA_VISIBLE_DEVICES}" != "1" ]]; then
  echo "Run5 training only uses GPU 1 (CUDA_VISIBLE_DEVICES=1); refusing CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
export GPU=1
export CUDA_VISIBLE_DEVICES=1

# Serializes GPU1 work between the queue controller and manual drivers.
LOCK="${LOCK:-/tmp/tiercd_v1_gpu1.lock}"

# ---- frozen Run5 assets ----------------------------------------------------
# Run5 has no router and no validation center statistics: only the Run4 frozen
# training-split prototype bank (k=16) is needed, and only by ICTPD v5 arms.
BANK_PATH="$CKPT_ROOT/$VERSION/assets/$DATASET_DIR/ictpd_bank_k16.pth"
BANK_SHA=fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c
export BANK_PATH BANK_SHA

# ---- helpers ---------------------------------------------------------------
log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit "${DIE_CODE:-1}"
}

# run_dir ARM SEED -> $OUTPUT_ROOT/v1_tier/Run5_<ARM>_sysu_seed<SEED>_strict/SYSU-CD-256
run_dir() {
  printf '%s/%s/Run5_%s_sysu_seed%s_strict/%s' "$OUTPUT_ROOT" "$VERSION" "$1" "$2" "$DATASET_DIR"
}

# ckpt_dir ARM SEED -> same relative layout under CKPT_ROOT
ckpt_dir() {
  printf '%s/%s/Run5_%s_sysu_seed%s_strict/%s' "$CKPT_ROOT" "$VERSION" "$1" "$2" "$DATASET_DIR"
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

# ALLOWED_ARMS: Run5 pre-registered arms.  Seed-confirmation arms are added
# after the screen/module stage by extending this table and the plan.
ALLOWED_ARMS="B P R E5 I5 R_NOPROTECT E5_RANDOM I5_SHUFFLE I5_NOINTERV I5_E5"

# arm_config ARM: sets ROUTER ICTPD ECSR NEED_BANK; returns 2 on unknown arm.
arm_config() {
  local arm="${1:-}"
  ROUTER=off
  ICTPD=off
  ECSR=off
  NEED_BANK=0
  case "$arm" in
    B)
      ROUTER=off; ICTPD=off; ECSR=off; NEED_BANK=0
      ;;
    P)
      ROUTER=off; ICTPD=off; ECSR=v4_point; NEED_BANK=0
      ;;
    R)
      ROUTER=off; ICTPD=off; ECSR=v5_region; NEED_BANK=0
      ;;
    E5)
      ROUTER=off; ICTPD=off; ECSR=v5_full; NEED_BANK=0
      ;;
    I5)
      ROUTER=off; ICTPD=v5_full; ECSR=v5_evidence; NEED_BANK=1
      ;;
    R_NOPROTECT)
      ROUTER=off; ICTPD=off; ECSR=v5_noprotect; NEED_BANK=0
      ;;
    E5_RANDOM)
      ROUTER=off; ICTPD=off; ECSR=v5_random; NEED_BANK=0
      ;;
    I5_SHUFFLE)
      ROUTER=off; ICTPD=v5_shuffle; ECSR=v5_evidence; NEED_BANK=1
      ;;
    I5_NOINTERV)
      ROUTER=off; ICTPD=v5_no_interv; ECSR=v5_evidence; NEED_BANK=1
      ;;
    I5_E5)
      ROUTER=off; ICTPD=v5_full; ECSR=v5_joint; NEED_BANK=1
      ;;
    *)
      echo "Unknown Run5 arm: '${arm}' (allowed: $ALLOWED_ARMS)" >&2
      return 2
      ;;
  esac
  return 0
}

# require_stage_approved STAGE [PLAN]: require plan schema, gpu==1, stage exists,
# approved is true, and arms non-empty.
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
if plan.get("schema") != "run5-plan-1":
    print(f"ERROR: plan schema={plan.get('schema')!r} != 'run5-plan-1' ({plan_path})", file=sys.stderr)
    sys.exit(1)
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

# require_arm_stage_approved ARM SEED ROUTER ICTPD ECSR [PLAN]: find the
# pre-registered stage entry for ARM+SEED (seed defaults to plan seed) and
# require that (a) the owning stage is approved, (b) the entry's modes match
# the arm_config used to launch, and (c) the entry's run name matches the
# default Run5 name. Mode fields omitted on a stage entry fall back to the
# base arm entry from earlier stages (used by seed-confirmation entries).
require_arm_stage_approved() {
  local arm="${1:?arm required}"
  local seed="${2:?seed required}"
  local router="${3:-off}"
  local ictpd="${4:-off}"
  local ecsr="${5:-off}"
  local plan_path="${6:-$PLAN}"
  if [[ ! -f "$plan_path" ]]; then
    echo "ERROR: plan file missing: $plan_path" >&2
    return 1
  fi
  run_python - "$plan_path" "$arm" "$seed" "$router" "$ictpd" "$ecsr" <<'PY'
import json
import sys

plan_path, arm, seed_text, router, ictpd, ecsr = sys.argv[1:7]
try:
    seed = int(seed_text)
except ValueError:
    print(f"ERROR: invalid seed {seed_text!r}", file=sys.stderr)
    sys.exit(1)
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("schema") != "run5-plan-1":
    print(f"ERROR: plan schema={plan.get('schema')!r} != 'run5-plan-1' ({plan_path})", file=sys.stderr)
    sys.exit(1)
if plan.get("gpu") != 1:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != 1 ({plan_path})", file=sys.stderr)
    sys.exit(1)
plan_seed = int(plan.get("seed", 42))
stages = plan.get("stages") or {}
stages_in_order = list(stages.values())


def _items(stage_entry):
    return [
        item for item in (stage_entry.get("arms") or [])
        if isinstance(item, dict) and str(item.get("arm") or "").strip()
    ]


base_item = None
for entry in stages_in_order:
    if not isinstance(entry, dict):
        continue
    for item in _items(entry):
        if str(item["arm"]).strip() == arm:
            base_item = item
            break
    if base_item is not None:
        break
if base_item is None:
    print(f"ERROR: arm {arm!r} is not pre-registered in any plan stage ({plan_path})", file=sys.stderr)
    sys.exit(1)


def _expected(item, key):
    value = item.get(key)
    if value is None and base_item is not item:
        value = base_item.get(key)
    if value is None:
        value = "off"
    return str(value)


matched_stage = None
matched_item = None
for stage_name, entry in stages.items():
    if not isinstance(entry, dict):
        continue
    for item in _items(entry):
        if str(item["arm"]).strip() != arm:
            continue
        item_seed = int(item.get("seed", plan_seed))
        if item_seed != seed:
            continue
        matched_stage = stage_name
        matched_item = item
        break
    if matched_item is not None:
        break
if matched_item is None:
    allowed = []
    for stage_name, entry in stages.items():
        if not isinstance(entry, dict):
            continue
        for item in _items(entry):
            if str(item["arm"]).strip() == arm:
                allowed.append(f"{stage_name}:seed{int(item.get('seed', plan_seed))}")
    print(
        f"ERROR: arm {arm!r} seed {seed} is not a pre-registered Run5 run "
        f"(allowed for this arm: {', '.join(allowed) or 'none'})",
        file=sys.stderr,
    )
    sys.exit(1)
stage_entry = stages[matched_stage]
if stage_entry.get("approved") is not True:
    print(
        f"ERROR: plan stage {matched_stage!r} for arm {arm!r} seed {seed} is not approved "
        f"(approved={stage_entry.get('approved')!r}); review {plan_path} first",
        file=sys.stderr,
    )
    sys.exit(1)
if not stage_entry.get("arms"):
    print(f"ERROR: plan stage {matched_stage!r} has no arms", file=sys.stderr)
    sys.exit(1)
expected = {
    "router_mode": _expected(matched_item, "router_mode"),
    "ictpd_mode": _expected(matched_item, "ictpd_mode"),
    "ecsr_mode": _expected(matched_item, "ecsr_mode"),
}
got = {"router_mode": router, "ictpd_mode": ictpd, "ecsr_mode": ecsr}
for key, want in expected.items():
    if got[key] != want:
        print(
            f"ERROR: arm {arm!r} {key} launch={got[key]!r} does not match plan={want!r} "
            f"({plan_path})",
            file=sys.stderr,
        )
        sys.exit(1)
run = str(matched_item.get("run") or f"Run5_{arm}_sysu_seed{seed}_strict")
expected_run = f"Run5_{arm}_sysu_seed{seed}_strict"
if run != expected_run:
    print(
        f"ERROR: plan run {run!r} != expected Run5 name {expected_run!r}",
        file=sys.stderr,
    )
    sys.exit(1)
print(
    f"[plan] arm '{arm}' seed {seed} stage '{matched_stage}' approved "
    f"(router={router} ictpd={ictpd} ecsr={ecsr} run={run})"
)
PY
}

# lock_gpu1: take a non-blocking exclusive flock on fd 9 for this process tree.
lock_gpu1() {
  mkdir -p "$(dirname "$LOCK")"
  exec 9>"$LOCK"
  if ! flock -n 9; then
    echo "ERROR: GPU1 lock is busy: $LOCK (another Run5 controller/driver is running)" >&2
    exit 5
  fi
}
