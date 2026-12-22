#!/usr/bin/env bash
# Run6 (TIER-CD, v1_tier) shared environment, plan lookup and GPU policy.
# Source this file from every Run6 script; never execute it directly.
#
# Run6 trains/diagnoses the 8 pre-registered arms (ALL/E/I/B x LEVIR/SYSU).
# The physical GPU is selected by the plan (plan["gpu"], e.g. 0 or 1); GPU and
# CUDA_VISIBLE_DEVICES must both match it (common.sh forces
# CUDA_VISIBLE_DEVICES=$GPU when unset and exits 2 on any mismatch).
set -euo pipefail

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
PLAN="${PLAN:-$PROJECT_ROOT/docs/experiments/v1_tier/Run6_plan.json}"
PY="${PY:-/home/yqwang/miniforge3/envs/tiercd/bin/python}"
TORCHRUN="${TORCHRUN:-/home/yqwang/miniforge3/envs/tiercd/bin/torchrun}"
export DATA_ROOT OUTPUT_ROOT CKPT_ROOT VERSION PLAN PY TORCHRUN

if [[ ! -x "$PY" && -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  conda activate tiercd || true
fi
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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

# ---- GPU policy (physical GPU selected by plan["gpu"]) ---------------------
GPU="${GPU:-0}"
if [[ ! "$GPU" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU must be a non-negative integer, got GPU=$GPU" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && -n "${CUDA_VISIBLE_DEVICES}" && "${CUDA_VISIBLE_DEVICES}" != "$GPU" ]]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES does not match GPU=$GPU" >&2
  exit 2
fi
export GPU
export CUDA_VISIBLE_DEVICES="$GPU"

# Per-GPU lock: a Run5 GPU1 controller and a Run6 GPU0 controller never block
# each other, while two controllers on the same GPU cannot overlap.
LOCK="${LOCK:-/tmp/tiercd_v1_gpu${GPU}.lock}"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit "${DIE_CODE:-1}"
}

# arm_config ARM_ID: resolve one pre-registered Run6 arm from Run6_plan.json.
# Sets: ARM_ID ARM_NAME DATASET_DIR CLI_DATASET LABEL RUN_NAME ICTPD ECSR
#       ICTPD_WEIGHT ECSR_WEIGHT ICTPD_START ECSR_START NEED_BANK
#       BANK_PATH BANK_SHA PLAN_SEED
arm_config() {
  local arm_id="${1:-}"
  local out
  if [[ -z "$arm_id" ]]; then
    echo "ERROR: arm_config requires an ARM_ID" >&2
    return 2
  fi
  if [[ ! -f "$PLAN" ]]; then
    echo "ERROR: Run6 plan missing: $PLAN" >&2
    return 2
  fi
if ! out="$(run_python - "$PLAN" "$CKPT_ROOT" "$arm_id" "$GPU" <<'PY'
import json
import shlex
import sys

plan_path, ckpt_root, arm_id, gpu_expected = sys.argv[1:5]
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("schema") != "run6-plan-1":
    print(f"ERROR: plan schema={plan.get('schema')!r} != 'run6-plan-1' ({plan_path})", file=sys.stderr)
    sys.exit(1)
if str(plan.get("gpu")) != gpu_expected:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != GPU={gpu_expected} ({plan_path})", file=sys.stderr)
    sys.exit(1)
arms = {str(a.get("id")): a for a in (plan.get("arms") or []) if isinstance(a, dict)}
arm = arms.get(arm_id)
if arm is None:
    allowed = ", ".join(sorted(arms))
    print(f"ERROR: unknown Run6 arm id {arm_id!r} (allowed: {allowed})", file=sys.stderr)
    sys.exit(2)
label = str(arm.get("label") or "").strip()
dataset_dir = str(arm.get("dataset") or "").strip()
if label not in ("LEVIR", "SYSU") or dataset_dir not in ("LEVIR-CD-256", "SYSU-CD-256"):
    print(f"ERROR: arm {arm_id}: invalid label/dataset ({label!r}/{dataset_dir!r})", file=sys.stderr)
    sys.exit(2)
seed = int(arm.get("seed", plan.get("seed", 42)))
run_name = str(arm.get("run") or f"Run6_{arm.get('arm')}_{label}_seed{seed}_strict")
bank_assets = plan.get("bank_assets") or {}
bank_entry = bank_assets.get(dataset_dir) or {}
bank_path = ""
bank_sha = ""
if bank_entry:
    rel = str(bank_entry.get("root") or "")
    path = str(bank_entry.get("path") or "")
    if rel == "CKPT_ROOT" and path:
        bank_path = f"{ckpt_root.rstrip('/')}/{path.lstrip('/')}"
    elif path:
        bank_path = path
    bank_sha = str(bank_entry.get("sha256") or "")
fields = {
    "ARM_ID": arm_id,
    "ARM_NAME": str(arm.get("arm") or ""),
    "DATASET_DIR": dataset_dir,
    "CLI_DATASET": label,
    "LABEL": label,
    "RUN_NAME": run_name,
    "ICTPD": str(arm.get("ictpd_mode") or "off"),
    "ECSR": str(arm.get("ecsr_mode") or "off"),
    "ICTPD_WEIGHT": str(arm.get("ictpd_weight", 0.0)),
    "ECSR_WEIGHT": str(arm.get("ecsr_weight", 0.0)),
    "ICTPD_START": str(int(arm.get("ictpd_student_start", 10))),
    "ECSR_START": str(int(arm.get("ecsr_student_start", 5))),
    "NEED_BANK": "1" if arm.get("needs_bank") else "0",
    "BANK_PATH": bank_path,
    "BANK_SHA": bank_sha,
    "PLAN_SEED": str(int(plan.get("seed", 42))),
}
for key, value in fields.items():
    print(f"{key}={shlex.quote(value)}")
PY
)"; then
    return 2
  fi
  eval "$out"
  return 0
}

# run_dir ARM_ID -> $OUTPUT_ROOT/$VERSION/$RUN_NAME/$DATASET_DIR
run_dir() {
  local arm_id="${1:?run_dir requires ARM_ID}"
  arm_config "$arm_id" || return 2
  printf '%s/%s/%s/%s' "$OUTPUT_ROOT" "$VERSION" "$RUN_NAME" "$DATASET_DIR"
}

# ckpt_dir ARM_ID -> $CKPT_ROOT/$VERSION/$RUN_NAME/$DATASET_DIR
ckpt_dir() {
  local arm_id="${1:?ckpt_dir requires ARM_ID}"
  arm_config "$arm_id" || return 2
  printf '%s/%s/%s/%s' "$CKPT_ROOT" "$VERSION" "$RUN_NAME" "$DATASET_DIR"
}

expect_asset() {
  local path="${1:?expect_asset requires path}"
  local want="${2:-}"
  local got
  if [[ -z "$want" ]]; then
    echo "[asset] sha256 not frozen in plan: $path" >&2
    return 1
  fi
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

# require_stage_approved STAGE [PLAN]: plan schema/gpu/stage approved/arms present.
require_stage_approved() {
  local stage="${1:-main}"
  local plan_path="${2:-$PLAN}"
  if [[ ! -f "$plan_path" ]]; then
    echo "ERROR: plan file missing: $plan_path" >&2
    return 1
  fi
  run_python - "$plan_path" "$stage" "$GPU" <<'PY'
import json
import sys

plan_path, stage, gpu_expected = sys.argv[1:4]
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("schema") != "run6-plan-1":
    print(f"ERROR: plan schema={plan.get('schema')!r} != 'run6-plan-1' ({plan_path})", file=sys.stderr)
    sys.exit(1)
if str(plan.get("gpu")) != gpu_expected:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != GPU={gpu_expected} ({plan_path})", file=sys.stderr)
    sys.exit(1)
stages = plan.get("stages") or {}
entry = stages.get(stage)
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

# require_arm_approved ARM_ID SEED [PLAN]: arm must be pre-registered, its
# seed/run must match the plan, and the owning stage must be approved.
require_arm_approved() {
  local arm_id="${1:?arm id required}"
  local seed="${2:?seed required}"
  local plan_path="${3:-$PLAN}"
  if [[ ! -f "$plan_path" ]]; then
    echo "ERROR: plan file missing: $plan_path" >&2
    return 1
  fi
  run_python - "$plan_path" "$arm_id" "$seed" "$GPU" <<'PY'
import json
import sys

plan_path, arm_id, seed_text, gpu_expected = sys.argv[1:5]
try:
    seed = int(seed_text)
except ValueError:
    print(f"ERROR: invalid seed {seed_text!r}", file=sys.stderr)
    sys.exit(1)
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("schema") != "run6-plan-1":
    print(f"ERROR: plan schema={plan.get('schema')!r} != 'run6-plan-1' ({plan_path})", file=sys.stderr)
    sys.exit(1)
if str(plan.get("gpu")) != gpu_expected:
    print(f"ERROR: plan gpu={plan.get('gpu')!r} != GPU={gpu_expected} ({plan_path})", file=sys.stderr)
    sys.exit(1)
arms = {str(a.get("id")): a for a in (plan.get("arms") or []) if isinstance(a, dict)}
arm = arms.get(arm_id)
if arm is None:
    print(f"ERROR: arm {arm_id!r} is not pre-registered in {plan_path}", file=sys.stderr)
    sys.exit(1)
plan_seed = int(plan.get("seed", 42))
arm_seed = int(arm.get("seed", plan_seed))
if arm_seed != seed:
    print(
        f"ERROR: arm {arm_id!r} seed {seed} is not pre-registered (plan seed {arm_seed}); "
        "extend Run6_plan.json and scripts before running another seed",
        file=sys.stderr,
    )
    sys.exit(1)
label = str(arm.get("label") or "")
arm_name = str(arm.get("arm") or "")
expected_run = f"Run6_{arm_name}_{label}_seed{arm_seed}_strict"
run_name = str(arm.get("run") or expected_run)
if run_name != expected_run:
    print(f"ERROR: plan run {run_name!r} != expected Run6 name {expected_run!r}", file=sys.stderr)
    sys.exit(1)
owning = None
for stage_name, entry in (plan.get("stages") or {}).items():
    if not isinstance(entry, dict):
        continue
    for item in entry.get("arms") or []:
        aid = item.get("id") if isinstance(item, dict) else item
        if str(aid) == arm_id:
            owning = (stage_name, entry)
            break
    if owning is not None:
        break
if owning is None:
    print(f"ERROR: arm {arm_id!r} is not listed in any plan stage", file=sys.stderr)
    sys.exit(1)
stage_name, stage_entry = owning
if stage_entry.get("approved") is not True:
    print(
        f"ERROR: plan stage {stage_name!r} for arm {arm_id!r} is not approved "
        f"(approved={stage_entry.get('approved')!r}); review {plan_path} first",
        file=sys.stderr,
    )
    sys.exit(1)
print(
    f"[plan] arm '{arm_id}' seed {seed} stage '{stage_name}' approved "
    f"(ictpd={arm.get('ictpd_mode')} ecsr={arm.get('ecsr_mode')} run={run_name})"
)
PY
}

lock_gpu1() {
  mkdir -p "$(dirname "$LOCK")"
  exec 9>"$LOCK"
  if ! flock -n 9; then
    echo "ERROR: GPU$GPU lock is busy: $LOCK (another v1_tier controller/driver is running on GPU$GPU)" >&2
    exit 5
  fi
}
