#!/usr/bin/env bash
# Run3 common environment, paths, arm table, GPU1-only policy and locks.
# Source this file from every Run3 script (never execute it directly).
set -euo pipefail

ROOT=/home/yqwang/projects/TIER-CD
OUTROOT=/home/yqwang/outputs/TIER-CD
CKROOT=/share_datasets/yqwang/checkpoints/TIER-CD
DATAROOT=/share_datasets/CD
ENC=/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth
D="$ROOT/train_scripts/v1_tier/Run3"
PLAN="$ROOT/docs/experiments/v1_tier/Run3_plan.json"
MANIFEST="$ROOT/docs/experiments/v1_tier/Run3_freeze.json"
RUN2_PLAN="$ROOT/docs/experiments/v1_tier/Run2_plan.json"
RUN2_REPORT_DIR="$ROOT/docs/experiments/v1_tier"
REPORT_DIR="$ROOT/docs/experiments/v1_tier"

# ---- GPU1-only policy -------------------------------------------------------
# Physical GPU 1 only.  A process sees it as cuda:0 because CUDA_VISIBLE_DEVICES=1.
# Reject any other explicit GPUS/CUDA_VISIBLE_DEVICES value (including 0 or 0,1).
if [[ -n ${GPUS+x} && ${GPUS} != 1 ]]; then
  echo "Run3 GPU1-only policy: GPUS must be 1 or unset (got '${GPUS}')" >&2
  exit 2
fi
if [[ -n ${CUDA_VISIBLE_DEVICES+x} && ${CUDA_VISIBLE_DEVICES} != 1 ]]; then
  echo "Run3 GPU1-only policy: CUDA_VISIBLE_DEVICES must be unset or '1' (got '${CUDA_VISIBLE_DEVICES}')" >&2
  exit 2
fi
GPUS=1
export GPUS
export CUDA_VISIBLE_DEVICES=1

# ---- conda env / repo root --------------------------------------------------
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  conda activate tiercd
else
  echo "Run3 requires conda env 'tiercd' ($HOME/miniforge3/etc/profile.d/conda.sh missing)" >&2
  exit 2
fi
cd "$ROOT"

# ---- datasets / run names ---------------------------------------------------
# Accept short keys (SYSU) or canonical names (SYSU-CD-256); always emit canonical short key.
ds_key() {
  local key=""
  case "$1" in
    LEVIR|LEVIR-CD-256) key=LEVIR ;;
    WHU|WHU-CD-256) key=WHU ;;
    SYSU|SYSU-CD-256) key=SYSU ;;
    CDD|CDD-CD-256) key=CDD ;;
    *) echo "Unknown dataset: $1 (expected LEVIR/WHU/SYSU/CDD or *-CD-256)" >&2; return 2 ;;
  esac
  printf '%s\n' "$key"
}
canonical_ds() {
  local key
  key=$(ds_key "$1") || return 2
  printf '%s-CD-256\n' "$key"
}
run_name() {
  local arm=$1 ds=$2 seed=$3 key lc
  key=$(ds_key "$ds") || return 2
  lc=$(printf '%s' "$key" | tr 'A-Z' 'a-z')
  printf 'Run3_%s_%s_seed%s_strict' "$arm" "$lc" "$seed"
}
run_name_round() {
  local round=$1 arm=$2 ds=$3 seed=$4 key lc
  key=$(ds_key "$ds") || return 2
  lc=$(printf '%s' "$key" | tr 'A-Z' 'a-z')
  printf '%s_%s_%s_seed%s_strict' "$round" "$arm" "$lc" "$seed"
}
bank_path() {
  local canonical=${1:?canonical dataset}
  printf '%s/v1_tier/assets/%s/ictpd_bank_k16.pth' "$CKROOT" "$canonical"
}
# Registered Run2 SYSU train bank sha256 (reused unchanged by Run3; verified from Run2 configs).
SYSU_BANK_SHA=fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c

# ---- arm table --------------------------------------------------------------
# Sets ARM_ROUTER ARM_ICTPD ARM_ECSR ARM_IW ARM_EW ARM_NEEDS_BANK in the caller.
arm_config() {
  local arm=$1
  local router ictpd ecsr iw ew bank
  case "$arm" in
    B)          router=off; ictpd=off;         ecsr=off;      iw=0;    ew=0;    bank=0 ;;
    I3_ARCH)    router=v3;  ictpd=off;         ecsr=off;      iw=0;    ew=0;    bank=0 ;;
    I3)         router=v3;  ictpd=v3_full;     ecsr=off;      iw=0.10; ew=0;    bank=1 ;;
    I3_NOPRED)  router=v3;  ictpd=v3_no_pred;  ecsr=off;      iw=0.10; ew=0;    bank=0 ;;
    I3_NOINTERV) router=v3; ictpd=v3_no_interv; ecsr=off;     iw=0.10; ew=0;    bank=1 ;;
    I3_MATCH)   router=v3;  ictpd=v3_match;    ecsr=off;      iw=0.10; ew=0;    bank=1 ;;
    E3_WEIGHT)  router=off; ictpd=off;         ecsr=v3_weight; iw=0;   ew=0.10; bank=0 ;;
    E3)         router=off; ictpd=off;         ecsr=v3_full;  iw=0;    ew=0.10; bank=0 ;;
    E3_NOCF)    router=off; ictpd=off;         ecsr=v3_nocf;  iw=0;    ew=0.10; bank=0 ;;
    E3_MATCH)   router=off; ictpd=off;         ecsr=v3_match; iw=0;    ew=0.10; bank=0 ;;
    IE3)        router=v3;  ictpd=v3_full;     ecsr=v3_full;  iw=0.10; ew=0.10; bank=1 ;;
    *) echo "Unknown Run3 arm: $arm" >&2; return 2 ;;
  esac
  ARM_ROUTER=$router
  ARM_ICTPD=$ictpd
  ARM_ECSR=$ecsr
  ARM_IW=$iw
  ARM_EW=$ew
  ARM_NEEDS_BANK=$bank
}
needs_bank() { [[ ${ARM_NEEDS_BANK:-0} == 1 ]]; }

# ---- GPU1 / run locks -------------------------------------------------------
# Manual scripts take an exclusive GPU1 flock.  The single queue controller holds
# a shared GPU1 lock for its lifetime and sets QUEUE_ALLOW_CONCURRENT=1 +
# TIERCD_QUEUE_DIR + TIERCD_QUEUE_TASK for its children only; those children skip
# the exclusive GPU1 lock because the controller schedules GPU1 itself.  Every
# train/diagnose invocation still takes an exclusive per-run lock.
LOCKDIR="${TIERCD_LOCK_DIR:-$HOME/.cache/tiercd-locks}"

lock_run() {
  local run=${1:?run name}
  if [[ ! $run =~ ^[A-Za-z0-9_.=-]+$ ]]; then
    echo "Invalid run name for lock: $run" >&2
    exit 2
  fi
  mkdir -p "$LOCKDIR"
  exec 8>"$LOCKDIR/run_${run}.lock"
  flock -n 8 || { echo "Run lock busy: $run (duplicate training/diagnosis refused)" >&2; exit 6; }
}

lock_gpu() {
  if [[ ${QUEUE_ALLOW_CONCURRENT:-0} == 1 ]]; then
    if [[ -z ${TIERCD_QUEUE_DIR:-} || -z ${TIERCD_QUEUE_TASK:-} ]]; then
      echo "Queue bypass refused: QUEUE_ALLOW_CONCURRENT=1 requires TIERCD_QUEUE_DIR and TIERCD_QUEUE_TASK set by the GPU1 queue controller" >&2
      exit 5
    fi
    echo "[lock] queue-launched task ${TIERCD_QUEUE_TASK}: GPU1 scheduling delegated to controller; per-run lock still enforced" >&2
    return 0
  fi
  mkdir -p "$LOCKDIR"
  exec 9>"$LOCKDIR/gpu1.lock"
  flock -n 9 || {
    echo "GPU1 exclusive lock busy (manual Run3 scripts hold it exclusively; if the queue controller is running, use the queue or wait)" >&2
    exit 5
  }
}

# ---- plan / approval gates --------------------------------------------------
# Prints the approved stage containing RUN or exits nonzero with a clear reason.
run_approved_stage() {
  local run=${1:?run} plan=${2:-$PLAN} round=${3:-Run3}
  [[ -f "$plan" ]] || { echo "ERROR: plan file missing: $plan" >&2; return 1; }
  python - "$plan" "$run" "$round" <<'PY'
import json
import sys

plan_path, run, expected_round = sys.argv[1:4]
try:
    with open(plan_path, encoding="utf-8") as fh:
        plan = json.load(fh)
except Exception as exc:  # noqa: BLE001
    print(f"ERROR: cannot read plan {plan_path}: {exc}", file=sys.stderr)
    sys.exit(1)
if not isinstance(plan, dict) or plan.get("round") != expected_round:
    print(f"ERROR: plan round={plan.get('round')!r} != {expected_round!r} ({plan_path})", file=sys.stderr)
    sys.exit(1)

def ds_key(value):
    text = str(value)
    if text.endswith("-CD-256"):
        text = text[: -len("-CD-256")]
    return text.upper()

stages = plan.get("stages")
if not isinstance(stages, dict):
    print(f"ERROR: plan has no stages dict: {plan_path}", file=sys.stderr)
    sys.exit(1)
found = []
for stage, entry in stages.items():
    if not isinstance(entry, dict):
        continue
    for item in entry.get("runs") or []:
        if not isinstance(item, dict):
            continue
        name = item.get("run")
        if not name and item.get("arm") is not None and item.get("dataset") is not None and item.get("seed") is not None:
            name = f"{expected_round}_{item['arm']}_{ds_key(item['dataset']).lower()}_seed{int(item['seed'])}_strict"
        if name == run:
            found.append((stage, entry.get("approved") is True))
if not found:
    print(f"ERROR: {run} is not listed in any stage of {plan_path}", file=sys.stderr)
    sys.exit(1)
approved = [stage for stage, ok in found if ok]
if not approved:
    print(f"ERROR: {run} is listed only in unapproved stage(s): {', '.join(s for s, _ in found)}", file=sys.stderr)
    sys.exit(1)
print(approved[0])
PY
}

# Full training gate:
#  - the run must be listed in an approved stage of Run3_plan.json;
#  - screen training only requires screen.approved=true (paired-B completion is
#    not a training prerequisite; the screen report enforces paired comparisons);
#  - later stages (controls/seeds/joint/cross) additionally require the tool's
#    --check-run evidence/prerequisite gate to pass.
gate_train_run() {
  local run=${1:?run}
  local stage
  if ! stage=$(run_approved_stage "$run" "$PLAN" Run3); then
    return 1
  fi
  if [[ "$stage" == screen ]]; then
    echo "[plan] $run approved in Run3 plan stage 'screen' (screen.approved=true)" >&2
    return 0
  fi
  echo "[plan] $run listed in approved stage '$stage'; running evidence/prerequisite check" >&2
  python tools/summarize_v3_val.py --plan "$PLAN" --check-run "$run"
}

# Diagnosis gate: Run3 runs must be listed in an approved Run3 stage (screen
# diagnostics are allowed even if the paired B run is incomplete); Run2 runs
# must be listed in an approved Run2 stage.
gate_diag_run() {
  local round=$1 run=$2
  if [[ "$round" == Run3 ]]; then
    local stage
    stage=$(run_approved_stage "$run" "$PLAN" Run3) || return 1
    echo "[plan] $run approved in Run3 plan stage '$stage'" >&2
  else
    local stage
    stage=$(run_approved_stage "$run" "$RUN2_PLAN" Run2) || return 1
    echo "[plan] $run approved in Run2 plan stage '$stage'" >&2
  fi
}

# Verify one stage's approved flag explicitly (for multi-run stage drivers).
require_stage_approved() {
  local stage=${1:?stage} plan=${2:-$PLAN} round=${3:-Run3}
  [[ -f "$plan" ]] || { echo "ERROR: plan file missing: $plan" >&2; return 1; }
  python - "$plan" "$stage" "$round" <<'PY'
import json
import sys

plan_path, stage, expected_round = sys.argv[1:4]
try:
    with open(plan_path, encoding="utf-8") as fh:
        plan = json.load(fh)
except Exception as exc:  # noqa: BLE001
    print(f"ERROR: cannot read plan {plan_path}: {exc}", file=sys.stderr)
    sys.exit(1)
if plan.get("round") != expected_round:
    print(f"ERROR: plan round={plan.get('round')!r} != {expected_round!r}", file=sys.stderr)
    sys.exit(1)
entry = (plan.get("stages") or {}).get(stage)
if not isinstance(entry, dict):
    print(f"ERROR: plan stage missing: {stage}", file=sys.stderr)
    sys.exit(1)
if entry.get("approved") is not True:
    print(f"ERROR: plan stage '{stage}' is not approved (approved={entry.get('approved')!r})", file=sys.stderr)
    sys.exit(1)
if stage != "screen" and not entry.get("evidence"):
    print(f"ERROR: plan stage '{stage}' is approved but has no evidence entries", file=sys.stderr)
    sys.exit(1)
print(f"[plan] stage '{stage}' approved ({len(entry.get('runs') or [])} listed runs)")
PY
}

require_queue_gpu1() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found; Run3 GPU1 scripts require NVIDIA GPU 1" >&2
    return 1
  fi
  if ! nvidia-smi -i 1 --query-gpu=index --format=csv,noheader >/dev/null 2>&1; then
    echo "GPU index 1 not visible via nvidia-smi; refusing to run" >&2
    return 1
  fi
}
