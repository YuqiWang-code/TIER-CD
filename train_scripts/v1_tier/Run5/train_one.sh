#!/usr/bin/env bash
# train_one.sh <ARM> [SEED=42] [DATASET=SYSU]
#
# Launch one pre-registered Run5 arm on physical GPU1 only.
#   - ARM must be one of the Run5 arms defined in common.sh (B P R E5 I5 and
#     controls R_NOPROTECT E5_RANDOM I5_SHUFFLE I5_NOINTERV I5_E5).
#   - GPU1 only: common.sh refuses GPU != 1 and forces CUDA_VISIBLE_DEVICES=1.
#   - RESUME=none (default) refuses a non-empty run/checkpoint directory;
#     RESUME=auto passes --resume auto (requires last.pth + config.json +
#     train_log.csv).
#   - No router, no Run4 center statistics; student pulse starts at epoch 5
#     (5-epoch linear ramp, decay from epoch 30, zero at epoch 60); evidence
#     weights switch on at epoch 10 inside the engine.
#   - Serialization on GPU1 is done by train_screen.sh / queue_run5.py;
#     train_one itself does not take the GPU1 lock.
#   - Does not create files inside the run/checkpoint directories before
#     torchrun (train.py's resume validation requires them untouched).  The
#     train log lives outside: $OUTPUT_ROOT/v1_tier/Run5_logs/<run>_train.log.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: bash train_scripts/v1_tier/Run5/train_one.sh <ARM> [SEED=42] [DATASET=SYSU]" >&2
  exit 2
fi
arm="$1"
seed="${2:-42}"
dataset="${3:-SYSU}"
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer: $seed" >&2
  exit 2
fi
if [[ "$dataset" != "SYSU" ]]; then
  echo "Run5 train_one.sh supports only DATASET=SYSU (got '$dataset')" >&2
  exit 2
fi
arm_config "$arm" || exit 2
require_arm_stage_approved "$arm" "$seed" "$ROUTER" "$ICTPD" "$ECSR"

resume="${RESUME:-none}"
case "$resume" in
  none|auto) ;;
  *)
    echo "RESUME must be 'none' or 'auto' (got '$resume')" >&2
    exit 2
    ;;
esac

MASTER_PORT="${MASTER_PORT:-${PORT:-29701}}"
if [[ ! "$MASTER_PORT" =~ ^[0-9]+$ ]] || (( 10#$MASTER_PORT < 1 || 10#$MASTER_PORT > 65535 )); then
  echo "MASTER_PORT must be an integer in 1..65535 (got '$MASTER_PORT')" >&2
  exit 2
fi

RUN="Run5_${arm}_sysu_seed${seed}_strict"
RUN_DIR="$(run_dir "$arm" "$seed")"
CKPT_DIR="$(ckpt_dir "$arm" "$seed")"

# Refuse to overwrite an existing run unless RESUME=auto.
dir_nonempty() {
  [[ -e "$1" ]] || return 1
  [[ -d "$1" ]] || return 0
  [[ -n "$(ls -A "$1" 2>/dev/null)" ]]
}
if [[ "$resume" == "none" ]]; then
  if dir_nonempty "$RUN_DIR" || dir_nonempty "$CKPT_DIR"; then
    echo "ERROR: run output exists; set RESUME=auto or remove: $RUN_DIR / $CKPT_DIR" >&2
    exit 3
  fi
fi

# Verify the frozen bank only when this arm's ICTPD v5 teacher needs it.
if [[ "$NEED_BANK" == "1" ]]; then
  if ! bash "$SCRIPT_DIR/prepare_assets.sh" --check-only >&2; then
    echo "ERROR: required Run5 prototype bank is not ready; run: bash train_scripts/v1_tier/Run5/prepare_assets.sh" >&2
    exit 4
  fi
fi

extra_args=()
if [[ "$NEED_BANK" == "1" ]]; then
  extra_args+=(--ictpd-bank "$BANK_PATH" --ictpd-bank-sha "$BANK_SHA")
fi

LOG_DIR="$OUTPUT_ROOT/$VERSION/Run5_logs"
mkdir -p "$LOG_DIR"
TRAIN_LOG="$LOG_DIR/${RUN}_train.log"

cmd=(
  "$TORCHRUN" --nproc_per_node=1 --master_port "$MASTER_PORT" --
  "$PROJECT_ROOT/models/train.py"
  --dataset SYSU
  --version v1_tier
  --run "$RUN"
  --seed "$seed"
  --protocol strict
  --tfm-mode diff_mean
  --batch-size 16
  --epochs 200
  --aug basic
  --loss-type hinge
  --lovasz-weight 2.0
  --warmup-epochs 5
  --clip-grad 1.0
  --workers 8
  --eval-workers 4
  --eval-batch-size 8
  --lr-backbone 1e-4
  --lr-head 3e-4
  --weight-decay 5e-4
  --min-lr 1e-6
  --eval-every 1
  --save-diagnostic-epochs 10,30,59
  --resume "$resume"
  --impl-version 5
  --router-mode "$ROUTER"
  --ictpd-mode "$ICTPD"
  --ecsr-mode "$ECSR"
  --innovation-policy pulse
  --innovation-start 5
  --innovation-ramp 5
  --innovation-decay-start 30
  --innovation-end 60
  --ictpd-weight 0.0
  --ecsr-weight 0.05
  --ecsr-student-start 5
  --ictpd-student-start 5
  --evidence-start 10
  --master-port "$MASTER_PORT"
  --data-root "$DATA_ROOT"
  --output-root "$OUTPUT_ROOT"
  --ckpt-root "$CKPT_ROOT"
  "${extra_args[@]}"
)

log "[train] arm=$arm seed=$seed run=$RUN"
log "[train] flags: router=$ROUTER ictpd=$ICTPD ecsr=$ECSR need_bank=$NEED_BANK"
log "[train] resume=$resume master_port=$MASTER_PORT output_root=$OUTPUT_ROOT ckpt_root=$CKPT_ROOT"
log "[train] gpu=1 CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
log "[train] log=$TRAIN_LOG"
log "[train] cmd: ${cmd[*]}"

started_epoch="$(date +%s)"
set +e
"${cmd[@]}" 2>&1 | tee -a "$TRAIN_LOG"
train_rc="${PIPESTATUS[0]}"
set -e
finished_epoch="$(date +%s)"
elapsed="$((finished_epoch - started_epoch))"
if [[ "$train_rc" -ne 0 ]]; then
  log "[train] FAILED arm=$arm seed=$seed run=$RUN exit=$train_rc elapsed=${elapsed}s log=$TRAIN_LOG"
  exit "$train_rc"
fi
log "[train] DONE arm=$arm seed=$seed run=$RUN exit=0 elapsed=${elapsed}s log=$TRAIN_LOG"
exit 0
