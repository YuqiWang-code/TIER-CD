#!/usr/bin/env bash
# train_one.sh <ARM> [SEED=42] [DATASET=SYSU]
#
# Launch one pre-registered Run4 arm on physical GPU1 only.
#   - ARM must be one of the Run4 arms defined in common.sh (B A I4 E4_POINT E4
#     and the future controls I4_SIGN I4_NOINTERV E4_PAIR A_E4 I4_E4).
#   - GPU1 only: common.sh refuses GPU != 1 and forces CUDA_VISIBLE_DEVICES=1.
#   - RESUME=none (default) refuses a non-empty run/checkpoint directory;
#     RESUME=auto passes --resume auto (requires last.pth + config.json + train_log.csv).
#   - Serialization on GPU1 is done by train_screen.sh / queue_run4.py; train_one
#     itself does not take the GPU1 lock.
#   - Does not create files inside the run/checkpoint directories before torchrun
#     (train.py's resume validation requires them untouched). The train log lives
#     outside the run dir: $OUTPUT_ROOT/v1_tier/Run4_logs/<run>_train.log
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: bash train_scripts/v1_tier/Run4/train_one.sh <ARM> [SEED=42] [DATASET=SYSU]" >&2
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
  echo "Run4 train_one.sh supports only DATASET=SYSU (got '$dataset')" >&2
  exit 2
fi
arm_config "$arm" || exit 2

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

RUN="Run4_${arm}_sysu_seed${seed}_strict"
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

# Verify/install assets required by this arm (no network, no fitting).
if [[ "$NEED_BANK" == "1" || "$NEED_STATS" == "1" ]]; then
  if ! bash "$SCRIPT_DIR/prepare_assets.sh" --check-only >&2; then
    echo "ERROR: required Run4 assets are not ready; run: bash train_scripts/v1_tier/Run4/prepare_assets.sh" >&2
    exit 4
  fi
fi

extra_args=()
if [[ "$NEED_BANK" == "1" ]]; then
  extra_args+=(--ictpd-bank "$BANK_PATH" --ictpd-bank-sha "$BANK_SHA")
fi
if [[ "$NEED_STATS" == "1" ]]; then
  extra_args+=(--ictpd-v4-stats "$STATS_PATH" --ictpd-v4-stats-sha "$STATS_SHA")
fi

# Plan schedule: ictpd_student_start=6 for v4 ICTPD arms, else 5; ecsr_student_start=5.
if [[ "$ICTPD" == v4_* ]]; then
  ICTPD_STUDENT_START=6
else
  ICTPD_STUDENT_START=5
fi
ECSR_STUDENT_START=5

LOG_DIR="$OUTPUT_ROOT/$VERSION/Run4_logs"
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
  --resume "$resume"
  --impl-version 4
  --router-mode "$ROUTER"
  --ictpd-mode "$ICTPD"
  --ecsr-mode "$ECSR"
  --innovation-policy pulse
  --innovation-start 5
  --innovation-ramp 5
  --innovation-decay-start 30
  --innovation-end 60
  --ictpd-weight 0.10
  --ecsr-weight 0.05
  --ecsr-student-start "$ECSR_STUDENT_START"
  --ictpd-student-start "$ICTPD_STUDENT_START"
  --master-port "$MASTER_PORT"
  --data-root "$DATA_ROOT"
  --output-root "$OUTPUT_ROOT"
  --ckpt-root "$CKPT_ROOT"
  "${extra_args[@]}"
)

log "[train] arm=$arm seed=$seed run=$RUN"
log "[train] flags: router=$ROUTER ictpd=$ICTPD ecsr=$ECSR need_bank=$NEED_BANK need_stats=$NEED_STATS"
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
