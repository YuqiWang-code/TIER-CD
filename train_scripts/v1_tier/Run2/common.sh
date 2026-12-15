#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/yqwang/projects/TIER-CD
OUTROOT=/home/yqwang/outputs/TIER-CD
CKROOT=/share_datasets/yqwang/checkpoints/TIER-CD
DATAROOT=/share_datasets/CD
ENC=/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth
D="$ROOT/train_scripts/v1_tier/Run2"
PLAN="$ROOT/docs/experiments/v1_tier/Run2_plan.json"
MANIFEST="$ROOT/docs/experiments/v1_tier/Run2_freeze.json"
GPUS=${GPUS:-0}
PORT=${PORT:-29681}
[[ "$GPUS" =~ ^[0-9]+$ ]] || { echo 'Run2 requires exactly one GPU index' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$GPUS"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate tiercd
cd "$ROOT"

canonical_ds() {
  case "$1" in
    LEVIR) echo LEVIR-CD-256 ;;
    WHU) echo WHU-CD-256 ;;
    SYSU) echo SYSU-CD-256 ;;
    CDD) echo CDD-CD-256 ;;
    *) echo "Unknown dataset: $1" >&2; return 2 ;;
  esac
}
arm_modes() {
  im=off; em=off
  case "$1" in
    B) ;;
    I2) im=v2_full ;;
    E2) em=v2_full ;;
    IE2) im=v2_full; em=v2_full ;;
    I1P) im=full ;;
    E1P) em=full ;;
    I2_NOPRED) im=v2_no_pred ;;
    I2_NOINTERV) im=v2_no_interv ;;
    I2_MATCH) im=v2_match ;;
    E2_WEIGHT) em=v2_weight ;;
    E2_NOCF) em=v2_no_cf ;;
    E2_MATCH) em=v2_match ;;
    *) echo "Unknown arm: $1" >&2; return 2 ;;
  esac
}
needs_bank() { [[ "$1" != off && "$1" != v2_no_pred ]]; }
run_name() { printf 'Run2_%s_%s_seed%s_strict' "$1" "${2,,}" "$3"; }
bank_path() { printf '%s/v1_tier/assets/%s/ictpd_bank_k16.pth' "$CKROOT" "$1"; }
# flock held until process exits; only prevents cooperating Run2 scripts on this host.
# It cannot reserve GPUs against other projects: user must confirm nvidia-smi first.
lock_gpu() {
  # ALLOW_CONCURRENT=1 is only for a user-confirmed shared GPU: run dirs and the
  # train_one.sh existence check still prevent two jobs from writing the same run.
  if [[ ${ALLOW_CONCURRENT:-0} == 1 ]]; then
    echo "[lock] ALLOW_CONCURRENT=1: skipping GPU flock" >&2
    return 0
  fi
  mkdir -p "$HOME/.cache/tiercd-locks"
  exec 9>"$HOME/.cache/tiercd-locks/gpu${GPUS}.lock"
  flock -n 9 || { echo "GPU $GPUS already locked by TIER-CD" >&2; exit 5; }
}
