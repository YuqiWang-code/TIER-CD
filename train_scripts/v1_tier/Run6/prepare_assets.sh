#!/usr/bin/env bash
# prepare_assets.sh [--check-only] [--arm ARM_ID]
#
# Verify the frozen training-split ICTPD prototype banks (k=16) declared in
# Run6_plan.json bank_assets.  Run6 has no validation-center statistics.
#   - With --arm ARM_ID: verify only the bank needed by that arm (nothing for
#     B/E arms; SYSU bank for I/ALL SYSU; LEVIR bank for I/ALL LEVIR).
#   - Without --arm: check both datasets declared in bank_assets.
# This script never downloads, builds or overwrites a bank.  Missing LEVIR bank
# or null sha256 in the plan fails with an actionable message.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

check_only=0
arm_id=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only) check_only=1; shift ;;
    --arm)
      [[ $# -ge 2 ]] || { echo "ERROR: --arm requires ARM_ID" >&2; exit 2; }
      arm_id="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: bash train_scripts/v1_tier/Run6/prepare_assets.sh [--check-only] [--arm ARM_ID]

Checks frozen k=16 prototype banks (train split only) from Run6_plan.json:
  SYSU  : $CKPT_ROOT/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth
  LEVIR : $CKPT_ROOT/v1_tier/assets/LEVIR-CD-256/ictpd_bank_k16.pth

Run6 has no extra assets (no validation center statistics).  LEVIR bank must
be built with tools/build_ictpd_bank.py from LEVIR-CD-256 list/train.txt and
its sha256 filled into Run6_plan.json before LEVIR I/ALL arms can start.
EOF
      exit 0 ;;
    *)
      echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

check_arm_bank() {
  local id="$1"
  arm_config "$id" || return 2
  if [[ "$NEED_BANK" != "1" ]]; then
    log "[assets] arm=$id needs no prototype bank"
    return 0
  fi
  if [[ -z "$BANK_PATH" ]]; then
    echo "ERROR: arm $id needs the $DATASET_DIR prototype bank but plan bank_assets has no path" >&2
    return 4
  fi
  if [[ -z "$BANK_SHA" || "$BANK_SHA" == "None" ]]; then
    echo "ERROR: arm $id bank sha256 is not frozen in $PLAN for $DATASET_DIR" >&2
    echo "       Build the bank with tools/build_ictpd_bank.py from $DATASET_DIR/list/train.txt," >&2
    echo "       install it at $BANK_PATH and fill its sha256 into bank_assets.$DATASET_DIR" >&2
    return 4
  fi
  if expect_asset "$BANK_PATH" "$BANK_SHA"; then
    log "[assets] arm=$id bank ready: $BANK_PATH"
    return 0
  fi
  echo "ERROR: missing or sha-mismatched Run6 bank for $id: $BANK_PATH" >&2
  echo "Expected sha256: $BANK_SHA" >&2
  return 4
}

rc=0
if [[ -n "$arm_id" ]]; then
  check_arm_bank "$arm_id" || rc=$?
else
  check_arm_bank "ALL_SYSU" || rc=$?
  check_arm_bank "ALL_LEVIR" || rc=$?
fi
if [[ "$rc" -ne 0 ]]; then
  exit "$rc"
fi
log "[assets] Run6 banks ready; check_only=$check_only arm=${arm_id:-all}"
exit 0
