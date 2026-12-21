#!/usr/bin/env bash
# prepare_assets.sh [--check-only] [--force]
#
# Verify the frozen training-split ICTPD prototype bank required by Run5 ICTPD v5
# arms.  Run5 deliberately has no validation-center statistics file: the Run4
# center statistics are not used and must not be installed or passed by Run5.
# This script is offline, does not train, and never overwrites an existing bank.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

check_only=0
force=0
for arg in "$@"; do
  case "$arg" in
    --check-only) check_only=1 ;;
    --force) force=1 ;;
    -h|--help)
      cat <<'EOF'
Usage: bash train_scripts/v1_tier/Run5/prepare_assets.sh [--check-only] [--force]

Checks the frozen Run4 prototype bank (k=16) at:
  $CKPT_ROOT/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth
with sha256 fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c.

Run5 has no extra assets.  --check-only is accepted for train_one.sh and
--force is accepted for symmetry with Run4; neither downloads or rewrites the
bank because it must stay byte-identical to the frozen Run4 asset.
EOF
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if expect_asset "$BANK_PATH" "$BANK_SHA"; then
  log "[assets] Run5 bank ready (no center stats needed); check_only=$check_only force=$force"
  exit 0
fi

echo "ERROR: Run5 prototype bank missing or sha mismatch: $BANK_PATH" >&2
echo "Expected sha256: $BANK_SHA" >&2
echo "Transfer/verify the frozen Run4 bank before training ICTPD v5 arms." >&2
exit 4
