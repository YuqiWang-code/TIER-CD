#!/usr/bin/env bash
# prepare_assets.sh [--check-only] [--force]
#
# Verify the frozen Run4 assets on the server:
#   bank  : $BANK_PATH  sha256=$BANK_SHA  (existing Run1/Run2 train-split asset, never overwritten)
#   stats : $STATS_PATH sha256=$STATS_SHA (installed atomically from $LOCAL_STATS if missing)
# A differing existing stats file is never overwritten unless FORCE=1/--force is given.
# A differing existing bank file always fails (the bank is frozen, never rebuilt by Run4).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

check_only=0
force="${FORCE:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only) check_only=1; shift ;;
    --force) force=1; shift ;;
    -h|--help)
      echo "Usage: bash train_scripts/v1_tier/Run4/prepare_assets.sh [--check-only] [--force]"
      echo "  (env: FORCE=1 same as --force)"
      exit 0
      ;;
    *)
      echo "Unknown prepare_assets.sh argument: $1" >&2
      exit 2
      ;;
  esac
done

sha256_of() {
  sha256sum "$1" | awk '{print $1}'
}

# 1) Frozen bank asset (train split). Existing on server; verify only.
if [[ ! -f "$BANK_PATH" ]]; then
  echo "ERROR: bank asset missing: $BANK_PATH" >&2
  echo "  expected sha256=$BANK_SHA" >&2
  echo "  Run4 never fits or overwrites the bank; restore/copy the frozen asset to $BANK_PATH." >&2
  exit 4
fi
if ! expect_asset "$BANK_PATH" "$BANK_SHA"; then
  echo "ERROR: bank asset sha256 mismatch; refusing to overwrite frozen bank: $BANK_PATH" >&2
  exit 4
fi
log "bank ok: $BANK_PATH sha256=$BANK_SHA"

# 2) v4 center stats asset (train split), installed from the repo copy if needed.
current_sha=""
if [[ -f "$STATS_PATH" ]]; then
  current_sha="$(sha256_of "$STATS_PATH")"
fi

if [[ -n "$current_sha" && "$current_sha" == "$STATS_SHA" ]]; then
  log "stats ok: $STATS_PATH sha256=$STATS_SHA"
elif [[ "$check_only" == "1" ]]; then
  if [[ -f "$STATS_PATH" ]]; then
    echo "ERROR: stats asset sha256 mismatch: $STATS_PATH got=$current_sha expected=$STATS_SHA" >&2
  else
    echo "ERROR: stats asset missing: $STATS_PATH" >&2
    echo "  run: bash train_scripts/v1_tier/Run4/prepare_assets.sh" >&2
  fi
  exit 4
else
  if [[ -f "$STATS_PATH" && "$force" != "1" ]]; then
    echo "ERROR: existing stats asset sha256 mismatch: $STATS_PATH" >&2
    echo "  got=$current_sha expected=$STATS_SHA" >&2
    echo "  refusing to overwrite differing file without FORCE=1/--force" >&2
    exit 4
  fi
  if [[ ! -f "$LOCAL_STATS" ]]; then
    echo "ERROR: local stats asset missing: $LOCAL_STATS" >&2
    exit 4
  fi
  local_sha="$(sha256_of "$LOCAL_STATS")"
  if [[ "$local_sha" != "$STATS_SHA" ]]; then
    echo "ERROR: local stats sha256 mismatch: $LOCAL_STATS got=$local_sha expected=$STATS_SHA" >&2
    exit 4
  fi
  mkdir -p "$(dirname "$STATS_PATH")"
  tmp_path="$STATS_PATH.tmp.$$"
  cp -f "$LOCAL_STATS" "$tmp_path"
  tmp_sha="$(sha256_of "$tmp_path")"
  if [[ "$tmp_sha" != "$STATS_SHA" ]]; then
    rm -f "$tmp_path"
    echo "ERROR: copied stats sha256 mismatch: $tmp_path got=$tmp_sha expected=$STATS_SHA" >&2
    exit 4
  fi
  mv -f "$tmp_path" "$STATS_PATH"
  installed_sha="$(sha256_of "$STATS_PATH")"
  if [[ "$installed_sha" != "$STATS_SHA" ]]; then
    echo "ERROR: installed stats sha256 mismatch: $STATS_PATH got=$installed_sha expected=$STATS_SHA" >&2
    exit 4
  fi
  log "stats installed: $STATS_PATH sha256=$STATS_SHA (from $LOCAL_STATS)"
fi

if [[ "$check_only" == "1" ]]; then
  log "assets check passed (check-only): bank=$BANK_PATH stats=$STATS_PATH"
else
  log "assets ready: bank=$BANK_PATH stats=$STATS_PATH"
fi
exit 0
