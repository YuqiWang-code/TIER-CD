#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if (( $# < 2 || $# > 3 )); then
    echo "Usage: bash diagnose_one.sh <ARM_ID> <best|last|epoch_010|epoch_030|epoch_059|all> [42]" >&2
    exit 2
fi
exec "${queue[@]}" --only "diagnose:$1:$2" --seed "${3:-42}"
