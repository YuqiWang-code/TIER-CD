#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash train_one.sh <ARM_ID> [42]" >&2
    exit 2
fi
exec "${queue[@]}" --only "train:$1" --seed "${2:-42}"
