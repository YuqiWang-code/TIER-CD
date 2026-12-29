#!/usr/bin/env bash
set -euo pipefail
export STAGE=raw
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/queue_gpu0.sh" "$@"
