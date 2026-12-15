#!/usr/bin/env bash
# test_all.sh: run strict test for every frozen Run3 checkpoint in the manifest.
# Requires APPROVED=1 and a frozen Run3 manifest.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ ${APPROVED:-0} == 1 ]] || { echo "Refused: test_all.sh only runs after explicit freeze approval (set APPROVED=1)" >&2; exit 2; }
[[ -f "$MANIFEST" ]] || { echo "Refused: frozen manifest missing: $MANIFEST (run freeze.sh after approval)" >&2; exit 7; }
require_queue_gpu1 || exit 2

python - "$MANIFEST" "$D" <<'PY'
import json
import subprocess
import sys

manifest_path, script_dir = sys.argv[1:3]
with open(manifest_path, encoding="utf-8") as fh:
    manifest = json.load(fh)
if manifest.get("status") != "frozen":
    raise SystemExit(f"Refused: manifest status={manifest.get('status')!r} != 'frozen'")
if manifest.get("protocol") != "strict":
    raise SystemExit(f"Refused: manifest protocol={manifest.get('protocol')!r} != 'strict'")
if manifest.get("round") != "Run3":
    raise SystemExit(f"Refused: manifest round={manifest.get('round')!r} != 'Run3'")
entries = manifest.get("checkpoints")
if not isinstance(entries, list) or not entries:
    raise SystemExit("Refused: frozen manifest lists no checkpoints")
for entry in entries:
    subprocess.run(
        [
            "bash",
            script_dir + "/test_one.sh",
            entry["run"],
            entry["dataset_key"],
            entry["checkpoint"],
            entry["checkpoint_sha256"],
        ],
        check=True,
    )
PY
