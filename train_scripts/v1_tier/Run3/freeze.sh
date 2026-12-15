#!/usr/bin/env bash
# freeze.sh: freeze approved Run3 best checkpoints into Run3_freeze.json.
# Requires APPROVED=1 AND plan freeze.approved=true; tools/build_v3_freeze.py
# performs the full stage/evidence/checkpoint validation before writing.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ ${APPROVED:-0} == 1 ]] || { echo "Refused: set APPROVED=1 after explicit freeze approval" >&2; exit 2; }
[[ -f "$PLAN" ]] || { echo "Refused: plan file missing: $PLAN" >&2; exit 7; }
python - "$PLAN" <<'PY'
import json
import sys

plan_path = sys.argv[1]
with open(plan_path, encoding="utf-8") as fh:
    plan = json.load(fh)
if plan.get("round") != "Run3":
    raise SystemExit(f"ERROR: plan round={plan.get('round')!r} != 'Run3'")
freeze = plan.get("freeze")
if not isinstance(freeze, dict) or freeze.get("approved") is not True:
    raise SystemExit(
        "Refused: plan freeze stage is not approved (freeze.approved != true); "
        "complete validation stages and approve freeze first"
    )
print(f"[freeze] plan freeze approved ({len(freeze.get('runs') or [])} listed runs)")
PY
python tools/build_v3_freeze.py --plan "$PLAN" --manifest "$MANIFEST" \
  --output-root "$OUTROOT" --ckpt-root "$CKROOT" --data-root "$DATAROOT" --apply
echo "[freeze] manifest=$MANIFEST"
