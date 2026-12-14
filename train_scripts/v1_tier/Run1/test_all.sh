#!/usr/bin/env bash
# v1_tier Run1: serve the frozen manifest and test every listed checkpoint.
#
# The Python heredoc is the allow-list: nothing outside Run1_freeze.json is
# tested, so test numbers can never be scanned to select models.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
export GPUS=${GPUS:-0}

python - <<'PY'
import json, subprocess
manifest = "docs/experiments/v1_tier/Run1_freeze.json"
with open(manifest, encoding="utf-8") as fh:
    m = json.load(fh)
assert m["status"] == "frozen", "manifest not frozen"
assert m["protocol"] == "strict", "manifest protocol must be strict"
for x in m["checkpoints"]:
    subprocess.run(
        ["bash", "train_scripts/v1_tier/Run1/test_one.sh",
         x["run"], x["dataset_key"], x["checkpoint"], x["checkpoint_sha256"]],
        check=True,
    )
PY
