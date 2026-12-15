#!/usr/bin/env bash
# smoke.sh: CPU pytest (Run3 innovation/tool tests) + tools/smoke_run3.py on
# physical GPU1 (no --peak; peak probes are a separate queue task).
# Report: ${OUTROOT}/_smoke/v1_tier/Run3_<UTC timestamp>/smoke_report.json
# Exit nonzero if pytest or smoke_run3.py fails; the report is still written.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

require_queue_gpu1 || exit 2
ts=$(date -u +%Y%m%dT%H%M%SZ)
out=${SMOKE_OUT_DIR:-$OUTROOT/_smoke/v1_tier/Run3_$ts}
mkdir -p "$out"
lock_run "Run3_smoke"
lock_gpu

echo "[smoke] out=$out gpu=physical1(cuda:0)"
date -u +%Y-%m-%dT%H:%M:%SZ > "$out/started_at.txt"
{
  echo "host=$(hostname)"
  echo "pwd=$PWD"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "GPUS=$GPUS"
  python -c 'import sys, torch; print("python="+sys.version.split()[0]); print("torch="+torch.__version__); print("cuda_available="+str(torch.cuda.is_available())); print("torch_cuda="+str(torch.version.cuda))'
  nvidia-smi -i 1 --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader
} > "$out/env.txt" 2>&1 || true

shopt -s nullglob
test_files=(tests/test_innovations_v3*.py tests/test_tools_v3.py)
shopt -u nullglob
pytest_rc=0
if [[ ${#test_files[@]} -eq 0 ]]; then
  echo "[smoke] ERROR: no tests/test_innovations_v3*.py or tests/test_tools_v3.py found" | tee "$out/pytest.log" >&2
  pytest_rc=1
else
  echo "[smoke] pytest: ${test_files[*]}"
  if ! python -m pytest -q "${test_files[@]}" 2>&1 | tee "$out/pytest.log"; then
    pytest_rc=1
  fi
fi

smoke_rc=0
if [[ ! -f "$ROOT/tools/smoke_run3.py" ]]; then
  echo "[smoke] ERROR: tools/smoke_run3.py missing" >&2
  smoke_rc=1
elif ! python tools/smoke_run3.py --out-dir "$out" 2>&1 | tee "$out/smoke_run3.log"; then
  smoke_rc=1
fi

date -u +%Y-%m-%dT%H:%M:%SZ > "$out/finished_at.txt"
if [[ -f "$out/smoke_report.json" ]]; then
  echo "[smoke] report=$out/smoke_report.json"
else
  echo "[smoke] ERROR: smoke_report.json was not written under $out" >&2
  smoke_rc=1
fi
echo "[smoke] result pytest_rc=$pytest_rc smoke_run3_rc=$smoke_rc"
if [[ $pytest_rc -ne 0 || $smoke_rc -ne 0 ]]; then
  exit 1
fi
exit 0
