#!/usr/bin/env bash
# prepare_bank.sh [DATASET|SYSU-CD-256] [--check-only] [--expected-sha SHA] [--sha-file PATH]
#
# Run3 reuses the frozen Run2 train-split ICTPD prototype bank asset unchanged.
# This script ONLY verifies provenance/hashes/tensors; it never fits, refits or
# overwrites a bank.  Refusal is the intended behavior on any mismatch.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ds=SYSU
if [[ $# -gt 0 && $1 != -* ]]; then
  ds=$1
  shift
fi
check_only=0
expected_sha=${EXPECTED_BANK_SHA:-}
sha_file=${BANK_SHA_FILE:-}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only) check_only=1; shift ;;
    --expected-sha) [[ $# -ge 2 ]] || { echo "--expected-sha requires a value" >&2; exit 2; }; expected_sha=$2; shift 2 ;;
    --sha-file) [[ $# -ge 2 ]] || { echo "--sha-file requires a path" >&2; exit 2; }; sha_file=$2; shift 2 ;;
    --build|--force|--refit|--overwrite)
      echo "Refused: Run3 never fits/overwrites banks (reuse the verified Run2 asset)" >&2
      exit 2 ;;
    *) echo "Unknown prepare_bank.sh argument: $1" >&2; exit 2 ;;
  esac
done

canonical=$(canonical_ds "$ds")
key=$(ds_key "$ds")
asset=$(bank_path "$canonical")

if [[ "$key" == SYSU && -z "$expected_sha" ]]; then
  expected_sha=$SYSU_BANK_SHA
fi

if [[ ! -f "$asset" ]]; then
  echo "Refused: bank asset missing: $asset" >&2
  echo "Run3 never fits a new bank; restore/reuse the frozen Run2 train-split asset." >&2
  exit 4
fi

# Acquire shared lock for reading so no cooperating script mutates the asset.
if [[ -z ${QUEUE_ALLOW_CONCURRENT:-} ]]; then
  lock_gpu
fi

python - "$asset" "$canonical" "$DATAROOT" "$ENC" "$expected_sha" "$sha_file" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import torch

asset, canonical, data_root, encoder, expected_sha, sha_file = sys.argv[1:7]
if not Path(asset).is_file():
    raise SystemExit(f"ERROR: bank asset missing: {asset}")
payload = torch.load(asset, map_location="cpu", weights_only=False)
if not isinstance(payload, dict):
    raise SystemExit(f"ERROR {asset}: payload is not a dict")
meta = payload.get("meta")
if not isinstance(meta, dict):
    raise SystemExit(f"ERROR {asset}: missing provenance meta")

def expect(key, value):
    if meta.get(key) != value:
        raise SystemExit(f"ERROR {asset}: meta.{key}={meta.get(key)!r} != {value!r}")

expect("dataset", canonical)
expect("split", "train")
expect("k", 16)
try:
    temperature = float(meta.get("temperature"))
except (TypeError, ValueError):
    raise SystemExit(f"ERROR {asset}: meta.temperature={meta.get('temperature')!r} is invalid")
if abs(temperature - 0.1) > 1e-12:
    raise SystemExit(f"ERROR {asset}: meta.temperature={temperature!r} != 0.1")
expect("algorithm_version", "ictpd-bank-v1")
expect("seed", 2026)
for key in ("train_list_sha256", "encoder_weights_sha256"):
    value = meta.get(key)
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise SystemExit(f"ERROR {asset}: meta.{key} missing/not a lowercase sha256: {value!r}")

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

train_list = Path(data_root) / canonical / "list" / "train.txt"
if not train_list.is_file():
    raise SystemExit(f"ERROR train list not found: {train_list}")
current_list_sha = sha256_file(train_list)
if current_list_sha != meta["train_list_sha256"]:
    raise SystemExit(
        f"ERROR {asset}: meta.train_list_sha256={meta['train_list_sha256']} != current {train_list} sha {current_list_sha}"
    )
weights = Path(encoder)
if not weights.is_file():
    raise SystemExit(f"ERROR encoder weights not found: {weights}")
current_enc_sha = sha256_file(weights)
if current_enc_sha != meta["encoder_weights_sha256"]:
    raise SystemExit(
        f"ERROR {asset}: meta.encoder_weights_sha256={meta['encoder_weights_sha256']} != current {weights} sha {current_enc_sha}"
    )

for key, channels in (("bank2", 32), ("bank3", 96)):
    tensor = payload.get(key)
    if not isinstance(tensor, torch.Tensor):
        raise SystemExit(f"ERROR {asset}: {key} missing/not a tensor")
    if tuple(tensor.shape) != (16, channels):
        raise SystemExit(f"ERROR {asset}: {key} shape {tuple(tensor.shape)} != (16, {channels})")
    if tensor.dtype != torch.float32:
        raise SystemExit(f"ERROR {asset}: {key} dtype={tensor.dtype} != torch.float32")
    if not torch.isfinite(tensor).all():
        raise SystemExit(f"ERROR {asset}: {key} contains NaN/Inf")
    row_norms = tensor.float().norm(dim=1)
    if (row_norms == 0).any():
        raise SystemExit(f"ERROR {asset}: {key} has zero rows (norms={row_norms.tolist()})")

digest = sha256_file(asset)
if len(expected_sha) != 64:
    raise SystemExit(f"ERROR expected bank sha256 must be 64 hex chars, got {expected_sha!r}")
if digest != expected_sha.lower():
    raise SystemExit(f"ERROR {asset}: sha256={digest} != expected {expected_sha.lower()}")
if sha_file:
    path = Path(sha_file)
    if not path.is_file():
        raise SystemExit(f"ERROR bank sha file not found: {sha_file}")
    token = path.read_text(encoding="utf-8").strip().split()
    if not token or token[0].lower() != digest:
        raise SystemExit(f"ERROR {sha_file}: sha file entry {token[:1]} != actual {digest}")
    print(f"[bank] sha-file verified: {sha_file}")

print(f"[bank] path={asset}")
print(f"[bank] sha256={digest} expected={expected_sha.lower()}")
print(f"[bank] meta={json.dumps(meta, sort_keys=True)}")
print(
    f"[bank] verified {asset} dataset={canonical} split=train k=16 temperature=0.1 "
    f"algorithm_version={meta['algorithm_version']} seed={meta['seed']} "
    f"train_list_sha256={meta['train_list_sha256']} "
    f"encoder_weights_sha256={meta['encoder_weights_sha256']} sha256={digest}"
)
PY
sha256sum "$asset"
