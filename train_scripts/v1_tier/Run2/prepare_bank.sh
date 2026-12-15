#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ds=${1:?dataset LEVIR/WHU/SYSU/CDD}
canonical=$(canonical_ds "$ds")
asset=$(bank_path "$canonical")
lock_gpu
mkdir -p "$(dirname "$asset")"

# Reuse-and-verify: the bank is train-only, seed 2026, and an existing asset is
# never overwritten.  A mismatching asset is a hard failure; build a new asset
# name/algorithm instead of passing --force.
validate_bank() {
  python - "$asset" "$canonical" "$DATAROOT" "$ENC" <<'PY'
import hashlib
import sys
from pathlib import Path

import torch

asset, canonical, data_root, encoder = sys.argv[1:5]
payload = torch.load(asset, map_location="cpu", weights_only=False)
if not isinstance(payload, dict):
    raise SystemExit(f"ERROR {asset}: payload is not a dict")
meta = payload.get("meta")
if not isinstance(meta, dict):
    raise SystemExit(f"ERROR {asset}: missing provenance meta")
if meta.get("dataset") != canonical:
    raise SystemExit(f"ERROR {asset}: meta.dataset={meta.get('dataset')!r} != {canonical!r}")
if meta.get("split") != "train":
    raise SystemExit(f"ERROR {asset}: meta.split={meta.get('split')!r} != 'train'")
if meta.get("k") != 16:
    raise SystemExit(f"ERROR {asset}: meta.k={meta.get('k')!r} != 16")
try:
    temperature = float(meta.get("temperature"))
except (TypeError, ValueError):
    raise SystemExit(f"ERROR {asset}: meta.temperature={meta.get('temperature')!r} is invalid")
if abs(temperature - 0.1) > 1e-12:
    raise SystemExit(f"ERROR {asset}: meta.temperature={temperature!r} != 0.1")
if meta.get("algorithm_version") != "ictpd-bank-v1":
    raise SystemExit(
        f"ERROR {asset}: meta.algorithm_version={meta.get('algorithm_version')!r} != 'ictpd-bank-v1'"
    )
if meta.get("seed") != 2026:
    raise SystemExit(f"ERROR {asset}: meta.seed={meta.get('seed')!r} != 2026")
for key in ("train_list_sha256", "encoder_weights_sha256"):
    value = meta.get(key)
    if not isinstance(value, str) or len(value) != 64:
        raise SystemExit(f"ERROR {asset}: meta.{key} missing/not a sha256: {value!r}")

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

train_list = Path(data_root) / canonical / "list" / "train.txt"
if not train_list.is_file():
    raise SystemExit(f"ERROR train list not found: {train_list}")
if sha256_file(train_list) != meta["train_list_sha256"]:
    raise SystemExit(f"ERROR {asset}: train_list_sha256 does not match {train_list}")
weights = Path(encoder)
if not weights.is_file():
    raise SystemExit(f"ERROR encoder weights not found: {weights}")
if sha256_file(weights) != meta["encoder_weights_sha256"]:
    raise SystemExit(f"ERROR {asset}: encoder_weights_sha256 does not match {weights}")
expected_banks = (("bank2", 32), ("bank3", 96))
for key, channels in expected_banks:
    tensor = payload.get(key)
    if not isinstance(tensor, torch.Tensor):
        raise SystemExit(f"ERROR {asset}: {key} missing/not a tensor")
    if tuple(tensor.shape) != (16, channels):
        raise SystemExit(f"ERROR {asset}: {key} shape {tuple(tensor.shape)} != (16, {channels})")
    if not torch.isfinite(tensor).all():
        raise SystemExit(f"ERROR {asset}: {key} contains NaN/Inf")
digest = sha256_file(asset)
print(
    f"[bank] verified {asset} dataset={canonical} split=train k=16 temperature=0.1 "
    f"algorithm_version={meta['algorithm_version']} seed={meta['seed']} "
    f"train_list_sha256={meta['train_list_sha256']} "
    f"encoder_weights_sha256={meta['encoder_weights_sha256']} sha256={digest}"
)
PY
}

if [[ -f "$asset" ]]; then
  validate_bank
else
  python tools/build_ictpd_bank.py --dataset "$ds" --data-root "$DATAROOT" \
    --encoder-weights "$ENC" --seed 2026 --output "$asset"
  validate_bank
fi
sha256sum "$asset"
