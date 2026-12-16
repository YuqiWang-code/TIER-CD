"""Build the Run4 ICTPD v4 centre statistics from the Run3 I3 diagnostics.

The I4 design (``docs/temporary/TIER-CD_Run3_训练复盘与轻量化六指标改进方案.md``
§3.2) centres the teacher excess on stable/change statistics measured on the
previous round:

    mu0  mean raw_excess_clean of GT-stable cells   (y <= 0.05)
    mu1  mean raw_excess_clean of GT-change cells   (y >= 0.50)
    b    (mu0 + mu1) / 2
    tau  max((mu1 - mu0) / 2, 0.1)
    inactive when mu1 <= mu0 (that scale pauses route supervision)

The Run3 diagnostics on the fixed 256-pair validation subset are the registered
source (only default-selected ``last`` epoch is written to the asset; ``best`` is
recorded in the provenance block for transparency). No test split is read.

Output JSON schema ``ictpd-v4-stats-1``::

    {"algorithm_version": "ictpd-v4-stats-1", "dataset": "SYSU-CD",
     "split": "val_fixed_256", "seed": 42, "y_stable": 0.05, "y_changed": 0.5,
     "source": {...hashes...},
     "scales": {"stage2": {"mu0": .., "mu1": .., "b": .., "tau": .., "active": true},
                "stage3": {...}}}

CLI::

    python tools/build_ictpd_v4_stats.py --diagnostics <last.json> \
        --best-diagnostics <best.json> --dataset SYSU --seed 42 \
        --output docs/experiments/v1_tier/Run4_ictpd_v4_center_stats.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

ALGORITHM_VERSION = "ictpd-v4-stats-1"
STAGES = ("stage2", "stage3")
Y_STABLE = 0.05
Y_CHANGED = 0.5
TAU_MIN = 0.1


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _epoch_entry(payload):
    """Return the single epoch entry in a Run3 diagnostics JSON."""
    epochs = payload.get("epochs")
    if not isinstance(epochs, dict) or len(epochs) != 1:
        raise ValueError("diagnostics JSON must contain exactly one epoch entry")
    key, entry = next(iter(epochs.items()))
    return key, entry


def _scale_means(entry):
    ictpd = entry.get("ictpd") or {}
    scales = ictpd.get("scales") or {}
    out = {}
    for stage in STAGES:
        scale = scales.get(stage)
        if not isinstance(scale, dict):
            raise ValueError(f"diagnostics missing ictpd.scales.{stage}")
        excess = scale.get("raw_excess_clean")
        if not isinstance(excess, dict):
            raise ValueError(f"diagnostics missing raw_excess_clean for {stage}")
        stable = excess.get("gt_stable") or {}
        changed = excess.get("gt_changed") or {}
        mu0, mu1 = stable.get("mean"), changed.get("mean")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (mu0, mu1)):
            raise ValueError(f"diagnostics mean missing/NaN for {stage}: {mu0!r}, {mu1!r}")
        b = 0.5 * (float(mu0) + float(mu1))
        tau = max(0.5 * (float(mu1) - float(mu0)), TAU_MIN)
        out[stage] = {
            "mu0": float(mu0),
            "mu1": float(mu1),
            "b": b,
            "tau": tau,
            "active": bool(float(mu1) > float(mu0)),
            "n_stable": int(stable.get("count", 0)),
            "n_changed": int(changed.get("count", 0)),
        }
    return out


def build_stats(last_path, best_path=None, dataset="SYSU", seed=42):
    last_path = Path(last_path)
    payload = _read_json(last_path)
    epoch_key, entry = _epoch_entry(payload)
    scales = _scale_means(entry)
    source = {
        "run": "Run3_I3_sysu_seed42_strict",
        "diagnostics_schema": payload.get("schema") or payload.get("version"),
        "last": {
            "path": str(last_path).replace("\\", "/"),
            "sha256": sha256_file(last_path),
            "epoch_key": str(epoch_key),
        },
        "best": None,
    }
    if best_path:
        best_path = Path(best_path)
        best_payload = _read_json(best_path)
        best_key, _ = _epoch_entry(best_payload)
        source["best"] = {
            "path": str(best_path).replace("\\", "/"),
            "sha256": sha256_file(best_path),
            "epoch_key": str(best_key),
        }
    for stage in STAGES:
        if any(not math.isfinite(v) for v in (scales[stage]["mu0"], scales[stage]["mu1"])):
            raise ValueError(f"non-finite statistics for {stage}")
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "dataset": dataset,
        "split": "val_fixed_256",
        "seed": int(seed),
        "y_stable": Y_STABLE,
        "y_changed": Y_CHANGED,
        "tau_min": TAU_MIN,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "scales": scales,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--diagnostics", required=True, help="Run3 I3 diagnostics_val_last.json")
    parser.add_argument("--best-diagnostics", default="", help="optional Run3 I3 diagnostics_val_best.json")
    parser.add_argument("--dataset", default="SYSU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    stats = build_stats(
        args.diagnostics,
        args.best_diagnostics or None,
        dataset=args.dataset,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(stats, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(blob, encoding="utf-8")
    os.replace(tmp, out_path)
    print(json.dumps(stats, indent=2, ensure_ascii=False, sort_keys=True))
    print(f"sha256={sha256_file(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
