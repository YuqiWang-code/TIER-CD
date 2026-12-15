#!/usr/bin/env python
"""Run3 (TIER-CD) validation-only mechanism diagnostics.

This tool implements the Run3 diagnostics contract (spec 1.3, 6.8, 8.1):

* val split only (``--split val`` is the only accepted value; never test/train);
* a fixed, registered subset of val pairs selected by deterministic hash
  (default 256 pairs, seed 42; same ids/fingerprint across every arm), plus a
  full-val diagnostic at the registered full epoch (default epoch 59);
* diagnostics use the real module forward math through ``diagnose_batch`` of
  ``models.innovations.ictpd_v3.ICTPDV3`` and
  ``models.innovations.ecsr_v3.ECSRV3`` -- no approximate fallbacks;
* checkpoint/config/args identity is validated strictly (dataset, run, seed,
  protocol strict, tfm diff_mean, impl_version, router/ictpd/ecsr modes) and
  the model is strict-loaded with ``weights_only=False``;
* no training stream is touched: the training-mode/RNG state is restored after
  the diagnostic run and every randomness source uses dedicated diagnostic
  streams derived from ``--seed`` and the checkpoint epoch;
* diagnostic checkpoints saved by ``models/train.py`` for epochs 10/30/59
  (``diagnostic_epoch_<EEE>.pth``) are discovered explicitly when
  ``--periodic-dir`` is given (or ``--checkpoint`` is a directory); missing
  requested diagnostic epochs are reported as errors, never fabricated.

Output JSON schema version: ``run3-diagnostics-1`` (top-level
``"version": "run3-diagnostics-1"``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.build import build_model  # noqa: E402
from models.data import ChangeDetectionDataset, canonical_dataset  # noqa: E402
from models.innovations.common import freeze_bn_stats, stream_generator  # noqa: E402
from models.innovations.ictpd import photometric  # noqa: E402
from models.metrics import ConfusionMatrix  # noqa: E402
from models.model import ROUTER_STAGES  # noqa: E402

TOOL_VERSION = "run3-diagnose-1"
ROUND = "Run3"
VERSION = "v1_tier"
SCHEMA_VERSION = "run3-diagnostics-1"
DIAGNOSTIC_SCHEMA_VERSION = SCHEMA_VERSION
IMPL_VERSION = "run3-router-1"
EXPECTED_EPOCHS = 200
EXPECTED_CROP_SIZE = 256

SUBSET_SEED_DEFAULT = 42
SUBSET_SIZE_DEFAULT = 256
DIAG_EPOCHS_DEFAULT = (10, 30, 59)
FULL_EPOCH_DEFAULT = 59

ROUTER_MODES = ("off", "v3")
ICTPD_V3_MODES = ("v3_full", "v3_no_pred", "v3_no_interv", "v3_match")
ECSR_V3_MODES = ("v3_full", "v3_weight", "v3_match", "v3_nocf")
ICTPD_MODES = ("off",) + ICTPD_V3_MODES
ECSR_MODES = ("off",) + ECSR_V3_MODES
STAGES = ("stage2", "stage3")
DATASET_KEYS = ("sysu", "levir", "whu", "cdd")
CANONICAL = {
    "sysu": "SYSU-CD-256",
    "levir": "LEVIR-CD-256",
    "whu": "WHU-CD-256",
    "cdd": "CDD-CD-256",
}
CANONICAL_TO_KEY = {v: k for k, v in CANONICAL.items()}
CANONICAL_ALIASES = {
    "sysu": "SYSU-CD-256",
    "sysu-cd": "SYSU-CD-256",
    "sysu-cd-256": "SYSU-CD-256",
    "levir": "LEVIR-CD-256",
    "levir-cd": "LEVIR-CD-256",
    "levir-cd-256": "LEVIR-CD-256",
    "whu": "WHU-CD-256",
    "whu-cd": "WHU-CD-256",
    "whu-cd-256": "WHU-CD-256",
    "cdd": "CDD-CD-256",
    "cdd-cd": "CDD-CD-256",
    "cdd-cd-256": "CDD-CD-256",
}

RUN_RE = re.compile(
    r"^Run3_(?P<arm>[A-Z0-9_]+)_(?P<ds>levir|whu|sysu|cdd)_seed(?P<seed>[0-9]+)_strict$"
)
SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# Mechanism gate thresholds (pre-registered; spec §9).  These are configuration
# constants of the evaluator, deliberately not tuned on evaluation data.
ICTPD_RAW_AUROC_MIN = 0.60
ICTPD_EFFECTIVE_COVERAGE_MIN = 0.01
ICTPD_EFFECTIVE_CHANGE_WEIGHT_MIN = 0.01
ICTPD_SATURATION_THRESHOLD = 0.95
ICTPD_ROUTE_SAT_REFERENCE = 0.90
ICTPD_REF_EXCESS_THRESHOLD = 0.2
ICTPD_REF_WEIGHT_THRESHOLD = 0.7
ECSR_PRECISION_MIN = 0.90
ECSR_NET_GAIN_MIN = 0.0
ECSR_DAMAGE_RATE_MAX = 0.005
ECSR_STRUCT_COVERAGE_MIN = 0.05
ECSR_CURVE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
TEACHER_END_EPOCH = 60
EPS = 1e-9


class ToolError(Exception):
    """Fatal diagnostic error (invalid arguments, checkpoint or config)."""


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_name(dataset):
    raw = str(dataset).strip()
    return CANONICAL_ALIASES.get(raw.lower(), raw)


def dataset_key(dataset):
    canon = canonical_name(dataset)
    key = CANONICAL_TO_KEY.get(canon)
    if key is None:
        raise ToolError(f"unknown dataset {dataset!r} (expected SYSU-CD/LEVIR-CD/WHU-CD/CDD-CD)")
    return key


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.numel() == 1:
            value = value.item()
        else:
            return json_safe(value.tolist())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(json_safe(data), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def load_json_file(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except OSError as exc:
        raise ToolError(f"cannot read JSON file {path}: {exc}") from exc
    except ValueError as exc:
        raise ToolError(f"malformed JSON file {path}: {exc}") from exc


def _safe_div(num, den, default=None, clamp_den=1.0):
    den = float(den)
    if den == 0.0:
        return default
    return float(num) / max(den, clamp_den) if clamp_den else float(num) / den


# ---------------------------------------------------------------------------
# Deterministic val subset selection
# ---------------------------------------------------------------------------


def select_subset_names(names, size, seed=SUBSET_SEED_DEFAULT):
    """Return ``(sample_ids, fingerprint)`` for a deterministic val subset.

    Selection is by ascending ``sha256(f"{seed}:{name}")`` over the sorted val
    sample ids.  The result depends only on the val names, the seed and the
    requested size -- never on the order of the directory listing, the epoch or
    the arm -- so every Run3 arm evaluates the exact same pairs.  The returned
    ``sample_ids`` are sorted lexicographically.
    """
    names = [str(n) for n in names]
    if len(set(names)) != len(names):
        raise ToolError("duplicate sample ids in val list; refusing to build subset")
    if not isinstance(size, int) or size <= 0:
        raise ToolError(f"subset size must be a positive integer, got {size!r}")
    if size > len(names):
        raise ToolError(
            f"requested subset size {size} exceeds val size {len(names)}; "
            "refusing to fabricate a subset"
        )
    ranked = sorted(
        names, key=lambda n: (hashlib.sha256(f"{seed}:{n}".encode("utf-8")).hexdigest(), n)
    )
    chosen = sorted(ranked[:size])
    fingerprint = hashlib.sha256("\n".join(chosen).encode("utf-8")).hexdigest()
    return chosen, fingerprint


def full_val_fingerprint(names):
    """Fingerprint of the complete ordered val list (same rule as the fingerprint tooling)."""
    ordered = [str(n) for n in names]
    return hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def auroc_ap(scores, labels):
    """AUROC and average precision for binary labels (bool/0-1) vs scores.

    Returns ``(auroc, ap)``; either is ``None`` when the subset is degenerate
    (no positives or no negatives) or all scores are non-finite.  Ties in scores
    receive average ranks for AUROC and are grouped for AP, matching the usual
    sklearn definitions.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1).astype(bool)
    if s.shape[0] != y.shape[0]:
        raise ValueError("scores and labels length mismatch")
    finite = np.isfinite(s)
    s, y = s[finite], y[finite]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0 or s.size == 0:
        return None, None
    # AUROC via average ranks (Mann-Whitney U).
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    avg_rank = (cum - counts) + (counts + 1.0) / 2.0
    ranks = avg_rank[inv]
    auroc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    # AP grouped over unique thresholds descending.
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    uniq, first_idx, group_counts = np.unique(
        s_sorted, return_index=True, return_counts=True
    )
    tp = 0.0
    fp = 0.0
    prev_recall = 0.0
    ap = 0.0
    for start, cnt in zip(first_idx, group_counts):
        group_y = y_sorted[int(start): int(start + cnt)]
        tp += float(group_y.sum())
        fp += float(cnt - group_y.sum())
        precision = tp / max(tp + fp, 1.0)
        recall = tp / n_pos
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return float(auroc), float(ap)


def pearson_corr(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size != y.size or x.size == 0:
        return None
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2:
        return None
    xm = x - x.mean()
    ym = y - y.mean()
    den = math.sqrt(float((xm * xm).sum()) * float((ym * ym).sum()))
    if den <= 1e-15:
        return None
    return float((xm * ym).sum() / den)


def smooth_l1_np(x, y):
    diff = np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    return np.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)


def describe(arr, prefix=""):
    """Mean/median/quantiles/min/max/count of finite values (None if empty)."""
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None, "min": None, "max": None}
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _bool(arr):
    return np.asarray(arr).reshape(-1) > 0.5


def _float(arr):
    return np.asarray(arr, dtype=np.float64).reshape(-1)


# ---------------------------------------------------------------------------
# Config / checkpoint validation
# ---------------------------------------------------------------------------


def _norm_impl_version(value):
    if value is None:
        return None
    text = str(value).strip()
    if text in ("3", "run3-router-1", "run3"):
        return IMPL_VERSION
    if text in ("2", "run2-pulse-1", "run2"):
        return "run2-pulse-1"
    return text


def validate_checkpoint_identity(cfg, ckpt_args, expected):
    """Validate checkpoint/config identity against CLI expectations.

    ``expected`` keys: ``run`` (optional name), ``dataset`` (canonical name),
    ``split`` ("val"), ``epochs`` (int 200).  Returns ``(errors, warnings, info)``.
    """
    errors = []
    warnings = []
    info = {}

    if not isinstance(cfg, dict):
        return ["config.json is not a JSON object"], warnings, info
    if not isinstance(ckpt_args, dict):
        return ["checkpoint args are missing or not a dict"], warnings, info

    # --- config checks ---
    if cfg.get("version") != VERSION:
        errors.append(f"config version must be {VERSION!r}, got {cfg.get('version')!r}")
    if cfg.get("protocol") != "strict":
        errors.append(f"config protocol must be 'strict', got {cfg.get('protocol')!r}")
    run = cfg.get("run")
    m = RUN_RE.match(str(run)) if run is not None else None
    if run is None:
        errors.append("config run is missing")
    elif not m:
        errors.append(
            f"config run {run!r} is not a canonical Run3 strict run name "
            "(Run3_<ARM>_<dataset>_seed<seed>_strict)"
        )
    else:
        info["arm"] = m.group("arm")
        info["run_dataset_key"] = m.group("ds")
        info["run_seed"] = int(m.group("seed"))
    if expected.get("run"):
        exp_run = expected["run"]
        if run != exp_run:
            errors.append(f"config run {run!r} does not match requested run {exp_run!r}")
    exp_ds = canonical_name(expected.get("dataset", ""))
    cfg_ds = canonical_name(cfg.get("dataset", ""))
    if cfg_ds != exp_ds:
        errors.append(
            f"config dataset {cfg.get('dataset')!r} (canonical {cfg_ds}) does not match "
            f"requested dataset {expected.get('dataset')!r} (canonical {exp_ds})"
        )
    if exp_ds not in CANONICAL_TO_KEY:
        errors.append(f"requested dataset {expected.get('dataset')!r} is not a canonical Run3 dataset")
    if "dataset_key" not in info and exp_ds in CANONICAL_TO_KEY:
        info["dataset_key"] = CANONICAL_TO_KEY[exp_ds]
    seed = cfg.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed <= 0:
        errors.append(f"config seed must be a positive integer, got {seed!r}")
    else:
        info["cfg_seed"] = seed
        if m and int(m.group("seed")) != seed:
            errors.append(
                f"config seed {seed} does not match run-name seed {m.group('seed')}"
            )
    if cfg.get("epochs") != expected.get("epochs", EXPECTED_EPOCHS):
        errors.append(
            f"config epochs must be {expected.get('epochs', EXPECTED_EPOCHS)}, got {cfg.get('epochs')!r}"
        )
    if cfg.get("world_size", 1) != 1:
        errors.append(f"config world_size must be 1 for diagnostics, got {cfg.get('world_size')!r}")
    if cfg.get("tfm_mode") != "diff_mean":
        errors.append(f"config tfm_mode must be 'diff_mean', got {cfg.get('tfm_mode')!r}")
    if _norm_impl_version(cfg.get("impl_version")) != IMPL_VERSION:
        errors.append(
            f"config impl_version must be {IMPL_VERSION!r} (Run3), got {cfg.get('impl_version')!r}"
        )
    router = cfg.get("router_mode", "off")
    ictpd = cfg.get("ictpd_mode", "off")
    ecsr = cfg.get("ecsr_mode", "off")
    if router not in ROUTER_MODES:
        errors.append(f"config router_mode {router!r} is not one of {ROUTER_MODES}")
    if ictpd not in ICTPD_MODES:
        errors.append(
            f"config ictpd_mode {ictpd!r} is not a Run3/off mode ({ICTPD_MODES}); "
            "use tools/diagnose_v2.py for Run2 modes"
        )
    if ecsr not in ECSR_MODES:
        errors.append(
            f"config ecsr_mode {ecsr!r} is not a Run3/off mode ({ECSR_MODES}); "
            "use tools/diagnose_v2.py for Run2 modes"
        )
    if router == "v3" and cfg.get("tfm_mode") != "diff_mean":
        errors.append("router_mode v3 requires tfm_mode diff_mean")
    if ictpd in ICTPD_V3_MODES and router != "v3":
        errors.append(f"ictpd_mode {ictpd!r} requires router_mode 'v3'")
    if (router == "v3" or ictpd in ICTPD_V3_MODES or ecsr in ECSR_V3_MODES) and cfg.get(
        "innovation_policy"
    ) != "pulse":
        errors.append("Run3 v3 modes/router require innovation_policy 'pulse'")
    if ictpd in ("v3_full", "v3_no_interv", "v3_match"):
        bank_sha = cfg.get("ictpd_bank_sha")
        if not (isinstance(bank_sha, str) and SHA_RE.match(bank_sha)):
            errors.append(f"config ictpd_mode {ictpd!r} requires a 64-hex ictpd_bank_sha")
    for lim in ("limit_train", "limit_test"):
        if cfg.get(lim) not in (None, 0):
            errors.append(f"config {lim}={cfg.get(lim)!r} is not allowed in a strict run")
    fps = cfg.get("split_fingerprints")
    val_lines = None
    split_lines = None
    if not isinstance(fps, dict):
        errors.append("config split_fingerprints is missing")
    else:
        for split in ("train", "val", "test"):
            ent = fps.get(split)
            if not isinstance(ent, dict):
                errors.append(f"config split_fingerprints.{split} is missing")
                continue
            sha = ent.get("sha256")
            lines = ent.get("lines")
            if not (isinstance(sha, str) and SHA_RE.match(sha)):
                errors.append(f"config split_fingerprints.{split}.sha256 is not a 64-hex digest")
            if not isinstance(lines, int) or isinstance(lines, bool) or lines <= 0:
                errors.append(f"config split_fingerprints.{split}.lines must be a positive integer")
            elif split == "val":
                val_lines = lines
            if isinstance(expected.get("split"), str) and split == expected.get("split"):
                split_lines = lines
            sha16 = ent.get("sha256_16")
            if sha16 is not None and isinstance(sha, str) and sha16 != sha[:16]:
                errors.append(f"config split_fingerprints.{split}.sha256_16 does not match sha256")
    info["val_lines"] = val_lines
    info["split_lines"] = split_lines
    info["modes"] = {"router_mode": router, "ictpd_mode": ictpd, "ecsr_mode": ecsr}
    info["fingerprints"] = fps if isinstance(fps, dict) else None

    # --- checkpoint args consistency ---
    if ckpt_args:
        for key in ("dataset", "run", "seed", "protocol", "tfm_mode"):
            if key not in ckpt_args:
                errors.append(f"checkpoint args missing required key {key!r}")
                continue
            cval = ckpt_args[key]
            cfg_val = cfg.get(key)
            if key == "dataset":
                if canonical_name(cval) != canonical_name(cfg_val):
                    errors.append(
                        f"checkpoint args dataset {cval!r} does not match config dataset {cfg_val!r}"
                    )
            elif key == "tfm_mode":
                if cval != cfg_val:
                    errors.append(
                        f"checkpoint args tfm_mode {cval!r} does not match config tfm_mode {cfg_val!r}"
                    )
            elif key == "run":
                if cval != cfg_val:
                    errors.append(
                        f"checkpoint args run {cval!r} does not match config run {cfg_val!r}"
                    )
            elif key == "seed":
                if cval != cfg_val:
                    errors.append(f"checkpoint args seed {cval!r} does not match config seed {cfg_val!r}")
            elif key == "protocol":
                if cval != cfg_val:
                    errors.append(
                        f"checkpoint args protocol {cval!r} does not match config protocol {cfg_val!r}"
                    )
        if "impl_version" in ckpt_args:
            if _norm_impl_version(ckpt_args.get("impl_version")) != IMPL_VERSION:
                errors.append(
                    f"checkpoint args impl_version {ckpt_args.get('impl_version')!r} is not {IMPL_VERSION!r}"
                )
        else:
            errors.append("checkpoint args missing 'impl_version' (Run3 requires impl-version 3)")
        for key in ("router_mode", "ictpd_mode", "ecsr_mode"):
            if key in ckpt_args and ckpt_args[key] != cfg.get(key):
                errors.append(
                    f"checkpoint args {key} {ckpt_args[key]!r} does not match config {cfg.get(key)!r}"
                )
            elif key not in ckpt_args:
                errors.append(f"checkpoint args missing {key!r}")
    if expected.get("split") != "val":
        errors.append(
            f"diagnostics only allow split 'val' (requested {expected.get('split')!r}); "
            "never train or test"
        )
    return errors, warnings, info


def discover_config_path(args, ckpt_path, run_hint):
    """Locate config.json for a checkpoint (explicit --config wins)."""
    searched = []
    if args.config:
        p = Path(args.config)
        searched.append(str(p))
        return (p if p.is_file() else None), searched
    out_roots = []
    if args.output_root:
        out_roots.append(Path(args.output_root))
    out_roots.append(Path("/home/yqwang/outputs/TIER-CD"))
    out_roots.append(REPO_ROOT / "outputs")
    candidates = []
    if args.run:
        rp = Path(args.run)
        if rp.is_dir():
            candidates += [
                rp / "config.json",
                rp / (ckpt_path.parent.name) / "config.json",
                rp / VERSION / (ckpt_path.parent.name) / "config.json",
            ]
    if run_hint:
        for root in out_roots:
            candidates.append(root / VERSION / run_hint / ckpt_path.parent.name / "config.json")
    candidates.append(ckpt_path.parent / "config.json")
    candidates.append(ckpt_path.parent.parent / "config.json")
    for cand in candidates:
        searched.append(str(cand))
        if cand.is_file():
            return cand, searched
    return None, searched


# ---------------------------------------------------------------------------
# Checkpoint / model loading
# ---------------------------------------------------------------------------


def load_checkpoint_payload(path):
    """Load a checkpoint safely; reject stubs / malformed payloads clearly."""
    path = Path(path)
    if not path.is_file():
        raise ToolError(f"checkpoint not found: {path}")
    try:
        with open(path, "rb") as f:
            head = f.read(64)
    except OSError as exc:
        raise ToolError(f"cannot read checkpoint {path}: {exc}") from exc
    if not head:
        raise ToolError(f"checkpoint is empty: {path}")
    if head.lstrip().startswith((b"{", b"[")):
        raise ToolError(
            f"checkpoint {path} is a JSON/text file (error stub or metrics), not a torch checkpoint"
        )
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - surface the real loader error
        raise ToolError(f"failed to load checkpoint {path}: {exc}") from exc
    if not isinstance(ckpt, dict):
        raise ToolError(f"malformed checkpoint {path}: top-level object is {type(ckpt).__name__}")
    missing = [k for k in ("model", "optimizer", "epoch", "args") if k not in ckpt]
    if missing:
        raise ToolError(f"malformed checkpoint {path}: missing keys {missing}")
    if not isinstance(ckpt["model"], dict) or not ckpt["model"]:
        raise ToolError(f"malformed checkpoint {path}: 'model' state_dict is missing/empty")
    if not isinstance(ckpt["args"], dict) or not ckpt["args"]:
        raise ToolError(f"malformed checkpoint {path}: 'args' is missing/empty")
    epoch = ckpt.get("epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ToolError(f"malformed checkpoint {path}: invalid epoch {epoch!r}")
    args_epochs = ckpt["args"].get("epochs")
    if isinstance(args_epochs, int) and epoch >= args_epochs + 1:
        raise ToolError(
            f"malformed checkpoint {path}: epoch {epoch} outside configured epochs {args_epochs}"
        )
    return ckpt


def build_and_load_model(ckpt, device):
    """Build the exact Run3 architecture from checkpoint args and strict-load."""
    ckpt_args = ckpt["args"]
    try:
        model = build_model(ckpt_args, encoder_weights=None, pretrained=False)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"failed to build model from checkpoint args: {exc}") from exc
    try:
        model.load_state_dict(ckpt["model"], strict=True)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"strict state_dict load failed: {exc}") from exc
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Model forward decomposition (mirrors TIERBaseline.forward exactly)
# ---------------------------------------------------------------------------


def _forward_parts(model, t1, t2):
    """Run the deployment forward and return intermediates for diagnostics.

    Mirrors ``TIERBaseline.forward`` line by line (no innovations) so the
    diagnosed features are the ones the trained model actually uses.
    """
    f1, f2 = model.encode(t1, t2)
    p1 = [proj(f) for proj, f in zip(model.proj, f1)]
    p2 = [proj(f) for proj, f in zip(model.proj, f2)]
    router_g = None
    if getattr(model, "router_mode", "off") == "v3":
        router_g = []
        for stage in ROUTER_STAGES:
            d = (p1[stage] - p2[stage]).abs()
            m = (p1[stage] + p2[stage]) * 0.5
            router_g.append(model.routers[stage - 1](d, m))
        feats = []
        for idx, (tfm, a, b) in enumerate(zip(model.tfm, p1, p2)):
            if idx in ROUTER_STAGES:
                g = router_g[idx - 1]
                d = (a - b).abs() * (1.0 + 0.25 * g)
                m = (a + b) * 0.5
                feats.append(tfm(None, None, dm=(d, m)))
            else:
                feats.append(tfm(a, b))
    else:
        feats = [tfm(a, b) for tfm, a, b in zip(model.tfm, p1, p2)]
    d4 = feats[3]
    d3 = model.dec3(d4, feats[2])
    d2 = model.dec2(d3, feats[1])
    d1 = model.dec1(d2, feats[0])
    logits = model.head(d1)
    main = torch.nn.functional.interpolate(
        logits, size=t1.shape[-2:], mode="bilinear", align_corners=False
    )
    return {
        "p1": p1,
        "p2": p2,
        "router_g": router_g,
        "d1": d1,
        "d2": d2,
        "main": main,
    }


# ---------------------------------------------------------------------------
# Module diagnostics accumulation
# ---------------------------------------------------------------------------


def _concat_series(chunks):
    out = {}
    if not chunks:
        return out
    for key in chunks[0]:
        parts = [c[key] for c in chunks if key in c]
        if parts:
            out[key] = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts])
    return out


def _aggregate_scalars(scalar_batches):
    """Aggregate per-batch module scalars.

    ``_valid_n`` / ``e3_*_n`` style counts are summed; every other scalar is a
    per-batch mean weighted by that batch's valid-cell count (or by the
    corresponding stage count for ICTPD stage keys).
    """
    if not scalar_batches:
        return {}
    keys = set()
    for item in scalar_batches:
        keys.update(item.keys())
    out = {}
    for key in sorted(keys):
        vals = []
        weights = []
        for item in scalar_batches:
            if key not in item:
                continue
            v = item[key]
            if v is None:
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(v):
                continue
            w = None
            if key.startswith("stage2_"):
                w = float(item.get("stage2_valid_n", 0.0))
            elif key.startswith("stage3_"):
                w = float(item.get("stage3_valid_n", 0.0))
            elif key.startswith("e3_"):
                w = float(item.get("e3_valid_n", 0.0))
            vals.append(v)
            weights.append(w if (w is not None and w > 0) else 1.0)
        if not vals:
            out[key] = None
            continue
        if key.endswith("_n") or key in ("stage2_valid_n", "stage3_valid_n", "e3_valid_n"):
            out[key] = float(sum(vals))
        elif key in ("e3_batch_size",):
            out[key] = float(max(vals))
        else:
            wsum = float(sum(weights))
            out[key] = float(sum(v * w for v, w in zip(vals, weights)) / wsum) if wsum > 0 else float(np.mean(vals))
    # grid metadata
    for key in ("stage2_valid_n", "stage3_valid_n", "e3_valid_n"):
        if key in out:
            out[key] = float(out[key])
    return out


# ---------------------------------------------------------------------------
# ICTPD v3 summaries
# ---------------------------------------------------------------------------


def _ictpd_scale_summary(arrays, mode, grid=None, num_images=None, scalar=None):
    """Compute per-scale ICTPD diagnostics from collected series arrays."""
    valid = _bool(arrays["valid"])
    n = int(valid.sum())
    out = {
        "mode": mode,
        "grid": list(grid) if grid else None,
        "counts": {
            "valid_cells": n,
            "images": num_images,
            "grid_cells": (int(grid[0]) * int(grid[1]) * int(num_images))
            if (grid and num_images)
            else None,
        },
    }
    if n == 0:
        out["empty"] = True
        return out
    ex_c = _float(arrays["excess_clean"])[valid]
    ex_a = _float(arrays["excess_aug"])[valid]
    se_c = _float(arrays["se_clean"])[valid]
    se_a = _float(arrays["se_aug"])[valid]
    e_t = _float(arrays["e_target"])[valid]
    g = _float(arrays["router_g"])[valid]
    w = _float(arrays["w"])[valid]
    margin = _float(arrays["margin"])[valid] if "margin" in arrays else None
    gt_ch = _bool(arrays["gt_changed"])[valid]
    gt_st = _bool(arrays["gt_stable"])[valid]
    hard = gt_ch | gt_st
    changed = gt_ch & ~gt_st
    stable = gt_st & ~gt_ch
    mixed = ~hard
    out["counts"].update(
        {
            "gt_changed": int(changed.sum()),
            "gt_stable": int(stable.sum()),
            "gt_mixed": int(mixed.sum()),
            "gt_hard": int(hard.sum()),
        }
    )

    # Raw excess distributions.
    out["raw_excess_clean"] = {
        "all_valid": describe(ex_c),
        "gt_changed": describe(ex_c[changed]),
        "gt_stable": describe(ex_c[stable]),
        "gt_mixed": describe(ex_c[mixed]),
    }
    out["raw_excess_aug"] = {
        "all_valid": describe(ex_a),
        "gt_changed": describe(ex_a[changed]),
        "gt_stable": describe(ex_a[stable]),
    }
    out["raw_se_clean"] = describe(se_c)
    out["raw_se_aug"] = describe(se_a)

    # Curves by GT soft-coverage bins (uses y_soft = per-cell change coverage).
    # The bin condition uses the GT label for diagnostic breakdown only; the
    # evidence values themselves are label-free.
    if "y_soft" in arrays:
        y = _float(arrays["y_soft"])[valid]
        bin_edges = (
            (0.0, 0.05),
            (0.05, 0.25),
            (0.25, 0.5),
            (0.5, 0.75),
            (0.75, 1.0),
        )
        coverage_bins = []
        for lo, hi in bin_edges:
            if lo == 0.0:
                sel = y <= hi
            else:
                sel = (y > lo) & (y <= hi)
            entry = {"lo": float(lo), "hi": float(hi), "cells": int(sel.sum())}
            if sel.any():
                entry.update(
                    {
                        "mean_excess_clean": float(ex_c[sel].mean()),
                        "mean_excess_aug": float(ex_a[sel].mean()),
                        "mean_se_clean": float(se_c[sel].mean()),
                        "mean_se_aug": float(se_a[sel].mean()),
                        "mean_e_target": float(e_t[sel].mean()),
                        "mean_w": float(w[sel].mean()),
                        "mean_router_g": float(g[sel].mean()),
                        "mean_margin": float(margin[sel].mean()) if margin is not None else None,
                    }
                )
            else:
                entry.update(
                    {
                        "mean_excess_clean": None,
                        "mean_excess_aug": None,
                        "mean_se_clean": None,
                        "mean_se_aug": None,
                        "mean_e_target": None,
                        "mean_w": None,
                        "mean_router_g": None,
                        "mean_margin": None,
                    }
                )
            coverage_bins.append(entry)
        out["gt_coverage_bins"] = coverage_bins
    else:
        out["gt_coverage_bins"] = None

    # Raw evidence AUROC/AP: score = signed raw excess_clean; labels = GT hard.
    auroc_hard, ap_hard = auroc_ap(ex_c[hard], changed[hard])
    auroc_all, ap_all = auroc_ap(ex_c, gt_ch)
    auroc_aug, ap_aug = auroc_ap(ex_a[hard], changed[hard])
    out["raw_excess_clean_auroc"] = auroc_hard
    out["raw_excess_clean_ap"] = ap_hard
    out["gt_hard_raw_excess_clean_auroc"] = auroc_hard
    out["gt_hard_raw_excess_clean_ap"] = ap_hard
    out["all_valid_raw_excess_clean_auroc"] = auroc_all
    out["all_valid_raw_excess_clean_ap"] = ap_all
    out["raw_excess_aug_auroc"] = auroc_aug
    out["raw_excess_aug_ap"] = ap_aug
    out["raw_router_g_auroc"] = auroc_ap(g[hard], changed[hard])[0]
    out["raw_router_g_ap"] = auroc_ap(g[hard], changed[hard])[1]
    if margin is not None:
        out["raw_margin_auroc"] = auroc_ap(margin[hard], changed[hard])[0]
        out["raw_margin_ap"] = auroc_ap(margin[hard], changed[hard])[1]
    else:
        out["raw_margin_auroc"] = None
        out["raw_margin_ap"] = None

    # Target calibration statistics.
    tanh_ex = np.tanh(ex_c / 0.5)
    target_source = "label_2y_minus_1 (v3_no_pred)" if mode == "v3_no_pred" else (
        "matched_shuffled_e_target (v3_match)" if mode == "v3_match" else "tanh(excess_clean/0.5)"
    )
    out["target_calibration"] = {
        "target_source": target_source,
        "e_target": describe(e_t),
        "e_target_gt_changed": describe(e_t[changed]),
        "e_target_gt_stable": describe(e_t[stable]),
        "e_target_saturation_frac": float((np.abs(e_t) >= ICTPD_SATURATION_THRESHOLD).mean()),
        "e_target_positive_frac": float((e_t > 0).mean()),
        "mae_e_target_vs_tanh_excess": float(np.mean(np.abs(e_t - tanh_ex))) if n else None,
        "pearson_corr_e_target_vs_tanh_excess": pearson_corr(e_t, tanh_ex),
        "pearson_corr_e_target_vs_excess": pearson_corr(e_t, ex_c),
        "raw_excess_tanh_mean": float(tanh_ex.mean()),
        "e_target_mean": float(e_t.mean()),
        "excess_clean_mean": float(ex_c.mean()),
    }

    # Router statistics.
    out["router_stats"] = {
        "mean": float(g.mean()),
        "mean_abs": float(np.abs(g).mean()),
        "std": float(g.std()),
        "min": float(g.min()),
        "max": float(g.max()),
        "positive_frac": float((g > 0).mean()),
        "saturation_threshold": ICTPD_SATURATION_THRESHOLD,
        "saturation_frac_abs_ge_095": float((np.abs(g) >= ICTPD_SATURATION_THRESHOLD).mean()),
        "saturation_frac_abs_ge_090": float((np.abs(g) >= ICTPD_ROUTE_SAT_REFERENCE).mean()),
        "gt_changed_mean": float(g[changed].mean()) if changed.any() else None,
        "gt_stable_mean": float(g[stable].mean()) if stable.any() else None,
        "gt_changed_abs_mean": float(np.abs(g[changed]).mean()) if changed.any() else None,
        "gt_stable_abs_mean": float(np.abs(g[stable]).mean()) if stable.any() else None,
        "pearson_corr_with_e_target": pearson_corr(g, e_t),
        "mae_with_e_target": float(np.mean(np.abs(g - e_t))),
        "sign_agreement_with_e_target": float(((g * e_t) > 0).mean()),
    }

    # Effective weights and coverage.
    w_sum = float(w.sum())
    changed_w_sum = float(w[changed].sum())
    stable_w_sum = float(w[stable].sum())
    n_changed = int(changed.sum())
    n_stable = int(stable.sum())
    eff_change_weight_fraction = changed_w_sum / n_changed if n_changed else 0.0
    eff_coverage = w_sum / n
    out["effective_weights"] = {
        "w": describe(w),
        "w_sum": w_sum,
        "w_mean": float(w.mean()),
        "w_nonzero_frac": float((w > 1e-6).mean()),
        "changed_weight_sum": changed_w_sum,
        "stable_weight_sum": stable_w_sum,
        "mixed_weight_sum": float(w[mixed].sum()) if mixed.any() else 0.0,
        "changed_weight_mean": float(w[changed].mean()) if n_changed else None,
        "stable_weight_mean": float(w[stable].mean()) if n_stable else None,
        "mixed_weight_mean": float(w[mixed].mean()) if mixed.any() else None,
        "effective_change_weight_fraction": eff_change_weight_fraction,
        "effective_weight_coverage": eff_coverage,
        "effective_weight_per_valid": float(w.mean() * n),
        "threshold": ICTPD_EFFECTIVE_COVERAGE_MIN,
        "effective_coverage_pass": bool(
            eff_coverage >= ICTPD_EFFECTIVE_COVERAGE_MIN
            or eff_change_weight_fraction >= ICTPD_EFFECTIVE_CHANGE_WEIGHT_MIN
        ),
    }

    # Soft route loss (diagnostic reconstruction of the training objective).
    sl = smooth_l1_np(g, e_t)
    wsum_safe = max(w_sum, EPS)
    out["soft_route_loss"] = {
        "weighted_smooth_l1": float((w * sl).sum() / wsum_safe) if w_sum > 0 else None,
        "unweighted_smooth_l1": float(sl.mean()),
        "weighted_mean_abs_error": float((w * np.abs(g - e_t)).sum() / wsum_safe)
        if w_sum > 0
        else None,
        "unweighted_mean_abs_error": float(np.mean(np.abs(g - e_t))),
        "note": "diagnostic reconstruction: per-cell SmoothL1(beta=1) of router g vs e_target, "
        "weighted by effective reliability w; uses no GT.",
    }

    # Label-free reference hard gate (diagnostic only; v3 trains soft weights).
    accepted = valid & (ex_c >= ICTPD_REF_EXCESS_THRESHOLD) & (w >= ICTPD_REF_WEIGHT_THRESHOLD)
    hary = accepted & hard
    prec = (
        float((accepted & changed).sum()) / float(hary.sum()) if hary.any() else None
    )
    rec = float((accepted & changed).sum()) / n_changed if n_changed else None
    out["reference_hard_gate"] = {
        "note": "diagnostic label-free reference gate: excess_clean >= "
        f"{ICTPD_REF_EXCESS_THRESHOLD} and w >= {ICTPD_REF_WEIGHT_THRESHOLD}; "
        "v3 training uses continuous soft weights, this hard gate is reported for comparability only",
        "accepted_n": int(accepted.sum()),
        "accept_rate": float(accepted.mean()),
        "accepted_changed_n": int((accepted & changed).sum()),
        "accepted_stable_n": int((accepted & stable).sum()),
        "accepted_mixed_n": int((accepted & mixed).sum()),
        "crosstab": {
            "accepted_gt_changed": int((accepted & changed).sum()),
            "accepted_gt_stable": int((accepted & stable).sum()),
            "accepted_gt_mixed": int((accepted & mixed).sum()),
            "rejected_gt_changed": int((~accepted & changed).sum()),
            "rejected_gt_stable": int((~accepted & stable).sum()),
            "rejected_gt_mixed": int((~accepted & mixed).sum()),
        },
        "hard_changed_precision": prec,
        "hard_changed_recall": rec,
        "raw_label_free_stats": {
            "accepted_mean_excess": float(ex_c[accepted].mean()) if accepted.any() else None,
            "accepted_median_excess": float(np.median(ex_c[accepted])) if accepted.any() else None,
            "accepted_mean_w": float(w[accepted].mean()) if accepted.any() else None,
            "accepted_mean_router_g": float(g[accepted].mean()) if accepted.any() else None,
            "accepted_mean_e_target": float(e_t[accepted].mean()) if accepted.any() else None,
            "rejected_mean_excess": float(ex_c[~accepted].mean()) if (~accepted).any() else None,
            "rejected_mean_router_g": float(g[~accepted].mean()) if (~accepted).any() else None,
        },
    }

    # Prototype entropy / usage.
    proto_entropy = scalar.get("proto_entropy") if scalar else None
    out["prototype"] = {
        "entropy": proto_entropy,
        "usage": None,
        "usage_note": "diagnose_batch exposes prototype entropy only; per-prototype usage "
        "counts are recorded during training in innovation_stats.jsonl, not in the val diagnostic",
    }

    # Intervention response (augmented view vs clean view).
    if mode == "v3_no_pred":
        interv_note = "v3_no_pred: no predicted evidence features (excess/se are constant zero)"
    elif mode == "v3_no_interv":
        interv_note = "v3_no_interv: augmented view equals clean view by construction"
    else:
        interv_note = "augmented photometric view vs clean view projected evidence"
    out["intervention_response"] = {
        "mean_abs_excess_diff": float(np.mean(np.abs(ex_a - ex_c))),
        "mean_abs_se_diff": float(np.mean(np.abs(se_a - se_c))),
        "mean_excess_aug_minus_clean": float(np.mean(ex_a - ex_c)),
        "pearson_corr_excess_clean_aug": pearson_corr(ex_c, ex_a),
        "mean_abs_router_diff": None,
        "note": interv_note,
    }
    out["label_free_evidence"] = {
        "mean_excess_clean": float(ex_c.mean()),
        "median_excess_clean": float(np.median(ex_c)),
        "mean_abs_excess_clean": float(np.abs(ex_c).mean()),
        "mean_router_g": float(g.mean()),
        "mean_abs_router_g": float(np.abs(g).mean()),
        "mean_e_target": float(e_t.mean()),
        "mean_w": float(w.mean()),
        "note": "statistics computed over all valid cells without using GT labels",
    }
    return out


def _pooled_ictpd_fields(arrays_by_stage):
    """Pooled (both scales) AUROC/AP and coverage gate inputs."""
    ex_list = []
    changed_list = []
    stable_list = []
    w_list = []
    valid_list = []
    for stage in STAGES:
        arr = arrays_by_stage.get(stage)
        if not arr or "excess_clean" not in arr:
            continue
        v = _bool(arr["valid"])
        ch = _bool(arr["gt_changed"])[v]
        st = _bool(arr["gt_stable"])[v]
        hard = ch | st
        ex = _float(arr["excess_clean"])[v]
        w = _float(arr["w"])[v]
        ex_list.append(ex[hard])
        changed_list.append((ch & ~st)[hard])
        stable_list.append((st & ~ch)[hard])
        w_list.append(w)
        valid_list.append(np.ones(int(v.sum()), dtype=bool))
    if not ex_list:
        return {
            "pooled": None,
            "raw_excess_auroc": None,
            "raw_excess_ap": None,
            "effective_weight_coverage": None,
            "effective_change_weight_fraction": None,
        }
    ex_all = np.concatenate(ex_list)
    ch_all = np.concatenate(changed_list)
    st_all = np.concatenate(stable_list)
    w_all = np.concatenate(w_list)
    valid_all = np.concatenate(valid_list)
    # Need joint changed/stable arrays pooled per cell: rebuild from per-stage valid cells.
    ex_cells = []
    ch_cells = []
    st_cells = []
    w_cells = []
    for stage in STAGES:
        arr = arrays_by_stage.get(stage)
        if not arr or "excess_clean" not in arr:
            continue
        v = _bool(arr["valid"])
        ex_cells.append(_float(arr["excess_clean"])[v])
        ch_cells.append(_bool(arr["gt_changed"])[v])
        st_cells.append(_bool(arr["gt_stable"])[v])
        w_cells.append(_float(arr["w"])[v])
    ex_cells = np.concatenate(ex_cells)
    ch_cells = np.concatenate(ch_cells)
    st_cells = np.concatenate(st_cells)
    w_cells = np.concatenate(w_cells)
    hard_cells = (ch_cells | st_cells) & ~(ch_cells & st_cells)
    changed_cells = ch_cells & ~st_cells
    auroc, ap = auroc_ap(ex_cells[hard_cells], changed_cells[hard_cells])
    n_valid = int(ex_cells.size)
    n_changed = int(changed_cells.sum())
    w_sum = float(w_cells.sum())
    changed_w_sum = float(w_cells[changed_cells].sum())
    eff_cov = w_sum / n_valid if n_valid else None
    eff_change = changed_w_sum / n_changed if n_changed else None
    return {
        "raw_excess_auroc": auroc,
        "raw_excess_ap": ap,
        "effective_weight_coverage": eff_cov,
        "effective_change_weight_fraction": eff_change,
        "changed_weight_sum": changed_w_sum,
        "weight_sum": w_sum,
        "valid_cells": n_valid,
        "gt_hard_changed_cells": n_changed,
        "gt_hard_stable_cells": int((st_cells & ~ch_cells).sum()),
        "gt_mixed_cells": int((~hard_cells).sum()),
    }


def _ictpd_gate(pooled):
    """Build the I3 mechanism gate record from pooled fields."""
    auroc = pooled.get("raw_excess_auroc") if pooled else None
    cov = pooled.get("effective_weight_coverage") if pooled else None
    chw = pooled.get("effective_change_weight_fraction") if pooled else None
    auroc_pass = bool(auroc is not None and auroc >= ICTPD_RAW_AUROC_MIN)
    cov_pass = bool(
        (cov is not None and cov >= ICTPD_EFFECTIVE_COVERAGE_MIN)
        or (chw is not None and chw >= ICTPD_EFFECTIVE_CHANGE_WEIGHT_MIN)
    )
    reasons = []
    if auroc is None:
        reasons.append("raw excess evidence AUROC unavailable (degenerate/constant scores)")
    elif not auroc_pass:
        reasons.append(
            f"raw excess evidence AUROC {auroc:.4f} < {ICTPD_RAW_AUROC_MIN:.2f}"
        )
    if not cov_pass:
        reasons.append(
            "effective coverage near zero "
            f"(coverage={cov}, change_weight_fraction={chw}, threshold={ICTPD_EFFECTIVE_COVERAGE_MIN})"
        )
    return {
        "raw_excess_auroc": auroc,
        "raw_excess_auroc_threshold": ICTPD_RAW_AUROC_MIN,
        "raw_excess_auroc_pass": auroc_pass,
        "effective_weight_coverage": cov,
        "effective_change_weight_fraction": chw,
        "effective_coverage_threshold": ICTPD_EFFECTIVE_COVERAGE_MIN,
        "effective_coverage_pass": cov_pass,
        "pass": bool(auroc_pass and cov_pass),
        "reasons": reasons,
    }


def summarize_ictpd(series, scalar_aggs, mode, grids=None, num_images=None):
    """Summarize accumulated ICTPD v3 series for one diagnostic pass."""
    result = {
        "available": False,
        "applicable": mode != "off",
        "mode": mode,
        "errors": [],
        "reasons": [],
        "scales": {},
        "summary": {},
        "mechanism_gate": None,
    }
    if mode == "off":
        result["reasons"].append("ictpd mode is off")
        return result
    if mode not in ICTPD_V3_MODES:
        result["errors"].append(
            f"ictpd mode {mode!r} is not a Run3 v3 mode; use tools/diagnose_v2.py for Run2 modes"
        )
        return result
    present = [st for st in STAGES if f"{st}_excess_clean" in series]
    if not present:
        result["errors"].append("diagnose_batch returned no ICTPD v3 series")
        return result
    arrays_by_stage = {}
    for stage in STAGES:
        if stage not in present:
            continue
        stage_arrays = {}
        prefix = f"{stage}_"
        for key, val in series.items():
            if key.startswith(prefix):
                stage_arrays[key[len(prefix):]] = val
        arrays_by_stage[stage] = stage_arrays
        scalar_view = {
            "proto_entropy": (scalar_aggs or {}).get(f"{stage}_proto_entropy"),
        }
        grid = (grids or {}).get(stage)
        result["scales"][stage] = _ictpd_scale_summary(
            stage_arrays, mode, grid=grid, num_images=num_images, scalar=scalar_view
        )
        result["scales"][stage]["module_scalars"] = {
            k: (scalar_aggs or {}).get(k)
            for k in (
                f"{stage}_proto_entropy",
                f"{stage}_valid_n",
                f"{stage}_g_mean",
                f"{stage}_g_abs_mean",
                f"{stage}_route_sat",
                f"{stage}_w_mean",
                f"{stage}_interv_shift",
            )
        }
    pooled = _pooled_ictpd_fields(arrays_by_stage)
    gate = _ictpd_gate(pooled)
    summary = dict(pooled)
    summary["router_saturation_abs_ge_095"] = (
        float(
            np.mean(
                np.concatenate(
                    [
                        np.abs(_float(arrays_by_stage[st]["router_g"])[_bool(arrays_by_stage[st]["valid"])])
                        for st in arrays_by_stage
                    ]
                )
                >= ICTPD_SATURATION_THRESHOLD
            )
        )
        if arrays_by_stage
        else None
    )
    summary["mechanism_gate"] = gate
    summary["teacher_exited_note"] = (
        "checkpoint epoch >= 60: teacher/ICT precision module has exited training; "
        "student features may have drifted"
    )
    result["summary"] = summary
    result["mechanism_gate"] = gate
    result["available"] = True
    return result


# ---------------------------------------------------------------------------
# ECSR v3 summaries
# ---------------------------------------------------------------------------


def _ecsr_precision_coverage(scores_add, scores_rem, P, Y, add, rem, V, thresholds, structural_thresholds=None):
    """Threshold sweep of a raw action gate: precision/coverage points.

    Gate semantics follow ``raw_action_gate`` with ``s > t`` replacing ``s > 0``:
    Add requires ``~P & s_add > t & s_add > s_remove``; Remove requires
    ``P & s_remove > t & s_remove > s_add``.  GT is used only to evaluate the
    accepted pixels (never to form the gate).  Precision = GT-correct accepted /
    all accepted; coverage = GT-correct accepted structural candidates /
    all structural candidates (``add | rem``).
    """
    points = []
    structural_n = int(((add | rem) & V).sum())
    for t in thresholds:
        gate_add = (~P) & V & (scores_add > t) & (scores_add > scores_rem)
        gate_rem = P & V & (scores_rem > t) & (scores_rem > scores_add)
        accepted = gate_add | gate_rem
        correct = (gate_add & Y) | (gate_rem & ~Y)
        acc_n = int(accepted.sum())
        fixed_n = int(correct.sum())
        damage_n = int((accepted & ~correct).sum())
        struct_fixed = int((correct & (add | rem)).sum())
        precision = fixed_n / acc_n if acc_n else None
        coverage = struct_fixed / structural_n if structural_n else None
        points.append(
            {
                "threshold": float(t),
                "accepted_n": acc_n,
                "acceptance_rate": float(accepted.sum() / max(int(V.sum()), 1)),
                "fixed_n": fixed_n,
                "damage_n": damage_n,
                "precision": precision,
                "structural_fixed_n": struct_fixed,
                "structural_coverage": coverage,
                "net_gain": int(fixed_n - damage_n),
                "add_accepted_n": int(gate_add.sum()),
                "remove_accepted_n": int(gate_rem.sum()),
            }
        )
    return points


def _ecsr_legacy_q_curve(q_add, q_rem, P, Y, add, rem, V, thresholds):
    """Reference q-threshold precision/coverage curve (old q>=0.9 gate family)."""
    structural_n = int(((add | rem) & V).sum())
    points = []
    for t in thresholds:
        gate_add = (~P) & V & (q_add >= t) & (q_add >= q_rem)
        gate_rem = P & V & (q_rem >= t) & (q_rem > q_add)
        accepted = gate_add | gate_rem
        correct = (gate_add & Y) | (gate_rem & ~Y)
        acc_n = int(accepted.sum())
        fixed_n = int(correct.sum())
        struct_fixed = int((correct & (add | rem)).sum())
        points.append(
            {
                "threshold": float(t),
                "accepted_n": acc_n,
                "fixed_n": fixed_n,
                "damage_n": int((accepted & ~correct).sum()),
                "precision": (fixed_n / acc_n) if acc_n else None,
                "structural_coverage": (struct_fixed / structural_n) if structural_n else None,
                "net_gain": int(fixed_n - int((accepted & ~correct).sum())),
            }
        )
    return points


def summarize_ecsr(series, scalar_aggs, mode, num_images=None):
    """Summarize accumulated ECSR v3 series for one diagnostic pass."""
    result = {
        "available": False,
        "applicable": mode != "off",
        "mode": mode,
        "errors": [],
        "reasons": [],
        "summary": {},
        "gt_verified_selection": None,
        "mechanism_gate": None,
        "teacher_cost_terms": {},
        "correction_stats": {},
        "curves": {},
        "per_class_denominators": {},
    }
    if mode == "off":
        result["reasons"].append("ecsr mode is off")
        return result
    if mode not in ECSR_V3_MODES:
        result["errors"].append(
            f"ecsr mode {mode!r} is not a Run3 v3 mode; use tools/diagnose_v2.py for Run2 modes"
        )
        return result
    if "gate_raw_add" not in series:
        result["errors"].append("diagnose_batch returned no ECSR v3 series")
        return result

    V = _bool(series["V"])
    n_valid = int(V.sum())
    if n_valid == 0:
        result["errors"].append("no valid pixels in ECSR diagnostic series")
        return result
    P = _bool(series["P"])
    Y = _bool(series["Y"])
    add = _bool(series["add"])
    rem = _bool(series["rem"])
    correct = _bool(series["correct"])
    margin = _float(series["margin"])
    p = _float(series["p"])
    s_add = _float(series["s_add"])
    s_remove = _float(series["s_remove"])
    w_add = _float(series["w_add"])
    w_remove = _float(series["w_remove"])
    teacher_w_add = _float(series["teacher_w_add"])
    teacher_w_remove = _float(series["teacher_w_remove"])
    gate_raw_add = _bool(series["gate_raw_add"]) & V
    gate_raw_remove = _bool(series["gate_raw_remove"]) & V
    raw_acc_add = _bool(series.get("raw_acc_add", gate_raw_add)) & V
    raw_acc_remove = _bool(series.get("raw_acc_remove", gate_raw_remove)) & V
    sel_add = _bool(series["sel_add"])
    sel_remove = _bool(series["sel_remove"])
    teacher_sel_add = _bool(series["teacher_sel_add"])
    teacher_sel_remove = _bool(series["teacher_sel_remove"])
    cf_edited = _bool(series["cf_edited"])
    p_cf = _float(series["p_cf"])
    P_cf = _bool(series["P_cf"])
    q_keep = _float(series["q_keep"])
    q_add = _float(series["q_add"])
    q_rem = _float(series["q_rem"])
    q_ready_fraction = float((q_keep[V] >= 0.9).mean()) if n_valid > 0 else None

    structural = (add | rem) & V
    n_add = int((add & V).sum())
    n_rem = int((rem & V).sum())
    n_struct = n_add + n_rem
    correct_fg = int((correct & P & V).sum())
    correct_bg = int((correct & ~P & V).sum())

    # Raw accepted (label-free gate evaluated against GT).
    raw_fixed = (raw_acc_add & Y) | (raw_acc_remove & ~Y)
    raw_damage = (raw_acc_add | raw_acc_remove) & ~raw_fixed
    raw_acc_all = raw_acc_add | raw_acc_remove
    raw_acc_n = int(raw_acc_all.sum())
    raw_fixed_n = int(raw_fixed.sum())
    raw_damage_n = int(raw_damage.sum())
    raw_add_acc_n = int(raw_acc_add.sum())
    raw_rem_acc_n = int(raw_acc_remove.sum())
    raw_add_fixed = int((raw_acc_add & Y).sum())
    raw_add_damage = int((raw_acc_add & ~Y).sum())
    raw_rem_fixed = int((raw_acc_remove & ~Y).sum())
    raw_rem_damage = int((raw_acc_remove & Y).sum())
    precision = raw_fixed_n / max(raw_acc_n, 1)
    precision_add = raw_add_fixed / max(raw_add_acc_n, 1)
    precision_remove = raw_rem_fixed / max(raw_rem_acc_n, 1)
    # Structural candidates that are GT-correctable: add ⊂ fn (Y), rem ⊂ fp (~P & ~Y).
    correctable_add = int((add & Y & V).sum())
    correctable_rem = int((rem & ~Y & V).sum())
    correctable_n = correctable_add + correctable_rem
    recall_struct = raw_fixed_n / max(correctable_n, 1)
    # GT-verified raw gate fix: raw accepted that are structural candidates.
    raw_struct_fixed = int((raw_fixed & structural).sum())
    raw_struct_cov = raw_struct_fixed / max(n_struct, 1)
    fg_damage_n = raw_rem_damage
    bg_damage_n = raw_add_damage
    fg_damage_rate = fg_damage_n / max(correct_fg, 1)
    bg_damage_rate = bg_damage_n / max(correct_bg, 1)
    net_gain = raw_fixed_n - raw_damage_n
    raw_precision_cost = raw_damage_n / max(raw_acc_n, 1)
    raw_cov_accepted = raw_acc_n / max(n_valid, 1)

    # Effective (w>0) selected structural candidates.
    eff_sel_add = sel_add & add & (w_add > 0)
    eff_sel_remove = sel_remove & rem & (w_remove > 0)
    sel_add_n = int(sel_add.sum())
    sel_remove_n = int(sel_remove.sum())
    eff_sel_add_n = int(eff_sel_add.sum())
    eff_sel_remove_n = int(eff_sel_remove.sum())
    struct_fixed_n = eff_sel_add_n + eff_sel_remove_n
    struct_coverage = struct_fixed_n / max(n_struct, 1)
    w_pos_candidates = int((((add & V) & (w_add > 0)) | ((rem & V) & (w_remove > 0))).sum())
    sel_total = sel_add_n + sel_remove_n
    sel_union = sel_add | sel_remove
    sel_gt_correct = (sel_add & Y) | (sel_remove & ~Y)
    sel_precision = float(sel_gt_correct.sum()) / max(int(sel_union.sum()), 1)
    gt_verified_selection = {
        "note": "GT-verified effective selected structural actions (post GT intersection); "
        "precision is against the GT mask",
        "selected_n": int(sel_union.sum()),
        "selected_add_n": int(sel_add.sum()),
        "selected_remove_n": int(sel_remove.sum()),
        "selected_gt_correct_n": int(sel_gt_correct.sum()),
        "precision": sel_precision,
        "add_gt_correct_n": int((sel_add & Y).sum()),
        "remove_gt_correct_n": int((sel_remove & ~Y).sum()),
        "structural_precision": sel_precision,
    }

    # Weights / reliability distributions.
    w_distribution = {
        "s_add": describe(s_add[add & V]),
        "s_remove": describe(s_remove[rem & V]),
        "w_add_candidates": describe(w_add[add & V]),
        "w_remove_candidates": describe(w_remove[rem & V]),
        "w_add_selected": describe(w_add[sel_add]),
        "w_remove_selected": describe(w_remove[sel_remove]),
        "teacher_w_add": describe(teacher_w_add[teacher_sel_add]),
        "teacher_w_remove": describe(teacher_w_remove[teacher_sel_remove]),
        "s_add_selected": describe(s_add[sel_add]),
        "s_remove_selected": describe(s_remove[sel_remove]),
        "w_add_sum": float(w_add.sum()),
        "w_remove_sum": float(w_remove.sum()),
        "w_add_mean_over_candidates": float(w_add[add & V].mean()) if n_add else None,
        "w_remove_mean_over_candidates": float(w_remove[rem & V].mean()) if n_rem else None,
        "w_add_mean_over_selected": float(w_add[sel_add].mean()) if sel_add.any() else None,
        "w_remove_mean_over_selected": float(w_remove[sel_remove].mean()) if sel_remove.any() else None,
        "w_add_quantiles": _quantiles(w_add[add & V]),
        "w_remove_quantiles": _quantiles(w_remove[rem & V]),
    }

    # Effective coverage on selected candidates and denominators.
    cov_effective = float(w_add.sum() + w_remove.sum()) / max(n_struct, 1)
    per_class_denominators = {
        "n_valid_pixels": n_valid,
        "n_images": num_images,
        "n_add_candidates": n_add,
        "n_remove_candidates": n_rem,
        "n_structural_candidates": n_struct,
        "n_add_correctable": correctable_add,
        "n_remove_correctable": correctable_rem,
        "n_correctable_structural": correctable_n,
        "n_correct_fg": correct_fg,
        "n_correct_bg": correct_bg,
        "selection": {
            "sel_add_n": sel_add_n,
            "sel_remove_n": sel_remove_n,
            "eff_sel_add_n": eff_sel_add_n,
            "eff_sel_remove_n": eff_sel_remove_n,
            "selected_total_n": sel_total,
            "w_positive_candidates_n": w_pos_candidates,
            "sel_add_denominator": n_add,
            "sel_remove_denominator": n_rem,
            "student_denom_add": max(float(w_add.sum()) * 0.1, 0.1 * n_add, 1.0) * 10.0,
            "student_denom_remove": max(float(w_remove.sum()) * 0.1, 0.1 * n_rem, 1.0) * 10.0,
            "effective_weight_denom_add": max(float(w_add.sum()), 0.1 * n_add, 1.0),
            "effective_weight_denom_remove": max(float(w_remove.sum()), 0.1 * n_rem, 1.0),
            "effective_sel_cov_add": eff_sel_add_n / max(n_add, 1),
            "effective_sel_cov_remove": eff_sel_remove_n / max(n_rem, 1),
            "coverage_effective_w": cov_effective,
            "cov_add": float(w_add.sum()) / max(n_add, 1),
            "cov_remove": float(w_remove.sum()) / max(n_rem, 1),
        },
    }

    # Teacher cost terms.
    teacher_cost_terms = {
        k: (scalar_aggs or {}).get(k)
        for k in (
            "e3_teacher",
            "e3_cf",
            "e3_keep_edit",
            "e3_student",
            "e3_l_add",
            "e3_l_remove",
            "e3_present_classes",
            "e3_keep_mean",
            "e3_add_mean",
            "e3_remove_mean",
            "e3_margin_add_pos",
            "e3_margin_rem_neg",
            "e3_teacher_add_n",
            "e3_teacher_remove_n",
            "e3_old_gate_add_n",
            "e3_old_gate_remove_n",
        )
    }
    teacher_cost_terms["teacher_loss_available"] = mode not in ("v3_weight",)
    teacher_cost_terms["note"] = (
        "v3_weight has no teacher; teacher/cf/keep-edit terms are zero by construction"
        if mode == "v3_weight"
        else "teacher cost terms from ECSR v3 repair teacher (real + coherent CF branches)"
    )

    # Coherent CF edit stats.
    edited_n = int(cf_edited.sum())
    p_correct_before = int(((P == Y) & V).sum())
    p_cf_correct_after = int(((P_cf == Y) & V).sum())
    changed_pred = P_cf != P
    correction_stats = {
        "cf_edit_n": edited_n,
        "cf_edit_rate_of_candidates": edited_n / max(n_struct, 1),
        "mean_abs_p_cf_minus_p": float(np.mean(np.abs(p_cf - p))) if n_valid else None,
        "mean_abs_p_cf_minus_p_on_edited": float(np.mean(np.abs(p_cf[cf_edited] - p[cf_edited])))
        if edited_n
        else None,
        "prediction_changed_by_cf_n": int(changed_pred.sum()),
        "p_correct_pixels": p_correct_before,
        "p_cf_correct_pixels": p_cf_correct_after,
        "p_cf_correct_delta": p_cf_correct_after - p_correct_before,
        "p_cf_correct_on_edited": int(((P_cf == Y) & cf_edited).sum()),
        "p_correct_on_edited": int(((P == Y) & cf_edited).sum()),
        "cf_edited_gt_changed_n": int((cf_edited & Y).sum()),
        "cf_edited_gt_stable_n": int((cf_edited & ~Y).sum()),
        "note": "coherent counterfactual teacher branch; absent in v3_weight/v3_nocf",
    }

    # Precision/coverage curves (diagnostic only).
    raw_curve = _ecsr_precision_coverage(
        s_add, s_remove, P, Y, add, rem, V, ECSR_CURVE_THRESHOLDS
    )
    legacy_curve = _ecsr_legacy_q_curve(
        q_add, q_rem, P, Y, add, rem, V, ECSR_CURVE_THRESHOLDS
    )
    curves = {
        "thresholds": list(ECSR_CURVE_THRESHOLDS),
        "raw_score_gate_precision_coverage": raw_curve,
        "legacy_q_gate_precision_coverage": legacy_curve,
        "note": "diagnostic curves only; thresholds are never tuned on val",
    }

    # Raw gate stats before GT intersection (label-free).
    raw_gate_stats = {
        "raw_gate_add_n": int(gate_raw_add.sum()),
        "raw_gate_remove_n": int(gate_raw_remove.sum()),
        "raw_gate_rate": float((gate_raw_add | gate_raw_remove).sum() / max(n_valid, 1)),
        "q_ready_fraction_q_keep_ge_0.9": q_ready_fraction,
        "raw_gate_add_rate_of_bg": float(
            gate_raw_add.sum() / max(int(((~P) & V).sum()), 1)
        ),
        "raw_gate_remove_rate_of_fg": float(
            gate_raw_remove.sum() / max(int((P & V).sum()), 1)
        ),
        "label_free_note": "raw gate depends only on teacher q and P; GT applied afterwards",
    }

    summary = {
        "raw_accepted": {
            "raw_accepted_n": raw_acc_n,
            "raw_acc_add_n": raw_add_acc_n,
            "raw_acc_remove_n": raw_rem_acc_n,
            "raw_fixed_n": raw_fixed_n,
            "raw_damage_n": raw_damage_n,
            "raw_add_fixed_n": raw_add_fixed,
            "raw_add_damage_n": raw_add_damage,
            "raw_remove_fixed_n": raw_rem_fixed,
            "raw_remove_damage_n": raw_rem_damage,
            "precision": precision,
            "precision_add": precision_add,
            "precision_remove": precision_remove,
            "recall_structural": recall_struct,
            "structural_fixed_n": raw_struct_fixed,
            "structural_coverage": raw_struct_cov,
            "acceptance_rate": raw_cov_accepted,
            "damage_cost_fraction": raw_precision_cost,
            "net_gain": net_gain,
            "net_gain_frac_of_accepted": net_gain / max(raw_acc_n, 1),
            "damage_fg_rate": fg_damage_rate,
            "damage_bg_rate": bg_damage_rate,
            "damage_fg_n": fg_damage_n,
            "damage_bg_n": bg_damage_n,
            "note": "raw gate evaluated on all valid pixels before GT intersection; "
            "precision/net_gain compare raw accepted actions against GT",
        },
        "structural": {
            "n_add": n_add,
            "n_remove": n_rem,
            "n_structural": n_struct,
            "sel_add_n": sel_add_n,
            "sel_remove_n": sel_remove_n,
            "eff_sel_add_n": eff_sel_add_n,
            "eff_sel_remove_n": eff_sel_remove_n,
            "struct_fixed_n": struct_fixed_n,
            "struct_coverage": struct_coverage,
            "gt_verified_selection_precision": sel_precision,
            "teacher_sel_add_n": int(teacher_sel_add.sum()),
            "teacher_sel_remove_n": int(teacher_sel_remove.sum()),
            "w_positive_candidates_n": w_pos_candidates,
            "tag": mode,
        },
        "damage": {
            "fg_damage_rate": fg_damage_rate,
            "bg_damage_rate": bg_damage_rate,
            "fg_damage_n": fg_damage_n,
            "bg_damage_n": bg_damage_n,
            "correct_fg_n": correct_fg,
            "correct_bg_n": correct_bg,
        },
        "weight_reliability": w_distribution,
        "raw_gate": raw_gate_stats,
        "coverage": {
            "structural_coverage": struct_coverage,
            "coverage_effective_w": cov_effective,
            "cov_add": float(w_add.sum()) / max(n_add, 1),
            "cov_remove": float(w_remove.sum()) / max(n_rem, 1),
            "eff_sel_cov_add": eff_sel_add_n / max(n_add, 1),
            "eff_sel_cov_remove": eff_sel_remove_n / max(n_rem, 1),
            "estimated_effective_coverage_selected": cov_effective,
            "note": "structural_coverage uses GT-verified effective (w>0) selected structural "
            "candidates; effective coverage is mean reliability weight over structural candidates",
        },
        "images": num_images,
    }

    gate = _ecsr_gate(summary)
    result["summary"] = summary
    result["gt_verified_selection"] = gt_verified_selection
    result["mechanism_gate"] = gate
    result["per_class_denominators"] = per_class_denominators
    result["teacher_cost_terms"] = teacher_cost_terms
    result["correction_stats"] = correction_stats
    result["curves"] = curves
    result["available"] = True
    return result


def _ecsr_gate(summary):
    raw = summary.get("raw_accepted") or {}
    damage = summary.get("damage") or {}
    precision = raw.get("precision")
    net_gain = raw.get("net_gain")
    fg = damage.get("fg_damage_rate")
    bg = damage.get("bg_damage_rate")
    cov = raw.get("structural_coverage")
    checks = {
        "raw_precision": precision is not None and precision >= ECSR_PRECISION_MIN,
        "net_gain": net_gain is not None and net_gain > ECSR_NET_GAIN_MIN,
        "fg_damage": fg is not None and fg <= ECSR_DAMAGE_RATE_MAX,
        "bg_damage": bg is not None and bg <= ECSR_DAMAGE_RATE_MAX,
        "structural_coverage": cov is not None and cov >= ECSR_STRUCT_COVERAGE_MIN,
    }
    reasons = []
    if not checks["raw_precision"]:
        reasons.append(f"raw accepted precision {precision} < {ECSR_PRECISION_MIN:.2f}")
    if not checks["net_gain"]:
        reasons.append(f"net_gain {net_gain} is not > 0")
    if not checks["fg_damage"]:
        reasons.append(f"FG damage rate {fg} > {ECSR_DAMAGE_RATE_MAX}")
    if not checks["bg_damage"]:
        reasons.append(f"BG damage rate {bg} > {ECSR_DAMAGE_RATE_MAX}")
    if not checks["structural_coverage"]:
        reasons.append(f"structural coverage {cov} < {ECSR_STRUCT_COVERAGE_MIN}")
    return {
        "checks": checks,
        "thresholds": {
            "raw_precision_min": ECSR_PRECISION_MIN,
            "net_gain_min_exclusive": ECSR_NET_GAIN_MIN,
            "damage_rate_max": ECSR_DAMAGE_RATE_MAX,
            "structural_coverage_min": ECSR_STRUCT_COVERAGE_MIN,
        },
        "values": {
            "raw_precision": precision,
            "net_gain": net_gain,
            "fg_damage_rate": fg,
            "bg_damage_rate": bg,
            "structural_coverage": cov,
        },
        "pass": bool(all(checks.values())),
        "reasons": reasons,
    }


def _quantiles(arr):
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"count": 0, "q10": None, "q25": None, "q50": None, "q75": None, "q90": None, "q99": None}
    return {
        "count": int(a.size),
        "q10": float(np.percentile(a, 10)),
        "q25": float(np.percentile(a, 25)),
        "q50": float(np.percentile(a, 50)),
        "q75": float(np.percentile(a, 75)),
        "q90": float(np.percentile(a, 90)),
        "q99": float(np.percentile(a, 99)),
    }


# ---------------------------------------------------------------------------
# Dataset selection / pass driver
# ---------------------------------------------------------------------------


def build_eval_dataset(data_root, dataset, limit=0, split="val"):
    """Diagnostic dataset for the requested split (val formal, train exploratory), no augmentation."""
    return ChangeDetectionDataset(
        str(data_root), dataset, split=str(split), crop_size=EXPECTED_CROP_SIZE, train=False, limit=limit
    )


def select_samples(dataset, subset_size, seed):
    """Return ``(indices, sample_ids, fingerprint, is_full)`` for the val diagnostics.

    For each call the val records are inspected in a deterministic name-sorted
    order; subset selection is hash-based (independent of order and arm).
    """
    records = getattr(dataset, "records", None)
    if records is None:
        raise ToolError("dataset object does not expose records; cannot select deterministic subset")
    names = [str(r[3]) for r in records]
    if len(set(names)) != len(names):
        raise ToolError("duplicate val sample names detected")
    if subset_size is None or subset_size >= len(names):
        ordered = sorted(range(len(names)), key=lambda i: names[i])
        ids = [names[i] for i in ordered]
        fp = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        return ordered, ids, fp, True
    chosen_ids, fp = select_subset_names(names, subset_size, seed)
    name_to_index = {n: i for i, n in enumerate(names)}
    indices = sorted(name_to_index[n] for n in chosen_ids)
    return indices, chosen_ids, fp, False


def run_pass(
    model,
    dataset,
    indices,
    subset_ids,
    device,
    batch_size,
    workers,
    diag_seed,
    epoch,
    cfg_modes,
    config,
):
    """Run one diagnostic pass over the selected val samples."""
    from torch.utils.data import DataLoader, Subset

    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=False,
        drop_last=False,
    )
    modes = cfg_modes
    ictpd_mode = modes.get("ictpd_mode", "off")
    ecsr_mode = modes.get("ecsr_mode", "off")
    router_mode = modes.get("router_mode", "off")
    ictpd_chunks = []
    ecsr_chunks = []
    ictpd_scalars = []
    ecsr_scalars = []
    ictpd_errors = []
    ecsr_errors = []
    ictpd_applicable = ictpd_mode != "off"
    ecsr_applicable = ecsr_mode != "off"
    ictpd_v3 = ictpd_mode in ICTPD_V3_MODES
    ecsr_v3 = ecsr_mode in ECSR_V3_MODES
    grids = {}
    num_images = 0
    total_pixels = 0
    cm = ConfusionMatrix(num_classes=2, device="cpu")
    was_training = model.training
    model.eval()

    has_ictpd_mod = getattr(model, "ictpd", None) is not None
    has_ecsr_mod = getattr(model, "ecsr", None) is not None
    if ictpd_applicable and not ictpd_v3:
        ictpd_errors.append(
            f"ictpd mode {ictpd_mode!r} is not a Run3 v3 mode; diagnose_v3 does not approximate other mechanisms"
        )
        ictpd_applicable = False
    if ecsr_applicable and not ecsr_v3:
        ecsr_errors.append(
            f"ecsr mode {ecsr_mode!r} is not a Run3 v3 mode; diagnose_v3 does not approximate other mechanisms"
        )
        ecsr_applicable = False
    if ictpd_applicable and not has_ictpd_mod:
        ictpd_errors.append("model has no ictpd module but ictpd_mode is enabled")
        ictpd_applicable = False
    if ecsr_applicable and not has_ecsr_mod:
        ecsr_errors.append("model has no ecsr module but ecsr_mode is enabled")
        ecsr_applicable = False
    if ictpd_applicable and not hasattr(model.ictpd, "diagnose_batch"):
        ictpd_errors.append(
            "model.ictpd has no diagnose_batch(); Run3 requires models/innovations/ictpd_v3.ICTPDV3"
        )
        ictpd_applicable = False
    if ecsr_applicable and not hasattr(model.ecsr, "diagnose_batch"):
        ecsr_errors.append(
            "model.ecsr has no diagnose_batch(); Run3 requires models/innovations/ecsr_v3.ECSRV3"
        )
        ecsr_applicable = False
    if ictpd_applicable and router_mode != "v3":
        ictpd_errors.append("ictpd v3 requires router_mode 'v3'")
        ictpd_applicable = False

    started = time.time()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            t1, t2, mask, _names = batch
            t1 = t1.to(device, non_blocking=False).float()
            t2 = t2.to(device, non_blocking=False).float()
            mask = mask.to(device, non_blocking=False)
            b, _, h, w = t1.shape
            num_images += b
            parts = _forward_parts(model, t1, t2)
            main = parts["main"]
            pred = main.argmax(dim=1).cpu()
            cm.update(pred, mask.cpu())
            grids = {
                "stage2": [int(parts["p1"][1].shape[-2]), int(parts["p1"][1].shape[-1])],
                "stage3": [int(parts["p1"][2].shape[-2]), int(parts["p1"][2].shape[-1])],
            }

            if ictpd_applicable:
                try:
                    view_gen = stream_generator(
                        device, diag_seed, epoch, batch_idx, 0, "diag_ictpd_view"
                    )
                    gate_gen = stream_generator(
                        device, diag_seed, epoch, batch_idx, 0, "diag_ictpd_gate"
                    )
                    ev1 = ev2 = g1 = g2 = None
                    if ictpd_mode != "v3_no_pred":
                        with freeze_bn_stats(model.encoder, model.proj):
                            ev1, ev2 = model.project_until3(t1, t2)
                            if ictpd_mode == "v3_no_interv":
                                g1, g2 = ev1, ev2
                            else:
                                g1, g2 = model.project_until3(
                                    photometric(t1, view_gen), photometric(t2, view_gen)
                                )
                    out = model.ictpd.diagnose_batch(
                        t1,
                        t2,
                        parts["p1"],
                        parts["p2"],
                        ev1,
                        ev2,
                        g1,
                        g2,
                        parts["router_g"],
                        mask,
                        main,
                        mode=ictpd_mode,
                        generator=gate_gen,
                    )
                    if not isinstance(out, dict) or "series" not in out:
                        raise RuntimeError("ictpd.diagnose_batch did not return {'scalars','series'}")
                    # The v3 module emits both canonical ``stage/name`` keys and
                    # backward-compatible ``stage_name`` aliases (the underscore
                    # alias set may not cover every canonical series, e.g.
                    # y_soft). Normalize slash keys to underscore keys so the
                    # summarizer always sees the complete series set.
                    chunk = {}
                    for k, v in out["series"].items():
                        arr = v.cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                        kk = str(k)
                        if "/" in kk:
                            st_name, rest = kk.split("/", 1)
                            kk = f"{st_name}_{rest}"
                        chunk.setdefault(kk, arr)
                    ictpd_chunks.append(chunk)
                    ictpd_scalars.append(
                        {k: (float(v.item()) if isinstance(v, torch.Tensor) else v)
                         for k, v in (out.get("scalars") or {}).items()}
                    )
                except Exception as exc:  # noqa: BLE001
                    ictpd_errors.append(f"batch {batch_idx}: {exc}")
            if ecsr_applicable:
                try:
                    cf_gen = stream_generator(
                        device, diag_seed, epoch, batch_idx, 0, "diag_ecsr_cf"
                    )
                    match_gen = stream_generator(
                        device, diag_seed, epoch, batch_idx, 0, "diag_ecsr_gate"
                    )
                    out = model.ecsr.diagnose_batch(
                        parts["d1"].float(),
                        parts["d2"].float(),
                        main.float(),
                        mask,
                        generator=cf_gen,
                        mode=ecsr_mode,
                        match_generator=match_gen,
                    )
                    if not isinstance(out, dict) or "series" not in out:
                        raise RuntimeError("ecsr.diagnose_batch did not return {'scalars','series'}")
                    ecsr_chunks.append(
                        {k: v.cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                         for k, v in out["series"].items()}
                    )
                    ecsr_scalars.append(
                        {k: (float(v.item()) if isinstance(v, torch.Tensor) else v)
                         for k, v in (out.get("scalars") or {}).items()}
                    )
                except Exception as exc:  # noqa: BLE001
                    ecsr_errors.append(f"batch {batch_idx}: {exc}")
                if not ecsr_errors:
                    ecsr_last_batch = batch_idx
    elapsed = time.time() - started

    metrics = cm.compute()
    total_pixels = int(metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"])
    main_section = {
        "metrics": {
            k: float(metrics[k])
            for k in ("recall", "precision", "oa", "f1", "iou", "kappa")
        },
        "confusion": {
            "tp": int(metrics["tp"]),
            "fp": int(metrics["fp"]),
            "fn": int(metrics["fn"]),
            "tn": int(metrics["tn"]),
        },
        "num_images": num_images,
        "total_pixels": total_pixels,
        "pred_fg_ratio": (int(metrics["tp"]) + int(metrics["fp"])) / max(total_pixels, 1),
        "gt_fg_ratio": (int(metrics["tp"]) + int(metrics["fn"])) / max(total_pixels, 1),
    }

    ictpd_series = _concat_series(ictpd_chunks)
    ecsr_series = _concat_series(ecsr_chunks)
    ictpd_scalar_aggs = _aggregate_scalars(ictpd_scalars)
    ecsr_scalar_aggs = _aggregate_scalars(ecsr_scalars)
    ictpd_section = summarize_ictpd(
        ictpd_series, ictpd_scalar_aggs, ictpd_mode, grids=grids, num_images=num_images
    )
    if ictpd_errors:
        ictpd_section["errors"] = list(dict.fromkeys(ictpd_errors))
        ictpd_section["available"] = False
        ictpd_section["mechanism_gate"] = _ictpd_gate(None)
    ecsr_section = summarize_ecsr(ecsr_series, ecsr_scalar_aggs, ecsr_mode, num_images=num_images)
    if ecsr_errors:
        ecsr_section["errors"] = list(dict.fromkeys(ecsr_errors))
        ecsr_section["available"] = False
        ecsr_section["mechanism_gate"] = _ecsr_gate({})
    if ictpd_applicable and not ictpd_errors:
        ictpd_section["applicable"] = True
    if ecsr_applicable and not ecsr_errors:
        ecsr_section["applicable"] = True

    if epoch >= TEACHER_END_EPOCH:
        note = (
            f"checkpoint epoch {epoch} >= {TEACHER_END_EPOCH}: teacher/ICT precision module has exited "
            "training; student features may have drifted from the active window"
        )
    else:
        note = None

    result = {
        "main": main_section,
        "ictpd": ictpd_section,
        "ecsr": ecsr_section,
        "ictpd_scalars": ictpd_scalar_aggs,
        "ecsr_scalars": ecsr_scalar_aggs,
        "note": note,
        "elapsed_seconds": round(elapsed, 3),
        "grids": grids,
        "mode": {
            "router_mode": router_mode,
            "ictpd_mode": ictpd_mode,
            "ecsr_mode": ecsr_mode,
        },
    }
    # Restore training mode (history: caller restores full RNG state).
    model.train(was_training)
    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Run3 val-only mechanism diagnostics for TIER-CD (v1_tier, strict runs)."
    )
    p.add_argument("--checkpoint", default="", help="checkpoint .pth path (best/last/diagnostic_epoch_EEE)")
    p.add_argument("--periodic-dir", default="", help="checkpoint directory containing diagnostic_epoch_<EEE>.pth")
    p.add_argument("--dataset", required=True, help="dataset alias (SYSU-CD / LEVIR-CD / WHU-CD / CDD-CD)")
    p.add_argument("--run", default="", help="Run3 run name or run output directory")
    p.add_argument(
        "--split",
        default="val",
        choices=("val",),
        help="diagnostic split: val only (never train or test)",
    )
    p.add_argument("--epochs", default="10,30,59", help="diagnostic epochs for periodic checkpoints")
    p.add_argument("--full-epoch", type=int, default=FULL_EPOCH_DEFAULT, help="epoch with full-val diagnostic (default 59)")
    p.add_argument("--subset", type=int, default=SUBSET_SIZE_DEFAULT, help="fixed registered val subset size (default 256)")
    p.add_argument("--subset-seed", type=int, default=SUBSET_SEED_DEFAULT, help="subset selection seed (default 42)")
    p.add_argument("--output", required=True, help="output JSON path")
    p.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    p.add_argument("--seed", type=int, default=SUBSET_SEED_DEFAULT, help="diagnostic RNG seed (default 42)")
    p.add_argument("--data-root", default="/share_datasets/CD", help="dataset root")
    p.add_argument("--output-root", default="/home/yqwang/outputs/TIER-CD", help="run output root for config discovery")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="debug only; never allowed for formal output")
    p.add_argument("--config", default="", help="explicit config.json path")
    p.add_argument("--epoch-tag", default="", help="optional label; if numeric must match checkpoint epoch")
    p.add_argument("--full", action="store_true", help="force full-val diagnostic (default only at --full-epoch)")
    p.add_argument("--allow-test-split", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _parse_int_list(text):
    try:
        vals = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    except ValueError as exc:
        raise ToolError(f"--epochs must be comma-separated integers, got {text!r}") from exc
    if not vals:
        raise ToolError("--epochs must not be empty")
    return vals


def _resolve_periodic(args, ckpt_arg):
    """Return (checkpoint_paths: list[(label, path, source)], errors)."""
    entries = []
    errors = []
    periodic_dir = None
    if args.periodic_dir:
        periodic_dir = Path(args.periodic_dir)
    ckpt_path = Path(ckpt_arg) if ckpt_arg else None
    if ckpt_path is not None and ckpt_path.is_dir():
        periodic_dir = ckpt_path
        ckpt_path = None
    if ckpt_path is not None:
        entries.append(("primary", ckpt_path, "checkpoint"))
    if periodic_dir is not None:
        epochs = _parse_int_list(args.epochs)
        for ep in sorted(set(epochs)):
            cand = periodic_dir / f"diagnostic_epoch_{ep:03d}.pth"
            if cand.is_file():
                if any(Path(e[1]).resolve() == cand.resolve() for e in entries):
                    continue
                entries.append((f"epoch{ep}", cand, "periodic"))
            else:
                errors.append(
                    {"epoch": ep, "error": f"missing diagnostic checkpoint for epoch {ep}: expected {cand}"}
                )
    if not entries:
        raise ToolError("no checkpoint available: pass --checkpoint FILE or --periodic-dir DIR")
    return entries, errors


def _load_config_for(args, ckpt_path, run_hint):
    cfg_path, searched = discover_config_path(args, ckpt_path, run_hint)
    if cfg_path is None:
        raise ToolError(
            "config.json not found; searched: " + "; ".join(searched)
        )
    try:
        cfg = load_json_file(cfg_path)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"failed to read config {cfg_path}: {exc}") from exc
    return cfg, cfg_path, searched


def _run_epoch_checkpoint(args, ckpt_path, cfg, cfg_path, cfg_sha, device, eval_meta):
    """Validate + evaluate one checkpoint and build its epoch result entry."""
    ckpt_sha = sha256_file(ckpt_path)
    ckpt = load_checkpoint_payload(ckpt_path)
    ckpt_args = ckpt["args"]
    ckpt_epoch = int(ckpt["epoch"])
    errors, warnings, info = validate_checkpoint_identity(
        cfg,
        ckpt_args,
        {
            "run": None,
            "dataset": args.dataset,
            "split": args.split,
            "epochs": EXPECTED_EPOCHS,
        },
    )
    if args.run:
        rp = Path(args.run)
        expected_run = rp.name if rp.is_dir() else args.run
        if expected_run and expected_run != cfg.get("run"):
            errors.append(
                f"requested run {expected_run!r} does not match config run {cfg.get('run')!r}"
            )
    cfg_canon = canonical_name(cfg.get("dataset", ""))
    cfg_dkey = CANONICAL_TO_KEY.get(cfg_canon)
    if cfg_dkey and info.get("run_dataset_key") and info["run_dataset_key"] != cfg_dkey:
        errors.append(
            f"run name dataset {info['run_dataset_key']!r} does not match config dataset {cfg_canon!r}"
        )
    if args.epoch_tag:
        tag = str(args.epoch_tag).strip()
        if tag.isdigit() and int(tag) != ckpt_epoch:
            errors.append(
                f"--epoch-tag {tag!r} does not match checkpoint epoch {ckpt_epoch}"
            )
    if errors:
        raise ToolError("checkpoint/config validation failed: " + "; ".join(errors))

    model = build_and_load_model(ckpt, device)
    modes = {
        "router_mode": cfg.get("router_mode", "off"),
        "ictpd_mode": cfg.get("ictpd_mode", "off"),
        "ecsr_mode": cfg.get("ecsr_mode", "off"),
    }
    # Verify model architecture matches selected modes.
    for attr, key in (("ictpd_mode", "ictpd_mode"), ("ecsr_mode", "ecsr_mode"), ("router_mode", "router_mode")):
        if getattr(model, attr, None) != modes[key]:
            raise ToolError(
                f"loaded model {attr}={getattr(model, attr, None)!r} does not match "
                f"config {key}={modes[key]!r}"
            )

    dataset_cache = eval_meta["dataset"]
    val_names = eval_meta["val_names"]
    val_lines = eval_meta["val_lines"]
    subset_size = args.subset
    full_mode = bool(args.full or ckpt_epoch == args.full_epoch)
    split_name = str(args.split)
    full_mode_name = "full_val" if split_name == "val" else "full_train"
    if args.limit:
        raise ToolError(
            "--limit is disabled: partial-val output must never masquerade as a "
            "formal fixed-subset or full-val diagnostic"
        )

    if full_mode:
        if len(dataset_cache) != val_lines:
            raise ToolError(
                f"val dataset size {len(dataset_cache)} does not match config val lines {val_lines}"
            )
        indices = sorted(range(len(val_names)), key=lambda i: val_names[i])
        selected_ids = [val_names[i] for i in indices]
        fp = full_val_fingerprint(selected_ids)
        subset_meta = {
            "mode": full_mode_name,
            "seed": int(args.subset_seed),
            "requested_size": int(subset_size),
            "size": len(selected_ids),
            "fingerprint": fp,
            "full_val": True,
            "val_size": len(val_names),
            "split": split_name,
            "epochs": _parse_int_list(args.epochs),
            "full_epoch": int(args.full_epoch),
            "sample_ids": selected_ids,
        }
    else:
        if len(dataset_cache) < subset_size:
            raise ToolError(
                f"val has {len(dataset_cache)} pairs, fewer than requested subset {subset_size}"
            )
        indices, selected_ids, fp, _is_full = select_samples(
            dataset_cache, subset_size, args.subset_seed
        )
        subset_meta = {
            "mode": "fixed_subset",
            "seed": int(args.subset_seed),
            "requested_size": int(subset_size),
            "size": len(selected_ids),
            "fingerprint": fp,
            "full_val": False,
            "val_size": len(val_names),
            "split": split_name,
            "epochs": _parse_int_list(args.epochs),
            "full_epoch": int(args.full_epoch),
            "sample_ids": selected_ids,
        }

    # Save and restore global RNG + training mode so diagnostics never disturb training.
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = model.training
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        result = run_pass(
            model,
            dataset_cache,
            indices,
            selected_ids,
            device,
            args.batch_size,
            args.workers,
            args.seed,
            ckpt_epoch,
            modes,
            cfg,
        )
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        model.train(was_training)

    entry = {
        "checkpoint": {
            "path": str(ckpt_path),
            "sha256": ckpt_sha,
            "epoch": ckpt_epoch,
        },
        "epoch_tag": str(args.epoch_tag) if args.epoch_tag else str(ckpt_epoch),
        "config_path": str(cfg_path),
        "config_sha256": cfg_sha,
        "subset": subset_meta,
        "main": result["main"],
        "ictpd": result["ictpd"],
        "ecsr": result["ecsr"],
        "ictpd_scalars": result["ictpd_scalars"],
        "ecsr_scalars": result["ecsr_scalars"],
        "note": result["note"],
        "grids": result["grids"],
        "mode": result["mode"],
        "warnings": warnings,
    }
    return entry, info, ckpt_args


def run_diagnostics(args):
    """Programmatic entry point; returns (result_dict, exit_code)."""
    start_utc = utc_now()
    result = {
        "version": SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "round": ROUND,
        "generated_utc": start_utc,
        "git_commit": None,
        "run": None,
        "dataset": canonical_name(args.dataset),
        "split": args.split,
        "checkpoint": None,
        "config": None,
        "subset": {
            "seed": int(args.subset_seed),
            "size": int(args.subset),
            "fingerprint": None,
            "epochs": _parse_int_list(args.epochs),
            "full_epoch": int(args.full_epoch),
        },
        "epochs": {},
        "errors": [],
        "warnings": [],
        "summary": {},
    }
    if args.split != "val":
        result["errors"].append("split must be 'val'; diagnostics never run on test or train")
        return result, 1
    if args.allow_test_split:
        result["errors"].append("--allow-test-split is not permitted: diagnostics are val-only")
        return result, 1
    try:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ToolError("CUDA device requested but not available")
        entries, periodic_errors = _resolve_periodic(args, args.checkpoint)
        # Resolve config using primary checkpoint (or first periodic checkpoint).
        first_ckpt = entries[0][1]
        try:
            ckpt_probe = load_checkpoint_payload(first_ckpt)
        except ToolError as exc:
            result["errors"].append(str(exc))
            result["checkpoint"] = {
                "path": str(first_ckpt),
                "sha256": sha256_file(first_ckpt) if first_ckpt.is_file() else None,
                "epoch": None,
            }
            return result, 1
        run_hint = args.run if args.run and not Path(args.run).is_dir() else ckpt_probe["args"].get("run")
        cfg, cfg_path, searched = _load_config_for(args, first_ckpt, run_hint)
        cfg_sha = sha256_file(cfg_path)
        if not isinstance(cfg, dict):
            raise ToolError(f"config {cfg_path} is not a JSON object")
        result["run"] = cfg.get("run")
        result["git_commit"] = cfg.get("git_commit")
        result["config"] = {
            "path": str(cfg_path),
            "sha256": cfg_sha,
            "protocol": cfg.get("protocol"),
            "version": cfg.get("version"),
            "dataset": cfg.get("dataset"),
            "data_root": cfg.get("data_root"),
            "tfm_mode": cfg.get("tfm_mode"),
            "impl_version": cfg.get("impl_version"),
            "router_mode": cfg.get("router_mode", "off"),
            "ictpd_mode": cfg.get("ictpd_mode", "off"),
            "ecsr_mode": cfg.get("ecsr_mode", "off"),
            "innovation_policy": cfg.get("innovation_policy"),
            "innovation": cfg.get("innovation"),
            "seed": cfg.get("seed"),
            "epochs": cfg.get("epochs"),
            "split_fingerprints": cfg.get("split_fingerprints"),
        }
        canon = canonical_name(args.dataset)
        dkey = dataset_key(args.dataset)
        fps_map = cfg.get("split_fingerprints")
        split_ent = fps_map.get(args.split) if isinstance(fps_map, dict) else None
        split_lines = split_ent.get("lines") if isinstance(split_ent, dict) else None
        if not isinstance(split_lines, int) or split_lines <= 0:
            raise ToolError(f"config split_fingerprints.{args.split}.lines is missing/invalid")
        val_lines = split_lines
        dataset = build_eval_dataset(args.data_root, canon, split=args.split)
        if len(dataset) != val_lines:
            raise ToolError(
                f"val dataset has {len(dataset)} pairs but config val lines={val_lines} "
                f"(data root {args.data_root})"
            )
        val_names = [str(r[3]) for r in dataset.records]
        eval_meta = {
            "dataset": dataset,
            "val_names": val_names,
            "val_lines": val_lines,
            "split": args.split,
        }
        ids = []
        for label, path, source in entries:
            entry, info, ckpt_args = _run_epoch_checkpoint(
                args, path, cfg, cfg_path, cfg_sha, device, eval_meta
            )
            ep_key = str(entry["checkpoint"]["epoch"])
            if ep_key in result["epochs"]:
                raise ToolError(f"duplicate epoch {ep_key} in diagnostic checkpoints")
            result["epochs"][ep_key] = entry
            ids.append(ep_key)
            if result["checkpoint"] is None:
                result["checkpoint"] = dict(entry["checkpoint"])
                result["subset"] = {
                    "seed": entry["subset"]["seed"],
                    "size": entry["subset"]["size"],
                    "requested_size": entry["subset"]["requested_size"],
                    "mode": entry["subset"]["mode"],
                    "fingerprint": entry["subset"]["fingerprint"],
                    "epochs": entry["subset"]["epochs"],
                    "full_epoch": entry["subset"]["full_epoch"],
                    "sample_ids": entry["subset"]["sample_ids"],
                    "val_size": entry["subset"]["val_size"],
                }
        result["evaluated_epochs"] = ids
        if periodic_errors:
            for pe in periodic_errors:
                result["errors"].append(pe["error"])
        # Top-level summary: primary / full epoch / best perf, plus gate pass aggregate.
        primary_ep = str(result["checkpoint"]["epoch"]) if result["checkpoint"] else None
        full_ep_key = str(args.full_epoch)
        summary = {
            "evaluated_epochs": ids,
            "primary_epoch": primary_ep,
            "full_epoch": full_ep_key,
            "epochs_available": sorted(result["epochs"].keys(), key=lambda x: int(x)),
        }
        for ep_key, entry in result["epochs"].items():
            summary.setdefault("per_epoch", {})[ep_key] = {
                "checkpoint": entry["checkpoint"],
                "subset_mode": entry["subset"]["mode"],
                "subset_size": entry["subset"]["size"],
                "subset_fingerprint": entry["subset"]["fingerprint"],
                "main_f1": entry["main"]["metrics"]["f1"],
                "main_iou": entry["main"]["metrics"]["iou"],
                "ictpd_applicable": entry["ictpd"].get("applicable"),
                "ictpd_available": entry["ictpd"].get("available"),
                "ictpd_gate_pass": (entry["ictpd"].get("mechanism_gate") or {}).get("pass"),
                "ictpd_raw_excess_auroc": (entry["ictpd"].get("mechanism_gate") or {}).get(
                    "raw_excess_auroc"
                ),
                "ictpd_effective_weight_coverage": (entry["ictpd"].get("mechanism_gate") or {}).get(
                    "effective_weight_coverage"
                ),
                "ictpd_effective_change_weight_fraction": (
                    entry["ictpd"].get("mechanism_gate") or {}
                ).get("effective_change_weight_fraction"),
                "ecsr_applicable": entry["ecsr"].get("applicable"),
                "ecsr_available": entry["ecsr"].get("available"),
                "ecsr_gate_pass": (entry["ecsr"].get("mechanism_gate") or {}).get("pass"),
                "ecsr_raw_precision": ((entry["ecsr"].get("summary") or {}).get("raw_accepted") or {}).get(
                    "precision"
                ),
                "ecsr_net_gain": ((entry["ecsr"].get("summary") or {}).get("raw_accepted") or {}).get(
                    "net_gain"
                ),
                "ecsr_structural_coverage": ((entry["ecsr"].get("summary") or {}).get("raw_accepted") or {}).get(
                    "structural_coverage"
                ),
                "ecsr_fg_damage_rate": ((entry["ecsr"].get("summary") or {}).get("damage") or {}).get(
                    "fg_damage_rate"
                ),
                "ecsr_bg_damage_rate": ((entry["ecsr"].get("summary") or {}).get("damage") or {}).get(
                    "bg_damage_rate"
                ),
                "note": entry.get("note"),
            }
        # Gate summary at the full epoch (if evaluated) else primary.
        ref_key = full_ep_key if full_ep_key in result["epochs"] else primary_ep
        ref = result["epochs"].get(ref_key)
        if ref is not None:
            summary["ictpd_gate"] = ref["ictpd"].get("mechanism_gate")
            summary["ecsr_gate"] = ref["ecsr"].get("mechanism_gate")
            summary["reference_epoch"] = ref_key
            summary["reference_subset_mode"] = ref["subset"]["mode"]
        summary["errors"] = list(result["errors"])
        result["summary"] = summary
        exit_code = 0 if not result["errors"] else 2
        return result, exit_code
    except ToolError as exc:
        result["errors"].append(str(exc))
        result["summary"] = {"errors": list(result["errors"])}
        return result, 1
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"unexpected error: {type(exc).__name__}: {exc}")
        result["summary"] = {"errors": list(result["errors"])}
        return result, 1


def main(argv=None):
    args = parse_args(argv)
    result, code = run_diagnostics(args)
    write_json_atomic(args.output, result)
    if result.get("errors"):
        for err in result["errors"]:
            eprint(f"[diagnose_v3] ERROR: {err}")
    if code == 0:
        eps = result.get("evaluated_epochs", [])
        print(
            f"[diagnose_v3] wrote {args.output} (run={result.get('run')}, epochs={eps})"
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
