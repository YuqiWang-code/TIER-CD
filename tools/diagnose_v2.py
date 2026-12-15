#!/usr/bin/env python3
"""Run2 mechanism diagnostics for TIER-CD (best/last validation checkpoints).

The tool is intentionally self-contained at the CLI boundary:

  python tools/diagnose_v2.py --dataset SYSU --run Run2_I2_sysu_seed42_strict \
      --checkpoint <path/to/best.pth> --split val --data-root /share_datasets/CD \
      --batch-size 8 --workers 4 --seed 2026 \
      --output <outputs>/v1_tier/<run>/<canonical>/diagnostics_val_best.json

Only ``train`` and ``val`` splits are accepted.  The validation protocol is fixed:
:class:`ChangeDetectionDataset` is constructed with ``train=False`` and no
shuffle, so every sample is evaluated once at its native 256x256 resolution.
All diagnostics run in FP32 with a deterministic per-batch stream derived from
``--seed``; the training seed is read from ``config.json`` and written to the
JSON identity fields (``seed``), while ``--seed`` is the diagnostic stream seed.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.build import load_model
from models.data.dataset import ChangeDetectionDataset, canonical_dataset
from models.innovations.common import freeze_bn_stats, stream_generator
from models.innovations.ictpd import photometric
from models.metrics import ConfusionMatrix

TOOL_VERSION = "run2-diagnose-v1"
DIAGNOSTIC_SCHEMA_VERSION = "run2-diagnostics-v1"
CANONICAL_DATASETS = {
    "LEVIR": "LEVIR-CD-256",
    "WHU": "WHU-CD-256",
    "SYSU": "SYSU-CD-256",
    "CDD": "CDD-CD-256",
}
ICTPD_MODES = ("off", "full", "no_pred", "no_interv", "v2_full", "v2_no_pred", "v2_no_interv", "v2_match")
ECSR_MODES = ("off", "full", "no_cf", "weight", "v2_full", "v2_no_cf", "v2_weight", "v2_match")
EXPECTED_EPOCHS = 200
EXPECTED_CROP = 256
DIST_CAP = 50000

METRIC_KEYS = ("recall", "precision", "oa", "f1", "iou", "kappa")
DIST_KEYS = (
    "se",
    "ce",
    "excess",
    "se_eval",
    "excess_eval",
    "se_aug",
    "excess_aug",
    "evidence",
    "margin",
    "dc",
    "dz",
)
INTERVENTION_VARIANTS = (
    ("zero_z", "z", (1, 2)),
    ("zero_c", "c", (1, 2)),
    ("zero_z_stage2", "z", (1,)),
    ("zero_z_stage3", "z", (2,)),
    ("zero_c_stage2", "c", (1,)),
    ("zero_c_stage3", "c", (2,)),
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise TypeError("cannot JSON-encode a non-scalar tensor")
        return _json_safe(value.detach().cpu().item())
    if isinstance(value, Path):
        return str(value)
    raise TypeError("cannot JSON-encode value of type %s" % type(value).__name__)


def _write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(_json_safe(payload), fh, indent=2, ensure_ascii=True, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, str(path))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _is_sha256_hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)


def validate_diagnostics_document(doc, expected=None):
    """Validate a diagnostics JSON document (Run2 single-epoch or Run3 multi-epoch).

    Flags as invalid: error stubs (e.g. the ~692B failure stub), documents with a
    missing/absent epoch, split != val, missing subset fingerprint, and
    args/config identity mismatches against `expected` (run, dataset, seed,
    protocol, tfm_mode, impl_version, checkpoint, epoch, modes).

    Returns (errors, warnings); an empty error list means valid.
    """
    errors = []
    warnings = []
    expected = expected or {}
    if not isinstance(doc, dict):
        return ["diagnostics document must be a JSON object"], warnings
    round_name = doc.get("round")
    if round_name not in ("Run2", "Run3"):
        errors.append("diagnostics.round=%r expected Run2/Run3" % (round_name,))
    ver = doc.get("version")
    if not isinstance(ver, str) or not ver.strip():
        errors.append("diagnostics.version missing or empty")
    if doc.get("split") != "val":
        errors.append(
            "diagnostics.split=%r expected 'val' (train/test diagnostics are invalid)" % (doc.get("split"),)
        )
    derr = doc.get("errors")
    if derr is None:
        derr = []
    if not isinstance(derr, list):
        errors.append("diagnostics.errors missing or not a list")
        derr = []
    elif derr:
        errors.append("diagnostics.errors non-empty: %s" % str(derr)[:300])

    is_run3 = round_name == "Run3" or isinstance(doc.get("epochs"), dict)
    entry = None
    if is_run3:
        epochs = doc.get("epochs") if isinstance(doc.get("epochs"), dict) else {}
        exp_epoch = expected.get("epoch")
        summ = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
        ref_key = None
        if isinstance(summ, dict) and str(summ.get("reference_epoch")) in epochs:
            ref_key = str(summ.get("reference_epoch"))
        elif exp_epoch is not None and str(exp_epoch) in epochs:
            ref_key = str(exp_epoch)
        elif epochs:
            ref_key = next(iter(epochs.keys()))
        if not epochs or not isinstance(epochs.get(ref_key), dict):
            errors.append("diagnostics epoch entry missing (epochs=%r)" % (sorted(epochs.keys()),))
        else:
            entry = epochs[ref_key]
        ident = doc.get("config") if isinstance(doc.get("config"), dict) else {}
        ck = doc.get("checkpoint") if isinstance(doc.get("checkpoint"), dict) else {}
        ck_epoch = ck.get("epoch")
        ckpt_path = ck.get("path")
        ckpt_sha = ck.get("sha256")
        subset = entry.get("subset") if isinstance(entry, dict) and isinstance(entry.get("subset"), dict) else doc.get("subset")
        main = entry.get("main") if isinstance(entry, dict) else None
        ictpd_sec = entry.get("ictpd") if isinstance(entry, dict) else None
        ecsr_sec = entry.get("ecsr") if isinstance(entry, dict) else None
        mode = entry.get("mode") if isinstance(entry, dict) and isinstance(entry.get("mode"), dict) else doc.get("mode")
        entry_ck = entry.get("checkpoint") if isinstance(entry, dict) and isinstance(entry.get("checkpoint"), dict) else {}
        if entry_ck:
            ck_epoch = entry_ck.get("epoch", ck_epoch)
            ckpt_path = entry_ck.get("path") or ckpt_path
            ckpt_sha = entry_ck.get("sha256") or ckpt_sha
        if round_name == "Run3" and ver != "run3-diagnostics-1":
            errors.append("diagnostics.version=%r expected 'run3-diagnostics-1'" % (ver,))
    else:
        entry = doc
        ident = doc.get("args") if isinstance(doc.get("args"), dict) else {}
        if not ident:
            ident = doc.get("config") if isinstance(doc.get("config"), dict) else {}
        ck_epoch = doc.get("epoch")
        ckpt_path = doc.get("checkpoint")
        ckpt_sha = doc.get("checkpoint_sha256")
        subset = doc.get("subset")
        main = doc.get("main")
        ictpd_sec = doc.get("ictpd")
        ecsr_sec = doc.get("ecsr")
        mode = doc.get("mode")
        if not ident:
            warnings.append(
                "diagnostics.args/config identity block missing (legacy diagnostics); identity not verifiable"
            )

    # Stub / missing-epoch detection.
    if entry is None or main is None:
        errors.append("diagnostics is an error/incomplete stub (missing epoch entry or main section)")
    elif not isinstance(ictpd_sec, dict) and not isinstance(ecsr_sec, dict):
        errors.append("diagnostics is an error/incomplete stub (no ictpd/ecsr sections)")
    if not isinstance(ck_epoch, int) or isinstance(ck_epoch, bool):
        errors.append("diagnostics.epoch missing or not int")
    elif not (0 <= ck_epoch < EXPECTED_EPOCHS):
        errors.append("diagnostics.epoch=%r out of [0,%d)" % (ck_epoch, EXPECTED_EPOCHS))
    elif expected.get("epoch") is not None and ck_epoch != expected["epoch"]:
        errors.append("diagnostics.epoch=%r expected %r" % (ck_epoch, expected["epoch"]))

    # main metrics / num_images.
    ni = doc.get("num_images") if not is_run3 else (main.get("num_images") if isinstance(main, dict) else None)
    if not isinstance(ni, int) or isinstance(ni, bool) or ni <= 0:
        errors.append("diagnostics.num_images missing or not positive int")
    if isinstance(main, dict):
        mm = main.get("metrics")
        if not isinstance(mm, dict):
            errors.append("diagnostics.main.metrics missing or not an object")
        else:
            for mk in METRIC_KEYS:
                v = mm.get(mk)
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    errors.append("diagnostics.main.metrics.%s missing or not finite" % mk)
    elif not is_run3 and not derr:
        errors.append("diagnostics.main missing or not an object")

    # args/config identity comparison.
    ident_sources = []
    if isinstance(ident, dict) and ident:
        ident_sources.append(("args", ident))
    if is_run3 and isinstance(doc.get("config"), dict) and doc.get("config") is not ident:
        ident_sources.append(("config", doc["config"]))
    ident_pairs = [
        ("run", "run", None),
        ("dataset", "dataset", "canonical"),
        ("seed", "seed", None),
        ("protocol", "protocol", None),
        ("tfm_mode", "tfm_mode", "tfm"),
        ("impl_version", "impl_version", None),
    ]
    for key, exp_key, kind in ident_pairs:
        exp_val = expected.get(exp_key)
        if exp_val is None:
            continue
        if not ident_sources:
            # legacy diagnostics without args/config: cannot cross-check
            if round_name == "Run3" or "args" not in doc:
                errors.append("diagnostics.args/config missing; cannot verify %s identity" % key)
            continue
        for src_name, src in ident_sources:
            if kind == "tfm":
                val = src.get("tfm_mode", src.get("tfm"))
            else:
                val = src.get(key)
            if val is None:
                errors.append("diagnostics.%s.%s missing" % (src_name, key))
                continue
            if kind == "canonical":
                try:
                    ok = _canonical(val) == _canonical(exp_val)
                except Exception:
                    ok = val == exp_val
            elif kind == "tfm":
                ok = val == exp_val
            elif key == "seed":
                try:
                    ok = int(val) == int(exp_val)
                except Exception:
                    ok = False
            else:
                ok = val == exp_val
            if not ok:
                errors.append("diagnostics.%s.%s=%r does not match expected %r" % (src_name, key, val, exp_val))

    exp_modes = expected.get("modes") or {}
    if isinstance(mode, dict):
        for key in ("router_mode", "ictpd_mode", "ecsr_mode"):
            exp_val = exp_modes.get(key)
            if exp_val is None:
                continue
            got = mode.get(key)
            if got is None:
                if key == "router_mode" and str(exp_val) == "off":
                    # Backward compatibility: Run2 diagnostics predate router_mode.
                    continue
                errors.append("diagnostics.mode.%s missing" % key)
            elif str(got) != str(exp_val):
                errors.append("diagnostics.mode.%s=%r expected %r" % (key, got, exp_val))
    elif mode is None and exp_modes:
        errors.append("diagnostics.mode missing or not an object")

    if expected.get("checkpoint"):
        if not isinstance(ckpt_path, str) or not ckpt_path:
            errors.append("diagnostics.checkpoint missing or empty")
        else:
            try:
                same = os.path.normcase(os.path.abspath(ckpt_path)) == os.path.normcase(
                    os.path.abspath(str(expected["checkpoint"]))
                )
            except Exception:
                same = ckpt_path == str(expected["checkpoint"])
            if not same:
                errors.append("diagnostics.checkpoint=%r does not match expected %r" % (ckpt_path, expected["checkpoint"]))
    if expected.get("checkpoint_sha256"):
        if not _is_sha256_hex(ckpt_sha):
            errors.append("diagnostics.checkpoint_sha256 missing or not 64-hex")
        elif ckpt_sha.lower() != str(expected["checkpoint_sha256"]).lower():
            errors.append("diagnostics.checkpoint_sha256 does not match expected checkpoint sha256")
    elif ckpt_sha is not None and not _is_sha256_hex(ckpt_sha):
        errors.append("diagnostics.checkpoint_sha256 not 64-hex")

    # subset fingerprint recording
    if not isinstance(subset, dict):
        errors.append("diagnostics.subset missing or not an object (subset fingerprint not recorded)")
    else:
        fp = subset.get("fingerprint")
        if not _is_sha256_hex(fp):
            errors.append("diagnostics.subset.fingerprint missing or not 64-hex")
        smode = subset.get("mode")
        if smode not in ("full_val", "fixed_subset"):
            errors.append("diagnostics.subset.mode=%r expected full_val|fixed_subset" % (smode,))
        ssize = subset.get("size")
        if not isinstance(ssize, int) or isinstance(ssize, bool) or ssize <= 0:
            errors.append("diagnostics.subset.size missing or not positive int")
        elif isinstance(ni, int) and not isinstance(ni, bool) and ni > 0 and ssize != ni:
            errors.append("diagnostics.subset.size=%r does not match num_images=%r" % (ssize, ni))
        val_lines = expected.get("val_lines")
        if isinstance(val_lines, int) and val_lines > 0 and smode in ("full_val", "fixed_subset"):
            want = val_lines if smode == "full_val" else min(256, val_lines)
            if isinstance(ssize, int) and ssize != want:
                errors.append(
                    "diagnostics.subset.size=%r expected %r for subset.mode=%s" % (ssize, want, smode)
                )
        if isinstance(val_lines, int) and val_lines > 0 and isinstance(ni, int) and not isinstance(ni, bool):
            if smode == "full_val" and ni != val_lines:
                errors.append("diagnostics.num_images=%r does not match val split lines=%r" % (ni, val_lines))
    return errors, warnings


def _canonical(name):
    return canonical_dataset(str(name))


def _tensor_float(value):
    if torch.is_tensor(value):
        return float(value.detach().float().item())
    return float(value)


def _same_number(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-9
    except (TypeError, ValueError):
        return False


def _pick(cfg, cargs, key, required=True):
    in_cfg = key in cfg
    in_args = key in cargs
    if in_cfg and in_args:
        a, b = cfg.get(key), cargs.get(key)
        if key == "dataset":
            if _canonical(a) != _canonical(b):
                raise ValueError("config.json/checkpoint args disagree on dataset: %r vs %r" % (a, b))
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if not _same_number(a, b):
                raise ValueError("config.json/checkpoint args disagree on %s: %r vs %r" % (key, a, b))
        elif a != b:
            raise ValueError("config.json/checkpoint args disagree on %s: %r vs %r" % (key, a, b))
        return a
    if in_cfg:
        return cfg.get(key)
    if in_args:
        return cargs.get(key)
    if required:
        raise ValueError("missing required field %r in config.json and checkpoint args" % key)
    return None


def _validate_identity(cfg, cfg_path, cargs, args, ckpt_epoch):
    required_cfg = (
        "version",
        "protocol",
        "run",
        "dataset",
        "seed",
        "epochs",
        "world_size",
        "tfm_mode",
        "ictpd_mode",
        "ecsr_mode",
        "innovation_policy",
    )
    missing = [k for k in required_cfg if k not in cfg]
    if missing:
        raise ValueError("config.json missing required Run2 fields: %s" % ", ".join(missing))
    if cfg.get("version") != "v1_tier":
        raise ValueError("config.json version must be 'v1_tier', got %r" % (cfg.get("version"),))
    if cfg.get("protocol") != "strict":
        raise ValueError("config.json protocol must be 'strict', got %r" % (cfg.get("protocol"),))
    run = cfg.get("run")
    if not isinstance(run, str) or not run.startswith("Run2_") or not run.endswith("_strict") or "_smoke" in run.lower():
        raise ValueError("not a Run2 strict run name: %r" % (run,))
    if args.run is not None and args.run != run:
        raise ValueError("--run %r does not match config.json run %r" % (args.run, run))
    if not isinstance(cfg.get("seed"), int) or isinstance(cfg.get("seed"), bool):
        raise ValueError("config.json seed is not an int: %r" % (cfg.get("seed"),))
    if not isinstance(cfg.get("epochs"), int) or isinstance(cfg.get("epochs"), bool) or cfg.get("epochs") != EXPECTED_EPOCHS:
        raise ValueError("Run2 diagnostics require epochs==%d, got %r" % (EXPECTED_EPOCHS, cfg.get("epochs")))
    if cfg.get("world_size") != 1:
        raise ValueError("Run2 diagnostics require world_size==1, got %r" % (cfg.get("world_size"),))
    if cfg.get("tfm_mode") != "diff_mean":
        raise ValueError("Run2 diagnostics require tfm_mode=='diff_mean', got %r" % (cfg.get("tfm_mode"),))
    if cfg.get("innovation_policy") != "pulse":
        raise ValueError("Run2 diagnostics require innovation_policy=='pulse', got %r" % (cfg.get("innovation_policy"),))
    ictpd_mode = cfg.get("ictpd_mode")
    ecsr_mode = cfg.get("ecsr_mode")
    if ictpd_mode not in ICTPD_MODES:
        raise ValueError("unknown ictpd_mode in config.json: %r" % (ictpd_mode,))
    if ecsr_mode not in ECSR_MODES:
        raise ValueError("unknown ecsr_mode in config.json: %r" % (ecsr_mode,))

    # Cross-check fields saved in the checkpoint args when present.  Older
    # checkpoints may omit a key; we only reject explicit disagreement.
    for key in (
        "version",
        "protocol",
        "run",
        "seed",
        "epochs",
        "world_size",
        "tfm_mode",
        "ictpd_mode",
        "ecsr_mode",
        "innovation_policy",
        "batch_size",
        "crop_size",
        "aug",
        "loss_type",
        "lovasz_weight",
        "innovation_start",
        "innovation_ramp",
        "innovation_decay_start",
        "innovation_end",
        "ecsr_student_start",
        "ictpd_weight",
        "ecsr_weight",
    ):
        if key not in cargs:
            continue
        a, b = cfg.get(key), cargs.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if not _same_number(a, b):
                raise ValueError("config.json/checkpoint args disagree on %s: %r vs %r" % (key, a, b))
        elif a != b:
            raise ValueError("config.json/checkpoint args disagree on %s: %r vs %r" % (key, a, b))

    requested_canonical = _canonical(args.dataset)
    cfg_canonical = _canonical(cfg.get("dataset"))
    if requested_canonical != cfg_canonical:
        raise ValueError("--dataset %r maps to %s but config.json dataset is %s" % (args.dataset, requested_canonical, cfg_canonical))
    if cfg_canonical not in CANONICAL_DATASETS.values():
        raise ValueError("unsupported dataset canonical name in config.json: %r" % (cfg.get("dataset"),))

    limit_train = cfg.get("limit_train", cargs.get("limit_train", 0))
    limit_test = cfg.get("limit_test", cargs.get("limit_test", 0))
    if int(limit_train or 0) != 0 or int(limit_test or 0) != 0:
        raise ValueError("limited/smoke config rejected: limit_train=%r limit_test=%r" % (limit_train, limit_test))

    fp = cfg.get("split_fingerprints")
    if not isinstance(fp, dict):
        raise ValueError("config.json missing split_fingerprints object")
    for split_name in ("train", "val", "test"):
        block = fp.get(split_name)
        if not isinstance(block, dict) or not isinstance(block.get("lines"), int) or block.get("lines") <= 0:
            raise ValueError("config.json split_fingerprints.%s.lines missing or invalid" % split_name)
    if not isinstance(ckpt_epoch, int) or isinstance(ckpt_epoch, bool):
        raise ValueError("checkpoint epoch missing or not an int: %r" % (ckpt_epoch,))
    if ckpt_epoch < 0 or ckpt_epoch >= EXPECTED_EPOCHS:
        raise ValueError("checkpoint epoch out of range 0..%d: %r" % (EXPECTED_EPOCHS - 1, ckpt_epoch))
    return run, cfg_canonical, ictpd_mode, ecsr_mode, int(fp["val"]["lines"])


class _DistStore:
    """Fixed-size deterministic sample store for one distribution (two classes)."""

    def __init__(self, cap=DIST_CAP):
        self.cap = int(cap)
        self.chunks = {"stable": [], "changed": []}
        self.seen = {"stable": 0, "changed": 0}
        self.size = {"stable": 0, "changed": 0}

    def add(self, tensor, masks):
        for cls, mask in masks.items():
            if mask is None:
                continue
            vals = tensor[mask]
            arr = vals.detach().float().cpu().reshape(-1).numpy()
            n = int(arr.size)
            self.seen[cls] += n
            need = self.cap - self.size[cls]
            if need > 0 and n > 0:
                take = arr[:need].astype(np.float64, copy=False)
                self.chunks[cls].append(take)
                self.size[cls] += int(take.size)

    def array(self, cls):
        if not self.chunks[cls]:
            return np.empty(0, dtype=np.float64)
        return np.concatenate(self.chunks[cls])


def _dist_summary(store):
    out = {}
    for cls in ("stable", "changed"):
        arr = store.array(cls)
        entry = {
            "num_cells": int(store.seen[cls]),
            "num_sampled": int(arr.size),
        }
        if arr.size:
            entry.update({
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "p10": float(np.percentile(arr, 10)),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
            })
        else:
            entry.update({"mean": None, "std": None, "min": None, "max": None, "p10": None, "p50": None, "p90": None})
        out[cls] = entry
    return out


def _rankdata(x):
    uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    starts = csum - counts
    avg = (starts + csum + 1.0) * 0.5
    return avg[inv]


def _auroc(pos, neg):
    pos = np.asarray(pos, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return None
    ranks = _rankdata(np.concatenate([pos, neg]))
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    rank_sum = float(ranks[: pos.size].sum())
    return (rank_sum - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)


class _ScaleAccumulator:
    """Dataset-level accumulators for one ICTPD scale."""

    def __init__(self, cap=DIST_CAP):
        self.dists = {key: _DistStore(cap) for key in DIST_KEYS}
        self.delta_store = _DistStore(cap)
        self.counts = {
            "stable": 0,
            "changed": 0,
            "invalid": 0,
            "gs": 0,
            "gc": 0,
            "gs_stable": 0,
            "gs_changed": 0,
            "gs_invalid": 0,
            "gc_stable": 0,
            "gc_changed": 0,
            "gc_invalid": 0,
        }
        self.evidence_loss_sum = 0.0
        self.evidence_loss_n = 0
        self.prototype_usage = None
        self.prototype_n = 0
        self.prototype_entropy_sum = 0.0

    @staticmethod
    def _count(t):
        return int(t.sum().item())

    def update(self, maps, num_pixels_hint=None):
        stable = maps["stable"].bool()
        changed = maps["changed"].bool()
        invalid = ~(stable | changed)

        for key in DIST_KEYS:
            self.dists[key].add(maps[key], {"stable": stable, "changed": changed})
        delta = maps["excess_aug"] - maps["excess_eval"]
        self.delta_store.add(delta, {"stable": stable, "changed": changed})

        c = self.counts
        st = self._count(stable)
        ch = self._count(changed)
        c["stable"] += st
        c["changed"] += ch
        c["invalid"] += int(stable.numel()) - st - ch
        gs = maps["gs"].bool()
        gc = maps["gc"].bool()
        c["gs"] += self._count(gs)
        c["gc"] += self._count(gc)
        c["gs_stable"] += self._count(gs & stable)
        c["gs_changed"] += self._count(gs & changed)
        c["gs_invalid"] += self._count(gs & invalid)
        c["gc_stable"] += self._count(gc & stable)
        c["gc_changed"] += self._count(gc & changed)
        c["gc_invalid"] += self._count(gc & invalid)

        self.evidence_loss_sum += float(maps.get("evidence_loss", 0.0))
        self.evidence_loss_n += 1

        q1 = maps["q1"].detach().float()
        q2 = maps["q2"].detach().float()
        usage = 0.5 * (q1.mean(dim=(0, 2, 3)) + q2.mean(dim=(0, 2, 3)))
        usage_np = usage.cpu().numpy().astype(np.float64)
        if self.prototype_usage is None:
            self.prototype_usage = np.zeros(usage_np.size, dtype=np.float64)
        self.prototype_usage += usage_np
        self.prototype_n += 1
        self.prototype_entropy_sum += float(maps.get("prototype_entropy", 0.0))

    @staticmethod
    def _rate(num, den):
        return float(num) / float(den) if den > 0 else None

    def finalize(self, label):
        c = self.counts
        auroc = {}
        auroc["excess"] = _auroc(self.dists["excess"].array("changed"), self.dists["excess"].array("stable"))
        auroc["excess_eval"] = _auroc(self.dists["excess_eval"].array("changed"), self.dists["excess_eval"].array("stable"))
        auroc["excess_aug"] = _auroc(self.dists["excess_aug"].array("changed"), self.dists["excess_aug"].array("stable"))
        auroc["evidence"] = _auroc(self.dists["evidence"].array("changed"), self.dists["evidence"].array("stable"))
        auroc["margin"] = _auroc(self.dists["margin"].array("changed"), self.dists["margin"].array("stable"))

        cov_stable = self._rate(c["gs_stable"], c["stable"])
        cov_changed = self._rate(c["gc_changed"], c["changed"])
        prec_stable = self._rate(c["gs_stable"], c["gs"])
        prec_changed = self._rate(c["gc_changed"], c["gc"])
        out = {
            "label": label,
            "cells": {
                "stable": c["stable"],
                "changed": c["changed"],
                "invalid": c["invalid"],
            },
            "changed_raw_excess_auroc": auroc["excess"],
            "changed_raw_excess_eval_auroc": auroc["excess_eval"],
            "changed_raw_excess_aug_auroc": auroc["excess_aug"],
            "changed_raw_evidence_auroc": auroc["evidence"],
            "changed_raw_margin_auroc": auroc["margin"],
            "changed_gate_coverage": cov_changed,
            "stable_gate_coverage": cov_stable,
            "changed_gate_precision": prec_changed,
            "stable_gate_precision": prec_stable,
            "gate_coverage": {"stable": cov_stable, "changed": cov_changed},
            "gate_precision": {"stable": prec_stable, "changed": prec_changed},
            "gate_crosstab": {
                "gs": {
                    "stable": c["gs_stable"],
                    "changed": c["gs_changed"],
                    "invalid": c["gs_invalid"],
                    "ungated_stable": c["stable"] - c["gs_stable"],
                    "ungated_changed": c["changed"] - c["gs_changed"],
                    "ungated_invalid": c["invalid"] - c["gs_invalid"],
                },
                "gc": {
                    "stable": c["gc_stable"],
                    "changed": c["gc_changed"],
                    "invalid": c["gc_invalid"],
                    "ungated_stable": c["stable"] - c["gc_stable"],
                    "ungated_changed": c["changed"] - c["gc_changed"],
                    "ungated_invalid": c["invalid"] - c["gc_invalid"],
                },
            },
            "aux_auroc": {
                "self_error_stable_vs_changed": _auroc(
                    self.dists["se"].array("stable"), self.dists["se"].array("changed")
                ),
                "common_error_stable_vs_changed": _auroc(
                    self.dists["ce"].array("stable"), self.dists["ce"].array("changed")
                ),
            },
            "distributions": {key: _dist_summary(self.dists[key]) for key in DIST_KEYS},
            "photometric_response": {
                "excess_aug_minus_eval": _dist_summary(self.delta_store),
            },
            "prototype_entropy": (
                self.prototype_entropy_sum / float(self.prototype_n) if self.prototype_n > 0 else None
            ),
            "prototype_usage": None,
            "evidence_loss_mean": (
                self.evidence_loss_sum / float(self.evidence_loss_n) if self.evidence_loss_n > 0 else None
            ),
        }
        if self.prototype_usage is not None and self.prototype_n > 0:
            usage = self.prototype_usage / float(self.prototype_n)
            total = float(usage.sum())
            if total > 0:
                usage = usage / total
            out["prototype_usage"] = [float(x) for x in usage.tolist()]
        return out


class _EcsrAccumulator:
    KEYS = (
        "add_n",
        "remove_n",
        "acc_add_n",
        "acc_remove_n",
        "struct_fixed_n",
        "fixed_n",
        "damage_n",
        "correct_n",
        "correct_fg_n",
        "correct_bg_n",
        "damage_fg_n",
        "damage_bg_n",
    )

    def __init__(self, mode):
        self.mode = mode
        self.totals = {key: 0.0 for key in self.KEYS}
        self.batch_count = 0

    def update(self, stats):
        for key in self.KEYS:
            prefixed = "e2_" + key
            if prefixed in stats:
                self.totals[key] += _tensor_float(stats[prefixed])
            elif key in stats:
                self.totals[key] += _tensor_float(stats[key])
        self.batch_count += 1

    @staticmethod
    def _rate(num, den):
        return float(num) / float(den) if den > 0 else None

    def finalize(self):
        t = self.totals
        accepted = t["fixed_n"] + t["damage_n"]
        structural_denom = t["add_n"] + t["remove_n"]
        counts = {
            "add_n": int(t["add_n"]),
            "remove_n": int(t["remove_n"]),
            "accepted_add_n": int(t["acc_add_n"]),
            "accepted_remove_n": int(t["acc_remove_n"]),
            "structural_fixed_n": int(t["struct_fixed_n"]),
            "fixed_n": int(t["fixed_n"]),
            "damage_n": int(t["damage_n"]),
            "correct_n": int(t["correct_n"]),
            "correct_fg_n": int(t["correct_fg_n"]),
            "correct_bg_n": int(t["correct_bg_n"]),
            "damage_fg_n": int(t["damage_fg_n"]),
            "damage_bg_n": int(t["damage_bg_n"]),
            "accepted_n": int(accepted),
        }
        out = {
            "available": True,
            "applicable": True,
            "mode": self.mode,
            "errors": [],
            "batch_count": self.batch_count,
            "accepted_precision": self._rate(t["fixed_n"], accepted),
            "net_gain": float(t["fixed_n"] - t["damage_n"]),
            "damage_fg_rate": self._rate(t["damage_fg_n"], t["correct_fg_n"]),
            "damage_bg_rate": self._rate(t["damage_bg_n"], t["correct_bg_n"]),
            "structural_coverage": self._rate(t["struct_fixed_n"], structural_denom),
            "counts": counts,
            "cf_edit_consistency": True if self.mode in ("v2_full", "v2_match") else None,
        }
        out["cf_edit_consistency_note"] = (
            "coherent_cf enforces (p_cf > 0.5) == p_cf_hard on every accepted edit"
            if self.mode in ("v2_full", "v2_match")
            else "counterfactual edit is not used in this mode"
        )
        return out


class _InterventionAccumulator:
    def __init__(self):
        self.conf = {name: ConfusionMatrix(2) for name, _, _ in INTERVENTION_VARIANTS}
        self.logit_sum = {name: 0.0 for name, _, _ in INTERVENTION_VARIANTS}
        self.pred_change = {name: 0 for name, _, _ in INTERVENTION_VARIANTS}
        self.pixels = {name: 0 for name, _, _ in INTERVENTION_VARIANTS}

    def update(self, name, main2, base_main, base_pred, mask):
        valid = (mask >= 0) & (mask < 2)
        pred = main2.argmax(dim=1)
        self.conf[name].update(pred.detach().cpu(), mask.detach().cpu())
        diff = (main2 - base_main).abs().mean(dim=1)
        self.logit_sum[name] += float(diff[valid].sum().item())
        self.pred_change[name] += int(((pred != base_pred) & valid).sum().item())
        self.pixels[name] += int(valid.sum().item())

    def finalize(self, base_metrics):
        variants = {}
        for name, _, _ in INTERVENTION_VARIANTS:
            comp = self.conf[name].compute()
            metrics = {k: float(comp[k]) for k in METRIC_KEYS}
            n = self.pixels[name]
            variants[name] = {
                "f1": metrics["f1"],
                "recall": metrics["recall"],
                "precision": metrics["precision"],
                "oa": metrics["oa"],
                "iou": metrics["iou"],
                "kappa": metrics["kappa"],
                "delta_f1_vs_main": metrics["f1"] - base_metrics["f1"],
                "delta_recall_vs_main": metrics["recall"] - base_metrics["recall"],
                "mean_abs_logit_difference": self.logit_sum[name] / float(n) if n > 0 else None,
                "prediction_change_rate": self.pred_change[name] / float(n) if n > 0 else None,
                "num_pixels": n,
            }
        return {
            "available": True,
            "description": (
                "Mean-preserving feature interventions at projected features p[1]/p[2] "
                "(ICTPD stage2/stage3): zero_z replaces each view's z half by the per-cell "
                "mean of both views while keeping c unchanged; zero_c replaces each view's "
                "c half by the mean while keeping z unchanged. TFM/decoder are rerun."
            ),
            "variants": variants,
            "baseline": {k: float(base_metrics[k]) for k in METRIC_KEYS},
        }


def _forward_parts(model, t1, t2):
    """Mirror TIERBaseline.forward up to main logits and expose intermediate tensors."""
    f1, f2 = model.encode(t1, t2)
    p1 = [proj(f) for proj, f in zip(model.proj, f1)]
    p2 = [proj(f) for proj, f in zip(model.proj, f2)]
    feats = [tfm(a, b) for tfm, a, b in zip(model.tfm, p1, p2)]
    d4 = feats[3]
    d3 = model.dec3(d4, feats[2])
    d2 = model.dec2(d3, feats[1])
    d1 = model.dec1(d2, feats[0])
    logits = model.head(d1)
    main = F.interpolate(logits, size=t1.shape[-2:], mode="bilinear", align_corners=False)
    return {
        "p1": p1,
        "p2": p2,
        "feats": feats,
        "d3": d3,
        "d2": d2,
        "d1": d1,
        "main": main,
    }


def _intervened_parts(model, parts, kind, indices):
    mp1 = list(parts["p1"])
    mp2 = list(parts["p2"])
    for idx in indices:
        c1, z1 = mp1[idx].chunk(2, 1)
        c2, z2 = mp2[idx].chunk(2, 1)
        if kind == "z":
            zm = 0.5 * (z1 + z2)
            z1, z2 = zm, zm
        else:
            cm = 0.5 * (c1 + c2)
            c1, c2 = cm, cm
        mp1[idx] = torch.cat([c1, z1], dim=1)
        mp2[idx] = torch.cat([c2, z2], dim=1)
    feats = list(parts["feats"])
    for idx in indices:
        feats[idx] = model.tfm[idx](mp1[idx], mp2[idx])
    d4 = feats[3]
    d3 = model.dec3(d4, feats[2])
    d2 = model.dec2(d3, feats[1])
    d1 = model.dec1(d2, feats[0])
    logits = model.head(d1)
    main = F.interpolate(logits, size=parts["main"].shape[-2:], mode="bilinear", align_corners=False)
    return main


def _empty_result(args, run, canonical, train_seed, epoch, ckpt_path, ckpt_sha):
    return {
        "version": TOOL_VERSION,
        "round": "Run2",
        "run": run,
        "dataset": canonical,
        "seed": train_seed,
        "diagnostic_seed": int(args.seed),
        "epoch": epoch,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "split": args.split,
        "num_images": 0,
        "total_pixels": 0,
        "mode": {},
        "diagnostic_schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "errors": [],
        "warnings": [],
        "main": None,
        "ictpd": None,
        "ecsr": None,
    }


def run_diagnostics(args):
    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError("checkpoint not found: %s" % ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)
    out_dir = ckpt_path.parent
    cfg_path = out_dir / "config.json"
    if not cfg_path.is_file():
        # Training writes config.json to the output directory, while checkpoints live
        # under --ckpt-root. Fall back to the output path's directory (the layout used
        # by Run2 scripts: --output <outputs>/diagnostics_val_<kind>.json).
        alt_cfg = Path(args.output).resolve().parent / "config.json"
        if alt_cfg.is_file():
            cfg_path = alt_cfg
        else:
            raise FileNotFoundError(
                "config.json not found next to checkpoint (%s) or output (%s)" % (cfg_path, alt_cfg)
            )
    cfg = _load_json(cfg_path)
    if not isinstance(cfg, dict):
        raise ValueError("config.json must be a JSON object: %s" % cfg_path)
    if args.split not in ("train", "val"):
        raise ValueError("only split=train or split=val is allowed (never test)")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError("checkpoint is missing a model state dict: %s" % ckpt_path)
    cargs = ckpt.get("args", {})
    if not isinstance(cargs, dict):
        raise ValueError("checkpoint args must be a dict")
    ckpt_epoch = ckpt.get("epoch")
    run, canonical, ictpd_mode, ecsr_mode, val_lines = _validate_identity(
        cfg, cfg_path, cargs, args, ckpt_epoch
    )
    train_seed = int(cfg.get("seed"))
    result = _empty_result(args, run, canonical, train_seed, int(ckpt_epoch), ckpt_path, ckpt_sha)
    innovation = cfg.get("innovation") if isinstance(cfg.get("innovation"), dict) else {}
    result["mode"] = {
        "ictpd_mode": ictpd_mode,
        "ecsr_mode": ecsr_mode,
        "router_mode": cfg.get("router_mode", "off"),
        "innovation_policy": cfg.get("innovation_policy"),
        "policy": innovation.get("policy", cfg.get("innovation_policy")),
    }
    result["config_path"] = str(cfg_path.resolve())
    result["config_sha256"] = sha256_file(cfg_path)
    result["batch_size"] = int(args.batch_size)
    result["data_root"] = str(args.data_root)
    result["device"] = str(args.device)

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    device = torch.device(args.device)
    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
        torch.backends.cudnn.benchmark = False

    dataset = ChangeDetectionDataset(
        args.data_root,
        args.dataset,
        split=args.split,
        crop_size=EXPECTED_CROP,
        train=False,
        limit=args.limit if args.limit and args.limit > 0 else None,
        aug="basic",
    )
    if args.limit and args.limit > 0:
        result["warnings"].append("--limit=%d used; this is a partial %s evaluation" % (args.limit, args.split))
    elif len(dataset) != val_lines:
        raise ValueError(
            "dataset %s/%s has %d images but config split_fingerprints.%s.lines=%d"
            % (canonical, args.split, len(dataset), args.split, val_lines)
        )
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=max(0, int(args.workers)),
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model, ckpt2 = load_model(str(ckpt_path), device=str(device))
    if ckpt2 is not ckpt:
        # load_model loads the checkpoint itself; the identity checks above use
        # the same file, so only the model is needed here.
        pass
    if str(getattr(model, "ictpd_mode", None)) != ictpd_mode:
        raise ValueError("checkpoint model ictpd_mode=%r does not match config %r" % (getattr(model, "ictpd_mode", None), ictpd_mode))
    if str(getattr(model, "ecsr_mode", None)) != ecsr_mode:
        raise ValueError("checkpoint model ecsr_mode=%r does not match config %r" % (getattr(model, "ecsr_mode", None), ecsr_mode))
    model.eval()

    ictpd_applicable = ictpd_mode != "off"
    ecsr_applicable = ecsr_mode != "off"
    ictpd_v2 = ictpd_mode.startswith("v2_")
    ecsr_v2 = ecsr_mode.startswith("v2_")
    stage_accs = None
    overall_acc = None
    intervention = None
    if ictpd_v2:
        stage_accs = {stage: _ScaleAccumulator() for stage in ("stage2", "stage3")}
        overall_acc = _ScaleAccumulator()
        intervention = _InterventionAccumulator()
    ecsr_acc = _EcsrAccumulator(ecsr_mode) if ecsr_v2 else None
    main_conf = ConfusionMatrix(2)
    total_pixels = 0
    num_images = 0
    ictpd_errors = []
    ecsr_errors = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            t1, t2, mask, _names = batch
            t1 = t1.to(device, non_blocking=True).float()
            t2 = t2.to(device, non_blocking=True).float()
            mask = mask.to(device, non_blocking=True)
            if mask.dim() == 4 and mask.shape[1] == 1:
                mask = mask[:, 0]
            valid = (mask >= 0) & (mask < 2)
            parts = _forward_parts(model, t1, t2)
            main = parts["main"]
            pred = main.argmax(dim=1)
            main_conf.update(pred.detach().cpu(), mask.detach().cpu())
            total_pixels += int(valid.sum().item())
            num_images += int(t1.shape[0])

            if ictpd_v2:
                try:
                    view_gen = stream_generator(device, int(args.seed), int(ckpt_epoch), batch_idx, 0, "diag_ictpd_view")
                    with freeze_bn_stats(model.encoder, model.proj):
                        ev1, ev2 = model.project_until3(t1, t2)
                        if ictpd_mode == "v2_no_interv":
                            g1, g2 = ev1, ev2
                        else:
                            g1, g2 = model.project_until3(
                                photometric(t1, view_gen), photometric(t2, view_gen)
                            )
                    maps = model.ictpd.evidence_maps(
                        t1, t2, parts["p1"], parts["p2"], ev1, ev2, g1, g2, mask, main, mode=ictpd_mode
                    )
                    for stage in ("stage2", "stage3"):
                        stage_map = maps["scales"][stage]
                        stage_accs[stage].update(stage_map)
                        overall_acc.update(stage_map)
                    base_pred = pred.detach()
                    for name, kind, indices in INTERVENTION_VARIANTS:
                        main2 = _intervened_parts(model, parts, kind, indices)
                        intervention.update(name, main2, main, base_pred, mask)
                except Exception as exc:
                    ictpd_errors.append("batch %d: %s" % (batch_idx, exc))
                    traceback.print_exc(file=sys.stderr)
                    break

            if ecsr_v2:
                try:
                    cf_gen = stream_generator(device, int(args.seed), int(ckpt_epoch), batch_idx, 0, "diag_ecsr_cf")
                    match_gen = stream_generator(device, int(args.seed), int(ckpt_epoch), batch_idx, 0, "diag_ecsr_gate")
                    with torch.autocast(device_type=device.type, enabled=False):
                        _student, _teacher, stats = model.ecsr(
                            parts["d1"].float(),
                            parts["d2"].float(),
                            main.float(),
                            mask,
                            cf_gen,
                            mode=ecsr_mode,
                            match_generator=match_gen,
                        )
                    ecsr_acc.update(stats)
                except Exception as exc:
                    ecsr_errors.append("batch %d: %s" % (batch_idx, exc))
                    traceback.print_exc(file=sys.stderr)
                    break

    main_comp = main_conf.compute()
    main_metrics = {k: float(main_comp[k]) for k in METRIC_KEYS}
    if not (num_images > 0 and total_pixels > 0):
        result["errors"].append("no images/pixels evaluated (num_images=%d total_pixels=%d)" % (num_images, total_pixels))
    if total_pixels > num_images * EXPECTED_CROP * EXPECTED_CROP:
        result["errors"].append("total_pixels exceeds num_images*crop^2")
    for k in METRIC_KEYS:
        if not math.isfinite(main_metrics[k]):
            result["errors"].append("main.metrics.%s is not finite" % k)
    if ictpd_errors:
        result["errors"].extend("ictpd: %s" % x for x in ictpd_errors)
    if ecsr_errors:
        result["errors"].extend("ecsr: %s" % x for x in ecsr_errors)

    result["num_images"] = int(num_images)
    result["total_pixels"] = int(total_pixels)
    result["main"] = {
        "metrics": main_metrics,
        "confusion": {
            "tp": int(main_comp["tp"]),
            "fp": int(main_comp["fp"]),
            "fn": int(main_comp["fn"]),
            "tn": int(main_comp["tn"]),
        },
        "num_images": int(num_images),
        "total_pixels": int(total_pixels),
    }

    if ictpd_v2:
        stage_out = {}
        try:
            for stage in ("stage2", "stage3"):
                stage_out[stage] = stage_accs[stage].finalize(stage)
            summary_out = overall_acc.finalize("aggregated")
            feature_out = intervention.finalize(main_metrics) if intervention is not None else None
            ictpd_out = {
                "available": len(ictpd_errors) == 0,
                "applicable": True,
                "mode": ictpd_mode,
                "errors": list(ictpd_errors),
                "scales": stage_out,
                "summary": summary_out,
                "aggregated": summary_out,
                "feature_intervention": feature_out,
            }
        except Exception as exc:
            ictpd_out = {
                "available": False,
                "applicable": True,
                "mode": ictpd_mode,
                "errors": ["finalize failed: %s" % exc],
            }
    elif ictpd_applicable:
        ictpd_out = {
            "available": False,
            "applicable": True,
            "mode": ictpd_mode,
            "errors": [],
            "reason": (
                "legacy ICTPD mode %r does not expose the Run2 v2 evidence_maps API; "
                "v2 mechanism gates cannot be computed for this arm" % (ictpd_mode,)
            ),
        }
    else:
        ictpd_out = {
            "available": False,
            "applicable": False,
            "mode": ictpd_mode,
            "errors": [],
            "reason": "ictpd mode is off",
        }
    result["ictpd"] = ictpd_out

    if ecsr_v2:
        try:
            ecsr_out = ecsr_acc.finalize()
            if ecsr_errors:
                ecsr_out["available"] = False
                ecsr_out["errors"] = list(ecsr_errors)
        except Exception as exc:
            ecsr_out = {
                "available": False,
                "applicable": True,
                "mode": ecsr_mode,
                "errors": ["finalize failed: %s" % exc],
            }
    elif ecsr_applicable:
        ecsr_out = {
            "available": False,
            "applicable": True,
            "mode": ecsr_mode,
            "errors": [],
            "reason": (
                "legacy ECSR mode %r does not expose Run2 v2 accepted-action diagnostics "
                "(accepted_precision/net_gain/damage rates/structural_coverage); "
                "v2 mechanism gates cannot be computed for this arm" % (ecsr_mode,)
            ),
        }
    else:
        ecsr_out = {
            "available": False,
            "applicable": False,
            "mode": ecsr_mode,
            "errors": [],
            "reason": "ecsr mode is off",
        }
    result["ecsr"] = ecsr_out

    # Self-describing identity + deterministic subset metadata: allows later
    # validation (including --validate-existing) to cross-check this document
    # against the run's config and checkpoint.
    result["args"] = {
        "run": run,
        "dataset": canonical,
        "seed": train_seed,
        "protocol": cfg.get("protocol"),
        "tfm_mode": cfg.get("tfm_mode"),
        "impl_version": cfg.get("impl_version"),
        "router_mode": cfg.get("router_mode", "off"),
        "ictpd_mode": ictpd_mode,
        "ecsr_mode": ecsr_mode,
        "epoch": int(ckpt_epoch),
        "split": args.split,
    }
    fingerprints = cfg.get("split_fingerprints") if isinstance(cfg.get("split_fingerprints"), dict) else {}
    val_fp = fingerprints.get(args.split) if isinstance(fingerprints.get(args.split), dict) else {}
    result["subset"] = {
        "mode": "full_val" if args.limit in (None, 0) else "limited",
        "size": int(result.get("num_images", 0)),
        "val_lines": int(val_lines),
        "seed": int(args.seed),
        "fingerprint": val_fp.get("sha256"),
        "fingerprint_16": val_fp.get("sha256_16"),
    }
    validation_errors, validation_warnings = validate_diagnostics_document(
        result,
        {
            "run": run,
            "dataset": canonical,
            "seed": train_seed,
            "protocol": cfg.get("protocol"),
            "tfm_mode": cfg.get("tfm_mode"),
            "impl_version": cfg.get("impl_version"),
            "epoch": int(ckpt_epoch),
            "val_lines": int(val_lines),
            "checkpoint": str(ckpt_path.resolve()),
            "checkpoint_sha256": ckpt_sha,
            "modes": {
                "router_mode": cfg.get("router_mode", "off"),
                "ictpd_mode": ictpd_mode,
                "ecsr_mode": ecsr_mode,
            },
        },
    )
    result["warnings"].extend(validation_warnings)
    if validation_errors:
        result["errors"].extend("diagnostics validation: %s" % e for e in validation_errors)
    result["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run2 validation mechanism diagnostics (best/last checkpoints)")
    p.add_argument("--dataset", default=None, help="Dataset alias (LEVIR/WHU/SYSU/CDD or canonical name)")
    p.add_argument("--run", default=None, help="Expected run name (Run2_<ARM>_<ds>_seed<seed>_strict)")
    p.add_argument("--checkpoint", default=None, help="Checkpoint path (best or last)")
    p.add_argument("--split", default="val", choices=("train", "val"), help="Evaluation split (never test)")
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026, help="Deterministic diagnostic RNG seed")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="Debug only: limit samples (not for official diagnostics)")
    p.add_argument("--output", default=None, help="Output diagnostics JSON path")
    p.add_argument(
        "--validate-existing",
        default=None,
        metavar="PATH",
        help="Validate an existing diagnostics JSON and exit (flags error stubs, split!=val, missing subset fingerprint, args/config mismatches)",
    )
    p.add_argument("--tfm-mode", default=None, help="With --validate-existing: expected tfm_mode")
    p.add_argument("--impl-version", default=None, help="With --validate-existing: expected impl_version")
    p.add_argument("--protocol", default=None, help="With --validate-existing: expected protocol")
    p.add_argument(
        "--expected-epoch",
        type=int,
        default=None,
        help="With --validate-existing: expected checkpoint epoch",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.validate_existing:
        try:
            doc = _load_json(args.validate_existing)
        except Exception as exc:
            print("diagnose_v2: ERROR: cannot read %s: %s" % (args.validate_existing, exc), file=sys.stderr)
            return 1
        expected = {}
        if args.dataset:
            expected["dataset"] = _canonical(args.dataset)
        if args.run:
            expected["run"] = args.run
        if args.tfm_mode:
            expected["tfm_mode"] = args.tfm_mode
        if args.impl_version:
            expected["impl_version"] = args.impl_version
        if args.protocol:
            expected["protocol"] = args.protocol
        if args.expected_epoch is not None:
            expected["epoch"] = int(args.expected_epoch)
        v_errors, v_warnings = validate_diagnostics_document(doc, expected)
        for w in v_warnings:
            print("diagnose_v2: WARNING: %s" % w, file=sys.stderr)
        if v_errors:
            for err in v_errors:
                print("diagnose_v2: ERROR: %s" % err, file=sys.stderr)
            return 1
        print(
            "diagnose_v2: OK %s run=%s dataset=%s epoch=%s split=val"
            % (args.validate_existing, doc.get("run"), doc.get("dataset"), doc.get("epoch")),
            file=sys.stderr,
        )
        return 0
    if not args.dataset or not args.checkpoint or not args.output:
        print(
            "diagnose_v2: ERROR: --dataset, --checkpoint and --output are required "
            "(unless --validate-existing is given)",
            file=sys.stderr,
        )
        return 2
    try:
        result = run_diagnostics(args)
        _write_json_atomic(args.output, result)
        if result["errors"]:
            for err in result["errors"]:
                print("diagnose_v2: ERROR: %s" % err, file=sys.stderr)
            return 1
        print(
            "diagnose_v2: wrote %s run=%s epoch=%s images=%d errors=0"
            % (args.output, result.get("run"), result.get("epoch"), result.get("num_images", 0)),
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print("diagnose_v2: ERROR: %s" % exc, file=sys.stderr)
        # Best-effort failure JSON so downstream tools fail closed with a reason
        # instead of silently treating an absent output as an old file.
        try:
            payload = {
                "version": TOOL_VERSION,
                "round": "Run2",
                "run": args.run,
                "dataset": _canonical(args.dataset),
                "seed": None,
                "diagnostic_seed": int(args.seed),
                "epoch": None,
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "checkpoint_sha256": None,
                "split": args.split,
                "num_images": 0,
                "total_pixels": 0,
                "mode": {},
                "diagnostic_schema_version": DIAGNOSTIC_SCHEMA_VERSION,
                "errors": [str(exc)],
                "main": None,
                "ictpd": None,
                "ecsr": None,
            }
            _write_json_atomic(args.output, payload)
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
