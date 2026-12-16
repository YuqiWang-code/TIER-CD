#!/usr/bin/env python3
"""Run3 (v1_tier strict protocol) validation summary and stage-gating tool.

Reads only Run3 outputs/plan/reports and the ignite/mechanism diagnostics
produced by tools/diagnose_v3.py (schema run3-diagnostics-1). Never edits the
plan, never approves a stage by itself, and never reads test metrics for
ranking. Stdlib only.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

VERSION = "v1_tier"
ROUND = "Run3"
PROTOCOL = "strict"
STAGES = ("screen", "controls", "seeds", "joint", "cross")
DEFAULT_OUTPUT_ROOT = "/home/yqwang/outputs/TIER-CD"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_DIR = REPO_ROOT / "docs" / "experiments" / "v1_tier"
DEFAULT_PLAN = DEFAULT_REPORT_DIR / "Run3_plan.json"

DATASETS = {
    "LEVIR": "LEVIR-CD-256",
    "WHU": "WHU-CD-256",
    "SYSU": "SYSU-CD-256",
    "CDD": "CDD-CD-256",
}
CANONICAL_TO_KEY = {v: k for k, v in DATASETS.items()}
_DATASET_ALIASES = {
    "LEVIR-CD": "LEVIR", "LEVIR-CD-256": "LEVIR", "LEVIR": "LEVIR",
    "WHU-CD": "WHU", "WHU-CD-256": "WHU", "WHU": "WHU",
    "SYSU-CD": "SYSU", "SYSU-CD-256": "SYSU", "SYSU": "SYSU",
    "CDD-CD": "CDD", "CDD-CD-256": "CDD", "CDD": "CDD",
}


def canonical_to_key(dataset):
    """Map a dataset alias / canonical name to its short key."""
    if isinstance(dataset, str):
        key = _DATASET_ALIASES.get(dataset)
        if key:
            return key
    raise ToolError("unknown dataset: %r" % (dataset,))
DS_KEYS = ("LEVIR", "WHU", "SYSU", "CDD")

ARM_MODES = {
    "B": {"router": "off", "ictpd": "off", "ecsr": "off", "ictpd_weight": 0.0, "ecsr_weight": 0.0},
    "I3_ARCH": {"router": "v3", "ictpd": "off", "ecsr": "off", "ictpd_weight": 0.0, "ecsr_weight": 0.0},
    "I3": {"router": "v3", "ictpd": "v3_full", "ecsr": "off", "ictpd_weight": 0.10, "ecsr_weight": 0.0},
    "I3_NOPRED": {"router": "v3", "ictpd": "v3_no_pred", "ecsr": "off", "ictpd_weight": 0.10, "ecsr_weight": 0.0},
    "I3_NOINTERV": {"router": "v3", "ictpd": "v3_no_interv", "ecsr": "off", "ictpd_weight": 0.10, "ecsr_weight": 0.0},
    "I3_MATCH": {"router": "v3", "ictpd": "v3_match", "ecsr": "off", "ictpd_weight": 0.10, "ecsr_weight": 0.0},
    "E3_WEIGHT": {"router": "off", "ictpd": "off", "ecsr": "v3_weight", "ictpd_weight": 0.0, "ecsr_weight": 0.10},
    "E3": {"router": "off", "ictpd": "off", "ecsr": "v3_full", "ictpd_weight": 0.0, "ecsr_weight": 0.10},
    "E3_NOCF": {"router": "off", "ictpd": "off", "ecsr": "v3_nocf", "ictpd_weight": 0.0, "ecsr_weight": 0.10},
    "E3_MATCH": {"router": "off", "ictpd": "off", "ecsr": "v3_match", "ictpd_weight": 0.0, "ecsr_weight": 0.10},
    "IE3": {"router": "v3", "ictpd": "v3_full", "ecsr": "v3_full", "ictpd_weight": 0.10, "ecsr_weight": 0.10},
}
ARM_ORDER = list(ARM_MODES.keys())

EXPECTED_EPOCHS = 200
EXPECTED_BATCH_SIZE = 16
EXPECTED_CROP_SIZE = 256
EXPECTED_PARAMS_M = 2.894018
EXPECTED_FLOPS_G = 1.062109184
EXPECTED_ROUTER_PARAMS = 8258
EXPECTED_ROUTER_MACS = 4476928
FLOPS_TOL = 1e-5 * EXPECTED_FLOPS_G
PARAMS_TOL = 1e-9
EXPECTED_IMPL_VERSION = "run3-router-1"
ROUTER_PARAMS = 8258
ROUTER_MACS = 4476928
ROUTER_PARAMS_M = EXPECTED_PARAMS_M + ROUTER_PARAMS / 1e6  # 2.902276M
ROUTER_FLOPS_LOW_G = 1.002 * EXPECTED_FLOPS_G
ROUTER_FLOPS_HIGH_G = 1.010 * EXPECTED_FLOPS_G
SUBSET_SIZE_DEFAULT = 256
DIAGNOSTIC_SCHEMA_VERSION = "run3-diagnostics-1"
BANK_ALGORITHM_VERSION = "ictpd-bank-v1"
BANK_SEED = 2026
BANK_K = 16
BANK_TEMPERATURE = 0.1

F1_DELTA_MIN_PP = 0.5
TAIL20_DELTA_MIN_PP = -0.3
IOU_DELTA_MIN = 0.0
MODULE_EXTRA_MIN_PP = 0.2
DROP_UNSTABLE_DIFF_PP = 0.5
CONTROL_ADVANTAGE_MIN_PP = 0.2
JOINT_MARGIN_MIN_PP = -0.1
JOINT_TARGET_PP = 0.3
CROSS_DROP_MAX_PP = -0.5

ICTPD_AUROC_MIN = 0.60
ICTPD_COVERAGE_MIN = 0.01
ICTPD_CHANGE_WEIGHT_MIN = 0.01
ECSR_PRECISION_MIN = 0.90
ECSR_DAMAGE_RATE_MAX = 0.005
ECSR_STRUCT_COV_MIN = 0.05

TAIL20_N = 20
EPS = 1e-9

SHA_RE = re.compile(r"^[0-9a-fA-F]{64}$")
RUN_RE = re.compile(
    r"^Run3_(?P<arm>[A-Z0-9_]+)_(?P<ds>levir|whu|sysu|cdd)_seed(?P<seed>[0-9]+)_strict$"
)

PRE_REGISTERED_SCREEN = [
    {"arm": "B", "dataset": "SYSU", "seed": 42, "run": "Run3_B_sysu_seed42_strict"},
    {"arm": "I3_ARCH", "dataset": "SYSU", "seed": 42, "run": "Run3_I3_ARCH_sysu_seed42_strict"},
    {"arm": "E3_WEIGHT", "dataset": "SYSU", "seed": 42, "run": "Run3_E3_WEIGHT_sysu_seed42_strict"},
    {"arm": "I3", "dataset": "SYSU", "seed": 42, "run": "Run3_I3_sysu_seed42_strict"},
    {"arm": "E3", "dataset": "SYSU", "seed": 42, "run": "Run3_E3_sysu_seed42_strict"},
]

ARM_DATASETS = ("SYSU", "LEVIR", "WHU", "CDD")
SEEDS = (42, 43, 44)

FORBIDDEN_STAGE_RESULT = ("fail", "incomplete", "pass")


class ToolError(Exception):
    pass


def eprint(*args):
    print(*args, file=sys.stderr)


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_name(arm, dataset_key, seed):
    return "Run3_%s_%s_seed%s_strict" % (arm, dataset_key.lower(), seed)


def get_report_dir():
    env = os.environ.get("TIERCD_RUN3_REPORT_DIR")
    if env:
        return Path(env)
    return DEFAULT_REPORT_DIR


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _as_num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        if math.isfinite(f):
            return f
    return None


def _is_sha256(v):
    return isinstance(v, str) and bool(SHA_RE.match(v))


_is_sha = _is_sha256


def _norm_hex(v):
    return v.lower() if isinstance(v, str) else v


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_path(path):
    return os.path.normcase(os.path.normpath(os.path.abspath(str(path))))


def same_path(a, b):
    try:
        return norm_path(a) == norm_path(b)
    except Exception:
        return False


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=True, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except Exception:
            pass
        raise


def load_json_file(path, label=None):
    label = label or str(path)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        raise ToolError("%s not found: %s" % (label, path))
    except Exception as exc:
        raise ToolError("%s JSON parse failed (%s): %s" % (label, path, exc))


def parse_run_name(name):
    if not isinstance(name, str) or not name:
        return None, "run name is missing or not a string"
    if name.startswith("Run1_"):
        return None, "Run1 run is rejected by Run3 entry points: %s" % name
    if name.startswith("Run2_"):
        return None, "Run2 run is rejected by Run3 entry points: %s" % name
    m = RUN_RE.match(name)
    if not m:
        return None, (
            "run name does not match Run3_<ARM>_<ds>_seed<seed>_strict: %r" % (name,)
        )
    arm = m.group("arm")
    dskey = m.group("ds").upper()
    try:
        seed = int(m.group("seed"))
    except Exception:
        return None, "invalid seed in run name: %s" % name
    if arm not in ARM_MODES:
        return None, "unknown arm %r in run name %s" % (arm, name)
    if dskey not in DATASETS:
        return None, "unknown dataset in run name: %s" % name
    if seed <= 0:
        return None, "invalid non-positive seed in run name: %s" % name
    if name != run_name(arm, dskey, seed):
        return None, "run name is not canonical Run3 form: %s" % name
    return {"run": name, "arm": arm, "dataset": dskey, "canonical": DATASETS[dskey], "seed": seed}, None


def needs_ictpd_bank(mode):
    return mode not in ("off", "v2_no_pred", "v3_no_pred")


def _req_exact(container, key, expected, errors, label):
    if key not in container:
        errors.append("%s.%s missing" % (label, key))
        return
    if container[key] != expected:
        errors.append("%s.%s=%r expected %r" % (label, key, container[key], expected))


def _req_int(container, key, expected, errors, label):
    if key not in container:
        errors.append("%s.%s missing" % (label, key))
        return
    v = container[key]
    if not _is_int(v):
        errors.append("%s.%s=%r is not an integer" % (label, key, v))
    elif v != expected:
        errors.append("%s.%s=%r expected %r" % (label, key, v, expected))


def _req_num(container, key, expected, errors, label, tol=1e-9):
    if key not in container:
        errors.append("%s.%s missing" % (label, key))
        return
    v = _as_num(container[key])
    if v is None:
        errors.append("%s.%s=%r is not a finite number" % (label, key, container[key]))
    elif abs(v - expected) > tol:
        errors.append("%s.%s=%r expected %r" % (label, key, container[key], expected))


def _req_bool(container, key, expected, errors, label):
    if key not in container:
        errors.append("%s.%s missing" % (label, key))
        return
    v = container[key]
    if not isinstance(v, bool) or v is not expected:
        errors.append("%s.%s=%r expected %r" % (label, key, v, expected))


def _req_str(container, key, expected, errors, label):
    if key not in container:
        errors.append("%s.%s missing" % (label, key))
        return
    v = container[key]
    if not isinstance(v, str) or v != expected:
        errors.append("%s.%s=%r expected %r" % (label, key, v, expected))


def validate_split_fingerprints(sf):
    errors = []
    out = None
    if not isinstance(sf, dict):
        return ["config.split_fingerprints missing or not an object"], None
    out = {}
    for split in ("train", "val", "test"):
        blk = sf.get(split)
        if not isinstance(blk, dict):
            errors.append("config.split_fingerprints.%s missing or not an object" % split)
            continue
        sha = blk.get("sha256")
        if not _is_sha256(sha):
            errors.append("config.split_fingerprints.%s.sha256 missing or not 64-hex" % split)
            continue
        sha = sha.lower()
        lines = blk.get("lines")
        if not _is_int(lines) or lines <= 0:
            errors.append("config.split_fingerprints.%s.lines missing or not positive int" % split)
            continue
        if "sha256_16" in blk and blk["sha256_16"] != sha[:16]:
            errors.append("config.split_fingerprints.%s.sha256_16 mismatch" % split)
        out[split] = {"sha256": sha, "lines": lines}
    return errors, (out if not errors else out)


def validate_config(cfg, run, arm, dataset_key, seed):
    errors = []
    warnings = []
    canonical = DATASETS[dataset_key]
    modes = ARM_MODES[arm]
    if not isinstance(cfg, dict):
        return ["config.json must be a JSON object"], warnings, {}
    _req_str(cfg, "version", VERSION, errors, "config")
    _req_str(cfg, "protocol", PROTOCOL, errors, "config")
    _req_str(cfg, "dataset", canonical, errors, "config")
    _req_str(cfg, "run", run, errors, "config")
    if isinstance(cfg.get("run"), str) and cfg.get("run").startswith(("Run1_", "Run2_")):
        errors.append("config.run is a Run1/Run2 run; rejected by Run3 entry points")
    if "seed" not in cfg or not _is_int(cfg.get("seed")) or cfg.get("seed") != seed:
        errors.append("config.seed=%r expected %r" % (cfg.get("seed"), seed))
    _req_int(cfg, "world_size", 1, errors, "config")
    _req_int(cfg, "epochs", EXPECTED_EPOCHS, errors, "config")
    _req_int(cfg, "batch_size", EXPECTED_BATCH_SIZE, errors, "config")
    _req_int(cfg, "crop_size", EXPECTED_CROP_SIZE, errors, "config")
    _req_str(cfg, "tfm_mode", "diff_mean", errors, "config")
    _req_str(cfg, "aug", "basic", errors, "config")
    _req_str(cfg, "loss_type", "hinge", errors, "config")
    _req_num(cfg, "lovasz_weight", 2.0, errors, "config")
    _req_str(cfg, "innovation_policy", "pulse", errors, "config")
    _req_int(cfg, "innovation_start", 5, errors, "config")
    _req_int(cfg, "innovation_ramp", 5, errors, "config")
    _req_int(cfg, "innovation_decay_start", 30, errors, "config")
    _req_int(cfg, "innovation_end", 60, errors, "config")
    _req_int(cfg, "ecsr_student_start", 10, errors, "config")
    _req_num(cfg, "ictpd_weight", modes["ictpd_weight"], errors, "config")
    _req_num(cfg, "ecsr_weight", modes["ecsr_weight"], errors, "config")
    _req_str(cfg, "impl_version", EXPECTED_IMPL_VERSION, errors, "config")
    _req_str(cfg, "router_mode", modes["router"], errors, "config")
    _req_str(cfg, "ictpd_mode", modes["ictpd"], errors, "config")
    _req_str(cfg, "ecsr_mode", modes["ecsr"], errors, "config")
    _req_num(cfg, "cutmix_prob", 0.0, errors, "config")
    _req_bool(cfg, "deep_supervision", False, errors, "config")
    _req_bool(cfg, "joint_encode", False, errors, "config")
    _req_bool(cfg, "sync_bn", False, errors, "config")
    _req_int(cfg, "limit_train", 0, errors, "config")
    _req_int(cfg, "limit_test", 0, errors, "config")

    inn = cfg.get("innovation")
    if not isinstance(inn, dict):
        errors.append("config.innovation missing or not an object")
    else:
        inn_exp = {
            "ictpd_mode": modes["ictpd"],
            "ecsr_mode": modes["ecsr"],
            "start": 5,
            "ramp": 5,
            "decay_start": 30,
            "end": 60,
            "ecsr_student_start": 10,
            "ictpd_weight": modes["ictpd_weight"],
            "ecsr_weight": modes["ecsr_weight"],
        }
        for k in ("ictpd_mode", "ecsr_mode"):
            _req_str(inn, k, inn_exp[k], errors, "config.innovation")
        for k in ("start", "ramp", "decay_start", "end", "ecsr_student_start"):
            _req_int(inn, k, inn_exp[k], errors, "config.innovation")
        for k in ("ictpd_weight", "ecsr_weight"):
            _req_num(inn, k, inn_exp[k], errors, "config.innovation")
        if "policy" in inn:
            _req_str(inn, "policy", "pulse", errors, "config.innovation")
        if "innovation_policy" in inn:
            _req_str(inn, "innovation_policy", "pulse", errors, "config.innovation")

    fp = None
    fp_errors, fp = validate_split_fingerprints(cfg.get("split_fingerprints"))
    errors.extend(fp_errors)

    enc = cfg.get("encoder_weights_sha256")
    if not _is_sha256(enc):
        errors.append("config.encoder_weights_sha256 missing or not 64-hex")
    else:
        enc = enc.lower()

    bank_info = None
    if "ictpd_bank_sha" not in cfg:
        errors.append("config.ictpd_bank_sha missing")
        bank_sha = None
    else:
        bank_sha = cfg.get("ictpd_bank_sha")
        if not isinstance(bank_sha, str):
            errors.append("config.ictpd_bank_sha is not a string")
            bank_sha = None

    need_bank = needs_ictpd_bank(modes["ictpd"])
    bank = cfg.get("ictpd_bank")
    if need_bank:
        if not isinstance(bank, dict):
            errors.append("config.ictpd_bank missing or not an object for ictpd_mode=%s" % modes["ictpd"])
        else:
            bpath = bank.get("path")
            bsha = bank.get("sha256")
            meta = bank.get("meta")
            if not isinstance(bpath, str) or not bpath.strip():
                errors.append("config.ictpd_bank.path missing or empty")
                bpath = None
            if not _is_sha256(bsha):
                errors.append("config.ictpd_bank.sha256 missing or not 64-hex")
                bsha = None
            else:
                bsha = bsha.lower()
            if not isinstance(meta, dict):
                errors.append("config.ictpd_bank.meta missing or not an object")
                meta = {}
            else:
                if meta.get("dataset") != canonical:
                    errors.append("config.ictpd_bank.meta.dataset=%r expected %r" % (meta.get("dataset"), canonical))
                if meta.get("split") != "train":
                    errors.append("config.ictpd_bank.meta.split=%r expected 'train'" % (meta.get("split"),))
                if fp is None or meta.get("train_list_sha256") != fp["train"]["sha256"]:
                    errors.append("config.ictpd_bank.meta.train_list_sha256 does not match train fingerprint")
                if enc is None or meta.get("encoder_weights_sha256") != enc:
                    errors.append("config.ictpd_bank.meta.encoder_weights_sha256 does not match config")
                if meta.get("k") != BANK_K:
                    errors.append("config.ictpd_bank.meta.k=%r expected %r" % (meta.get("k"), BANK_K))
                tv = _as_num(meta.get("temperature"))
                if tv is None or abs(tv - BANK_TEMPERATURE) > 1e-9:
                    errors.append("config.ictpd_bank.meta.temperature=%r expected %r" % (meta.get("temperature"), BANK_TEMPERATURE))
                if meta.get("algorithm_version") != BANK_ALGORITHM_VERSION:
                    errors.append("config.ictpd_bank.meta.algorithm_version=%r expected %r" % (meta.get("algorithm_version"), BANK_ALGORITHM_VERSION))
                if meta.get("seed") != BANK_SEED:
                    errors.append("config.ictpd_bank.meta.seed=%r expected %r" % (meta.get("seed"), BANK_SEED))
            if bank_sha is not None:
                if not _is_sha256(bank_sha):
                    errors.append("config.ictpd_bank_sha is not 64-hex")
                elif bsha is not None and bank_sha.lower() != bsha:
                    errors.append("config.ictpd_bank_sha does not match config.ictpd_bank.sha256")
            if bpath and bsha:
                if os.path.isfile(bpath):
                    actual = sha256_file(bpath)
                    if actual != bsha:
                        errors.append("ICTPD bank file sha256 mismatch: %s" % bpath)
                else:
                    warnings.append("ICTPD bank file not accessible for hash check: %s" % bpath)
                if canonical not in bpath:
                    warnings.append("ICTPD bank path does not contain canonical dataset name: %s" % bpath)
            bank_info = {"path": bpath, "sha256": bsha, "meta": meta}
    else:
        if bank not in (None, {}, ""):
            errors.append("config.ictpd_bank must be null for ictpd_mode=%s" % modes["ictpd"])
        if bank_sha not in ("", None):
            errors.append("config.ictpd_bank_sha must be empty for ictpd_mode=%s" % modes["ictpd"])
        if isinstance(bank_sha, str) and bank_sha.strip():
            errors.append("config.ictpd_bank_sha must be empty for ictpd_mode=%s" % modes["ictpd"])
        if isinstance(bank_sha, str) and not bank_sha.strip():
            bank_sha = ""
        bank_info = None

    info = {
        "modes": modes,
        "fingerprints": fp,
        "encoder_weights_sha256": enc,
        "ictpd_bank": bank_info,
        "ictpd_bank_sha": bank_sha,
    }
    return errors, warnings, info


def validate_train_log(csv_path, run, canonical, seed):
    errors = []
    warnings = []
    required_headers = ["epoch", "f1", "iou"]
    optional_headers = ["recall", "precision", "oa", "kappa"]
    rows = []
    headers = []
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            headers = list(reader.fieldnames or [])
            rows = list(reader)
    except Exception as exc:
        return ["train_log.csv read failed: %s" % exc], [], None
    for col in required_headers:
        if col not in headers:
            errors.append("train_log.csv missing column %r" % col)
    for col in ("eval_split", "protocol"):
        if col not in headers:
            errors.append("train_log.csv missing column %r" % col)
    present_optional = [c for c in optional_headers if c in headers]
    for col in present_optional:
        if col not in headers:
            errors.append("missing optional column %r" % col)
    if len(rows) != EXPECTED_EPOCHS:
        errors.append("train_log.csv has %d rows, expected %d continuous epochs 0..%d" % (len(rows), EXPECTED_EPOCHS, EXPECTED_EPOCHS - 1))
    series = {k: [] for k in ["f1", "iou"] + optional_headers}
    all_numeric = True
    for i, row in enumerate(rows):
        raw_epoch = (row.get("epoch") or "").strip()
        try:
            ep = int(raw_epoch)
        except Exception:
            errors.append("train_log.csv row %d invalid epoch %r" % (i, raw_epoch))
            ep = None
        if ep is not None and ep != i:
            errors.append("train_log.csv epoch sequence broken at row %d: got %r expected %d" % (i, ep, i))
        if "eval_split" in headers and (row.get("eval_split") or "").strip() != "val":
            errors.append("train_log.csv row %d eval_split=%r expected 'val'" % (i, row.get("eval_split")))
        if "protocol" in headers and (row.get("protocol") or "").strip() != PROTOCOL:
            errors.append("train_log.csv row %d protocol=%r expected %r" % (i, row.get("protocol"), PROTOCOL))
        for col in ["f1", "iou"] + present_optional:
            raw = (row.get(col) or "").strip()
            if raw == "":
                errors.append("train_log.csv row %d column %s is empty" % (i, col))
                all_numeric = False
                series[col].append(None)
                continue
            try:
                v = float(raw)
            except Exception:
                errors.append("train_log.csv row %d column %s not numeric: %r" % (i, col, raw))
                all_numeric = False
                series[col].append(None)
                continue
            if not math.isfinite(v):
                errors.append("train_log.csv row %d column %s is not finite" % (i, col))
                all_numeric = False
                series[col].append(None)
                continue
            series[col].append(v)
    if errors or not all_numeric or len(rows) != EXPECTED_EPOCHS:
        return errors, warnings, None
    f1s = series["f1"]
    max_f1 = max(f1s)
    argmax_epoch = f1s.index(max_f1)
    tail20 = sum(f1s[-TAIL20_N:]) / float(TAIL20_N)
    stats = {
        "f1": f1s,
        "iou": series["iou"],
        "recall": series["recall"],
        "precision": series["precision"],
        "oa": series["oa"],
        "kappa": series["kappa"],
        "max_f1": max_f1,
        "argmax_epoch": argmax_epoch,
        "tail20": tail20,
        "present_optional": present_optional,
    }
    return [], warnings, stats


def validate_complexity(out_dir, require_complexity=False, router_mode="off"):
    path = out_dir / "complexity.json"
    if not path.is_file():
        if require_complexity:
            return ["complexity.json missing at %s" % path], None, []
        return [], None, ["complexity.json missing at %s (not required for summarize)" % path]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            comp = json.load(fh)
    except Exception as exc:
        return ["complexity.json parse failed: %s" % exc], None, []
    if not isinstance(comp, dict):
        return ["complexity.json must be a JSON object"], None, []
    errors = []
    warnings = []
    deploy = _as_num(comp.get("deploy_params_m"))
    flops = _as_num(comp.get("flops_g"))
    train_p = _as_num(comp.get("train_params_m"))
    exp_params = ROUTER_PARAMS_M if router_mode == "v3" else EXPECTED_PARAMS_M
    if deploy is None:
        errors.append("complexity.deploy_params_m missing or not finite")
    elif abs(deploy - exp_params) > PARAMS_TOL:
        errors.append("complexity.deploy_params_m=%r expected %r" % (deploy, exp_params))
    if flops is None:
        errors.append("complexity.flops_g missing or not finite")
    elif router_mode == "v3":
        if not (ROUTER_FLOPS_LOW_G <= flops <= ROUTER_FLOPS_HIGH_G):
            errors.append(
                "complexity.flops_g=%r outside router-on window [%r, %r]"
                % (flops, ROUTER_FLOPS_LOW_G, ROUTER_FLOPS_HIGH_G)
            )
    elif abs(flops - EXPECTED_FLOPS_G) > FLOPS_TOL:
        errors.append("complexity.flops_g=%r expected %r" % (flops, EXPECTED_FLOPS_G))
    if train_p is None:
        errors.append("complexity.train_params_m missing or not finite")
    info = {
        "deploy_params_m": deploy,
        "flops_g": flops,
        "train_params_m": train_p,
        "path": str(path),
        "router_mode": router_mode,
    }
    return errors, info, warnings


def validate_summary(summary, run, arm, dataset_key, seed, cfg, cfg_info, csv_stats, comp_info, out_dir):
    errors = []
    warnings = []
    info = {}
    canonical = DATASETS[dataset_key]
    modes = ARM_MODES[arm]
    if not isinstance(summary, dict):
        return ["summary.json must be a JSON object"], warnings, info
    _req_exact(summary, "dataset", canonical, errors, "summary")
    _req_exact(summary, "run", run, errors, "summary")
    _req_exact(summary, "protocol", PROTOCOL, errors, "summary")
    _req_exact(summary, "eval_split", "val", errors, "summary")
    if "round" in summary and summary.get("round") != ROUND:
        errors.append("summary.round=%r expected %r" % (summary.get("round"), ROUND))
    if "version" in summary and summary.get("version") != VERSION:
        errors.append("summary.version=%r expected %r" % (summary.get("version"), VERSION))
    if "seed" in summary:
        if not _is_int(summary.get("seed")) or summary.get("seed") != seed:
            errors.append("summary.seed=%r expected %r" % (summary.get("seed"), seed))
    else:
        warnings.append("summary.seed missing; config seed validated")
    if "epochs" in summary:
        if not _is_int(summary.get("epochs")) or summary.get("epochs") != EXPECTED_EPOCHS:
            errors.append("summary.epochs=%r expected %r" % (summary.get("epochs"), EXPECTED_EPOCHS))
    else:
        errors.append("summary.epochs missing")
    if "epochs_planned" in summary:
        if not _is_int(summary.get("epochs_planned")) or summary.get("epochs_planned") != EXPECTED_EPOCHS:
            errors.append("summary.epochs_planned=%r expected %r" % (summary.get("epochs_planned"), EXPECTED_EPOCHS))
    else:
        warnings.append("summary.epochs_planned missing")

    best_f1 = _as_num(summary.get("best_f1"))
    if best_f1 is None:
        errors.append("summary.best_f1 missing or not finite")
    best_epoch = summary.get("best_epoch")
    if not _is_int(best_epoch) or not (0 <= best_epoch < EXPECTED_EPOCHS):
        errors.append("summary.best_epoch=%r missing or out of [0,%d)" % (best_epoch, EXPECTED_EPOCHS))
        best_epoch = None
    info["best_f1"] = best_f1
    info["best_epoch"] = best_epoch

    if csv_stats is not None and best_f1 is not None and best_epoch is not None:
        f1_at = csv_stats["f1"][best_epoch]
        if abs(f1_at - best_f1) > 1e-6:
            errors.append("summary.best_f1=%.8f does not match train_log.csv f1[%d]=%.8f" % (best_f1, best_epoch, f1_at))
        if abs(csv_stats["max_f1"] - best_f1) > 1e-6:
            errors.append("summary.best_f1=%.8f is not train_log.csv max f1=%.8f" % (best_f1, csv_stats["max_f1"]))
    if "encoder_weights_sha256" in summary:
        enc = summary.get("encoder_weights_sha256")
        if not _is_sha256(enc):
            errors.append("summary.encoder_weights_sha256 not 64-hex")
        elif cfg_info.get("encoder_weights_sha256") and enc.lower() != cfg_info["encoder_weights_sha256"]:
            errors.append("summary.encoder_weights_sha256 does not match config")
    else:
        warnings.append("summary.encoder_weights_sha256 missing")

    for key in ("params_m", "train_params_m", "flops_g"):
        v = _as_num(summary.get(key))
        if v is None:
            errors.append("summary.%s missing or not finite" % key)
        info[key] = v
    exp_params = ROUTER_PARAMS_M if modes["router"] == "v3" else EXPECTED_PARAMS_M
    if info.get("params_m") is not None and abs(info["params_m"] - exp_params) > PARAMS_TOL:
        errors.append("summary.params_m=%r expected %r" % (info["params_m"], exp_params))
    if info.get("flops_g") is not None:
        if modes["router"] == "v3":
            if not (ROUTER_FLOPS_LOW_G <= info["flops_g"] <= ROUTER_FLOPS_HIGH_G):
                errors.append(
                    "summary.flops_g=%r outside router-on window [%r, %r]"
                    % (info["flops_g"], ROUTER_FLOPS_LOW_G, ROUTER_FLOPS_HIGH_G)
                )
        elif abs(info["flops_g"] - EXPECTED_FLOPS_G) > FLOPS_TOL:
            errors.append("summary.flops_g=%r expected %r" % (info["flops_g"], EXPECTED_FLOPS_G))
    if comp_info:
        if info.get("params_m") is not None and comp_info.get("deploy_params_m") is not None:
            if abs(info["params_m"] - comp_info["deploy_params_m"]) > 1e-9:
                errors.append("summary.params_m does not match complexity.deploy_params_m")
        if info.get("flops_g") is not None and comp_info.get("flops_g") is not None:
            if abs(info["flops_g"] - comp_info["flops_g"]) > 1e-9:
                errors.append("summary.flops_g does not match complexity.flops_g")
        if info.get("train_params_m") is not None and comp_info.get("train_params_m") is not None:
            if abs(info["train_params_m"] - comp_info["train_params_m"]) > 1e-9:
                errors.append("summary.train_params_m does not match complexity.train_params_m")

    inn = summary.get("innovation")
    if not isinstance(inn, dict):
        errors.append("summary.innovation missing or not an object")
    else:
        inn_exp = {
            "ictpd_mode": modes["ictpd"],
            "ecsr_mode": modes["ecsr"],
            "policy": "pulse",
            "start": 5,
            "ramp": 5,
            "decay_start": 30,
            "end": 60,
            "ecsr_student_start": 10,
            "ictpd_weight": modes["ictpd_weight"],
            "ecsr_weight": modes["ecsr_weight"],
        }
        for k in ("ictpd_mode", "ecsr_mode", "policy"):
            _req_str(inn, k, inn_exp[k], errors, "summary.innovation")
        for k in ("start", "ramp", "decay_start", "end", "ecsr_student_start"):
            _req_int(inn, k, inn_exp[k], errors, "summary.innovation")
        for k in ("ictpd_weight", "ecsr_weight"):
            _req_num(inn, k, inn_exp[k], errors, "summary.innovation")

    if "ictpd_bank" in summary:
        sb = summary.get("ictpd_bank")
        cfg_mode = cfg.get("ictpd_mode", modes["ictpd"]) if isinstance(cfg, dict) else modes["ictpd"]
        if needs_ictpd_bank(cfg_mode):
            if not isinstance(sb, dict):
                errors.append("summary.ictpd_bank expected object for bank-using arm")
            else:
                sb_sha = sb.get("sha256")
                if not _is_sha256(sb_sha):
                    errors.append("summary.ictpd_bank.sha256 missing or not 64-hex")
                elif cfg_info.get("ictpd_bank_sha") and sb_sha.lower() != _norm_hex(cfg_info["ictpd_bank_sha"]):
                    errors.append("summary.ictpd_bank.sha256 does not match config.ictpd_bank_sha")
                sb_path = sb.get("path")
                cbank = cfg_info.get("ictpd_bank")
                if isinstance(cbank, dict) and cbank.get("path") and sb_path:
                    if not same_path(cbank["path"], sb_path):
                        errors.append("summary.ictpd_bank.path does not match config.ictpd_bank.path")
        else:
            if sb not in (None, {}, ""):
                errors.append("summary.ictpd_bank must be null for ictpd_mode=%s" % cfg_mode)
    else:
        warnings.append("summary.ictpd_bank missing")

    best_f1_for_name = best_f1
    bc = summary.get("best_checkpoint")
    info["best_checkpoint"] = None
    info["last_checkpoint"] = None
    info["ckpt_dir"] = None
    info["best_checkpoint_sha256"] = None
    info["sha_source"] = None
    if not isinstance(bc, str) or not bc.strip():
        errors.append("summary.best_checkpoint missing or empty")
    else:
        bp = Path(bc)
        info["best_checkpoint"] = str(bp)
        if not bp.is_file():
            errors.append("summary.best_checkpoint not found on disk: %s" % bp)
        else:
            if best_f1_for_name is not None:
                expected_name = "%s_best_F1=%.4f.pth" % (canonical, best_f1_for_name)
                if bp.name != expected_name:
                    errors.append("summary.best_checkpoint filename=%r expected %r" % (bp.name, expected_name))
            if bp.parent.name != canonical:
                errors.append("best checkpoint parent dir=%r expected canonical dataset %r" % (bp.parent.name, canonical))
            if bp.parent.parent.name != run:
                errors.append("best checkpoint run dir=%r expected run %r" % (bp.parent.parent.name, run))
            if bp.parent.parent.parent.name != VERSION:
                errors.append("best checkpoint version dir=%r expected %r" % (bp.parent.parent.parent.name, VERSION))
            last = bp.parent / "last.pth"
            info["last_checkpoint"] = str(last)
            info["ckpt_dir"] = str(bp.parent)
            if not last.is_file():
                errors.append("last.pth missing next to best checkpoint: %s" % last)
            actual = sha256_file(bp)
            info["best_checkpoint_sha256"] = actual
            rec = summary.get("best_checkpoint_sha256")
            if rec is None or rec == "":
                warnings.append("summary.best_checkpoint_sha256 missing; computed sha256 from best checkpoint file")
                info["sha_source"] = "computed"
            elif not _is_sha256(rec):
                errors.append("summary.best_checkpoint_sha256 not 64-hex")
            elif rec.lower() != actual:
                errors.append("summary.best_checkpoint_sha256 mismatch actual checkpoint sha256")
            else:
                if info["ckpt_dir"] is not None:
                    last_actual = sha256_file(last) if Path(last).is_file() else None
                    info["last_checkpoint_sha256"] = last_actual
                info["sha_source"] = "summary"

    if "csv" in summary:
        if not isinstance(summary.get("csv"), str) or not summary.get("csv", "").strip():
            errors.append("summary.csv missing/empty string")
    else:
        warnings.append("summary.csv missing")
    if "test_pending" in summary:
        if not isinstance(summary.get("test_pending"), bool):
            errors.append("summary.test_pending is not bool")
        elif summary.get("test_pending") is not True:
            warnings.append("summary.test_pending is false (final test may already be recorded)")
    else:
        errors.append("summary.test_pending missing")
    if "finished" in summary:
        if not isinstance(summary.get("finished"), str) or not summary.get("finished", "").strip():
            errors.append("summary.finished missing/empty")
    else:
        errors.append("summary.finished missing")
    return errors, warnings, info


def validate_run(entry, output_root, require_complexity=False):
    run = entry["run"]
    arm = entry["arm"]
    dskey = entry["dataset"]
    seed = entry["seed"]
    canonical = DATASETS[dskey]
    out_dir = Path(output_root) / VERSION / run / canonical
    result = {
        "run": run,
        "arm": arm,
        "dataset": dskey,
        "dataset_key": dskey,
        "canonical": canonical,
        "seed": seed,
        "status": "missing",
        "errors": [],
        "warnings": [],
        "out_dir": str(out_dir),
        "config_path": str(out_dir / "config.json"),
        "summary_path": str(out_dir / "summary.json"),
        "train_log_path": str(out_dir / "train_log.csv"),
        "config_sha256": None,
        "summary_sha256": None,
        "train_log_sha256": None,
        "best_f1": None,
        "best_val_f1": None,
        "best_f1_pp": None,
        "best_epoch": None,
        "best_iou": None,
        "best_val_iou": None,
        "best_iou_pp": None,
        "best_recall": None,
        "best_precision": None,
        "best_oa": None,
        "best_kappa": None,
        "recall": None,
        "precision": None,
        "oa": None,
        "kappa": None,
        "tail20": None,
        "tail20_pp": None,
        "drop": None,
        "drop_pp": None,
        "params_m": None,
        "flops_g": None,
        "train_params_m": None,
        "best_checkpoint": None,
        "best_checkpoint_sha256": None,
        "last_checkpoint": None,
        "last_checkpoint_sha256": None,
        "ckpt_dir": None,
        "split_fingerprints": None,
        "encoder_weights_sha256": None,
        "modes": ARM_MODES.get(arm),
        "config": None,
        "summary": None,
        "_csv_stats": None,
    }
    parsed, perr = parse_run_name(run)
    errors = result["errors"]
    warnings = result["warnings"]
    if perr:
        errors.append(perr)
    elif (
        parsed["arm"] != arm
        or parsed["dataset"] != dskey
        or parsed["seed"] != seed
        or parsed["run"] != run
    ):
        errors.append(
            "run entry metadata inconsistent with run name: arm=%s dataset=%s seed=%s run=%s"
            % (arm, dskey, seed, run)
        )
    if not out_dir.is_dir():
        result["status"] = "missing"
        result["errors"] = errors or ["run output directory missing: %s" % out_dir]
        return result

    required_files = {
        "config.json": out_dir / "config.json",
        "summary.json": out_dir / "summary.json",
        "train_log.csv": out_dir / "train_log.csv",
    }
    missing = [name for name, p in required_files.items() if not p.is_file()]
    if missing:
        result["status"] = "incomplete"
        result["errors"] = errors + ["missing required file: %s" % name for name in missing]
        return result

    cfg = None
    summary = None
    csv_stats = None
    try:
        with open(required_files["config.json"], "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        result["config_sha256"] = sha256_file(required_files["config.json"])
    except Exception as exc:
        errors.append("config.json parse failed: %s" % exc)
    try:
        with open(required_files["summary.json"], "r", encoding="utf-8") as fh:
            summary = json.load(fh)
        result["summary_sha256"] = sha256_file(required_files["summary.json"])
    except Exception as exc:
        errors.append("summary.json parse failed: %s" % exc)
    result["config"] = cfg if isinstance(cfg, dict) else None
    result["summary"] = summary if isinstance(summary, dict) else None
    try:
        result["train_log_sha256"] = sha256_file(required_files["train_log.csv"])
    except Exception as exc:
        errors.append("train_log.csv hash failed: %s" % exc)

    cfg_info = {}
    if cfg is not None:
        if isinstance(cfg, dict):
            c_errors, c_warnings, cfg_info = validate_config(cfg, run, arm, dskey, seed)
            errors.extend(c_errors)
            warnings.extend(c_warnings)
            result["split_fingerprints"] = cfg_info.get("fingerprints")
            result["encoder_weights_sha256"] = cfg_info.get("encoder_weights_sha256")
        else:
            errors.append("config.json must be a JSON object")

    csv_errors, csv_warnings, csv_stats = validate_train_log(
        required_files["train_log.csv"], run, canonical, seed
    )
    errors.extend(csv_errors)
    warnings.extend(csv_warnings)
    result["_csv_stats"] = csv_stats

    cfg_router_mode = "off"
    if isinstance(cfg, dict):
        cfg_router_mode = cfg.get(
            "router_mode", (ARM_MODES.get(arm) or {}).get("router", "off")
        )
        if cfg_router_mode not in ("off", "v3"):
            errors.append("config.router_mode=%r is not supported for Run3" % (cfg_router_mode,))
            cfg_router_mode = "off"
    comp_errors, comp_info, comp_warnings = validate_complexity(
        out_dir, require_complexity=require_complexity, router_mode=cfg_router_mode
    )
    errors.extend(comp_errors)
    warnings.extend(comp_warnings)
    result["complexity"] = comp_info
    result["config_router_mode"] = cfg_router_mode

    sum_info = {}
    if summary is not None:
        if isinstance(summary, dict):
            s_errors, s_warnings, sum_info = validate_summary(
                summary, run, arm, dskey, seed,
                cfg if isinstance(cfg, dict) else {},
                cfg_info, csv_stats, comp_info, out_dir,
            )
            errors.extend(s_errors)
            warnings.extend(s_warnings)
        else:
            errors.append("summary.json must be a JSON object")
    result["params_m"] = sum_info.get("params_m")
    result["flops_g"] = sum_info.get("flops_g")
    result["train_params_m"] = sum_info.get("train_params_m")
    result["best_checkpoint"] = sum_info.get("best_checkpoint")
    result["best_checkpoint_sha256"] = sum_info.get("best_checkpoint_sha256")
    result["last_checkpoint"] = sum_info.get("last_checkpoint")
    result["last_checkpoint_sha256"] = sum_info.get("last_checkpoint_sha256")
    result["ckpt_dir"] = sum_info.get("ckpt_dir")

    if csv_stats is not None and sum_info:
        best_epoch = sum_info.get("best_epoch")
        if best_epoch is not None and 0 <= best_epoch < len(csv_stats["f1"]):
            f1s = csv_stats["f1"]
            best_f1 = sum_info.get("best_f1")
            if best_f1 is None:
                best_f1 = f1s[best_epoch]
            tail20 = sum(f1s[-TAIL20_N:]) / float(TAIL20_N)
            drop = best_f1 - tail20
            best_iou = csv_stats["iou"][best_epoch]
            result["best_f1"] = best_f1
            result["best_val_f1"] = best_f1
            result["best_f1_pp"] = best_f1 * 100.0
            result["best_epoch"] = best_epoch
            result["best_iou"] = best_iou
            result["best_val_iou"] = best_iou
            result["best_iou_pp"] = best_iou * 100.0
            result["tail20"] = tail20
            result["tail20_pp"] = tail20 * 100.0
            result["drop"] = drop
            result["drop_pp"] = drop * 100.0
            for key in ("recall", "precision", "oa", "kappa"):
                v = csv_stats.get(key)
                val = v[best_epoch] if isinstance(v, list) and v[best_epoch] is not None else None
                result["best_" + key] = val
                result[key] = val
    result["status"] = "invalid" if errors else "complete"
    return result


def _safe_json(obj, limit=600):
    try:
        s = json.dumps(obj, ensure_ascii=True, default=str)
    except Exception:
        s = repr(obj)
    return s if len(s) <= limit else s[:limit] + "..."


# ---------------------------------------------------------------------------
# Diagnostics parsing and mechanism gates
# ---------------------------------------------------------------------------

def _iter_leaves(obj, path=(), depth=0, max_depth=8):
    if depth > max_depth:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, (dict, list)):
                yield from _iter_leaves(v, path + (kl,), depth + 1, max_depth)
            else:
                yield path, kl, v
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                yield from _iter_leaves(v, path + ("list%d" % idx,), depth + 1, max_depth)


def _path_text(path, key):
    return "_".join(list(path) + [str(key)])


def _nested_errors(obj, path=()):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl == "errors":
                if isinstance(v, list):
                    if len(v) > 0:
                        found.append(("%s.errors" % ".".join(path + (kl,)), v))
                elif v not in (None, "", {}, []):
                    found.append(("%s.errors" % ".".join(path + (kl,)), v))
            else:
                if isinstance(v, dict):
                    found.extend(_nested_errors(v, path + (kl,)))
                elif isinstance(v, list):
                    for idx, item in enumerate(v):
                        if isinstance(item, (dict, list)):
                            found.extend(_nested_errors(item, path + (kl, "list%d" % idx)))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                found.extend(_nested_errors(item, path + ("list%d" % idx,)))
    return found


def _pick_scalar(cands, label):
    """cands: list of (score, path, key, normalized_value_or_None)."""
    if not cands:
        return False, None, ["%s key missing" % label], []
    max_score = max(c[0] for c in cands)
    top = [c for c in cands if c[0] == max_score]
    keys = [_path_text(c[1], c[2]) for c in top]
    bad = [c for c in top if c[3] is None]
    if bad:
        return True, None, ["%s value invalid/null at keys %s" % (label, [_path_text(c[1], c[2]) for c in bad])], keys
    vals = []
    for c in top:
        v = c[3]
        if all(abs(v - u) > 1e-12 for u in vals):
            vals.append(v)
    if len(vals) > 1:
        return True, None, ["%s ambiguous across keys %s values %s" % (label, keys, vals)], keys
    return True, vals[0], [], keys


def _normalize_pct(key, value):
    kl = str(key).lower()
    if "pct" in kl or "percent" in kl or "%" in kl:
        return value / 100.0
    return value


def _ictpd_auroc_score(path, key):
    if "auroc" not in key and "auc" not in key:
        return None
    text = _path_text(path, key)
    toks = text.split("_")
    if "changed" not in toks and "changed" not in text:
        return None
    if "stable" in toks or "self" in toks or "gt" in toks or "gated" in toks or "label" in toks:
        return None
    if "raw" not in toks and "raw" not in key:
        return None
    if "excess" not in text:
        return None
    score = 0
    if "raw" in key:
        score += 20
    if "excess" in key:
        score += 20
    if "changed" in key:
        score += 10
    if key in (
        "changed_raw_excess_auroc",
        "raw_excess_auroc",
        "raw_excess_auroc_changed",
        "changed_raw_excess_auc",
    ):
        score += 30
    if "auroc" in key:
        score += 5
    return score


def _ictpd_coverage_score(path, key):
    if "coverage" not in key:
        return None
    text = _path_text(path, key)
    toks = text.split("_")
    if "changed" not in text:
        return None
    if "stable" in toks:
        return None
    if "gate" not in text:
        return None
    score = 0
    if "gate" in key:
        score += 20
    if "gate" in text:
        score += 10
    if "changed" in key:
        score += 5
    if "raw" in text:
        score -= 5
    if "evidence" in text:
        score -= 5
    return score


def _eval_ictpd_container(container, label):
    cands_auc = []
    cands_cov = []
    for path, key, val in _iter_leaves(container):
        if not _is_int(val) and not isinstance(val, float):
            continue
        fv = _as_num(val)
        if fv is None:
            continue
        sc = _ictpd_auroc_score(path, key)
        if sc is not None:
            cands_auc.append((sc, path, key, fv))
        sc = _ictpd_coverage_score(path, key)
        if sc is not None:
            cands_cov.append((sc, path, key, _normalize_pct(key, fv)))
    reasons = []
    metrics = {}
    keys = {}
    found_a, auc, errs, ks = _pick_scalar(cands_auc, "%s.changed_raw_excess_auroc" % label)
    keys["changed_raw_excess_auroc"] = ks
    if not found_a:
        reasons.extend(errs)
    else:
        if errs:
            reasons.extend(errs)
        elif auc is None or auc < 0.0 or auc > 1.0:
            reasons.append("%s changed_raw_excess_auroc=%r is invalid" % (label, auc))
        elif auc < ICTPD_AUROC_MIN - 1e-12:
            reasons.append("%s changed_raw_excess_auroc=%.6f < %.2f" % (label, auc, ICTPD_AUROC_MIN))
        metrics["changed_raw_excess_auroc"] = auc
    found_c, cov, errs, ks = _pick_scalar(cands_cov, "%s.changed_gate_coverage" % label)
    keys["changed_gate_coverage"] = ks
    if not found_c:
        reasons.extend(errs)
    else:
        if errs:
            reasons.extend(errs)
        elif cov is None or cov < 0.0 or cov > 1.0:
            reasons.append("%s changed_gate_coverage=%r is invalid" % (label, cov))
        elif cov < ICTPD_COVERAGE_MIN - 1e-12:
            reasons.append("%s changed_gate_coverage=%.6f < %.2f" % (label, cov, ICTPD_COVERAGE_MIN))
        metrics["changed_gate_coverage"] = cov
    return {"passed": len(reasons) == 0, "reasons": reasons, "metrics": metrics, "keys": keys, "label": label}


def eval_ictpd_section(ictpd):
    base_reasons = []
    if not isinstance(ictpd, dict):
        return {"passed": False, "reasons": ["diagnostics.ictpd missing or not an object"], "metrics": {}, "keys": {}}
    if ictpd.get("available") is False:
        base_reasons.append("diagnostics.ictpd.available is false")
    nerr = _nested_errors(ictpd)
    if nerr:
        base_reasons.append("diagnostics.ictpd.errors non-empty: %s" % _safe_json([x[1] for x in nerr]))
    scales = ictpd.get("scales")
    blocks = {}
    if isinstance(scales, dict):
        blocks = {str(k).lower(): v for k, v in scales.items() if isinstance(v, dict)}
    if blocks:
        reasons = list(base_reasons)
        per_scale = {}
        keys = {}
        any_failed = bool(base_reasons)
        for sname in ("stage2", "stage3"):
            if sname not in blocks:
                reasons.append("diagnostics.ictpd.scales.%s missing" % sname)
                any_failed = True
                continue
            res = _eval_ictpd_container(blocks[sname], "ictpd.scales.%s" % sname)
            per_scale[sname] = res["metrics"]
            keys[sname] = res["keys"]
            if not res["passed"]:
                any_failed = True
                reasons.extend("%s: %s" % (sname, x) for x in res["reasons"])
        return {
            "passed": (not any_failed) and len(reasons) == 0,
            "reasons": reasons,
            "metrics": {"mode": "per_scale", "per_scale": per_scale, "aggregated": None},
            "keys": keys,
        }
    container = None
    if isinstance(ictpd.get("summary"), dict):
        container = ictpd["summary"]
    elif isinstance(ictpd.get("aggregated"), dict):
        container = ictpd["aggregated"]
    else:
        container = ictpd
    res = _eval_ictpd_container(container, "ictpd.aggregated")
    reasons = list(base_reasons) + res["reasons"]
    return {
        "passed": len(reasons) == 0 and res["passed"],
        "reasons": reasons,
        "metrics": {"mode": "aggregated", "per_scale": None, "aggregated": res["metrics"]},
        "keys": res["keys"],
    }


def _norm_ecsr_key(key):
    k = str(key).lower()
    changed = True
    while changed:
        changed = False
        for pref in ("e2_", "ecsr_"):
            if k.startswith(pref):
                k = k[len(pref):]
                changed = True
    return k


def _ecsr_precision_score(path, key):
    nk = _norm_ecsr_key(key)
    text = _path_text(path, key)
    if nk in (
        "accepted_precision",
        "accepted_precision_rate",
        "val_accepted_precision",
        "val_accepted_precision_rate",
        "precision_accepted",
    ):
        return 100
    if "precision" in nk and ("accepted" in text or "gate" in text or "repair" in text):
        if "accepted" in text:
            return 80
        return 60
    return None


def _ecsr_net_gain_score(path, key):
    nk = _norm_ecsr_key(key)
    if "net_gain" in nk:
        if nk in ("net_gain", "net_gain_n", "net_gain_pixels", "net_gain_count", "net_gain_px"):
            return 100
        if "rate" not in nk and "pct" not in nk and "percent" not in nk:
            return 80
    return None


def _ecsr_damage_score(path, key, which):
    nk = _norm_ecsr_key(key)
    text = _path_text(path, key)
    aliases = {
        "fg": ("damage_fg_rate", "fg_damage_rate", "damage_rate_fg", "val_damage_fg_rate"),
        "bg": ("damage_bg_rate", "bg_damage_rate", "damage_rate_bg", "val_damage_bg_rate"),
    }[which]
    if nk in aliases:
        return 100
    if which == "fg":
        if ("damage_fg" in nk or "fg_damage" in nk) and "rate" in nk:
            return 80
        if ("damage_fg" in text or "fg_damage" in text) and "rate" in text:
            return 60
    else:
        if ("damage_bg" in nk or "bg_damage" in nk) and "rate" in nk:
            return 80
        if ("damage_bg" in text or "bg_damage" in text) and "rate" in text:
            return 60
    return None


def _ecsr_struct_cov_score(path, key):
    nk = _norm_ecsr_key(key)
    text = _path_text(path, key)
    if nk in (
        "structural_coverage",
        "struct_coverage",
        "structural_coverage_rate",
        "structure_coverage",
        "val_structural_coverage",
    ):
        return 100
    if ("structural" in nk or "struct" in nk) and "coverage" in nk:
        return 80
    if "coverage" in nk and ("structural" in text or "struct" in text):
        return 60
    return None


def _select_ecsr_metric(leaves, label, classifier, pct=False, allow_negative=False):
    cands = []
    for path, key, val in leaves:
        sc = classifier(path, key)
        if sc is None:
            continue
        fv = _as_num(val)
        if fv is not None and pct:
            fv = _normalize_pct(key, fv)
        cands.append((sc, path, key, fv))
    if not cands:
        return False, None, ["ecsr.%s key missing" % label], []
    max_score = max(c[0] for c in cands)
    top = [c for c in cands if c[0] == max_score]
    keys = [_path_text(c[1], c[2]) for c in top]
    if any(c[3] is None for c in top):
        return True, None, ["ecsr.%s value invalid/null at keys %s" % (label, keys)], keys
    vals = []
    for c in top:
        v = c[3]
        if all(abs(v - u) > 1e-12 for u in vals):
            vals.append(v)
    if len(vals) > 1:
        return True, None, ["ecsr.%s ambiguous across keys %s values %s" % (label, keys, vals)], keys
    return True, vals[0], [], keys


def _find_exact_counts(leaves, names):
    """Find unique numeric leaf whose normalized key is in names. Returns (found, value, keys, errors)."""
    cands = []
    for path, key, val in leaves:
        nk = _norm_ecsr_key(key)
        if nk not in names:
            continue
        fv = _as_num(val)
        cands.append((fv, _path_text(path, key)))
    if not cands:
        return False, None, [], []
    if any(c[0] is None for c in cands):
        return True, None, [c[1] for c in cands], ["count key non-numeric: %s" % [c[1] for c in cands if c[0] is None]]
    vals = []
    for c in cands:
        if all(abs(c[0] - u) > 1e-12 for u in vals):
            vals.append(c[0])
    if len(vals) > 1:
        return True, None, [c[1] for c in cands], ["ambiguous count keys %s values %s" % ([c[1] for c in cands], vals)]
    return True, vals[0], [c[1] for c in cands], []


def eval_ecsr_section(ecsr):
    if not isinstance(ecsr, dict):
        return {"passed": False, "reasons": ["diagnostics.ecsr missing or not an object"], "metrics": {}, "keys": {}}
    reasons = []
    if ecsr.get("available") is False:
        reasons.append("diagnostics.ecsr.available is false")
    nerr = _nested_errors(ecsr)
    if nerr:
        reasons.append("diagnostics.ecsr.errors non-empty: %s" % _safe_json([x[1] for x in nerr]))
    leaves = list(_iter_leaves(ecsr))
    metrics = {}
    keys = {}
    derivations = {}

    # accepted precision (must be reported, not inferred)
    found, val, errs, ks = _select_ecsr_metric(leaves, "accepted_precision", _ecsr_precision_score, pct=True)
    keys["accepted_precision"] = ks
    if not found:
        reasons.extend(errs)
    elif errs:
        reasons.extend(errs)
        metrics["accepted_precision"] = None
    else:
        metrics["accepted_precision"] = val
        if val < 0.0 or val > 1.0:
            reasons.append("ecsr.accepted_precision=%r invalid (not in [0,1])" % (val,))
        elif val < ECSR_PRECISION_MIN - 1e-12:
            reasons.append("ecsr.accepted_precision=%.6f < %.2f" % (val, ECSR_PRECISION_MIN))

    # net gain
    found, val, errs, ks = _select_ecsr_metric(leaves, "net_gain", _ecsr_net_gain_score, pct=False)
    if not found:
        ffound, fval, fkeys, ferrs = _find_exact_counts(leaves, {"fixed_n", "fixed", "fixed_pixels"})
        dfound, dval, dkeys, derrs = _find_exact_counts(leaves, {"damaged_n", "damaged", "damaged_pixels"})
        if ffound and dfound and fval is not None and dval is not None:
            val = fval - dval
            metrics["net_gain"] = val
            keys["net_gain"] = {"fixed": fkeys, "damaged": dkeys}
            derivations["net_gain"] = "fixed - damaged"
            if not (val > 0):
                reasons.append("ecsr.net_gain=%.6f (derived fixed-damaged) <= 0" % val)
        else:
            reasons.extend(errs)
            if ferrs:
                reasons.extend(ferrs)
            if derrs:
                reasons.extend(derrs)
            metrics["net_gain"] = None
    elif errs:
        reasons.extend(errs)
        metrics["net_gain"] = None
    else:
        metrics["net_gain"] = val
        keys["net_gain"] = ks
        if not (val > 0):
            reasons.append("ecsr.net_gain=%.6f <= 0" % val)

    # damage fg rate
    found, val, errs, ks = _select_ecsr_metric(leaves, "damage_fg_rate", lambda p, k: _ecsr_damage_score(p, k, "fg"), pct=True)
    if not found:
        nfound, nval, nkeys, nerrs = _find_exact_counts(leaves, {"damage_fg_n", "fg_damage_n"})
        cfound, cval, ckeys, cerrs = _find_exact_counts(leaves, {"correct_fg_n", "fg_correct_n", "correct_fg"})
        if nfound and cfound and nval is not None and cval is not None and cval > 0:
            val = nval / cval
            metrics["damage_fg_rate"] = val
            keys["damage_fg_rate"] = {"numerator": nkeys, "denominator": ckeys}
            derivations["damage_fg_rate"] = "damage_fg_n / correct_fg_n"
            if val > ECSR_DAMAGE_RATE_MAX + 1e-12:
                reasons.append("ecsr.damage_fg_rate=%.6f (derived) > %.3f" % (val, ECSR_DAMAGE_RATE_MAX))
        else:
            if not (nfound and cfound and nval is not None and cval is not None and cval == 0):
                reasons.extend(errs if not nfound or not cfound else ["ecsr.damage_fg_rate empty denominator"])
            else:
                reasons.append("ecsr.damage_fg_rate empty denominator (null)")
            if nerrs:
                reasons.extend(nerrs)
            if cerrs:
                reasons.extend(cerrs)
            metrics["damage_fg_rate"] = None
    elif errs:
        reasons.extend(errs)
        metrics["damage_fg_rate"] = None
    else:
        metrics["damage_fg_rate"] = val
        keys["damage_fg_rate"] = ks
        if val < 0.0 or val > 1.0:
            reasons.append("ecsr.damage_fg_rate=%r invalid" % (val,))
        elif val > ECSR_DAMAGE_RATE_MAX + 1e-12:
            reasons.append("ecsr.damage_fg_rate=%.6f > %.3f" % (val, ECSR_DAMAGE_RATE_MAX))

    # damage bg rate
    found, val, errs, ks = _select_ecsr_metric(leaves, "damage_bg_rate", lambda p, k: _ecsr_damage_score(p, k, "bg"), pct=True)
    if not found:
        nfound, nval, nkeys, nerrs = _find_exact_counts(leaves, {"damage_bg_n", "bg_damage_n"})
        cfound, cval, ckeys, cerrs = _find_exact_counts(leaves, {"correct_bg_n", "bg_correct_n", "correct_bg"})
        if nfound and cfound and nval is not None and cval is not None and cval > 0:
            val = nval / cval
            metrics["damage_bg_rate"] = val
            keys["damage_bg_rate"] = {"numerator": nkeys, "denominator": ckeys}
            derivations["damage_bg_rate"] = "damage_bg_n / correct_bg_n"
            if val > ECSR_DAMAGE_RATE_MAX + 1e-12:
                reasons.append("ecsr.damage_bg_rate=%.6f (derived) > %.3f" % (val, ECSR_DAMAGE_RATE_MAX))
        else:
            if not (nfound and cfound and nval is not None and cval is not None and cval == 0):
                reasons.extend(errs if not nfound or not cfound else ["ecsr.damage_bg_rate empty denominator"])
            else:
                reasons.append("ecsr.damage_bg_rate empty denominator (null)")
            if nerrs:
                reasons.extend(nerrs)
            if cerrs:
                reasons.extend(cerrs)
            metrics["damage_bg_rate"] = None
    elif errs:
        reasons.extend(errs)
        metrics["damage_bg_rate"] = None
    else:
        metrics["damage_bg_rate"] = val
        keys["damage_bg_rate"] = ks
        if val < 0.0 or val > 1.0:
            reasons.append("ecsr.damage_bg_rate=%r invalid" % (val,))
        elif val > ECSR_DAMAGE_RATE_MAX + 1e-12:
            reasons.append("ecsr.damage_bg_rate=%.6f > %.3f" % (val, ECSR_DAMAGE_RATE_MAX))

    # structural coverage
    found, val, errs, ks = _select_ecsr_metric(leaves, "structural_coverage", _ecsr_struct_cov_score, pct=True)
    if not found:
        ffound, fval, fkeys, ferrs = _find_exact_counts(
            leaves, {"structural_fixed_n", "struct_fixed_n", "structural_fixed", "struct_fixed"}
        )
        afound, aval, akeys, aerrs = _find_exact_counts(leaves, {"add_n", "add"})
        rfound, rval, rkeys, rerrs = _find_exact_counts(leaves, {"remove_n", "remove"})
        if ffound and afound and rfound and fval is not None and aval is not None and rval is not None:
            denom = aval + rval
            if denom > 0:
                val = fval / denom
                metrics["structural_coverage"] = val
                keys["structural_coverage"] = {"numerator": fkeys, "add": akeys, "remove": rkeys}
                derivations["structural_coverage"] = "structural_fixed_n / (add_n + remove_n)"
                if val < ECSR_STRUCT_COV_MIN - 1e-12:
                    reasons.append("ecsr.structural_coverage=%.6f (derived) < %.3f" % (val, ECSR_STRUCT_COV_MIN))
            else:
                reasons.append("ecsr.structural_coverage empty denominator (null)")
                metrics["structural_coverage"] = None
        else:
            reasons.extend(errs)
            for x in (ferrs, aerrs, rerrs):
                reasons.extend(x)
            metrics["structural_coverage"] = None
    elif errs:
        reasons.extend(errs)
        metrics["structural_coverage"] = None
    else:
        metrics["structural_coverage"] = val
        keys["structural_coverage"] = ks
        if val < 0.0 or val > 1.0:
            reasons.append("ecsr.structural_coverage=%r invalid" % (val,))
        elif val < ECSR_STRUCT_COV_MIN - 1e-12:
            reasons.append("ecsr.structural_coverage=%.6f < %.3f" % (val, ECSR_STRUCT_COV_MIN))

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "metrics": metrics,
        "keys": keys,
        "derivations": derivations,
    }


def _diag_gate(applicable, passed, reasons, metrics=None, keys=None):
    return {
        "applicable": bool(applicable),
        "pass": bool(passed) if applicable else None,
        "reasons": list(reasons),
        "metrics": metrics or {},
        "keys": keys or {},
    }


def _empty_diag_result(kind, path, status, errors, modes):
    gates = {}
    for mech in ("ictpd", "ecsr"):
        app = modes[mech] != "off"
        reason = errors if app else ["mode off (not applicable)"]
        gates[mech] = _diag_gate(app, False if app else None, reason)
    return {
        "kind": kind,
        "path": str(path),
        "exists": Path(path).is_file(),
        "status": status,
        "errors": list(errors),
        "warnings": [],
        "epoch": None,
        "main_f1": None,
        "sha256": None,
        "mechanism_gates": gates,
        "note": None,
    }


def _diag_public(res):
    return {
        "kind": res.get("kind"),
        "path": res.get("path"),
        "exists": res.get("exists"),
        "status": res.get("status"),
        "errors": list(res.get("errors", [])),
        "warnings": list(res.get("warnings", [])),
        "epoch": res.get("epoch"),
        "main_f1": res.get("main_f1"),
        "sha256": res.get("sha256"),
        "note": res.get("note"),
        "mechanism_gates": res.get("mechanism_gates"),
        "subset": res.get("subset"),
        "epoch_key": res.get("epoch_key"),
    }


def _diag_epoch_entries(diag):
    """Return [(epoch_key, entry)] for a diagnose_v3 result document."""
    epochs = diag.get("epochs")
    if isinstance(epochs, dict) and epochs:
        out = []
        for key, entry in epochs.items():
            if isinstance(entry, dict):
                out.append((str(key), entry))
        if out:
            return out
    # Flat single-epoch fallback (diagnostics produced without an epochs map).
    if isinstance(diag.get("main"), dict):
        return [("", diag)]
    return []


def _validate_v3_diag_entry(r, kind, diag, out_dir, exp_epoch, exp_ckpt, exp_sha, errors, warnings):
    """Validate a run3-diagnostics-1 document for one run.

    Returns (info, checkpoint_epoch, main_f1) where info carries the
    mechanism gates and selected subset metadata.  All errors are appended to
    ``errors`` (the caller derives the status from that list).
    """
    arm = r["arm"]
    modes = ARM_MODES[arm]
    canonical = DATASETS[r["dataset"]]
    errs = []

    if diag.get("version") != DIAGNOSTIC_SCHEMA_VERSION:
        errs.append(
            "diagnostics.version=%r expected %r"
            % (diag.get("version"), DIAGNOSTIC_SCHEMA_VERSION)
        )
    if diag.get("round") != ROUND:
        errs.append("diagnostics.round=%r expected %r" % (diag.get("round"), ROUND))
    if diag.get("run") != r["run"]:
        errs.append("diagnostics.run=%r does not match %r" % (diag.get("run"), r["run"]))
    dds = diag.get("dataset")
    try:
        dds_key = canonical_to_key(dds)
    except ToolError:
        dds_key = None
    if dds_key != r["dataset"]:
        errs.append(
            "diagnostics.dataset=%r (canonical %r) does not match %r"
            % (dds, DATASETS.get(dds_key), canonical)
        )
    if diag.get("split") != "val":
        errs.append("diagnostics.split=%r expected 'val' (never test/train)" % (diag.get("split"),))
    derrs = diag.get("errors")
    if isinstance(derrs, list):
        if derrs:
            errs.append("diagnostics.errors non-empty: %s" % "; ".join(str(x) for x in derrs[:5]))
    elif derrs is not None:
        errs.append("diagnostics.errors must be a list")

    cfg = diag.get("config")
    if not isinstance(cfg, dict):
        errs.append("diagnostics.config missing or not an object")
    else:
        if cfg.get("seed") != r["seed"]:
            errs.append("diagnostics.config.seed=%r != run seed %r" % (cfg.get("seed"), r["seed"]))
        if cfg.get("protocol") != PROTOCOL:
            errs.append(
                "diagnostics.config.protocol=%r expected %r" % (cfg.get("protocol"), PROTOCOL)
            )
        if cfg.get("version") != VERSION:
            errs.append("diagnostics.config.version=%r expected %r" % (cfg.get("version"), VERSION))
        if cfg.get("impl_version") != EXPECTED_IMPL_VERSION:
            errs.append(
                "diagnostics.config.impl_version=%r expected %r"
                % (cfg.get("impl_version"), EXPECTED_IMPL_VERSION)
            )
        if cfg.get("tfm_mode") != "diff_mean":
            errs.append("diagnostics.config.tfm_mode=%r expected 'diff_mean'" % (cfg.get("tfm_mode"),))
        for cfg_key, mode_key in (
            ("router_mode", "router"),
            ("ictpd_mode", "ictpd"),
            ("ecsr_mode", "ecsr"),
        ):
            got = cfg.get(cfg_key)
            if got != modes[mode_key]:
                errs.append(
                    "diagnostics.config.%s=%r does not match arm %s mode %r"
                    % (cfg_key, got, arm, modes[mode_key])
                )
        cfg_sha = cfg.get("sha256")
        if cfg_sha is not None and not _is_sha256(cfg_sha):
            errs.append("diagnostics.config.sha256 is not 64-hex")
        elif cfg_sha is not None and r.get("config_sha256"):
            if cfg_sha.lower() != str(r["config_sha256"]).lower():
                errs.append(
                    "diagnostics.config.sha256=%s does not match run config sha256=%s"
                    % (cfg_sha, r["config_sha256"])
                )

    entries = _diag_epoch_entries(diag)
    if not entries:
        errs.append("diagnostics has no evaluated epoch entries (error/incomplete stub?)")

    selected = None
    if entries:
        if exp_sha:
            for key, ent in entries:
                ck = ent.get("checkpoint")
                if isinstance(ck, dict) and str(ck.get("sha256", "")).lower() == exp_sha.lower():
                    selected = (key, ent)
                    break
        if selected is None and exp_ckpt:
            for key, ent in entries:
                ck = ent.get("checkpoint")
                if isinstance(ck, dict) and isinstance(ck.get("path"), str) and same_path(ck["path"], exp_ckpt):
                    selected = (key, ent)
                    break
        if selected is None and exp_epoch is not None:
            for key, ent in entries:
                ck = ent.get("checkpoint")
                ep = ck.get("epoch") if isinstance(ck, dict) else None
                if key == str(exp_epoch) or ep == exp_epoch:
                    selected = (key, ent)
                    break
        if selected is None and exp_epoch is None:
            ref = None
            summ = diag.get("summary")
            if isinstance(summ, dict):
                ref = summ.get("reference_epoch")
            emap = dict(entries)
            if ref is not None and str(ref) in emap:
                selected = (str(ref), emap[str(ref)])
            else:
                selected = entries[0]
        if selected is None:
            errs.append(
                "diagnostics has no epoch entry for expected %s checkpoint/epoch %r"
                % (kind, exp_epoch)
            )

    gates = {}
    ck_epoch = None
    main_f1 = None
    subset_public = None
    epoch_key = None
    if selected is not None:
        key, entry = selected
        epoch_key = key or None

        # --- checkpoint identity ---
        ck = entry.get("checkpoint")
        if not isinstance(ck, dict):
            errs.append("diagnostics checkpoint metadata missing")
        else:
            path = ck.get("path")
            sha = ck.get("sha256")
            ep = ck.get("epoch")
            if not isinstance(path, str) or not path:
                errs.append("diagnostics.checkpoint.path missing")
            else:
                if exp_ckpt and not same_path(path, exp_ckpt):
                    errs.append(
                        "diagnostics checkpoint path=%r does not match expected %r"
                        % (path, exp_ckpt)
                    )
                if Path(path).is_file():
                    actual = sha256_file(path)
                    if _is_sha256(sha) and actual.lower() != sha.lower():
                        errs.append(
                            "diagnostics checkpoint sha256=%s does not match file %s"
                            % (sha, actual)
                        )
                        if exp_sha and exp_sha.lower() != actual.lower():
                            errs.append(
                                "diagnostics checkpoint file sha256=%s != expected %s"
                                % (actual, exp_sha)
                            )
                else:
                    warnings.append("diagnostics checkpoint path not present locally: %s" % path)
            if not _is_sha256(sha):
                errs.append("diagnostics.checkpoint.sha256 missing or not 64-hex")
            elif exp_sha and sha.lower() != exp_sha.lower():
                errs.append(
                    "diagnostics.checkpoint.sha256=%s != expected %s" % (sha, exp_sha)
                )
            if not _is_int(ep) or not (0 <= ep < EXPECTED_EPOCHS):
                errs.append("diagnostics.checkpoint.epoch=%r is not a valid epoch" % (ep,))
            else:
                ck_epoch = ep
                if exp_epoch is not None and ep != exp_epoch:
                    errs.append(
                        "diagnostics checkpoint epoch=%r != expected %r" % (ep, exp_epoch)
                    )
                if key and key != str(ep):
                    errs.append(
                        "diagnostics epochs key=%r does not match checkpoint epoch=%r" % (key, ep)
                    )

        # --- subset / sample-set fingerprint ---
        sub = entry.get("subset")
        val_lines = None
        fps = r.get("split_fingerprints")
        if isinstance(fps, dict):
            vent = fps.get("val")
            if isinstance(vent, dict) and _is_int(vent.get("lines")):
                val_lines = vent["lines"]
        smode = None
        ssize = None
        if not isinstance(sub, dict):
            errs.append("diagnostics.subset missing")
        else:
            smode = sub.get("mode")
            ssize = sub.get("size")
            sseed = sub.get("seed")
            sfp = sub.get("fingerprint")
            if smode not in ("fixed_subset", "full_val"):
                errs.append("diagnostics.subset.mode=%r is not fixed_subset/full_val" % (smode,))
            if not _is_int(ssize) or ssize <= 0:
                errs.append("diagnostics.subset.size=%r must be a positive integer" % (ssize,))
            if not _is_int(sseed):
                errs.append("diagnostics.subset.seed=%r must be an integer" % (sseed,))
            elif sseed != 42:
                errs.append("diagnostics.subset.seed=%r must be the registered 42" % (sseed,))
            if not _is_sha256(sfp):
                errs.append("diagnostics.subset.fingerprint missing or not 64-hex")
            if val_lines is not None and _is_int(ssize) and ssize > 0:
                if smode == "full_val" and ssize != val_lines:
                    errs.append(
                        "diagnostics full_val subset.size=%d != val lines %d" % (ssize, val_lines)
                    )
                elif smode == "fixed_subset" and ssize != min(SUBSET_SIZE_DEFAULT, val_lines):
                    errs.append(
                        "diagnostics fixed_subset size=%d != registered %d"
                        % (ssize, min(SUBSET_SIZE_DEFAULT, val_lines))
                    )
            if isinstance(sfp, str) and _is_sha256(sfp):
                subset_public = {
                    "mode": smode,
                    "size": ssize if _is_int(ssize) else None,
                    "seed": sseed if _is_int(sseed) else None,
                    "fingerprint": sfp,
                }

        # --- main metrics / denominator checks ---
        main = entry.get("main")
        if not isinstance(main, dict):
            errs.append("diagnostics.main missing")
        else:
            mets = main.get("metrics")
            if not isinstance(mets, dict):
                errs.append("diagnostics.main.metrics missing")
            else:
                for mkey in ("recall", "precision", "oa", "f1", "iou", "kappa"):
                    val = _as_num(mets.get(mkey))
                    if val is None:
                        errs.append("diagnostics.main.metrics.%s missing or not finite" % mkey)
                    elif mkey != "kappa" and (val < -1e-9 or val > 1.0 + 1e-9):
                        errs.append("diagnostics.main.metrics.%s=%r out of [0,1]" % (mkey, val))
                main_f1 = _as_num(mets.get("f1"))
            num_images = main.get("num_images")
            if not _is_int(num_images) or num_images <= 0:
                errs.append("diagnostics.main.num_images must be a positive integer")
            else:
                if _is_int(ssize) and num_images != ssize:
                    errs.append(
                        "diagnostics.main.num_images=%d != subset.size=%d" % (num_images, ssize)
                    )
                if smode == "full_val" and val_lines is not None and num_images != val_lines:
                    errs.append(
                        "diagnostics full_val num_images=%d != val lines %d" % (num_images, val_lines)
                    )
                total_pixels = main.get("total_pixels")
                if not _is_int(total_pixels) or total_pixels <= 0:
                    errs.append("diagnostics.main.total_pixels must be a positive integer")
                elif total_pixels > num_images * EXPECTED_CROP_SIZE * EXPECTED_CROP_SIZE:
                    errs.append(
                        "diagnostics.main.total_pixels=%d exceeds num_images*crop^2=%d"
                        % (total_pixels, num_images * EXPECTED_CROP_SIZE * EXPECTED_CROP_SIZE)
                    )

        # --- mode inside entry ---
        emode = entry.get("mode")
        if emode is None:
            emode = diag.get("mode")
        if not isinstance(emode, dict):
            errs.append("diagnostics mode metadata missing")
        else:
            for cfg_key, mode_key in (
                ("router_mode", "router"),
                ("ictpd_mode", "ictpd"),
                ("ecsr_mode", "ecsr"),
            ):
                got = emode.get(cfg_key)
                if got is not None and got != modes[mode_key]:
                    errs.append(
                        "diagnostics.mode.%s=%r does not match arm %s mode %r"
                        % (cfg_key, got, arm, modes[mode_key])
                    )

        # --- mechanism gates (direct run3-diagnostics-1 fields) ---
        for mech, mode_key in (("ictpd", "ictpd"), ("ecsr", "ecsr")):
            applicable = modes[mode_key] != "off"
            if not applicable:
                gates[mech] = _diag_gate(False, None, ["mode off (not applicable)"], {}, {})
                continue
            reasons = []
            metrics = {}
            keys = {}
            section = entry.get(mech)
            if not isinstance(section, dict):
                reasons.append("diagnostics.%s section missing" % mech)
                gates[mech] = _diag_gate(True, False, reasons, metrics, keys)
                continue
            serrs = section.get("errors")
            if isinstance(serrs, list) and serrs:
                reasons.append(
                    "%s.errors non-empty: %s" % (mech, "; ".join(str(x) for x in serrs[:5]))
                )
            if section.get("available") is False:
                reasons.append("%s not available: %s" % (mech, _safe_json(section.get("reason"))))
            gate = section.get("mechanism_gate")
            if not isinstance(gate, dict):
                reasons.append("%s.mechanism_gate missing" % mech)
                gates[mech] = _diag_gate(True, False, reasons, metrics, keys)
                continue
            if mech == "ictpd":
                au = _as_num(gate.get("raw_excess_auroc"))
                cov = _as_num(gate.get("effective_weight_coverage"))
                chg = _as_num(gate.get("effective_change_weight_fraction"))
                if au is None:
                    reasons.append("ictpd.raw_excess_auroc missing or not finite")
                elif au < 0.0 or au > 1.0:
                    reasons.append("ictpd.raw_excess_auroc=%r out of [0,1]" % (au,))
                elif au < ICTPD_AUROC_MIN - 1e-12:
                    reasons.append("ictpd.raw_excess_auroc=%.6f < %.2f" % (au, ICTPD_AUROC_MIN))
                cov_ok = False
                if cov is not None:
                    if cov < 0.0 or cov > 1.0:
                        reasons.append("ictpd.effective_weight_coverage=%r out of [0,1]" % (cov,))
                    elif cov >= ICTPD_COVERAGE_MIN - 1e-12:
                        cov_ok = True
                if chg is not None:
                    if chg < 0.0 or chg > 1.0:
                        reasons.append(
                            "ictpd.effective_change_weight_fraction=%r out of [0,1]" % (chg,)
                        )
                    elif chg >= ICTPD_CHANGE_WEIGHT_MIN - 1e-12:
                        cov_ok = True
                if not cov_ok:
                    reasons.append(
                        "ictpd effective coverage near zero (coverage=%r, change_weight_fraction=%r, threshold=%.2f)"
                        % (cov, chg, ICTPD_COVERAGE_MIN)
                    )
                metrics = {
                    "raw_excess_auroc": au,
                    "effective_weight_coverage": cov,
                    "effective_change_weight_fraction": chg,
                }
                keys = {"source": "epochs[%s].ictpd.mechanism_gate" % key}
                declared_pass = gate.get("pass")
            else:
                raw = section.get("summary") if isinstance(section.get("summary"), dict) else {}
                raw_acc = raw.get("raw_accepted") if isinstance(raw.get("raw_accepted"), dict) else {}
                damage = raw.get("damage") if isinstance(raw.get("damage"), dict) else {}
                vals = gate.get("values") if isinstance(gate.get("values"), dict) else {}
                precision = _as_num(vals.get("raw_precision", raw_acc.get("precision")))
                net_gain = _as_num(vals.get("net_gain", raw_acc.get("net_gain")))
                fg = _as_num(vals.get("fg_damage_rate", damage.get("fg_damage_rate")))
                bg = _as_num(vals.get("bg_damage_rate", damage.get("bg_damage_rate")))
                cov = _as_num(vals.get("structural_coverage", raw_acc.get("structural_coverage")))
                checks = {
                    "raw_precision": precision is not None
                    and 0.0 <= precision <= 1.0
                    and precision >= ECSR_PRECISION_MIN - 1e-12,
                    "net_gain": net_gain is not None and net_gain > EPS,
                    "fg_damage": fg is not None and 0.0 <= fg <= 1.0
                    and fg <= ECSR_DAMAGE_RATE_MAX + 1e-12,
                    "bg_damage": bg is not None and 0.0 <= bg <= 1.0
                    and bg <= ECSR_DAMAGE_RATE_MAX + 1e-12,
                    "structural_coverage": cov is not None and 0.0 <= cov <= 1.0
                    and cov >= ECSR_STRUCT_COV_MIN - 1e-12,
                }
                if not checks["raw_precision"]:
                    reasons.append(
                        "ecsr raw accepted precision %r < %.2f" % (precision, ECSR_PRECISION_MIN)
                    )
                if not checks["net_gain"]:
                    reasons.append("ecsr net_gain=%r is not > 0" % (net_gain,))
                if not checks["fg_damage"]:
                    reasons.append(
                        "ecsr fg_damage_rate=%r > %.3f" % (fg, ECSR_DAMAGE_RATE_MAX)
                    )
                if not checks["bg_damage"]:
                    reasons.append(
                        "ecsr bg_damage_rate=%r > %.3f" % (bg, ECSR_DAMAGE_RATE_MAX)
                    )
                if not checks["structural_coverage"]:
                    reasons.append(
                        "ecsr structural_coverage=%r < %.2f" % (cov, ECSR_STRUCT_COV_MIN)
                    )
                metrics = {
                    "raw_precision": precision,
                    "net_gain": net_gain,
                    "fg_damage_rate": fg,
                    "bg_damage_rate": bg,
                    "structural_coverage": cov,
                    "checks": checks,
                }
                keys = {"source": "epochs[%s].ecsr.mechanism_gate" % key}
                declared_pass = gate.get("pass")
            if declared_pass is not True:
                greasons = gate.get("reasons")
                if isinstance(greasons, list) and greasons:
                    reasons.extend(str(x) for x in greasons)
                else:
                    reasons.append("%s mechanism_gate.pass is not true" % mech)
            gates[mech] = _diag_gate(True, len(reasons) == 0, reasons, metrics, keys)

    if errs:
        errors.extend(errs)
        for mech, gate in gates.items():
            if gate.get("applicable") and gate.get("pass"):
                gate["pass"] = False
                gate["reasons"].extend("diagnostics invalid/failed: %s" % e for e in errs[:5])
    if not gates:
        gates = {
            mech: _diag_gate(
                modes[mode_key] != "off",
                False if modes[mode_key] != "off" else None,
                errs if modes[mode_key] != "off" else ["mode off (not applicable)"],
            )
            for mech, mode_key in (("ictpd", "ictpd"), ("ecsr", "ecsr"))
        }
    return {"gates": gates, "subset": subset_public, "epoch_key": epoch_key}, ck_epoch, main_f1


def validate_diagnostics_file(r, kind):
    """Validate diagnostics_val_<kind>.json against diagnose_v3 schema (run3-diagnostics-1)."""
    arm = r["arm"]
    modes = ARM_MODES[arm]
    canonical = DATASETS[r["dataset"]]
    out_dir = Path(r["out_dir"])
    path = out_dir / ("diagnostics_val_%s.json" % kind)
    if not path.is_file():
        return _empty_diag_result(
            kind, path, "missing", ["diagnostics_val_%s.json missing at %s" % (kind, path)], modes
        )
    try:
        with open(path, "r", encoding="utf-8") as fh:
            diag = json.load(fh)
    except Exception as exc:
        return _empty_diag_result(kind, path, "invalid", ["diagnostics JSON parse failed: %s" % exc], modes)
    if not isinstance(diag, dict):
        return _empty_diag_result(kind, path, "invalid", ["diagnostics JSON must be an object"], modes)
    if not any(k in diag for k in ("epochs", "main", "checkpoint")):
        # e.g. the 692-byte failure stub emitted on exception by diagnose tools
        return _empty_diag_result(
            kind,
            path,
            "invalid",
            [
                "diagnostics is an error/incomplete stub (missing epochs/checkpoint/main): %s"
                % _safe_json({k: diag.get(k) for k in ("version", "round", "errors") if k in diag})
            ],
            modes,
        )

    errors = []
    warnings = []
    if kind == "best":
        exp_epoch = r.get("best_epoch")
        exp_ckpt = r.get("best_checkpoint")
        exp_sha = r.get("best_checkpoint_sha256")
    else:
        exp_epoch = EXPECTED_EPOCHS - 1
        exp_ckpt = r.get("last_checkpoint")
        if not exp_ckpt and r.get("ckpt_dir"):
            exp_ckpt = str(Path(r["ckpt_dir"]) / "last.pth")
        exp_sha = r.get("last_checkpoint_sha256")
        if exp_ckpt and Path(exp_ckpt).is_file() and not exp_sha:
            exp_sha = sha256_file(exp_ckpt)
        if not exp_ckpt or not Path(exp_ckpt).is_file():
            errors.append("expected %s checkpoint not found: %s" % (kind, exp_ckpt))
    if not exp_ckpt:
        errors.append("expected %s checkpoint path unavailable from summary" % kind)

    try:
        info, ck_epoch, main_f1 = _validate_v3_diag_entry(
            r, kind, diag, out_dir, exp_epoch, exp_ckpt, exp_sha, errors, warnings
        )
    except Exception as exc:  # noqa: BLE001 - malformed diagnostics must fail closed
        return _empty_diag_result(
            kind, path, "invalid", ["diagnostics validation error: %s" % exc], modes
        )
    gates = info.get("gates") or {}
    if not gates:
        gates = {
            mech: _diag_gate(
                modes[mech] != "off",
                False if modes[mech] != "off" else None,
                errors if modes[mech] != "off" else ["mode off (not applicable)"],
            )
            for mech in ("ictpd", "ecsr")
        }
    status = "invalid" if errors else "ok"
    return {
        "kind": kind,
        "path": str(path),
        "exists": True,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "epoch": ck_epoch,
        "main_f1": main_f1,
        "sha256": sha256_file(path),
        "mechanism_gates": gates,
        "subset": info.get("subset"),
        "epoch_key": info.get("epoch_key"),
        "note": None,
    }


def evaluate_mechanisms_for_run(r, stage):
    """Attach diagnostics and mechanism gates to a validated run dict.

    Cross protocol diagnoses val best only; last is optional there (but validated
    and required to pass when present). Other stages require both best and last.
    """
    modes = ARM_MODES[r["arm"]]
    best_res = validate_diagnostics_file(r, "best")
    last_path = Path(r["out_dir"]) / "diagnostics_val_last.json"
    allowed_missing_last = (stage == "cross") and (not last_path.is_file())
    if allowed_missing_last:
        last_res = _empty_diag_result(
            "last",
            last_path,
            "missing_allowed_cross_best_only",
            [],
            modes,
        )
        last_res["note"] = (
            "diagnostics_val_last.json absent; cross protocol diagnoses val best only "
            "(last is not required for cross runs)"
        )
    else:
        last_res = validate_diagnostics_file(r, "last")
    mechs = {}
    for mech in ("ictpd", "ecsr"):
        applicable = modes[mech] != "off"
        bg = best_res["mechanism_gates"][mech]
        lg = last_res["mechanism_gates"][mech]
        entry = {"applicable": applicable, "pass": None, "reasons": []}
        if not applicable:
            entry["reasons"] = ["mode off (not applicable)"]
            entry["last_required"] = stage != "cross"
        else:
            reasons = []
            if not bg["pass"]:
                reasons.extend("best: " + x for x in bg.get("reasons", []))
            if allowed_missing_last:
                passed = bool(bg["pass"])
                entry["last_required"] = False
                entry["note"] = last_res["note"]
            else:
                if not lg["pass"]:
                    reasons.extend("last: " + x for x in lg.get("reasons", []))
                passed = bool(bg["pass"]) and bool(lg["pass"])
                entry["last_required"] = True
            entry["pass"] = passed
            entry["reasons"] = reasons
            entry["metrics"] = {
                "best": bg.get("metrics", {}),
                "last": lg.get("metrics", {}) if not allowed_missing_last else None,
            }
        entry["best"] = bg
        entry["last"] = _diag_gate(
            lg["applicable"], lg["pass"], lg["reasons"], lg.get("metrics"), lg.get("keys")
        )
        mechs[mech] = entry
    r["mechanisms"] = mechs
    r["diagnostics"] = {"best": _diag_public(best_res), "last": _diag_public(last_res)}
    r["diagnostics_last_note"] = last_res.get("note")
    return mechs


# ---------------------------------------------------------------------------
# Plan / report / prerequisite helpers
# ---------------------------------------------------------------------------

def load_plan(plan_path):
    p = Path(plan_path)
    if not p.is_file():
        raise ToolError("plan file not found: %s" % p)
    try:
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        raise ToolError("plan JSON parse failed (%s): %s" % (p, exc))
    if not isinstance(data, dict):
        raise ToolError("plan must be a JSON object")
    if data.get("round") != ROUND:
        raise ToolError("plan.round=%r expected %r (Run1 or unknown plans rejected)" % (data.get("round"), ROUND))
    if data.get("protocol") != PROTOCOL:
        raise ToolError("plan.protocol=%r expected %r" % (data.get("protocol"), PROTOCOL))
    if not isinstance(data.get("stages"), dict):
        raise ToolError("plan.stages missing or not an object")
    return data, p.resolve(), sha256_file(p)


def normalize_run_entry(entry, where="plan"):
    if not isinstance(entry, dict):
        raise ToolError("%s: run entry must be an object" % where)
    arm = entry.get("arm")
    ds = entry.get("dataset")
    seed = entry.get("seed")
    run = entry.get("run")
    if arm not in ARM_MODES:
        raise ToolError("%s: unknown arm %r" % (where, arm))
    if not isinstance(ds, str):
        raise ToolError("%s: dataset missing or not a string" % where)
    if ds in DATASETS:
        dskey = ds
    elif ds in CANONICAL_TO_KEY:
        dskey = CANONICAL_TO_KEY[ds]
    else:
        raise ToolError("%s: unknown dataset %r" % (where, ds))
    if not _is_int(seed) or seed <= 0:
        raise ToolError("%s: seed=%r must be a positive int" % (where, seed))
    if not isinstance(run, str) or not run:
        raise ToolError("%s: run missing or not a string" % where)
    if run.startswith("Run1_"):
        raise ToolError("%s: Run1 run rejected: %s" % (where, run))
    parsed, perr = parse_run_name(run)
    if perr:
        raise ToolError("%s: %s" % (where, perr))
    expected = run_name(arm, dskey, seed)
    if run != expected:
        raise ToolError("%s: run=%r does not match arm/dataset/seed (expected %r)" % (where, run, expected))
    return {
        "run": run,
        "arm": arm,
        "dataset": dskey,
        "canonical": DATASETS[dskey],
        "seed": seed,
    }


def get_stage_entries(plan, stage, allow_empty_error=True):
    """Return (entries, block, fallback) for a stage from the plan.

    For screen with an empty/missing runs list, use the pre-registered fallback.
    """
    if stage not in STAGES:
        raise ToolError("unknown stage %r" % (stage,))
    stages = plan.get("stages", {})
    block = stages.get(stage)
    if block is None:
        block = {}
    if not isinstance(block, dict):
        raise ToolError("plan.stages.%s must be an object" % stage)
    runs_raw = block.get("runs", [])
    fallback = False
    if stage == "screen" and (runs_raw is None or (isinstance(runs_raw, list) and len(runs_raw) == 0)):
        fallback = True
        entries = []
        for item in PRE_REGISTERED_SCREEN:
            e = dict(item)
            e["source"] = "pre_registered"
            e["canonical"] = DATASETS[e["dataset"]]
            entries.append(e)
        return entries, block, fallback
    if not isinstance(runs_raw, list):
        raise ToolError("plan.stages.%s.runs must be a list" % stage)
    if len(runs_raw) == 0:
        if allow_empty_error:
            raise ToolError("stage %s has no runs registered in the plan" % stage)
        return [], block, fallback
    entries = []
    seen = set()
    for i, item in enumerate(runs_raw):
        ne = normalize_run_entry(item, "plan.stages.%s.runs[%d]" % (stage, i))
        if ne["run"] in seen:
            raise ToolError("duplicate run in plan.stages.%s: %s" % (stage, ne["run"]))
        seen.add(ne["run"])
        ne["source"] = "plan"
        entries.append(ne)
    return entries, block, fallback


def _looks_like_path(s):
    if not isinstance(s, str):
        return False
    sl = s.strip()
    if not sl:
        return False
    if "/" in sl or "\\" in sl:
        return True
    lower = sl.lower()
    return lower.endswith((".json", ".md", ".txt", ".csv", ".jsonl", ".log", ".pth"))


def _resolve_relative_path(s, plan_path):
    p = Path(s)
    if p.is_absolute():
        return p
    bases = [Path(plan_path).resolve().parent, REPO_ROOT, Path.cwd()]
    for base in bases:
        cand = base / p
        if cand.exists():
            return cand
    return bases[0] / p


def validate_evidence(evidence, plan_path):
    errors = []
    records = []
    if evidence is None:
        evidence = []
    if not isinstance(evidence, list):
        return {"valid": False, "errors": ["evidence must be a list"], "entries": []}
    for i, item in enumerate(evidence):
        if isinstance(item, str):
            if _looks_like_path(item):
                p = _resolve_relative_path(item, plan_path)
                if not p.is_file():
                    errors.append("evidence[%d] path not found: %s" % (i, p))
                else:
                    records.append({
                        "type": "path",
                        "path": str(p.resolve()),
                        "sha256": sha256_file(p),
                    })
            else:
                records.append({"type": "note", "text": item})
        elif isinstance(item, dict):
            pv = item.get("path")
            if not isinstance(pv, str) or not pv.strip():
                errors.append("evidence[%d] object missing path" % i)
                continue
            p = _resolve_relative_path(pv, plan_path)
            if not p.is_file():
                errors.append("evidence[%d] path not found: %s" % (i, p))
                continue
            actual = sha256_file(p)
            rec = {
                "type": "object",
                "path": str(p.resolve()),
                "sha256": actual,
            }
            claimed = item.get("sha256")
            if claimed is not None and claimed != "":
                if not _is_sha256(claimed):
                    errors.append("evidence[%d].sha256 not 64-hex" % i)
                elif claimed.lower() != actual:
                    errors.append("evidence[%d].sha256 mismatch for %s" % (i, p))
                rec["declared_sha256"] = claimed.lower()
            if "note" in item:
                rec["note"] = item.get("note")
            if "gate" in item:
                rec["gate"] = item.get("gate")
            records.append(rec)
        else:
            errors.append("evidence[%d] must be string or object" % i)
    return {"valid": len(errors) == 0, "errors": errors, "entries": records}


def load_report(report_stage, report_dir):
    path = Path(report_dir) / ("Run3_%s_report.json" % report_stage)
    if not path.is_file():
        return None, ["%s report missing: %s" % (report_stage, path)]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        return None, ["%s report JSON parse failed (%s): %s" % (report_stage, path, exc)]
    if not isinstance(data, dict):
        return None, ["%s report must be a JSON object" % report_stage]
    reasons = []
    if data.get("stage") != report_stage:
        reasons.append("%s report stage=%r mismatch" % (report_stage, data.get("stage")))
    if data.get("round") not in (None, ROUND):
        reasons.append("%s report round=%r mismatch" % (report_stage, data.get("round")))
    verdict = data.get("verdict", data.get("overall_verdict"))
    if verdict not in FORBIDDEN_STAGE_RESULT:
        reasons.append("%s report missing valid verdict/overall_verdict" % report_stage)
    elif verdict != "pass":
        reasons.append("%s report verdict=%r, need 'pass'" % (report_stage, verdict))
    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        reasons.append("%s report runs missing or empty" % report_stage)
    else:
        bad = []
        for r in runs:
            if not isinstance(r, dict) or r.get("status") != "complete":
                bad.append((r.get("run") if isinstance(r, dict) else None, r.get("status") if isinstance(r, dict) else None))
        if bad:
            reasons.append("%s report has non-complete runs: %s" % (report_stage, bad))
    if not isinstance(data.get("stage_gates"), dict):
        reasons.append("%s report stage_gates missing" % report_stage)
    return data, reasons


def _joint_required(plan, report_dir):
    stages = plan.get("stages", {})
    jb = stages.get("joint") if isinstance(stages, dict) else None
    if isinstance(jb, dict):
        if jb.get("approved") is True:
            return True
        if isinstance(jb.get("runs"), list) and len(jb.get("runs")) > 0:
            return True
        if (Path(report_dir) / "Run3_joint_report.json").is_file():
            return True
    return False


def check_stage_prerequisites(stage, plan, report_dir, mechs=None):
    """Validate prerequisite reports for a stage.

    mechs: None means stage-level check (requires at least one relevant mechanism
    gate where applicable); a list (possibly empty) requires those mechanisms.
    """
    reasons = []
    reports = {}
    if stage == "screen":
        return {"passed": True, "reasons": [], "reports": {}}
    if stage == "controls":
        rep, r = load_report("screen", report_dir)
        reports["screen"] = str(Path(report_dir) / "Run3_screen_report.json")
        reasons.extend(r)
        if rep is not None:
            sg = rep.get("stage_gates") if isinstance(rep.get("stage_gates"), dict) else {}
            if mechs is None:
                if not any(sg.get(m) is True for m in ("ictpd", "ecsr")):
                    reasons.append("screen report has no passed mechanism gate")
            else:
                for m in mechs:
                    if sg.get(m) is not True:
                        reasons.append("screen report mechanism gate %s not passed" % m)
    elif stage == "seeds":
        rep, r = load_report("controls", report_dir)
        reports["controls"] = str(Path(report_dir) / "Run3_controls_report.json")
        reasons.extend(r)
        if rep is not None:
            sg = rep.get("stage_gates") if isinstance(rep.get("stage_gates"), dict) else {}
            if mechs is None:
                if not any(sg.get(m) is True for m in ("ictpd", "ecsr")):
                    reasons.append("controls report has no passed mechanism gate")
            else:
                for m in mechs:
                    if sg.get(m) is not True:
                        reasons.append("controls report mechanism gate %s not passed" % m)
    elif stage == "joint":
        rep, r = load_report("seeds", report_dir)
        reports["seeds"] = str(Path(report_dir) / "Run3_seeds_report.json")
        reasons.extend(r)
        if rep is not None:
            sg = rep.get("stage_gates") if isinstance(rep.get("stage_gates"), dict) else {}
            for m in ("ictpd", "ecsr"):
                if sg.get(m) is not True:
                    reasons.append("seeds report mechanism gate %s not passed (joint requires both single mechanisms passed)" % m)
    elif stage == "cross":
        rep, r = load_report("seeds", report_dir)
        reports["seeds"] = str(Path(report_dir) / "Run3_seeds_report.json")
        reasons.extend(r)
        if rep is not None:
            sg = rep.get("stage_gates") if isinstance(rep.get("stage_gates"), dict) else {}
            if mechs is None:
                if not any(sg.get(m) is True for m in ("ictpd", "ecsr")):
                    reasons.append("seeds report has no passed mechanism gate")
            else:
                for m in mechs:
                    if sg.get(m) is not True:
                        reasons.append("seeds report mechanism gate %s not passed" % m)
        if _joint_required(plan, report_dir):
            repj, rj = load_report("joint", report_dir)
            reports["joint"] = str(Path(report_dir) / "Run3_joint_report.json")
            reasons.extend("joint prerequisite: " + x for x in rj)
            if repj is not None:
                sgj = repj.get("stage_gates") if isinstance(repj.get("stage_gates"), dict) else {}
                if sgj.get("joint") is not True and not (sgj.get("ictpd") is True and sgj.get("ecsr") is True):
                    reasons.append("joint report did not pass the joint gate")
    else:
        raise ToolError("unknown stage %r" % (stage,))
    return {"passed": len(reasons) == 0, "reasons": reasons, "reports": reports}


def compute_delta_fields(r, b):
    dbest = r["best_f1"] - b["best_f1"]
    diou = r["best_iou"] - b["best_iou"]
    dtail = r["tail20"] - b["tail20"]
    ddrop = r["drop"] - b["drop"]
    dbest_pp = dbest * 100.0
    diou_pp = diou * 100.0
    dtail_pp = dtail * 100.0
    ddrop_pp = ddrop * 100.0
    reasons = []
    if dbest_pp < F1_DELTA_MIN_PP - EPS:
        reasons.append("best F1 delta %+.6f pp < %+.1f pp" % (dbest_pp, F1_DELTA_MIN_PP))
    if diou < IOU_DELTA_MIN - 1e-12:
        reasons.append("IoU delta %+.6f < 0" % diou)
    if dtail_pp < TAIL20_DELTA_MIN_PP - EPS:
        reasons.append("tail20 delta %+.6f pp < %+.1f pp" % (dtail_pp, TAIL20_DELTA_MIN_PP))
    deltas = {
        "best_f1": dbest,
        "best_f1_pp": dbest_pp,
        "iou": diou,
        "iou_pp": diou_pp,
        "tail20": dtail,
        "tail20_pp": dtail_pp,
        "drop": ddrop,
        "drop_pp": ddrop_pp,
        "drop_candidate_pp": r.get("drop_pp"),
        "drop_b_pp": b.get("drop_pp"),
        "unstable_drop": bool(ddrop_pp > DROP_UNSTABLE_DIFF_PP + EPS),
    }
    return deltas, len(reasons) == 0, reasons


def _mech_gate(r, mech):
    if r is None:
        return False, ["run missing"]
    if r.get("status") != "complete":
        return False, ["run status %s" % r.get("status")]
    m = (r.get("mechanisms") or {}).get(mech)
    if not isinstance(m, dict):
        return False, ["mechanism %s not evaluated" % mech]
    if not m.get("applicable"):
        return False, ["mechanism %s not applicable" % mech]
    if m.get("pass") is True:
        return True, []
    return False, list(m.get("reasons") or ["mechanism %s gate failed" % mech])


def _lookup_run(arm, ds, seed, results, extra, output_root, stage):
    name = run_name(arm, ds, seed)
    if name in results:
        return results[name]
    if name in extra:
        return extra[name]
    entry = {"run": name, "arm": arm, "dataset": ds, "seed": seed}
    r = validate_run(entry, output_root)
    r["source"] = "evidence"
    if r["status"] == "complete":
        evaluate_mechanisms_for_run(r, stage)
    extra[name] = r
    return r


def _ensure_deltas_for(r, results, extra, output_root, stage):
    if r is None or r.get("status") != "complete" or r.get("arm") == "B":
        return r
    if r.get("pass_perf") is not None and r.get("deltas_vs_b") is not None:
        return r
    b = _lookup_run("B", r["dataset"], r["seed"], results, extra, output_root, stage)
    if b.get("status") == "complete":
        d, pp, reasons = compute_delta_fields(r, b)
        r["deltas_vs_b"] = d
        r["pass_perf"] = pp
        r["perf_reasons"] = reasons
        r["paired_b_run"] = b["run"]
    else:
        r["deltas_vs_b"] = None
        r["pass_perf"] = False
        r["perf_reasons"] = ["paired B %s status %s" % (b["run"], b.get("status"))]
        r["paired_b_run"] = b["run"]
    return r


def _active_mechs_for_arm(arm):
    modes = ARM_MODES[arm]
    return [m for m in ("ictpd", "ecsr") if modes[m] != "off"]


def _run_verdict_for(r):
    if r.get("status") != "complete":
        return r.get("status")
    if r.get("arm") == "B":
        return "baseline"
    reasons = []
    if not r.get("pass_perf"):
        reasons.extend(r.get("perf_reasons") or ["performance gate failed"])
    for mech in _active_mechs_for_arm(r["arm"]):
        ok, mr = _mech_gate(r, mech)
        if not ok:
            reasons.extend("%s: %s" % (mech, x) for x in mr)
    r["run_verdict_reasons"] = reasons
    return "pass" if not reasons else "fail"


def _public_run(r):
    keys = [
        "run", "arm", "dataset", "dataset_key", "canonical", "seed", "status",
        "errors", "warnings", "out_dir", "config_path", "summary_path", "train_log_path",
        "config_sha256", "summary_sha256", "train_log_sha256",
        "best_f1", "best_val_f1", "best_f1_pp", "best_epoch",
        "best_iou", "best_val_iou", "best_iou_pp",
        "best_recall", "best_precision", "best_oa", "best_kappa",
        "recall", "precision", "oa", "kappa",
        "tail20", "tail20_pp", "drop", "drop_pp",
        "params_m", "flops_g", "train_params_m",
        "best_checkpoint", "best_checkpoint_sha256",
        "last_checkpoint", "last_checkpoint_sha256", "ckpt_dir",
        "split_fingerprints", "encoder_weights_sha256", "modes",
        "paired_b_run", "deltas_vs_b", "pass_perf", "perf_reasons",
        "mechanisms", "diagnostics", "diagnostics_last_note",
        "run_verdict", "run_verdict_reasons", "source",
    ]
    out = {}
    for k in keys:
        if k in r:
            out[k] = r[k]
    return out


def build_stage_report(plan, plan_path, plan_sha, stage, output_root):
    report_dir = get_report_dir()
    registered, block, fallback = get_stage_entries(plan, stage)
    results = {}
    seen = {}
    for e in registered:
        e2 = dict(e)
        e2.setdefault("source", "pre_registered" if fallback else "plan")
        results[e2["run"]] = validate_run(e2, output_root)
        results[e2["run"]]["source"] = e2["source"]
        seen[e2["run"]] = e2
    for e in registered:
        if e["arm"] == "B":
            continue
        bname = run_name("B", e["dataset"], e["seed"])
        if bname not in results:
            bent = {
                "run": bname, "arm": "B", "dataset": e["dataset"],
                "canonical": e["canonical"], "seed": e["seed"], "source": "paired_baseline",
            }
            results[bname] = validate_run(bent, output_root)
            results[bname]["source"] = "paired_baseline"
            seen[bname] = bent

    # Split fingerprints must be identical per canonical dataset across all compared runs.
    fp_groups = {}
    for run, r in results.items():
        fp = r.get("split_fingerprints")
        if isinstance(fp, dict):
            fp_groups.setdefault(r["canonical"], []).append((run, fp))
    fp_mismatch_reasons = []
    for ds, items in fp_groups.items():
        if len(items) < 2:
            continue
        ref_run, ref_fp = items[0]
        for run, fp in items[1:]:
            if fp != ref_fp:
                msg = "split fingerprints differ from %s" % ref_run
                if msg not in results[run]["errors"]:
                    results[run]["errors"].append(msg)
                if results[run]["status"] == "complete":
                    results[run]["status"] = "invalid"
                fp_mismatch_reasons.append("%s: %s != %s" % (run, fp, ref_fp))

    for run, r in results.items():
        if r["status"] == "complete":
            evaluate_mechanisms_for_run(r, stage)
        else:
            r["mechanisms"] = {}
            r["diagnostics"] = None

    # Per-run performance deltas vs paired B.
    for run, r in results.items():
        if r["arm"] == "B":
            r["paired_b_run"] = run
            r["deltas_vs_b"] = None
            r["pass_perf"] = None
            r["perf_reasons"] = ["baseline B (no delta)"]
            continue
        bname = run_name("B", r["dataset"], r["seed"])
        r["paired_b_run"] = bname
        b = results.get(bname)
        reasons = []
        if r["status"] != "complete":
            reasons.append("run status %s" % r["status"])
        if b is None or b.get("status") != "complete":
            reasons.append("paired B %s status %s" % (bname, b.get("status") if b else "missing"))
        if reasons:
            r["deltas_vs_b"] = None
            r["pass_perf"] = False
            r["perf_reasons"] = reasons
        else:
            d, pp, preasons = compute_delta_fields(r, b)
            r["deltas_vs_b"] = d
            r["pass_perf"] = pp
            r["perf_reasons"] = preasons
            if d.get("unstable_drop"):
                msg = "drop increased vs paired B by %+.6f pp (> +0.5 pp; unstable flag)" % d["drop_pp"]
                if msg not in r["warnings"]:
                    r["warnings"].append(msg)

    extra = {}
    evidence = validate_evidence(block.get("evidence", []) if isinstance(block, dict) else [], plan_path)
    stage_gates = {"ictpd": None, "ecsr": None}
    gate_details = {}
    prereq = {"passed": True, "reasons": [], "reports": {}}
    candidate_next_stage = None
    notes = []
    verdict = "fail"
    verdict_reasons = []
    registered_entries = [e for e in registered]
    registered_runs = [results[e["run"]] for e in registered_entries]
    paired_runs = [results[run] for run, r in results.items() if r.get("source") == "paired_baseline"]
    relevant_mechs = sorted({m for e in registered_entries if e["arm"] != "B" for m in _active_mechs_for_arm(e["arm"])})

    if stage == "screen":
        all_complete = all(r["status"] == "complete" for r in results.values())
        bad_invalid = [r["run"] for r in results.values() if r["status"] == "invalid"]
        bad_missing = [r["run"] for r in results.values() if r["status"] in ("missing", "incomplete")]
        full_arm_for = {"ictpd": "I3", "ecsr": "E3"}
        arch_control_for = {"ictpd": "I3_ARCH", "ecsr": "E3_WEIGHT"}
        for mech, arm_name in (("ictpd", "I3"), ("ecsr", "E3")):
            reasons = []
            ctrl_arm = arch_control_for[mech]
            if not all_complete:
                non = [(r["run"], r["status"]) for r in results.values() if r["status"] != "complete"]
                reasons.append("not all screen runs complete: %s" % non)
            base = results.get(run_name("B", "SYSU", 42))
            if base is None or base.get("status") != "complete":
                reasons.append("B SYSU seed42 missing/incomplete in screen results")
            run = results.get(run_name(arm_name, "SYSU", 42))
            ctrl = results.get(run_name(ctrl_arm, "SYSU", 42))
            if run is None:
                reasons.append("%s SYSU seed42 is not registered in screen stage" % arm_name)
            elif run.get("status") != "complete":
                reasons.append("%s SYSU seed42 status %s" % (arm_name, run.get("status")))
            else:
                if not run.get("pass_perf"):
                    reasons.extend(run.get("perf_reasons") or ["performance gate failed"])
                ok, mr = _mech_gate(run, mech)
                if not ok:
                    reasons.extend("%s: %s" % (mech, x) for x in mr)
            if ctrl is None:
                reasons.append(
                    "%s SYSU seed42 (%s control) is not registered in screen stage" % (ctrl_arm, mech)
                )
            elif ctrl.get("status") != "complete":
                reasons.append("%s SYSU seed42 status %s" % (ctrl_arm, ctrl.get("status")))
            elif run is not None and run.get("status") == "complete":
                adv_pp = (run["best_f1"] - ctrl["best_f1"]) * 100.0
                if adv_pp < MODULE_EXTRA_MIN_PP - EPS:
                    reasons.append(
                        "full %s advantage over %s is %+.6f pp < %+.1f pp"
                        % (run["run"], ctrl["run"], adv_pp, MODULE_EXTRA_MIN_PP)
                    )
            passed = len(reasons) == 0
            stage_gates[mech] = passed
            gate_details[mech] = {
                "passed": passed,
                "reasons": reasons,
                "full_run": run["run"] if run is not None else None,
                "architecture_control": ctrl["run"] if ctrl is not None else None,
                "module_advantage_min_pp": MODULE_EXTRA_MIN_PP,
                "module_advantage_pp": (
                    (run["best_f1"] - ctrl["best_f1"]) * 100.0
                    if run is not None and ctrl is not None
                    and run.get("status") == "complete" and ctrl.get("status") == "complete"
                    else None
                ),
            }
        if bad_invalid:
            verdict = "fail"
            verdict_reasons.extend("invalid run: %s" % x for x in bad_invalid)
        elif bad_missing:
            verdict = "incomplete"
            verdict_reasons.extend("non-complete run: %s" % x for x in bad_missing)
        elif stage_gates["ictpd"] or stage_gates["ecsr"]:
            verdict = "pass"
            if not stage_gates["ictpd"]:
                verdict_reasons.append("ictpd screen gate false: " + "; ".join(gate_details["ictpd"]["reasons"]))
            if not stage_gates["ecsr"]:
                verdict_reasons.append("ecsr screen gate false: " + "; ".join(gate_details["ecsr"]["reasons"]))
        else:
            verdict = "fail"
            verdict_reasons.append("both screen mechanism gates failed")
        if fp_mismatch_reasons:
            verdict = "fail"
            verdict_reasons.extend("split fingerprint mismatch: " + x for x in fp_mismatch_reasons)
        candidates = {"controls": {"approved": False, "runs": [], "evidence": []}}
        if stage_gates["ictpd"] is True:
            for a in ("I3_NOPRED", "I3_NOINTERV", "I3_MATCH"):
                candidates["controls"]["runs"].append({
                    "arm": a, "dataset": "SYSU", "seed": 42, "run": run_name(a, "SYSU", 42),
                })
        if stage_gates["ecsr"] is True:
            for a in ("E3_MATCH", "E3_NOCF"):
                candidates["controls"]["runs"].append({
                    "arm": a, "dataset": "SYSU", "seed": 42, "run": run_name(a, "SYSU", 42),
                })
        if stage_gates["ictpd"] is True and stage_gates["ecsr"] is True:
            candidates["joint"] = {
                "approved": False,
                "runs": [{"arm": "IE3", "dataset": "SYSU", "seed": 42, "run": run_name("IE3", "SYSU", 42)}],
                "evidence": [],
                "note": "candidate only; joint also requires controls + seeds gates before running",
            }
        candidate_next_stage = candidates
        if fallback:
            notes.append(
                "plan.stages.screen.runs is empty; using pre-registered screen runs B/I3_ARCH/E3_WEIGHT/I3/E3 SYSU seed42"
            )

    elif stage == "controls":
        prereq = check_stage_prerequisites("controls", plan, report_dir, mechs=relevant_mechs)
        screen_rep, screen_r = load_report("screen", report_dir)
        screen_sg = (screen_rep or {}).get("stage_gates") if isinstance((screen_rep or {}).get("stage_gates"), dict) else {}
        for mech in ("ictpd", "ecsr"):
            rel = [e for e in registered_entries if ARM_MODES[e["arm"]][mech] != "off"]
            if not rel:
                stage_gates[mech] = None
                gate_details[mech] = {
                    "passed": None,
                    "reasons": ["no %s control runs registered in controls stage" % mech],
                }
                continue
            reasons = []
            reasons.extend("prerequisite: " + x for x in screen_r)
            if screen_rep is not None and screen_sg.get(mech) is not True:
                reasons.append("screen report mechanism gate %s not passed" % mech)
            full_arm = "I3" if mech == "ictpd" else "E3"
            full = _lookup_run(full_arm, "SYSU", 42, results, extra, output_root, "controls")
            _ensure_deltas_for(full, results, extra, output_root, "controls")
            if full.get("status") != "complete":
                reasons.append("full run %s status %s" % (full["run"], full.get("status")))
            else:
                if not full.get("pass_perf"):
                    reasons.extend("full run %s: %s" % (full["run"], x) for x in (full.get("perf_reasons") or ["performance gate failed"]))
                ok, mr = _mech_gate(full, mech)
                if not ok:
                    reasons.extend("full run %s: %s" % (full["run"], x) for x in mr)
            for e in rel:
                r = results.get(e["run"])
                if r is None or r.get("status") != "complete":
                    reasons.append("control run %s status %s" % (e["run"], r.get("status") if r else "missing"))
                    continue
                if not r.get("pass_perf"):
                    reasons.extend("%s: %s" % (e["run"], x) for x in (r.get("perf_reasons") or ["performance gate failed"]))
                ok, mr = _mech_gate(r, mech)
                if not ok:
                    reasons.extend("%s: %s" % (e["run"], x) for x in mr)
                if full.get("status") == "complete":
                    adv_pp = (full["best_f1"] - r["best_f1"]) * 100.0
                    if adv_pp < CONTROL_ADVANTAGE_MIN_PP - EPS:
                        reasons.append(
                            "full %s advantage over control %s is %+.6f pp < %+.1f pp"
                            % (full["run"], e["run"], adv_pp, CONTROL_ADVANTAGE_MIN_PP)
                        )
            passed = len(reasons) == 0
            stage_gates[mech] = passed
            gate_details[mech] = {"passed": passed, "reasons": reasons, "full_run": full["run"]}
        bad_invalid = [r["run"] for r in results.values() if r["status"] == "invalid"]
        bad_missing = [r["run"] for r in results.values() if r["status"] in ("missing", "incomplete")]
        if fp_mismatch_reasons:
            verdict = "fail"
            verdict_reasons.extend("split fingerprint mismatch: " + x for x in fp_mismatch_reasons)
        elif bad_invalid:
            verdict = "fail"
            verdict_reasons.extend("invalid run: %s" % x for x in bad_invalid)
        elif bad_missing:
            verdict = "incomplete"
            verdict_reasons.extend("non-complete run: %s" % x for x in bad_missing)
        elif not prereq["passed"]:
            verdict = "fail"
            verdict_reasons.extend("prerequisites: " + x for x in prereq["reasons"])
        elif any(stage_gates[m] is False for m in ("ictpd", "ecsr")):
            verdict = "fail"
            for m in ("ictpd", "ecsr"):
                if stage_gates[m] is False:
                    verdict_reasons.extend("%s: %s" % (m, x) for x in gate_details[m]["reasons"])
        elif any(stage_gates[m] is True for m in ("ictpd", "ecsr")):
            verdict = "pass"
        else:
            verdict = "fail"
            verdict_reasons.append("no mechanisms passed controls gate")

    elif stage == "seeds":
        prereq = check_stage_prerequisites("seeds", plan, report_dir, mechs=relevant_mechs)
        controls_rep, controls_r = load_report("controls", report_dir)
        controls_sg = (controls_rep or {}).get("stage_gates") if isinstance((controls_rep or {}).get("stage_gates"), dict) else {}
        for mech in ("ictpd", "ecsr"):
            reg_rel = [e for e in registered_entries if e["arm"] != "B" and ARM_MODES[e["arm"]][mech] != "off"]
            if not reg_rel:
                stage_gates[mech] = None
                gate_details[mech] = {
                    "passed": None,
                    "reasons": ["no %s seed runs registered in seeds stage" % mech],
                }
                continue
            reasons = []
            reasons.extend("prerequisite: " + x for x in controls_r)
            if controls_rep is not None and controls_sg.get(mech) is not True:
                reasons.append("controls report mechanism gate %s not passed" % mech)
            arm_name = "I3" if mech == "ictpd" else "E3"
            seed_rows = {}
            deltas_by_seed = {}
            for sd in (42, 43, 44):
                r = _lookup_run(arm_name, "SYSU", sd, results, extra, output_root, "seeds")
                b = _lookup_run("B", "SYSU", sd, results, extra, output_root, "seeds")
                row = {"seed": sd, "arm_run": r["run"], "b_run": b["run"]}
                if r.get("status") != "complete":
                    reasons.append("%s status %s" % (r["run"], r.get("status")))
                else:
                    ok, mr = _mech_gate(r, mech)
                    if not ok:
                        reasons.extend("%s: %s" % (r["run"], x) for x in mr)
                if b.get("status") != "complete":
                    reasons.append("%s status %s" % (b["run"], b.get("status")))
                if r.get("status") == "complete" and b.get("status") == "complete":
                    d, pp, pr = compute_delta_fields(r, b)
                    deltas_by_seed[sd] = d
                    row.update({
                        "best_f1_delta_pp": d["best_f1_pp"],
                        "iou_delta_pp": d["iou_pp"],
                        "tail20_delta_pp": d["tail20_pp"],
                        "drop_delta_pp": d["drop_pp"],
                        "per_seed_perf_pass": pp,
                    })
                    if d.get("unstable_drop"):
                        row["unstable_drop"] = True
                seed_rows[str(sd)] = row
            detail = {"passed": None, "reasons": reasons, "seeds": seed_rows}
            if len(deltas_by_seed) == 3:
                mean_best = sum(deltas_by_seed[s]["best_f1_pp"] for s in (42, 43, 44)) / 3.0
                mean_iou = sum(deltas_by_seed[s]["iou_pp"] for s in (42, 43, 44)) / 3.0
                mean_tail = sum(deltas_by_seed[s]["tail20_pp"] for s in (42, 43, 44)) / 3.0
                positive = sum(1 for s in (42, 43, 44) if deltas_by_seed[s]["best_f1_pp"] > 0)
                detail.update({
                    "mean_best_f1_delta_pp": mean_best,
                    "mean_iou_delta_pp": mean_iou,
                    "mean_tail20_delta_pp": mean_tail,
                    "positive_seeds": positive,
                })
                if mean_best < F1_DELTA_MIN_PP - EPS:
                    reasons.append("mean best F1 delta %+.6f pp < %+.1f pp" % (mean_best, F1_DELTA_MIN_PP))
                if positive < 2:
                    reasons.append("positive seeds %d/3 < 2/3" % positive)
                for s in (42, 43, 44):
                    if deltas_by_seed[s]["best_f1_pp"] < -0.5 - EPS:
                        reasons.append(
                            "seed %d best F1 delta %+.6f pp < -0.5 pp"
                            % (s, deltas_by_seed[s]["best_f1_pp"])
                        )
                if mean_tail < TAIL20_DELTA_MIN_PP - EPS:
                    reasons.append("mean tail20 delta %+.6f pp < %+.1f pp" % (mean_tail, TAIL20_DELTA_MIN_PP))
                if mean_iou < -1e-9:
                    reasons.append("mean IoU delta %+.6f < 0" % mean_iou)
            else:
                reasons.append("not all seeds 42/43/44 completed with paired B")
            passed = len(reasons) == 0
            stage_gates[mech] = passed
            detail["passed"] = passed
            gate_details[mech] = detail
        bad_invalid = [r["run"] for r in results.values() if r["status"] == "invalid"]
        bad_missing = [r["run"] for r in results.values() if r["status"] in ("missing", "incomplete")]
        if fp_mismatch_reasons:
            verdict = "fail"
            verdict_reasons.extend("split fingerprint mismatch: " + x for x in fp_mismatch_reasons)
        elif bad_invalid:
            verdict = "fail"
            verdict_reasons.extend("invalid run: %s" % x for x in bad_invalid)
        elif bad_missing:
            verdict = "incomplete"
            verdict_reasons.extend("non-complete run: %s" % x for x in bad_missing)
        elif not prereq["passed"]:
            verdict = "fail"
            verdict_reasons.extend("prerequisites: " + x for x in prereq["reasons"])
        elif any(stage_gates[m] is False for m in ("ictpd", "ecsr")):
            verdict = "fail"
            for m in ("ictpd", "ecsr"):
                if stage_gates[m] is False:
                    verdict_reasons.extend("%s: %s" % (m, x) for x in gate_details[m]["reasons"])
        elif any(stage_gates[m] is True for m in ("ictpd", "ecsr")):
            verdict = "pass"
        else:
            verdict = "fail"
            verdict_reasons.append("no mechanisms passed seeds gate")

    elif stage == "joint":
        prereq = check_stage_prerequisites("joint", plan, report_dir, mechs=["ictpd", "ecsr"])
        seeds_rep, seeds_r = load_report("seeds", report_dir)
        seeds_sg = (seeds_rep or {}).get("stage_gates") if isinstance((seeds_rep or {}).get("stage_gates"), dict) else {}
        reasons = []
        reasons.extend("prerequisite: " + x for x in seeds_r)
        for m in ("ictpd", "ecsr"):
            if seeds_sg.get(m) is not True:
                reasons.append("seeds report mechanism gate %s not passed (joint requires both single mechanisms passed)" % m)
        b = _lookup_run("B", "SYSU", 42, results, extra, output_root, "joint")
        i2 = _lookup_run("I3", "SYSU", 42, results, extra, output_root, "joint")
        e2 = _lookup_run("E3", "SYSU", 42, results, extra, output_root, "joint")
        ie2 = _lookup_run("IE3", "SYSU", 42, results, extra, output_root, "joint")
        for label, rr in (("B", b), ("I3", i2), ("E3", e2), ("IE3", ie2)):
            if rr.get("status") != "complete":
                reasons.append("%s run %s status %s" % (label, rr["run"], rr.get("status")))
        ie2_ictpd = (False, ["IE3 not complete"])
        ie2_ecsr = (False, ["IE3 not complete"])
        ie2_perf = False
        ie2_delta = None
        if ie2.get("status") == "complete":
            ie2_ictpd = _mech_gate(ie2, "ictpd")
            ie2_ecsr = _mech_gate(ie2, "ecsr")
            if not ie2_ictpd[0]:
                reasons.extend("IE2 ictpd: " + x for x in ie2_ictpd[1])
            if not ie2_ecsr[0]:
                reasons.extend("IE2 ecsr: " + x for x in ie2_ecsr[1])
            if b.get("status") == "complete":
                ie2_delta, ie2_perf, ie2_pr = compute_delta_fields(ie2, b)
                if not ie2_perf:
                    reasons.extend(ie2_pr)
            else:
                reasons.append("paired B %s status %s" % (b["run"], b.get("status")))
        else:
            reasons.append("IE3 SYSU seed42 missing/incomplete")
        comparison = None
        interaction = None
        target_met = None
        if i2.get("status") == "complete" and e2.get("status") == "complete" and ie2.get("status") == "complete" and b.get("status") == "complete":
            max_other = max(i2["best_f1"], e2["best_f1"])
            diff_pp = (ie2["best_f1"] - max_other) * 100.0
            target_met = bool(diff_pp >= JOINT_TARGET_PP - EPS)
            comparison = {
                "ie2_minus_max_i2_e2_f1": ie2["best_f1"] - max_other,
                "ie2_minus_max_i2_e2_pp": diff_pp,
                "floor_pp": JOINT_MARGIN_MIN_PP,
                "target_pp": JOINT_TARGET_PP,
                "target_met": target_met,
            }
            if diff_pp < JOINT_MARGIN_MIN_PP - EPS:
                reasons.append(
                    "IE3 best F1 is %+.6f pp vs max(I3,E3), below allowed floor %+.1f pp"
                    % (diff_pp, JOINT_MARGIN_MIN_PP)
                )
            interaction_f1 = ie2["best_f1"] - i2["best_f1"] - e2["best_f1"] + b["best_f1"]
            interaction = {"interaction_f1": interaction_f1, "interaction_pp": interaction_f1 * 100.0}
        ictpd_gate = bool(seeds_sg.get("ictpd") is True and ie2.get("status") == "complete" and ie2_ictpd[0])
        ecsr_gate = bool(seeds_sg.get("ecsr") is True and ie2.get("status") == "complete" and ie2_ecsr[0])
        joint_gate = bool(
            prereq["passed"]
            and not reasons
            and ie2_perf
            and ictpd_gate
            and ecsr_gate
        )
        stage_gates = {"ictpd": ictpd_gate, "ecsr": ecsr_gate, "joint": joint_gate}
        gate_details = {
            "ictpd": {
                "passed": ictpd_gate,
                "reasons": ([] if ictpd_gate else ["seeds ictpd gate not passed or IE2 ictpd gate failed: " + "; ".join(ie2_ictpd[1])]),
                "ie2_mechanism": ie2_ictpd[0],
            },
            "ecsr": {
                "passed": ecsr_gate,
                "reasons": ([] if ecsr_gate else ["seeds ecsr gate not passed or IE2 ecsr gate failed: " + "; ".join(ie2_ecsr[1])]),
                "ie2_mechanism": ie2_ecsr[0],
            },
            "joint": {
                "passed": joint_gate,
                "reasons": list(reasons),
                "comparison": comparison,
                "interaction": interaction,
                "target_met": target_met,
                "ie2_delta_vs_b": ie2_delta,
            },
        }
        bad_invalid = [r["run"] for r in results.values() if r["status"] == "invalid"]
        bad_missing = [r["run"] for r in results.values() if r["status"] in ("missing", "incomplete")]
        if fp_mismatch_reasons:
            verdict = "fail"
            verdict_reasons.extend("split fingerprint mismatch: " + x for x in fp_mismatch_reasons)
        elif bad_invalid:
            verdict = "fail"
            verdict_reasons.extend("invalid run: %s" % x for x in bad_invalid)
        elif bad_missing:
            verdict = "incomplete"
            verdict_reasons.extend("non-complete run: %s" % x for x in bad_missing)
        elif joint_gate:
            verdict = "pass"
            if target_met is False:
                verdict_reasons.append(
                    "note: joint target +0.3 pp not met (comparison %s); floor -0.1 pp met"
                    % (comparison["ie2_minus_max_i2_e2_pp"] if comparison else None)
                )
        else:
            verdict = "fail"
            verdict_reasons.extend(reasons or ["joint gate failed"])

    elif stage == "cross":
        prereq = check_stage_prerequisites("cross", plan, report_dir, mechs=relevant_mechs)
        notes.append(
            "cross protocol diagnoses val best only; diagnostics_val_last.json is required/pass-checked when present, "
            "and recorded as missing_allowed_cross_best_only (not silently skipped) when absent"
        )
        non_b_entries = [e for e in registered_entries if e["arm"] != "B"]
        common_reasons = []
        common_reasons.extend("prerequisite: " + x for x in prereq["reasons"])
        if not non_b_entries:
            common_reasons.append("no non-B cross runs registered")
        # Per-run validation for all approved runs (including auto paired B).
        per_run_delta = {}
        for e in registered_entries:
            r = results[e["run"]]
            if r["status"] != "complete":
                common_reasons.append("%s status %s" % (e["run"], r["status"]))
                continue
            if e["arm"] == "B":
                continue
            if not r.get("pass_perf"):
                common_reasons.extend("%s: %s" % (e["run"], x) for x in (r.get("perf_reasons") or ["performance gate failed"]))
            for mech in _active_mechs_for_arm(e["arm"]):
                ok, mr = _mech_gate(r, mech)
                if not ok:
                    common_reasons.extend("%s %s: %s" % (e["run"], mech, x) for x in mr)
            d = r.get("deltas_vs_b")
            if d is not None:
                per_run_delta[e["run"]] = d
                if d["best_f1_pp"] < CROSS_DROP_MAX_PP - EPS:
                    common_reasons.append(
                        "%s dataset drop %+.6f pp exceeds 0.5 pp" % (e["run"], d["best_f1_pp"])
                    )
            else:
                common_reasons.append("%s missing paired B delta" % e["run"])
        overall = None
        if len(per_run_delta) == len(non_b_entries) and non_b_entries:
            mean_best = sum(d["best_f1_pp"] for d in per_run_delta.values()) / float(len(per_run_delta))
            mean_iou = sum(d["iou_pp"] for d in per_run_delta.values()) / float(len(per_run_delta))
            mean_tail = sum(d["tail20_pp"] for d in per_run_delta.values()) / float(len(per_run_delta))
            max_drop_dataset = min(d["best_f1_pp"] for d in per_run_delta.values())
            overall = {
                "mean_best_f1_delta_pp": mean_best,
                "mean_iou_delta_pp": mean_iou,
                "mean_tail20_delta_pp": mean_tail,
                "worst_dataset_best_f1_delta_pp": max_drop_dataset,
                "direction_ok": bool(mean_best >= 0.0 - EPS and mean_iou >= -1e-9),
            }
            if mean_best < 0.0 - EPS:
                common_reasons.append("overall mean best F1 delta %+.6f pp < 0" % mean_best)
            if mean_iou < -1e-9:
                common_reasons.append("overall mean IoU delta %+.6f < 0" % mean_iou)
        else:
            common_reasons.append("cross paired metrics incomplete")
        for mech in ("ictpd", "ecsr"):
            rel = [e for e in non_b_entries if ARM_MODES[e["arm"]][mech] != "off"]
            if not rel:
                stage_gates[mech] = None
                gate_details[mech] = {
                    "passed": None,
                    "reasons": ["no cross runs for %s registered" % mech],
                }
                continue
            reasons = []
            reasons.extend(common_reasons)
            pr = check_stage_prerequisites("cross", plan, report_dir, mechs=[mech])
            if not pr["passed"]:
                reasons.extend("prerequisite: " + x for x in pr["reasons"] if ("prerequisite: " + x) not in reasons)
            missing_ds = [ds for ds in ("LEVIR", "WHU", "CDD") if not any(e["dataset"] == ds for e in rel)]
            if missing_ds:
                reasons.append("missing cross runs on datasets: %s" % missing_ds)
            for e in rel:
                r = results[e["run"]]
                if r["status"] != "complete":
                    reasons.append("%s status %s" % (e["run"], r["status"]))
                    continue
                if not r.get("pass_perf"):
                    reasons.extend("%s: %s" % (e["run"], x) for x in (r.get("perf_reasons") or ["performance gate failed"]))
                d = r.get("deltas_vs_b")
                if d is not None and d["best_f1_pp"] < CROSS_DROP_MAX_PP - EPS:
                    reasons.append("%s dataset drop %+.6f pp exceeds 0.5 pp" % (e["run"], d["best_f1_pp"]))
            # dedupe reasons preserving order
            uniq = []
            for x in reasons:
                if x not in uniq:
                    uniq.append(x)
            passed = len(uniq) == 0
            stage_gates[mech] = passed
            gate_details[mech] = {
                "passed": passed,
                "reasons": uniq,
                "datasets": sorted({e["dataset"] for e in rel}),
                "overall": overall,
            }
        bad_invalid = [r["run"] for r in results.values() if r["status"] == "invalid"]
        bad_missing = [r["run"] for r in results.values() if r["status"] in ("missing", "incomplete")]
        if fp_mismatch_reasons:
            verdict = "fail"
            verdict_reasons.extend("split fingerprint mismatch: " + x for x in fp_mismatch_reasons)
        elif bad_invalid:
            verdict = "fail"
            verdict_reasons.extend("invalid run: %s" % x for x in bad_invalid)
        elif bad_missing:
            verdict = "incomplete"
            verdict_reasons.extend("non-complete run: %s" % x for x in bad_missing)
        elif any(stage_gates[m] is False for m in ("ictpd", "ecsr")):
            verdict = "fail"
            for m in ("ictpd", "ecsr"):
                if stage_gates[m] is False:
                    verdict_reasons.extend("%s: %s" % (m, x) for x in gate_details[m]["reasons"])
        elif any(stage_gates[m] is True for m in ("ictpd", "ecsr")):
            verdict = "pass"
        else:
            verdict = "fail"
            verdict_reasons.append("no mechanisms passed cross gate")
    else:
        raise ToolError("unknown stage %r" % (stage,))

    # Finalize per-run verdicts after gates.
    for r in results.values():
        r["run_verdict"] = _run_verdict_for(r)

    public_runs = [_public_run(r) for r in registered_runs + paired_runs]
    if not (stage == "screen" and verdict == "pass"):
        pass
    # Keep stable ordering: registered runs first (plan order), then paired B additions.
    seen_run = set()
    dedup_runs = []
    for r in public_runs:
        if r["run"] in seen_run:
            continue
        seen_run.add(r["run"])
        dedup_runs.append(r)

    report = {
        "round": ROUND,
        "protocol": PROTOCOL,
        "generated_at": now_str(),
        "stage": stage,
        "plan": str(plan_path),
        "plan_sha256": plan_sha,
        "runs": dedup_runs,
        "stage_gates": stage_gates,
        "gates": {
            "stage": stage_gates,
            "mechanism_details": gate_details,
            "prerequisites": prereq,
            "evidence": evidence,
            "split_fingerprint_errors": fp_mismatch_reasons,
        },
        "evidence": evidence,
        "prerequisites": prereq,
        "verdict": verdict,
        "overall_verdict": verdict,
        "verdict_reasons": verdict_reasons,
        "notes": notes,
    }
    if candidate_next_stage is not None:
        report["candidate_next_stage"] = candidate_next_stage
    if stage == "cross":
        report["notes"] = notes
    return report


def _fmt_pct(v, digits=3):
    if v is None:
        return "-"
    return ("%." + str(digits) + "f") % v


def _fmt_pp(v, digits=3, signed=True):
    if v is None:
        return "-"
    fmt = "%+." + str(digits) + "f" if signed else "%." + str(digits) + "f"
    return fmt % v


def print_stage_table(report):
    header = (
        "run", "dataset", "seed", "arm", "BestF1%", "BestEpoch", "Tail20%", "Drop(pp)",
        "Recall%", "Precision%", "IoU%", "dBestF1(pp)", "dIoU(pp)", "dTail20(pp)",
        "mechanisms", "verdict",
    )
    print("\t".join(header))
    for r in report.get("runs", []):
        status = r.get("status")
        if status == "complete":
            d = r.get("deltas_vs_b") or {}
            mech_parts = []
            for m in ("ictpd", "ecsr"):
                me = (r.get("mechanisms") or {}).get(m)
                if not isinstance(me, dict) or not me.get("applicable"):
                    mech_parts.append("%s=off" % m)
                elif me.get("pass") is True:
                    mech_parts.append("%s=pass" % m)
                else:
                    mech_parts.append("%s=fail" % m)
            mech_str = ",".join(mech_parts)
            row = [
                r.get("run", "-"),
                r.get("dataset", "-"),
                str(r.get("seed", "-")),
                r.get("arm", "-"),
                _fmt_pct(r.get("best_f1_pp")),
                str(r.get("best_epoch")) if r.get("best_epoch") is not None else "-",
                _fmt_pct(r.get("tail20_pp")),
                _fmt_pp(r.get("drop_pp"), signed=False),
                _fmt_pct(r.get("best_recall") * 100.0 if r.get("best_recall") is not None else None),
                _fmt_pct(r.get("best_precision") * 100.0 if r.get("best_precision") is not None else None),
                _fmt_pct(r.get("best_iou_pp")),
                _fmt_pp(d.get("best_f1_pp")),
                _fmt_pp(d.get("iou_pp")),
                _fmt_pp(d.get("tail20_pp")),
                mech_str,
                r.get("run_verdict") or "-",
            ]
        else:
            row = [
                r.get("run", "-"),
                r.get("dataset", "-"),
                str(r.get("seed", "-")),
                r.get("arm", "-"),
                "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-",
                r.get("run_verdict") or status or "-",
            ]
        print("\t".join(row))
    print("overall_verdict: %s" % report.get("verdict"))
    if report.get("verdict_reasons"):
        for reason in report["verdict_reasons"]:
            print("  reason: %s" % reason)
    if report.get("stage") == "screen":
        cand = report.get("candidate_next_stage") or {}
        controls_runs = (cand.get("controls") or {}).get("runs", [])
        print("candidate_next_stage_controls_runs (candidate only, not written to plan):")
        if not controls_runs:
            print("  (none)")
        else:
            for item in controls_runs:
                print("  %s\t%s\t%s (%s)" % (item["arm"], item["dataset"], item["seed"], item["run"]))
        joint_runs = (cand.get("joint") or {}).get("runs", [])
        if joint_runs:
            print("candidate_joint_runs (candidate only, not written to plan; requires controls + seeds):")
            for item in joint_runs:
                print("  %s\t%s\t%s (%s)" % (item["arm"], item["dataset"], item["seed"], item["run"]))


def load_stage_submission(plan, plan_path, stage):
    entries, block, fallback = get_stage_entries(plan, stage)
    approved = fallback
    if not fallback:
        approved = block.get("approved") is True
    if not approved:
        raise ToolError("stage %s is not approved (plan.stages.%s.approved must be true)" % (stage, stage))
    evidence_raw = block.get("evidence", [])
    evidence = validate_evidence(evidence_raw, plan_path)
    if stage != "screen":
        if not isinstance(evidence_raw, list) or len(evidence_raw) == 0:
            raise ToolError("approved stage %s has empty evidence list" % stage)
        if not evidence["valid"]:
            raise ToolError("stage %s evidence invalid: %s" % (stage, "; ".join(evidence["errors"])))
    elif isinstance(evidence_raw, list) and len(evidence_raw) > 0 and not evidence["valid"]:
        raise ToolError("stage %s evidence invalid: %s" % (stage, "; ".join(evidence["errors"])))
    return entries, block, fallback, evidence


def cmd_stage(args, plan, plan_path, plan_sha):
    report = build_stage_report(plan, plan_path, plan_sha, args.stage, args.output_root)
    out_path = Path(args.report) if args.report else (get_report_dir() / ("Run3_%s_report.json" % args.stage))
    atomic_write_json(out_path, report)
    print_stage_table(report)
    eprint("report written: %s" % out_path.resolve())
    return 0


def cmd_check_run(args, plan, plan_path, plan_sha):
    run = args.check_run
    parsed, perr = parse_run_name(run)
    if perr:
        eprint("ERROR: " + perr)
        return 1
    report_dir = get_report_dir()
    matches = []
    for stage in STAGES:
        try:
            entries, block, fallback = get_stage_entries(plan, stage, allow_empty_error=False)
        except ToolError as exc:
            # A malformed unrelated stage still makes the plan invalid for strict gating.
            eprint("ERROR: plan stage %s invalid: %s" % (stage, exc))
            return 1
        for e in entries:
            if e["run"] == run:
                if stage == "screen":
                    stage_approved = bool(fallback or block.get("approved") is True)
                else:
                    stage_approved = bool(block.get("approved") is True)
                matches.append((stage, e, stage_approved, fallback))
                break
    if not matches:
        eprint("ERROR: run %s is not listed in any stage of the plan" % run)
        return 1
    approved_matches = [m for m in matches if m[2]]
    if not approved_matches:
        details = ", ".join("%s(unapproved)" % m[0] for m in matches)
        eprint("ERROR: run %s is listed only in unapproved stage(s): %s" % (run, details))
        return 1
    priority = {s: i for i, s in enumerate(STAGES)}
    matches_sorted = sorted(approved_matches, key=lambda m: priority.get(m[0], -1), reverse=True)
    chosen_stage = matches_sorted[0][0]
    chosen_entry = matches_sorted[0][1]
    try:
        entries, block, fallback, evidence = load_stage_submission(plan, plan_path, chosen_stage)
    except ToolError as exc:
        eprint("ERROR: " + str(exc))
        return 1
    # Ensure this exact run is in the loaded submission.
    if not any(e["run"] == run for e in entries):
        eprint("ERROR: run %s not found in approved stage %s entries" % (run, chosen_stage))
        return 1
    # Paired B must be present and complete for non-B runs.
    if chosen_entry["arm"] != "B":
        bname = run_name("B", chosen_entry["dataset"], chosen_entry["seed"])
        bent = {
            "run": bname, "arm": "B", "dataset": chosen_entry["dataset"],
            "canonical": chosen_entry["canonical"], "seed": chosen_entry["seed"],
        }
        bres = validate_run(bent, args.output_root)
        if bres["status"] != "complete":
            eprint(
                "ERROR: paired B run %s for %s is not completed/valid (status=%s): %s"
                % (bname, run, bres["status"], "; ".join(bres["errors"]))
            )
            return 1
    mechs = _active_mechs_for_arm(chosen_entry["arm"])
    prereq = check_stage_prerequisites(chosen_stage, plan, report_dir, mechs=mechs)
    if not prereq["passed"]:
        eprint(
            "ERROR: stage %s prerequisites not satisfied for %s: %s"
            % (chosen_stage, run, "; ".join(prereq["reasons"]))
        )
        return 1
    print("OK")
    return 0


def cmd_emit_stage(args, plan, plan_path, plan_sha):
    stage = args.emit_stage
    report_dir = get_report_dir()
    try:
        entries, block, fallback, evidence = load_stage_submission(plan, plan_path, stage)
    except ToolError as exc:
        eprint("ERROR: " + str(exc))
        return 1
    # Gate prerequisites: stage-level first.
    relevant = sorted({m for e in entries if e["arm"] != "B" for m in _active_mechs_for_arm(e["arm"])})
    prereq = check_stage_prerequisites(stage, plan, report_dir, mechs=relevant)
    if not prereq["passed"]:
        eprint("ERROR: stage %s prerequisites not satisfied: %s" % (stage, "; ".join(prereq["reasons"])))
        return 1
    # Per-run relevant mechanism prerequisites (check each approved run).
    for e in entries:
        mechs = _active_mechs_for_arm(e["arm"])
        pr = check_stage_prerequisites(stage, plan, report_dir, mechs=mechs)
        if not pr["passed"]:
            eprint(
                "ERROR: stage %s prerequisites not satisfied for run %s: %s"
                % (stage, e["run"], "; ".join(pr["reasons"]))
            )
            return 1
    results = {}
    for e in entries:
        results[e["run"]] = validate_run(e, args.output_root)
    entry_by_run = {e["run"]: e for e in entries}
    errors = []
    partial_msgs = []
    for e in entries:
        r = results[e["run"]]
        if r["status"] in ("incomplete", "invalid"):
            partial_msgs.append(
                "WARNING: run %s is partially present/invalid (status=%s): %s; skipping "
                "(no auto-restart; resume/resolve manually)"
                % (e["run"], r["status"], "; ".join(r["errors"])[:500])
            )
    # Validate paired B completeness for confirmations (all non-B approved runs).
    for e in entries:
        if e["arm"] == "B":
            continue
        bname = run_name("B", e["dataset"], e["seed"])
        if bname in results:
            bstate = results[bname]["status"]
            b_listed = True
        else:
            b_listed = False
            bent = {
                "run": bname, "arm": "B", "dataset": e["dataset"],
                "canonical": e["canonical"], "seed": e["seed"],
            }
            bres = validate_run(bent, args.output_root)
            bstate = bres["status"]
        if bstate == "complete":
            continue
        if bstate == "missing":
            if b_listed:
                # It is an approved missing run and will be emitted in this TSV.
                continue
            errors.append(
                "paired B run %s for %s is missing and not listed in approved stage %s"
                % (bname, e["run"], stage)
            )
            continue
        errors.append(
            "paired B run %s for %s is not complete (status=%s); resolve manually"
            % (bname, e["run"], bstate)
        )
    if errors:
        for msg in errors:
            eprint("ERROR: " + msg)
        return 1
    for msg in partial_msgs:
        eprint(msg)
    lines = []
    for e in entries:
        r = results[e["run"]]
        if r["status"] == "missing":
            lines.append("%s\t%s\t%s" % (e["arm"], e["dataset"], e["seed"]))
        elif r["status"] == "complete":
            eprint("INFO: run %s already complete (validated); skipping" % e["run"])
        # incomplete/invalid already reported in partial_msgs
    for line in lines:
        print(line)
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        description="Run3 TIER-CD validation summary and stage gate tool (read-only w.r.t. plan)"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=STAGES, help="summarize a plan stage and write report JSON")
    mode.add_argument("--check-run", default=None, metavar="RUN", help="check whether RUN is approved and prerequisites hold")
    mode.add_argument("--emit-stage", choices=STAGES, help="emit arm<TAB>dataset<TAB>seed for approved pending runs")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--plan", default=str(DEFAULT_PLAN))
    p.add_argument("--report", default=None, help="output report path for --stage")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.report and not args.stage:
        eprint("ERROR: --report is only valid with --stage")
        return 2
    try:
        plan, plan_path, plan_sha = load_plan(args.plan)
        if args.check_run:
            return cmd_check_run(args, plan, plan_path, plan_sha)
        if args.emit_stage:
            return cmd_emit_stage(args, plan, plan_path, plan_sha)
        return cmd_stage(args, plan, plan_path, plan_sha)
    except ToolError as exc:
        eprint("ERROR: " + str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
