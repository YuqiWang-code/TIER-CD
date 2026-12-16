#!/usr/bin/env python3
"""Run4 validation summary, pre-registered gates and stage report.

Stdlib-only helper for TIER-CD Run4 (plan schema ``run4-plan-1``).  The tool
has three entry points:

* ``--check-run RUN``: validate one Run4 run against its plan arm and print a
  compact JSON verdict line (exit 0 when ok, 2 otherwise).
* default: aggregate every arm of a stage into a report JSON (atomic write).
* ``--emit-stage`` (combined with the report): also print one compact JSON
  line with the candidate-next-stage decision.

Run directory layout is ``{output_root}/{plan.version}/{run}/{plan.dataset_dir}``.
For convenience, when ``--output-root`` already ends with ``plan.version``
(for example ``outputs/v1_tier`` with version ``v1_tier``) it is treated as
the tier root itself so the run directory is not duplicated.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path


DIAG_SCHEMA = "run4-diagnostics-1"
TOOL_NAME = "tools/summarize_v4_val.py"
EPS = 1e-9

SIX_METRICS = ("recall", "precision", "oa", "f1", "iou", "kappa")
CONTROL_ARMS = ("B", "A", "E4_POINT")
V4_ICTPD_MODES = ("v4_full", "v4_no_interv", "v4_sign")
ICTPD_REQUIRED_ASSETS = ("v4_full", "v4_no_interv")


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def as_num(value):
    """Return a finite float or None (booleans are not numbers here)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            out = float(text)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(out):
        return None
    return out


def as_int(value):
    num = as_num(value)
    if num is None:
        return None
    rounded = round(num)
    if abs(num - rounded) > 1e-9:
        return None
    return int(rounded)


def first_num(mapping, keys):
    """First numeric value under any of ``keys`` (None if absent/invalid)."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if key in mapping:
            num = as_num(mapping.get(key))
            if num is not None:
                return num
    return None


def lookup_field(mapping, aliases):
    """Return (found, value, key) for the first alias present in mapping."""
    if not isinstance(mapping, dict):
        return False, None, None
    for key in aliases:
        if key in mapping:
            return True, mapping.get(key), key
    return False, None, None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_matches(actual, expected) -> bool:
    if not isinstance(actual, str) or not isinstance(expected, str):
        return False
    return actual.strip().lower() == expected.strip().lower()


def load_json_file(path: Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def compact_line(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def tier_root(output_root, version: str) -> Path:
    root = Path(output_root).expanduser()
    if version and root.name != version:
        root = root / version
    return root


def run_dir_for(output_root, plan, run: str) -> Path:
    root = tier_root(output_root, str(plan.get("version", "")))
    return root / run / str(plan.get("dataset_dir", ""))


def resolve_arm_path(raw, run_dir: Path):
    """Resolve a checkpoint path stored in summary.json."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = run_dir / path
    return path


# ---------------------------------------------------------------------------
# train_log.csv
# ---------------------------------------------------------------------------


def validate_train_log(csv_path: Path, expected_epochs):
    """Read/validate train_log.csv.

    Returns ``(rows, headers, missing, invalid)``.  ``rows`` is a list of dicts
    when the file could be parsed, otherwise None.
    """
    missing = []
    invalid = []
    if not csv_path.is_file():
        return None, None, ["missing train_log.csv"], []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames
            if not headers:
                return None, None, [], ["train_log.csv is empty or has no header"]
            headers = [str(h).strip() if isinstance(h, str) else h for h in headers]
            reader.fieldnames = headers
            rows = list(reader)
    except Exception as exc:  # noqa: BLE001 - report any parse failure
        return None, None, [], [f"train_log.csv unreadable: {exc}"]

    if not rows:
        invalid.append("train_log.csv has no data rows")
        return rows, headers, missing, invalid

    for required in ("epoch", "f1", "iou"):
        if required not in headers:
            invalid.append(f"train_log.csv missing column {required!r}")

    expected_rows = as_int(expected_epochs)
    if expected_rows is not None and len(rows) != expected_rows:
        invalid.append(
            f"train_log.csv row count {len(rows)} != expected epochs {expected_rows}"
        )

    metric_cols = [m for m in SIX_METRICS if m in headers]
    for idx, row in enumerate(rows):
        if "epoch" in headers:
            ep = as_num(row.get("epoch"))
            if ep is None or abs(ep - idx) > 1e-9:
                invalid.append(
                    f"train_log.csv row {idx}: epoch {row.get('epoch')!r} != {idx}"
                )
        for col in metric_cols:
            if as_num(row.get(col)) is None:
                invalid.append(
                    f"train_log.csv row {idx}: invalid {col} {row.get(col)!r}"
                )
        if "eval_split" in headers and str(row.get("eval_split", "")).strip() != "val":
            invalid.append(f"train_log.csv row {idx}: eval_split != 'val'")
        if "protocol" in headers and str(row.get("protocol", "")).strip() != "strict":
            invalid.append(f"train_log.csv row {idx}: protocol != 'strict'")
    return rows, headers, missing, invalid


def metrics_from_rows(rows):
    if not rows:
        return {}
    parsed = []
    for idx, row in enumerate(rows):
        f1 = as_num(row.get("f1")) if isinstance(row, dict) else None
        if f1 is None:
            continue
        epoch = as_num(row.get("epoch"))
        ep = int(round(epoch)) if epoch is not None else idx
        parsed.append((ep, f1, row))
    if not parsed:
        return {}

    best_idx = 0
    best_f1 = parsed[0][1]
    for i, (_, f1, _) in enumerate(parsed):
        if f1 > best_f1:
            best_f1 = f1
            best_idx = i
    best_epoch, _, best_row = parsed[best_idx]
    out = {
        "best_val_f1": best_f1,
        "best_val_epoch": best_epoch,
        "f1": best_f1,
        "last_val_f1": parsed[-1][1],
        "tail20_f1": sum(v for _, v, _ in parsed[-20:]) / float(len(parsed[-20:])),
    }
    for metric in ("recall", "precision", "oa", "iou", "kappa"):
        out[metric] = as_num(best_row.get(metric)) if metric in best_row else None
    out["drop"] = best_f1 - out["last_val_f1"]
    return out


def metrics_from_summary(summary):
    if not isinstance(summary, dict):
        return {}
    out = {}
    best_f1 = first_num(summary, ["best_val_f1", "best_f1"])
    best_epoch = as_int(
        summary.get("best_val_epoch")
        if "best_val_epoch" in summary
        else summary.get("best_epoch")
    )
    if best_f1 is not None:
        out["best_val_f1"] = best_f1
        out["f1"] = best_f1
    if best_epoch is not None:
        out["best_val_epoch"] = best_epoch
    for metric in ("recall", "precision", "oa", "iou", "kappa"):
        val = first_num(
            summary,
            [metric, f"best_{metric}", f"best_val_{metric}", f"val_{metric}"],
        )
        if val is not None:
            out[metric] = val
    tail = first_num(summary, ["tail20_f1", "tail20_val_f1", "tail20", "tail_20_f1"])
    if tail is not None:
        out["tail20_f1"] = tail
    last = first_num(summary, ["last_val_f1", "last_f1", "final_val_f1"])
    if last is not None:
        out["last_val_f1"] = last
    drop = first_num(summary, ["drop", "f1_drop", "best_minus_last"])
    if drop is not None:
        out["drop"] = drop
    return out


def merge_metrics(primary, fallback):
    out = {}
    if isinstance(fallback, dict):
        out.update({k: v for k, v in fallback.items() if v is not None})
    if isinstance(primary, dict):
        for key, val in primary.items():
            if val is not None:
                out[key] = val
    if out.get("best_val_f1") is not None and out.get("f1") is None:
        out["f1"] = out["best_val_f1"]
    if (
        out.get("best_val_f1") is not None
        and out.get("last_val_f1") is not None
        and out.get("drop") is None
    ):
        out["drop"] = out["best_val_f1"] - out["last_val_f1"]
    return out


# ---------------------------------------------------------------------------
# validation: summary / config / checkpoints / diagnostics
# ---------------------------------------------------------------------------


def source_values(obj, top_keys, inner_keys=()):
    """Values for a key in obj and/or obj['innovation']."""
    out = []
    if not isinstance(obj, dict):
        return out
    for key in top_keys:
        if key in obj:
            out.append((key, obj.get(key)))
    inner = obj.get("innovation")
    if isinstance(inner, dict):
        for key in inner_keys or top_keys:
            if key in inner:
                out.append((f"innovation.{key}", inner.get(key)))
    return out


def validate_summary(summary, plan, arm):
    errors = []
    run = arm.get("run")
    if summary.get("run") != run:
        errors.append(f"summary run {summary.get('run')!r} != {run!r}")
    if not summary.get("finished"):
        errors.append("summary finished is not set/true")
    if summary.get("eval_split") != "val":
        errors.append(
            f"summary eval_split {summary.get('eval_split')!r} != 'val'"
        )
    if summary.get("protocol") != "strict":
        errors.append(f"summary protocol {summary.get('protocol')!r} != 'strict'")

    plan_seed = as_num(plan.get("seed"))
    sum_seed = as_num(summary.get("seed"))
    if sum_seed is None or (plan_seed is not None and sum_seed != plan_seed):
        errors.append(f"summary seed {summary.get('seed')!r} != plan seed {plan.get('seed')!r}")

    allowed_datasets = {plan.get("dataset"), plan.get("dataset_dir")}
    allowed_datasets.discard(None)
    if allowed_datasets and summary.get("dataset") not in allowed_datasets:
        errors.append(
            f"summary dataset {summary.get('dataset')!r} not in {sorted(str(x) for x in allowed_datasets)}"
        )

    expected_epochs = as_int(plan.get("epochs"))
    if expected_epochs is not None:
        seen_epochs = False
        for key in ("epochs", "epochs_planned"):
            if key in summary:
                seen_epochs = True
                val = as_num(summary.get(key))
                if val is None or abs(val - expected_epochs) > 1e-9:
                    errors.append(
                        f"summary {key} {summary.get(key)!r} != plan epochs {expected_epochs}"
                    )
        if not seen_epochs:
            errors.append("summary epochs missing")

    if summary.get("impl_version") != plan.get("impl_version"):
        errors.append(
            f"summary impl_version {summary.get('impl_version')!r} != plan impl_version {plan.get('impl_version')!r}"
        )

    for mode_key in ("router_mode", "ictpd_mode", "ecsr_mode"):
        expected = str(arm.get(mode_key, "off"))
        sources = source_values(summary, (mode_key,), (mode_key,))
        if not sources:
            errors.append(f"summary {mode_key} missing (expected {expected!r})")
        for where, val in sources:
            if str(val) != expected:
                errors.append(
                    f"summary {where} {val!r} != plan arm {mode_key} {expected!r}"
                )
    return errors


def schedule_expected(plan):
    sched = plan.get("schedule") if isinstance(plan.get("schedule"), dict) else {}

    def pick(key, default, alt=None):
        if key in sched and sched.get(key) is not None:
            return sched.get(key)
        if alt is not None and alt in sched and sched.get(alt) is not None:
            return sched.get(alt)
        return default

    return {
        "policy": "pulse",
        "start": pick("ictpd_teacher_start", 5, "start"),
        "ramp": pick("ramp_epochs", 5, "ramp"),
        "decay_start": pick("decay_start", 30),
        "end": pick("end", 60),
        "ictpd_weight": pick("ictpd_weight", 0.1),
        "ecsr_weight": pick("ecsr_weight", 0.05),
        "ecsr_student_start": pick("ecsr_student_start", 5),
        "ictpd_student_start": pick("ictpd_student_start", 6),
    }


def _check_config_value(sources, expected, label, errors, kind="num",
                        mandatory=True, allow_none=False):
    if not sources:
        if mandatory:
            errors.append(f"config {label} missing (expected {expected!r})")
        return
    for where, val in sources:
        if val is None:
            if allow_none:
                continue
            errors.append(f"config {where} ({label}) is null (expected {expected!r})")
            continue
        if kind == "str":
            ok = str(val) == str(expected)
        else:
            fv = as_num(val)
            fe = as_num(expected)
            ok = fv is not None and fe is not None and abs(fv - fe) <= 1e-9
        if not ok:
            errors.append(
                f"config {where} ({label}) = {val!r} != expected {expected!r}"
            )


def validate_config(config, plan, arm):
    errors = []
    if config.get("impl_version") != plan.get("impl_version"):
        errors.append(
            f"config impl_version {config.get('impl_version')!r} != plan impl_version {plan.get('impl_version')!r}"
        )

    ictpd_mode = str(arm.get("ictpd_mode", "off"))
    for mode_key in ("router_mode", "ictpd_mode", "ecsr_mode"):
        expected = str(arm.get(mode_key, "off"))
        sources = source_values(config, (mode_key,), (mode_key,))
        _check_config_value(sources, expected, mode_key, errors, kind="str",
                            mandatory=True)

    expected_sched = schedule_expected(plan)
    _check_config_value(
        source_values(config, ("innovation_policy", "policy"), ("policy", "innovation_policy")),
        expected_sched["policy"], "innovation_policy", errors, kind="str",
    )
    _check_config_value(
        source_values(config, ("innovation_start", "start"), ("start", "innovation_start")),
        expected_sched["start"], "innovation_start", errors,
    )
    _check_config_value(
        source_values(config, ("innovation_ramp", "ramp"), ("ramp", "innovation_ramp")),
        expected_sched["ramp"], "innovation_ramp", errors,
    )
    _check_config_value(
        source_values(config, ("innovation_decay_start", "decay_start"),
                      ("decay_start", "innovation_decay_start")),
        expected_sched["decay_start"], "innovation_decay_start", errors,
    )
    _check_config_value(
        source_values(config, ("innovation_end", "end"), ("end", "innovation_end")),
        expected_sched["end"], "innovation_end", errors,
    )
    _check_config_value(
        source_values(config, ("ictpd_weight",), ("ictpd_weight",)),
        expected_sched["ictpd_weight"], "ictpd_weight", errors,
    )
    _check_config_value(
        source_values(config, ("ecsr_weight",), ("ecsr_weight",)),
        expected_sched["ecsr_weight"], "ecsr_weight", errors,
    )
    _check_config_value(
        source_values(config, ("ecsr_student_start",), ("ecsr_student_start",)),
        expected_sched["ecsr_student_start"], "ecsr_student_start", errors,
    )

    student_sources = source_values(
        config, ("ictpd_student_start",), ("ictpd_student_start",)
    )
    if ictpd_mode.startswith("v4_"):
        # Run4 pre-registration fixes the v4 student start to epoch 6.
        _check_config_value(
            student_sources, 6, "ictpd_student_start", errors, mandatory=True,
        )
    else:
        # Non-v4 arms: value 5 when present, absent/None allowed.
        _check_config_value(
            student_sources, 5, "ictpd_student_start", errors,
            mandatory=False, allow_none=True,
        )

    # Asset sha256 validation for ICTPD v4 modes.
    assets = plan.get("assets") if isinstance(plan.get("assets"), dict) else {}
    plan_bank_sha = (
        (assets.get("ictpd_bank") or {}).get("sha256")
        if isinstance(assets.get("ictpd_bank"), dict)
        else assets.get("ictpd_bank")
    )
    plan_stats_sha = (
        (assets.get("ictpd_v4_center_stats") or {}).get("sha256")
        if isinstance(assets.get("ictpd_v4_center_stats"), dict)
        else assets.get("ictpd_v4_center_stats")
    )

    bank_cfg = config.get("ictpd_bank")
    stats_cfg = config.get("ictpd_v4_center_stats")
    bank_sha = bank_cfg.get("sha256") if isinstance(bank_cfg, dict) else None
    stats_sha = stats_cfg.get("sha256") if isinstance(stats_cfg, dict) else None

    if ictpd_mode in ICTPD_REQUIRED_ASSETS:
        if not plan_bank_sha:
            errors.append("plan.assets.ictpd_bank.sha256 missing")
        elif not bank_sha:
            errors.append("config ictpd_bank.sha256 missing for mode " + ictpd_mode)
        elif not sha_matches(bank_sha, plan_bank_sha):
            errors.append(
                f"config ictpd_bank.sha256 {bank_sha!r} != plan {plan_bank_sha!r}"
            )
        if not plan_stats_sha:
            errors.append("plan.assets.ictpd_v4_center_stats.sha256 missing")
        elif not stats_sha:
            errors.append(
                "config ictpd_v4_center_stats.sha256 missing for mode " + ictpd_mode
            )
        elif not sha_matches(stats_sha, plan_stats_sha):
            errors.append(
                f"config ictpd_v4_center_stats.sha256 {stats_sha!r} != plan {plan_stats_sha!r}"
            )
    elif ictpd_mode == "v4_sign":
        # v4_sign does not require the assets, but any non-null value must match.
        if bank_cfg is not None:
            if not plan_bank_sha:
                errors.append("plan.assets.ictpd_bank.sha256 missing")
            elif not bank_sha:
                errors.append("config ictpd_bank missing sha256 for v4_sign")
            elif not sha_matches(bank_sha, plan_bank_sha):
                errors.append(
                    f"config ictpd_bank.sha256 {bank_sha!r} != plan {plan_bank_sha!r}"
                )
        if stats_cfg is not None:
            if not plan_stats_sha:
                errors.append("plan.assets.ictpd_v4_center_stats.sha256 missing")
            elif not stats_sha:
                errors.append(
                    "config ictpd_v4_center_stats missing sha256 for v4_sign"
                )
            elif not sha_matches(stats_sha, plan_stats_sha):
                errors.append(
                    f"config ictpd_v4_center_stats.sha256 {stats_sha!r} != plan {plan_stats_sha!r}"
                )
    return errors


def validate_checkpoints(summary, run_dir: Path):
    """Validate best/last checkpoints.

    Returns dict with paths, summary sha values, actual computed shas and
    missing/invalid reason lists.
    """
    out = {
        "best_path": None,
        "last_path": None,
        "summary_best_sha": None,
        "summary_last_sha": None,
        "actual_best_sha": None,
        "actual_last_sha": None,
        "missing": [],
        "invalid": [],
    }
    missing = out["missing"]
    invalid = out["invalid"]

    summary_best_sha = summary.get("best_checkpoint_sha256")
    if not summary_best_sha:
        invalid.append("summary best_checkpoint_sha256 missing")
    else:
        out["summary_best_sha"] = str(summary_best_sha)

    best_raw = None
    for key in ("best_checkpoint", "best_ckpt", "best_checkpoint_path", "best"):
        if summary.get(key):
            best_raw = summary.get(key)
            break
    best_path = resolve_arm_path(best_raw, run_dir)
    out["best_path"] = best_path
    if best_path is None:
        invalid.append("summary best_checkpoint path missing")
    elif not best_path.is_file():
        missing.append(f"missing best checkpoint: {best_path}")
    else:
        actual_best = sha256_file(best_path)
        out["actual_best_sha"] = actual_best
        if out["summary_best_sha"] and not sha_matches(
            actual_best, out["summary_best_sha"]
        ):
            invalid.append(
                f"best checkpoint sha256 mismatch: actual {actual_best} != summary {out['summary_best_sha']}"
            )

    last_summary_sha = None
    for key in ("last_checkpoint_sha256", "last_ckpt_sha256"):
        if summary.get(key):
            last_summary_sha = str(summary.get(key))
            break
    out["summary_last_sha"] = last_summary_sha

    last_raw = None
    for key in ("last_checkpoint", "last_ckpt", "last_checkpoint_path", "last"):
        if summary.get(key):
            last_raw = summary.get(key)
            break
    last_path = resolve_arm_path(last_raw, run_dir)
    if last_path is None:
        if best_path is not None:
            last_path = best_path.parent / "last.pth"
        else:
            last_path = run_dir / "last.pth"
    out["last_path"] = last_path
    if not last_path.is_file():
        missing.append(f"missing last checkpoint: {last_path}")
    else:
        actual_last = sha256_file(last_path)
        out["actual_last_sha"] = actual_last
        if last_summary_sha and not sha_matches(actual_last, last_summary_sha):
            invalid.append(
                f"last checkpoint sha256 mismatch: actual {actual_last} != summary {last_summary_sha}"
            )
    return out


def validate_diag_file(path: Path, run_name: str, expected_sha, kind: str):
    missing = []
    invalid = []
    if not path.is_file():
        return None, [f"missing diagnostics_val_{kind}.json"], invalid
    try:
        data = load_json_file(path)
    except Exception as exc:  # noqa: BLE001
        return None, missing, [f"diagnostics_val_{kind}.json invalid JSON: {exc}"]
    if not isinstance(data, dict):
        return None, missing, [f"diagnostics_val_{kind}.json must be a JSON object"]
    if data.get("schema") != DIAG_SCHEMA:
        invalid.append(
            f"diagnostics_val_{kind}.json schema {data.get('schema')!r} != {DIAG_SCHEMA!r}"
        )
    if data.get("run") != run_name:
        invalid.append(
            f"diagnostics_val_{kind}.json run {data.get('run')!r} != {run_name!r}"
        )
    if "split" in data and data.get("split") != "val":
        invalid.append(
            f"diagnostics_val_{kind}.json split {data.get('split')!r} != 'val'"
        )
    ckpt = data.get("checkpoint")
    sha = ckpt.get("sha256") if isinstance(ckpt, dict) else None
    if not sha:
        invalid.append(f"diagnostics_val_{kind}.json checkpoint.sha256 missing")
    elif expected_sha:
        if not sha_matches(sha, expected_sha):
            invalid.append(
                f"diagnostics_val_{kind}.json checkpoint sha256 {sha!r} != expected {expected_sha!r}"
            )
    return data, missing, invalid


def diag_public(diag, path: Path):
    if not isinstance(diag, dict):
        return {"present": False, "path": str(path)}
    ckpt = diag.get("checkpoint") if isinstance(diag.get("checkpoint"), dict) else {}
    ictpd = diag.get("ictpd") if isinstance(diag.get("ictpd"), dict) else {}
    ecsr = diag.get("ecsr") if isinstance(diag.get("ecsr"), dict) else {}
    cf = diag.get("counterfactual") if isinstance(diag.get("counterfactual"), dict) else {}
    out = {
        "present": True,
        "path": str(path),
        "schema": diag.get("schema"),
        "run": diag.get("run"),
        "checkpoint_sha256": ckpt.get("sha256"),
        "ictpd_available": bool(ictpd.get("available", False)) if ictpd else False,
        "ecsr_available": bool(ecsr.get("available", False)) if ecsr else False,
        "counterfactual_available": bool(cf.get("available", False)) if cf else False,
    }
    if "epoch" in ckpt:
        out["checkpoint_epoch"] = ckpt.get("epoch")
    return out


def evaluate_run(plan, arm, run_dir: Path):
    """Validate one run and compute metrics (never raises on missing/invalid)."""
    arm_key = arm.get("arm") or arm.get("name") or "B"
    run = str(arm.get("run", ""))
    result = {
        "arm": arm_key,
        "run": run,
        "status": "missing",
        "reasons": [],
        "metrics": {},
        "diagnostics": {},
        "checks": {},
        "summary": None,
        "config": None,
        "diag_best": None,
        "diag_last": None,
    }
    missing = []
    invalid = []
    checks = result["checks"]

    if not run_dir.is_dir():
        msg = f"missing run directory: {run_dir}"
        checks["run_dir"] = {"ok": False, "errors": [msg]}
        result.update(status="missing", reasons=[msg])
        result["metrics"] = merge_metrics({}, {})
        return result
    checks["run_dir"] = {"ok": True, "errors": []}

    summary_path = run_dir / "summary.json"
    config_path = run_dir / "config.json"
    csv_path = run_dir / "train_log.csv"

    summary = None
    summary_errors = []
    summary_missing = []
    if not summary_path.is_file():
        summary_missing.append("missing summary.json")
    else:
        try:
            loaded = load_json_file(summary_path)
            if isinstance(loaded, dict):
                summary = loaded
            else:
                summary_errors.append("summary.json must be a JSON object")
        except Exception as exc:  # noqa: BLE001
            summary_errors.append(f"summary.json invalid JSON: {exc}")
    if isinstance(summary, dict):
        summary_errors.extend(validate_summary(summary, plan, arm))
    checks["summary"] = {
        "ok": not summary_missing and not summary_errors,
        "errors": summary_missing + summary_errors,
    }
    missing.extend(summary_missing)
    invalid.extend(summary_errors)
    result["summary"] = summary

    config = None
    config_errors = []
    config_missing = []
    if not config_path.is_file():
        config_missing.append("missing config.json")
    else:
        try:
            loaded = load_json_file(config_path)
            if isinstance(loaded, dict):
                config = loaded
            else:
                config_errors.append("config.json must be a JSON object")
        except Exception as exc:  # noqa: BLE001
            config_errors.append(f"config.json invalid JSON: {exc}")
    if isinstance(config, dict):
        config_errors.extend(validate_config(config, plan, arm))
    checks["config"] = {
        "ok": not config_missing and not config_errors,
        "errors": config_missing + config_errors,
    }
    missing.extend(config_missing)
    invalid.extend(config_errors)
    result["config"] = config

    rows, _headers, tl_missing, tl_invalid = validate_train_log(
        csv_path, plan.get("epochs")
    )
    checks["train_log"] = {
        "ok": not tl_missing and not tl_invalid,
        "errors": tl_missing + tl_invalid,
    }
    missing.extend(tl_missing)
    invalid.extend(tl_invalid)

    ckpt_info = None
    if isinstance(summary, dict):
        ckpt_info = validate_checkpoints(summary, run_dir)
        ckpt_errors = ckpt_info["missing"] + ckpt_info["invalid"]
        checks["checkpoints"] = {"ok": not ckpt_errors, "errors": ckpt_errors}
        missing.extend(ckpt_info["missing"])
        invalid.extend(ckpt_info["invalid"])
    else:
        checks["checkpoints"] = {
            "ok": False,
            "errors": ["cannot validate checkpoints: summary.json unavailable"],
        }

    expected_best_sha = None
    expected_last_sha = None
    if isinstance(summary, dict):
        expected_best_sha = (
            ckpt_info.get("summary_best_sha") if ckpt_info else None
        ) or summary.get("best_checkpoint_sha256")
        expected_last_sha = (
            ckpt_info.get("summary_last_sha") if ckpt_info else None
        ) or summary.get("last_checkpoint_sha256")
    if not expected_best_sha and ckpt_info:
        expected_best_sha = ckpt_info.get("actual_best_sha")
    if not expected_last_sha and ckpt_info:
        expected_last_sha = ckpt_info.get("actual_last_sha")
    expected_best_sha = expected_best_sha or None
    expected_last_sha = expected_last_sha or None

    diag_best_path = run_dir / "diagnostics_val_best.json"
    diag_last_path = run_dir / "diagnostics_val_last.json"
    diag_best, db_missing, db_invalid = validate_diag_file(
        diag_best_path, run, expected_best_sha, "best"
    )
    checks["diagnostics_val_best"] = {
        "ok": not db_missing and not db_invalid,
        "errors": db_missing + db_invalid,
    }
    missing.extend(db_missing)
    invalid.extend(db_invalid)
    result["diag_best"] = diag_best

    diag_last, dl_missing, dl_invalid = validate_diag_file(
        diag_last_path, run, expected_last_sha, "last"
    )
    checks["diagnostics_val_last"] = {
        "ok": not dl_missing and not dl_invalid,
        "errors": dl_missing + dl_invalid,
    }
    missing.extend(dl_missing)
    invalid.extend(dl_invalid)
    result["diag_last"] = diag_last

    summary_metrics = metrics_from_summary(summary)
    csv_metrics = metrics_from_rows(rows) if rows else {}
    metrics = merge_metrics(csv_metrics, summary_metrics)

    best_sha = None
    last_sha = None
    if isinstance(summary, dict):
        if summary.get("best_checkpoint_sha256"):
            best_sha = str(summary.get("best_checkpoint_sha256"))
        if summary.get("last_checkpoint_sha256"):
            last_sha = str(summary.get("last_checkpoint_sha256"))
    if not best_sha and ckpt_info and ckpt_info.get("actual_best_sha"):
        best_sha = ckpt_info.get("actual_best_sha")
    if not last_sha and ckpt_info and ckpt_info.get("actual_last_sha"):
        last_sha = ckpt_info.get("actual_last_sha")
    if not last_sha and isinstance(diag_last, dict):
        ck = diag_last.get("checkpoint")
        if isinstance(ck, dict) and ck.get("sha256"):
            last_sha = str(ck.get("sha256"))
    if best_sha:
        metrics["best_checkpoint_sha256"] = best_sha
    if last_sha:
        metrics["last_checkpoint_sha256"] = last_sha
    result["metrics"] = metrics
    result["diagnostics"] = {
        "val_best": diag_public(diag_best, diag_best_path),
        "val_last": diag_public(diag_last, diag_last_path),
    }

    reasons = missing + invalid
    if missing:
        status = "missing"
    elif invalid:
        status = "invalid"
    else:
        status = "complete"
    result["status"] = status
    result["reasons"] = reasons
    return result


# ---------------------------------------------------------------------------
# diagnostics extraction (alias tolerant)
# ---------------------------------------------------------------------------


def stage_view(obj):
    if not isinstance(obj, dict):
        return {}
    if isinstance(obj.get("scalars"), dict):
        merged = dict(obj)
        merged.update(obj["scalars"])
        return merged
    if isinstance(obj.get("metrics"), dict):
        merged = dict(obj)
        merged.update(obj["metrics"])
        return merged
    return obj


def _weighted_avg(pairs):
    vals = [(float(v), w) for v, w in pairs if v is not None]
    if not vals:
        return None
    if all(w is not None and w > 0 for _, w in vals):
        total = sum(w for _, w in vals)
        if total > 0:
            return sum(v * w for v, w in vals) / total
    return sum(v for v, _ in vals) / float(len(vals))


def _agg_coverage(stages, value_keys, n_keys, covered_count_keys):
    cov_total = 0.0
    n_total = 0.0
    counts_ok = bool(stages)
    for _label, stage in stages:
        cov_n = first_num(stage, covered_count_keys)
        n = first_num(stage, n_keys)
        if cov_n is None or n is None:
            counts_ok = False
            break
        cov_total += cov_n
        n_total += n
    if counts_ok and n_total > 0:
        return cov_total / n_total
    pairs = []
    for _label, stage in stages:
        val = first_num(stage, value_keys)
        n = first_num(stage, n_keys)
        if val is not None:
            pairs.append((val, n))
    if not pairs:
        return None
    if all(n is not None and n > 0 for _, n in pairs):
        total = sum(n for _, n in pairs)
        return sum(v * n for v, n in pairs) / total
    # no usable counts: require every stage (min), conservative
    return min(v for v, _ in pairs)


def _agg_g_positive(stages):
    pairs = []
    for _label, stage in stages:
        val = first_num(stage, ["g_positive_fraction"])
        if val is None:
            continue
        gs = first_num(stage, ["gt_stable_n"])
        gc = first_num(stage, ["gt_changed_n"])
        weight = None
        if gs is not None or gc is not None:
            weight = (gs or 0.0) + (gc or 0.0)
        pairs.append((val, weight))
    if not pairs:
        return None
    if all(w is not None and w > 0 for _, w in pairs):
        total = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / total
    # Conservative fallback: every stage must satisfy the upper bound.
    return max(v for v, _ in pairs)


def _agg_g_gap(stages):
    changed = []
    stable = []
    gaps = []
    for _label, stage in stages:
        mc = first_num(stage, ["g_mean_changed"])
        ms = first_num(stage, ["g_mean_stable"])
        gap = first_num(stage, ["g_gap"])
        if mc is not None:
            w = first_num(stage, ["gt_changed_n"])
            if w is None:
                w = first_num(stage, ["pos_group_n"])
            changed.append((mc, w))
        if ms is not None:
            w = first_num(stage, ["gt_stable_n"])
            if w is None:
                w = first_num(stage, ["neg_group_n"])
            stable.append((ms, w))
        if gap is not None:
            gs = first_num(stage, ["gt_stable_n"])
            gc = first_num(stage, ["gt_changed_n"])
            w = None
            if gs is not None or gc is not None:
                w = (gs or 0.0) + (gc or 0.0)
            gaps.append((gap, w))
    if changed and stable:
        mc_agg = _weighted_avg(changed)
        ms_agg = _weighted_avg(stable)
        if mc_agg is not None and ms_agg is not None:
            return mc_agg - ms_agg
    if gaps:
        return _weighted_avg(gaps)
    return None


def extract_ictpd_diag(diag):
    out = {
        "available": False,
        "counterfactual": {
            "available": False,
            "delta_fp": None,
            "delta_fn": None,
        },
        "coverage_pos": None,
        "coverage_neg": None,
        "g_positive_fraction": None,
        "g_gap": None,
        "g_mean_changed": None,
        "g_mean_stable": None,
        "issues": [],
    }
    if not isinstance(diag, dict):
        out["issues"].append("diagnostics missing")
        return out
    sec = diag.get("ictpd")
    if not isinstance(sec, dict):
        out["issues"].append("ictpd section missing")
        sec = {}
    else:
        if "available" in sec:
            out["available"] = bool(sec.get("available"))
        else:
            out["available"] = True
        if not out["available"]:
            out["issues"].append("ictpd available is false")

    scalars = sec.get("scalars") if isinstance(sec.get("scalars"), dict) else {}
    stages = []
    for label, keys in (
        ("stage2", ("stage2", "stage_2")),
        ("stage3", ("stage3", "stage_3")),
    ):
        found = False
        for source in (scalars, sec):
            if not isinstance(source, dict):
                continue
            for key in keys:
                if isinstance(source.get(key), dict):
                    stages.append((label, stage_view(source[key])))
                    found = True
                    break
            if found:
                break
    if not stages:
        flat_source = scalars if scalars else sec
        flat = stage_view(flat_source)
        known = (
            "coverage_pos",
            "coverage_neg",
            "g_positive_fraction",
            "g_gap",
            "g_mean_changed",
            "g_mean_stable",
        )
        if any(k in flat for k in known):
            stages = [("aggregate", flat)]
        elif flat_source:
            out["issues"].append("ictpd stage2/stage3 scalars missing")

    if stages:
        out["coverage_pos"] = _agg_coverage(
            stages,
            ["coverage_pos"],
            ["pos_group_n"],
            ["pos_covered_n", "covered_pos_n", "pos_coverage_n", "pos_hit_n"],
        )
        out["coverage_neg"] = _agg_coverage(
            stages,
            ["coverage_neg"],
            ["neg_group_n"],
            ["neg_covered_n", "covered_neg_n", "neg_coverage_n", "neg_hit_n"],
        )
        out["g_positive_fraction"] = _agg_g_positive(stages)
        out["g_gap"] = _agg_g_gap(stages)
        out["g_mean_changed"] = _weighted_avg(
            [
                (
                    first_num(st, ["g_mean_changed"]),
                    first_num(st, ["gt_changed_n", "pos_group_n"]),
                )
                for _, st in stages
                if first_num(st, ["g_mean_changed"]) is not None
            ]
        )
        out["g_mean_stable"] = _weighted_avg(
            [
                (
                    first_num(st, ["g_mean_stable"]),
                    first_num(st, ["gt_stable_n", "neg_group_n"]),
                )
                for _, st in stages
                if first_num(st, ["g_mean_stable"]) is not None
            ]
        )
        # Prime fallback: top-level scalar values if stage aggregation lacked them.
        top_scalars = scalars if scalars else {}
        for key in ("coverage_pos", "coverage_neg", "g_positive_fraction", "g_gap"):
            if out[key] is None:
                direct = first_num(top_scalars, [key])
                if direct is not None:
                    out[key] = direct

    cf = None
    for cand in (
        diag.get("counterfactual"),
        sec.get("counterfactual") if isinstance(sec, dict) else None,
        scalars.get("counterfactual") if isinstance(scalars, dict) else None,
    ):
        if isinstance(cand, dict):
            cf = cand
            break
    if cf is None and ("delta_fp" in sec or "delta_fn" in sec):
        cf = sec
    if cf is not None:
        cf_avail = bool(cf.get("available", False))
        delta_fp = first_num(cf, ["delta_fp", "cf_delta_fp", "fp_delta"])
        delta_fn = first_num(cf, ["delta_fn", "cf_delta_fn", "fn_delta"])
        out["counterfactual"] = {
            "available": cf_avail,
            "delta_fp": delta_fp,
            "delta_fn": delta_fn,
        }
    else:
        out["issues"].append("counterfactual section missing")
    return out


def _check_ictpd_kind(kind, diag, spec):
    ex = extract_ictpd_diag(diag)
    reasons = []
    conditions = {}

    cf = ex["counterfactual"]
    cf_ok = (
        bool(cf.get("available"))
        and cf.get("delta_fp") is not None
        and cf.get("delta_fn") is not None
        and cf["delta_fp"] < 0
        and cf["delta_fn"] < 0
    )
    conditions["counterfactual"] = {
        "passed": cf_ok,
        "available": bool(cf.get("available")),
        "delta_fp": cf.get("delta_fp"),
        "delta_fn": cf.get("delta_fn"),
        "requirement": "available and delta_fp < 0 and delta_fn < 0",
    }
    if not cf_ok:
        reasons.append(
            f"{kind}: counterfactual unavailable or deltas not both < 0 "
            f"(available={cf.get('available')}, delta_fp={cf.get('delta_fp')}, "
            f"delta_fn={cf.get('delta_fn')})"
        )

    cov_pos_min = spec["coverage_pos_min"]
    cov_neg_min = spec["coverage_neg_min"]
    g_pos_max = spec["g_positive_fraction_max"]
    g_gap_min = spec["g_gap_min"]
    specs = (
        ("coverage_pos", ">=", cov_pos_min, ex["coverage_pos"]),
        ("coverage_neg", ">=", cov_neg_min, ex["coverage_neg"]),
        ("g_positive_fraction", "<=", g_pos_max, ex["g_positive_fraction"]),
        ("g_gap", ">=", g_gap_min, ex["g_gap"]),
    )
    for name, op, threshold, value in specs:
        if value is None:
            ok = False
            reasons.append(f"{kind}: {name} missing")
        elif op == ">=":
            ok = value >= threshold - EPS
        else:
            ok = value <= threshold + EPS
        conditions[name] = {
            "passed": bool(ok),
            "value": value,
            "op": op,
            "threshold": threshold,
        }
        if value is not None and not ok:
            reasons.append(
                f"{kind}: {name} {value} fails {op} {threshold}"
            )

    for issue in ex.get("issues", []):
        if issue == "ictpd available is false" and not any(
            "ictpd available" in r for r in reasons
        ):
            reasons.append(f"{kind}: ictpd unavailable")
    passed = bool(ex["available"]) and all(
        c["passed"] for c in conditions.values()
    )
    return {
        "passed": passed,
        "available": bool(ex["available"]),
        "conditions": conditions,
        "extracted": {
            "coverage_pos": ex["coverage_pos"],
            "coverage_neg": ex["coverage_neg"],
            "g_positive_fraction": ex["g_positive_fraction"],
            "g_gap": ex["g_gap"],
            "g_mean_changed": ex["g_mean_changed"],
            "g_mean_stable": ex["g_mean_stable"],
        },
        "reasons": reasons,
    }


def eval_ictpd_gate(arm_eval, spec):
    if arm_eval.get("status") != "complete":
        return {
            "passed": False,
            "detail": {
                "reasons": [f"arm run status is {arm_eval.get('status')}"],
                "kinds": {},
            },
        }
    kinds = {}
    reasons = []
    for kind in ("best", "last"):
        res = _check_ictpd_kind(kind, arm_eval.get(f"diag_{kind}"), spec)
        kinds[kind] = {
            "passed": res["passed"],
            "available": res["available"],
            "conditions": res["conditions"],
            "extracted": res["extracted"],
        }
        reasons.extend(res["reasons"])
    passed = all(kinds[k]["passed"] for k in kinds)
    return {
        "passed": passed,
        "detail": {
            "reasons": reasons,
            "kinds": kinds,
            "thresholds": {
                "coverage_pos_min": spec["coverage_pos_min"],
                "coverage_neg_min": spec["coverage_neg_min"],
                "g_positive_fraction_max": spec["g_positive_fraction_max"],
                "g_gap_min": spec["g_gap_min"],
            },
        },
    }


def extract_ecsr_diag(diag):
    out = {"available": False, "scalars": {}, "issues": []}
    if not isinstance(diag, dict):
        out["issues"].append("diagnostics missing")
        return out
    sec = diag.get("ecsr")
    if not isinstance(sec, dict):
        out["issues"].append("ecsr section missing")
        return out
    out["available"] = bool(sec.get("available", True))
    if not out["available"]:
        out["issues"].append("ecsr unavailable")
    scalars = {}
    for key, value in sec.items():
        if key == "scalars":
            continue
        scalars[key] = value
    if isinstance(sec.get("scalars"), dict):
        scalars.update(sec["scalars"])
    out["scalars"] = scalars
    return out


ECSR_ALIASES = {
    "pair_auroc": ("pair_auroc", "auroc", "pair_auroc_raw"),
    "pair_selected_frac": ("pair_selected_frac", "selected_frac", "pair_sel_frac"),
    "pair_add_n": ("pair_add_n", "add_pair_n", "add_n", "selected_add_n"),
    "pair_remove_n": ("pair_remove_n", "remove_pair_n", "remove_n", "selected_remove_n"),
    "pair_sep_mean_u_le0": (
        "pair_sep_mean_u_le0",
        "sep_mean_u_le0",
        "pair_sep_u_le0",
        "sep_u_le0_mean",
    ),
    "add_n": ("add_n", "pair_add_n"),
    "remove_n": ("remove_n", "pair_remove_n"),
}


def _ecsr_numeric_check(found, value, name, op, threshold, extra_max=None):
    cond = {"present": bool(found), "op": op, "threshold": threshold}
    if not found:
        cond["passed"] = False
        cond["reason"] = f"{name} missing"
        return cond
    num = as_num(value)
    if num is None:
        cond["value"] = value
        cond["passed"] = False
        cond["reason"] = f"{name} is null/invalid ({value!r})"
        return cond
    cond["value"] = num
    if op == ">=":
        ok = num >= threshold - EPS
    elif op == ">":
        ok = num > threshold
    else:
        ok = True
    if ok and extra_max is not None:
        ok = num <= extra_max + EPS
    cond["passed"] = bool(ok)
    if not ok:
        cond["reason"] = f"{name} {num} fails {op} {threshold}" + (
            f"..{extra_max}" if extra_max is not None else ""
        )
    return cond


def _check_ecsr_kind(kind, diag, spec, point=False):
    ex = extract_ecsr_diag(diag)
    reasons = []
    conditions = {}
    scalars = ex["scalars"]

    if not ex["available"]:
        reasons.append(f"{kind}: ecsr unavailable")

    if not point:
        req = (
            ("pair_auroc", ECSR_ALIASES["pair_auroc"], ">=", spec["pair_auroc_min"], None),
            (
                "pair_selected_frac",
                ECSR_ALIASES["pair_selected_frac"],
                ">=",
                spec["pair_selected_frac_min"],
                spec["pair_selected_frac_max"],
            ),
            (
                "pair_add_n",
                ECSR_ALIASES["pair_add_n"],
                ">=",
                spec["pair_min_n"],
                None,
            ),
            (
                "pair_remove_n",
                ECSR_ALIASES["pair_remove_n"],
                ">=",
                spec["pair_min_n"],
                None,
            ),
            (
                "pair_sep_mean_u_le0",
                ECSR_ALIASES["pair_sep_mean_u_le0"],
                ">=",
                spec["pair_sep_mean_u_le0_min"],
                None,
            ),
        )
        for name, aliases, op, threshold, extra_max in req:
            found, value, _key = lookup_field(scalars, aliases)
            if name == "pair_auroc" and found and value is None:
                cond = {
                    "present": True,
                    "value": None,
                    "passed": False,
                    "reason": "pair_auroc is null (single class)",
                    "op": op,
                    "threshold": threshold,
                }
            elif not found:
                cond = {
                    "present": False,
                    "passed": False,
                    "reason": f"{name} missing",
                    "op": op,
                    "threshold": threshold,
                }
            else:
                cond = _ecsr_numeric_check(
                    found, value, name, op, threshold, extra_max
                )
            conditions[name] = cond
            if not cond["passed"]:
                reasons.append(f"{kind}: {cond.get('reason', name + ' failed')}")
    else:
        # v4_point: only these fields, and only when present.
        req = (
            ("add_n", ECSR_ALIASES["add_n"], ">=", spec["pair_min_n"], None),
            ("remove_n", ECSR_ALIASES["remove_n"], ">=", spec["pair_min_n"], None),
            (
                "pair_selected_frac",
                ECSR_ALIASES["pair_selected_frac"],
                ">=",
                spec["pair_selected_frac_min"],
                spec["pair_selected_frac_max"],
            ),
            (
                "pair_sep_mean_u_le0",
                ECSR_ALIASES["pair_sep_mean_u_le0"],
                ">=",
                spec["pair_sep_mean_u_le0_min"],
                None,
            ),
        )
        for name, aliases, op, threshold, extra_max in req:
            found, value, _key = lookup_field(scalars, aliases)
            if not found:
                conditions[name] = {
                    "present": False,
                    "skipped": True,
                    "passed": True,
                    "reason": "field not present",
                }
                continue
            cond = _ecsr_numeric_check(
                found, value, name, op, threshold, extra_max
            )
            conditions[name] = cond
            if not cond["passed"]:
                reasons.append(f"{kind}: {cond.get('reason', name + ' failed')}")

    passed = bool(ex["available"]) and all(
        c["passed"] for c in conditions.values()
    )
    return {
        "passed": passed,
        "available": bool(ex["available"]),
        "conditions": conditions,
        "scalars": scalars,
        "reasons": reasons,
    }


def eval_ecsr_gate(arm_eval, spec, point=False):
    gate_name = "ecsr_point" if point else "ecsr"
    if arm_eval.get("status") != "complete":
        return {
            "passed": False,
            "detail": {
                "gate": gate_name,
                "reasons": [f"arm run status is {arm_eval.get('status')}"],
                "kinds": {},
            },
        }
    kinds = {}
    reasons = []
    for kind in ("best", "last"):
        res = _check_ecsr_kind(
            kind, arm_eval.get(f"diag_{kind}"), spec, point=point
        )
        kinds[kind] = {
            "passed": res["passed"],
            "available": res["available"],
            "conditions": res["conditions"],
        }
        reasons.extend(res["reasons"])
    passed = all(kinds[k]["passed"] for k in kinds)
    detail = {
        "gate": gate_name,
        "reasons": reasons,
        "kinds": kinds,
    }
    if point:
        detail["mode"] = "v4_point_fields_only_when_present"
    else:
        detail["thresholds"] = {
            "pair_auroc_min": spec["pair_auroc_min"],
            "pair_selected_frac_min": spec["pair_selected_frac_min"],
            "pair_selected_frac_max": spec["pair_selected_frac_max"],
            "pair_min_n": spec["pair_min_n"],
            "pair_sep_mean_u_le0_min": spec["pair_sep_mean_u_le0_min"],
        }
    return {"passed": passed, "detail": detail}


# ---------------------------------------------------------------------------
# gate spec / arm helpers
# ---------------------------------------------------------------------------


def gate_spec(plan):
    spec = plan.get("gate_spec") if isinstance(plan.get("gate_spec"), dict) else {}
    perf = spec.get("performance") if isinstance(spec.get("performance"), dict) else {}
    ictpd = spec.get("ictpd") if isinstance(spec.get("ictpd"), dict) else {}
    ecsr = spec.get("ecsr") if isinstance(spec.get("ecsr"), dict) else {}

    def num(mapping, key, default):
        val = as_num(mapping.get(key))
        return default if val is None else val

    return {
        "f1_baseline_pp": num(perf, "f1_baseline_pp", 0.5),
        "iou_direction": str(perf.get("iou_direction", "positive")),
        "tail20_margin_pp": num(perf, "tail20_margin_pp", -0.3),
        "vs_control_pp": num(perf, "vs_control_pp", 0.2),
        "coverage_pos_min": num(ictpd, "coverage_pos_min", 0.3),
        "coverage_neg_min": num(ictpd, "coverage_neg_min", 0.3),
        "g_positive_fraction_max": num(ictpd, "g_positive_fraction_max", 0.9),
        "g_gap_min": num(ictpd, "g_gap_min", 0.0),
        "pair_auroc_min": num(ecsr, "pair_auroc_min", 0.6),
        "pair_selected_frac_min": num(ecsr, "pair_selected_frac_min", 0.05),
        "pair_selected_frac_max": num(ecsr, "pair_selected_frac_max", 0.9),
        "pair_min_n": num(ecsr, "pair_min_n_each_direction", 50.0),
        "pair_sep_mean_u_le0_min": num(ecsr, "pair_sep_u_le0_min", 0.0),
        "delivery_six_metrics_all_positive": bool(
            spec.get("delivery_six_metrics_all_positive", True)
        ),
    }


def effective_gates(arm_entry):
    gates = arm_entry.get("gates")
    if isinstance(gates, list):
        return list(gates)
    out = []
    ictpd_mode = str(arm_entry.get("ictpd_mode", "off"))
    ecsr_mode = str(arm_entry.get("ecsr_mode", "off"))
    if ictpd_mode in V4_ICTPD_MODES:
        out.append("ictpd")
    if ecsr_mode == "v4_full":
        out.append("ecsr")
    elif ecsr_mode == "v4_point":
        out.append("ecsr_point")
    return out


def vs_control_targets(arm_key, arm_entry, stage_arm_names):
    gates = effective_gates(arm_entry)
    ictpd_mode = str(arm_entry.get("ictpd_mode", "off"))
    ecsr_mode = str(arm_entry.get("ecsr_mode", "off"))
    if arm_key == "I4":
        return ["A"]
    if arm_key == "E4":
        return ["E4_POINT"]
    targets = []
    if "ictpd" in gates or ictpd_mode in V4_ICTPD_MODES:
        targets.append("B")
        if "A" in stage_arm_names and "A" not in targets:
            targets.append("A")
    if "ecsr" in gates or ecsr_mode == "v4_full":
        if "E4_POINT" in stage_arm_names and "E4_POINT" not in targets:
            targets.append("E4_POINT")
    return targets


def arm_complete(arm_eval):
    return isinstance(arm_eval, dict) and arm_eval.get("status") == "complete"


def eval_performance_gate(arm_eval, base_eval, spec, baseline_arm="B"):
    reasons = []
    if not arm_complete(arm_eval):
        reasons.append(f"arm run status is {arm_eval.get('status')}")
    if not arm_complete(base_eval):
        reasons.append(f"baseline {baseline_arm} incomplete")
    am = arm_eval.get("metrics") or {}
    bm = (base_eval or {}).get("metrics") or {}

    af = as_num(am.get("best_val_f1"))
    bf = as_num(bm.get("best_val_f1"))
    aiou = as_num(am.get("iou"))
    biou = as_num(bm.get("iou"))
    atail = as_num(am.get("tail20_f1"))
    btail = as_num(bm.get("tail20_f1"))

    f1_delta_pp = (af - bf) * 100.0 if af is not None and bf is not None else None
    iou_delta = aiou - biou if aiou is not None and biou is not None else None
    tail_delta_pp = (
        (atail - btail) * 100.0 if atail is not None and btail is not None else None
    )

    checks = {}
    f1_ok = f1_delta_pp is not None and f1_delta_pp >= spec["f1_baseline_pp"] - EPS
    checks["best_val_f1_delta_pp"] = {
        "passed": bool(f1_ok),
        "value": f1_delta_pp,
        "op": ">=",
        "threshold": spec["f1_baseline_pp"],
    }
    if f1_delta_pp is None:
        reasons.append("best_val_f1 missing for arm or baseline")
    elif not f1_ok:
        reasons.append(
            f"best_val_f1 delta {f1_delta_pp:.6f}pp < {spec['f1_baseline_pp']}pp"
        )

    if spec["iou_direction"] == "positive":
        iou_ok = iou_delta is not None and iou_delta > 0.0
        iou_op = ">"
    else:
        iou_ok = iou_delta is not None and iou_delta >= spec["iou_direction"]
        iou_op = ">="
    checks["iou_delta"] = {
        "passed": bool(iou_ok),
        "value": iou_delta,
        "op": iou_op,
        "threshold": 0.0 if spec["iou_direction"] == "positive" else spec["iou_direction"],
    }
    if iou_delta is None:
        reasons.append("iou missing for arm or baseline")
    elif not iou_ok:
        reasons.append(f"iou delta {iou_delta} not > 0")

    tail_ok = tail_delta_pp is not None and (
        tail_delta_pp >= spec["tail20_margin_pp"] - EPS
    )
    checks["tail20_delta_pp"] = {
        "passed": bool(tail_ok),
        "value": tail_delta_pp,
        "op": ">=",
        "threshold": spec["tail20_margin_pp"],
    }
    if tail_delta_pp is None:
        reasons.append("tail20_f1 missing for arm or baseline")
    elif not tail_ok:
        reasons.append(
            f"tail20 delta {tail_delta_pp:.6f}pp < {spec['tail20_margin_pp']}pp"
        )

    passed = bool(
        arm_complete(arm_eval)
        and arm_complete(base_eval)
        and all(c["passed"] for c in checks.values())
    )
    return {
        "passed": passed,
        "detail": {
            "reasons": reasons,
            "checks": checks,
            "baseline_arm": baseline_arm,
            "arm_best_val_f1": af,
            "baseline_best_val_f1": bf,
            "arm_tail20_f1": atail,
            "baseline_tail20_f1": btail,
            "arm_iou": aiou,
            "baseline_iou": biou,
            "thresholds": {
                "f1_baseline_pp": spec["f1_baseline_pp"],
                "iou_direction": spec["iou_direction"],
                "tail20_margin_pp": spec["tail20_margin_pp"],
            },
        },
    }


def eval_vs_control_gate(arm_key, arm_eval, targets, eval_by_arm, spec):
    reasons = []
    comparisons = []
    if not arm_complete(arm_eval):
        reasons.append(f"arm run status is {arm_eval.get('status')}")
    if not targets:
        reasons.append("no control target")
    am = arm_eval.get("metrics") or {}
    af = as_num(am.get("best_val_f1"))
    all_ok = bool(targets)
    for target in targets:
        ctrl_eval = eval_by_arm.get(target)
        comp = {
            "control_arm": target,
            "control_run": (
                ctrl_eval.get("run") if isinstance(ctrl_eval, dict) else None
            ),
            "arm_best_val_f1": af,
            "control_best_val_f1": None,
            "delta_pp": None,
            "threshold_pp": spec["vs_control_pp"],
            "passed": False,
        }
        if ctrl_eval is None:
            comp["reason"] = f"control arm {target} not present in stage"
            reasons.append(comp["reason"])
        elif not arm_complete(ctrl_eval):
            comp["reason"] = (
                f"control arm {target} run status is {ctrl_eval.get('status')}"
            )
            reasons.append(comp["reason"])
        else:
            cf = as_num((ctrl_eval.get("metrics") or {}).get("best_val_f1"))
            comp["control_best_val_f1"] = cf
            if af is None or cf is None:
                comp["reason"] = "best_val_f1 missing for arm or control"
                reasons.append(comp["reason"])
            else:
                delta = (af - cf) * 100.0
                comp["delta_pp"] = delta
                ok = delta >= spec["vs_control_pp"] - EPS
                comp["passed"] = bool(ok)
                if not ok:
                    reasons.append(
                        f"vs {target}: delta {delta:.6f}pp < {spec['vs_control_pp']}pp"
                    )
        comparisons.append(comp)
        if not comp.get("passed"):
            all_ok = False
    passed = bool(
        arm_complete(arm_eval) and targets and all_ok
        and all(c.get("passed") for c in comparisons)
    )
    return {
        "passed": passed,
        "detail": {
            "reasons": reasons,
            "comparisons": comparisons,
            "threshold_pp": spec["vs_control_pp"],
        },
    }


def eval_delivery_gate(arm_eval, base_eval, spec):
    reasons = []
    if not arm_complete(arm_eval):
        reasons.append(f"arm run status is {arm_eval.get('status')}")
    if not arm_complete(base_eval):
        reasons.append("baseline B incomplete")
    am = arm_eval.get("metrics") or {}
    bm = (base_eval or {}).get("metrics") or {}
    if not spec["delivery_six_metrics_all_positive"]:
        return {
            "passed": True,
            "detail": {
                "enabled": False,
                "reasons": [],
                "note": "delivery_six_metrics_all_positive disabled by gate_spec",
            },
        }
    diffs = {}
    checks = {}
    all_ok = True
    for metric in SIX_METRICS:
        av = as_num(am.get(metric))
        bv = as_num(bm.get(metric))
        if av is None or bv is None:
            diffs[metric] = None
            checks[metric] = {"passed": False, "diff": None, "op": ">", "threshold": 0.0}
            reasons.append(f"{metric} missing for arm or baseline")
            all_ok = False
            continue
        diff = av - bv
        diffs[metric] = diff
        ok = diff > 0.0
        checks[metric] = {"passed": bool(ok), "diff": diff, "op": ">", "threshold": 0.0}
        if not ok:
            reason = f"{metric} diff {diff:.9f} <= 0"
            checks[metric]["reason"] = reason
            reasons.append(reason)
            all_ok = False
    passed = bool(
        arm_complete(arm_eval) and arm_complete(base_eval) and all_ok
    )
    return {
        "passed": passed,
        "detail": {
            "reasons": reasons,
            "diffs": diffs,
            "checks": checks,
            "threshold": "> 0 for all six unrounded diffs vs B",
        },
    }


# ---------------------------------------------------------------------------
# report building
# ---------------------------------------------------------------------------


def find_arm_by_run(stage_obj, run, arm_name=None):
    arms = stage_obj.get("arms") if isinstance(stage_obj, dict) else None
    if not isinstance(arms, list):
        return None
    for arm in arms:
        if not isinstance(arm, dict):
            continue
        if run is not None and (
            arm.get("run") == run
            or arm.get("arm") == run
            or arm.get("name") == run
        ):
            return arm
        if arm_name is not None and (
            arm.get("arm") == arm_name or arm.get("name") == arm_name
        ):
            return arm
    return None


def arm_key_of(arm):
    return str(arm.get("arm") or arm.get("name") or arm.get("run") or "B")


def check_run_command(plan, plan_path, output_root, stage, run):
    failures = []
    stage_obj = {}
    stages = plan.get("stages") if isinstance(plan.get("stages"), dict) else {}
    if stage not in stages or not isinstance(stages.get(stage), dict):
        failures.append(f"stage {stage!r} not found in plan")
    else:
        stage_obj = stages[stage]
    arm = None
    if not failures:
        arm = find_arm_by_run(stage_obj, run)
        if arm is None:
            failures.append(
                f"arm not found for run {run!r} in stage {stage!r}"
            )
    if failures:
        return {
            "ok": False,
            "run": run,
            "arm": None,
            "failures": failures,
        }

    arm_key = arm_key_of(arm)
    run_dir = run_dir_for(output_root, plan, run)
    result = evaluate_run(plan, arm, run_dir)
    failures = list(result.get("reasons") or [])
    return {
        "ok": len(failures) == 0,
        "run": run,
        "arm": arm_key,
        "failures": failures,
    }


def build_report(plan, plan_path: Path, output_root, stage: str, dry_run: bool):
    stages = plan.get("stages") if isinstance(plan.get("stages"), dict) else {}
    stage_obj = stages.get(stage) if isinstance(stages.get(stage), dict) else {}
    stage_arms_raw = stage_obj.get("arms") if isinstance(stage_obj.get("arms"), list) else []
    arms = [a for a in stage_arms_raw if isinstance(a, dict)]

    baseline_arm = None
    for arm in arms:
        if arm_key_of(arm) == "B":
            baseline_arm = arm
            break
    if baseline_arm is None:
        seed = plan.get("seed", 42)
        baseline_arm = {
            "arm": "B",
            "run": f"Run4_B_sysu_seed{seed}_strict",
            "router_mode": "off",
            "ictpd_mode": "off",
            "ecsr_mode": "off",
            "gates": [],
        }
        arms = [baseline_arm] + arms

    stage_arm_names = {arm_key_of(a) for a in arms}
    eval_by_arm = {}
    run_order = []
    run_entries = {}
    arm_order = []
    for arm in arms:
        key = arm_key_of(arm)
        run = str(arm.get("run", ""))
        run_dir = run_dir_for(output_root, plan, run)
        ev = evaluate_run(plan, arm, run_dir)
        eval_by_arm[key] = ev
        arm_order.append(key)
        if run not in run_entries:
            run_entries[run] = {
                "arm": key,
                "status": ev["status"],
                "reasons": ev["reasons"],
                "metrics": ev["metrics"],
                "diagnostics": ev["diagnostics"],
                "checks": ev["checks"],
            }
            run_order.append(run)
        else:
            ev["reasons"].append(f"duplicate run {run!r} for arm {key}")

    spec = gate_spec(plan)
    baseline_key = "B"
    baseline_eval = eval_by_arm.get(baseline_key)
    baseline_complete = arm_complete(baseline_eval)

    gates_out = {}
    verdicts = {}
    passing_candidates = []
    for key in arm_order:
        ev = eval_by_arm[key]
        arm_entry = next(a for a in arms if arm_key_of(a) == key)
        is_control = key in CONTROL_ARMS or bool(
            arm_entry.get("control") is True
            or arm_entry.get("role") == "control"
        )
        if key == baseline_key:
            gates_out[key] = {}
            verdicts[key] = {
                "overall": "baseline",
                "failed_gates": [],
                "performance_pass": None,
                "mechanism_pass": None,
                "delivery_pass": None,
                "candidate_next_stage": False,
            }
            continue
        if is_control:
            # Control arms (A, E4_POINT) are reference points, not candidates.
            # E4_POINT still gets its informational v4_point mechanism check
            # when the plan lists the ecsr_point gate, but it never fails the
            # control verdict.
            control_gates = {}
            eff = effective_gates(arm_entry)
            if "ecsr_point" in eff:
                control_gates["ecsr_point"] = eval_ecsr_gate(ev, spec, point=True)
            gates_out[key] = control_gates
            verdicts[key] = {
                "overall": "control",
                "failed_gates": [],
                "performance_pass": None,
                "mechanism_pass": None,
                "delivery_pass": None,
                "candidate_next_stage": False,
            }
            continue

        arm_gates = {}
        arm_gates["performance"] = eval_performance_gate(
            ev, baseline_eval, spec, baseline_arm=baseline_key
        )
        targets = vs_control_targets(key, arm_entry, stage_arm_names)
        if targets:
            arm_gates["vs_control"] = eval_vs_control_gate(
                key, ev, targets, eval_by_arm, spec
            )
        arm_gates["delivery_six_metrics_all_positive"] = eval_delivery_gate(
            ev, baseline_eval, spec
        )
        eff = effective_gates(arm_entry)
        if "ictpd" in eff:
            arm_gates["ictpd"] = eval_ictpd_gate(ev, spec)
        if "ecsr" in eff:
            arm_gates["ecsr"] = eval_ecsr_gate(ev, spec, point=False)
        if "ecsr_point" in eff:
            arm_gates["ecsr_point"] = eval_ecsr_gate(ev, spec, point=True)
        gates_out[key] = arm_gates

        failed = [name for name, g in arm_gates.items() if not g.get("passed")]
        perf_pass = (
            arm_gates["performance"]["passed"] if "performance" in arm_gates else None
        )
        mech_names = [n for n in ("ictpd", "ecsr", "ecsr_point") if n in arm_gates]
        mech_pass = (
            all(arm_gates[n]["passed"] for n in mech_names) if mech_names else None
        )
        deliv_pass = (
            arm_gates["delivery_six_metrics_all_positive"]["passed"]
            if "delivery_six_metrics_all_positive" in arm_gates
            else None
        )
        overall = "pass" if (arm_complete(ev) and not failed) else "fail"
        candidate = bool(overall == "pass")
        verdicts[key] = {
            "overall": overall,
            "failed_gates": failed,
            "performance_pass": perf_pass,
            "mechanism_pass": mech_pass,
            "delivery_pass": deliv_pass,
            "candidate_next_stage": candidate,
        }
        if candidate:
            passing_candidates.append(key)

    complete = bool(
        baseline_complete
        and all(arm_complete(ev) for ev in eval_by_arm.values())
    )
    runs_out = {run: run_entries[run] for run in run_order}
    report = {
        "schema": f"run4-{stage}-report-1",
        "plan": {
            "path": str(plan_path),
            "sha256": sha256_file(plan_path) if Path(plan_path).is_file() else None,
            "schema": plan.get("schema"),
        },
        "stage": stage,
        "stage_approved": bool(stage_obj.get("approved", False)),
        "dry_run": bool(dry_run),
        "created_utc": utc_now(),
        "tool": TOOL_NAME,
        "complete": complete,
        "runs": runs_out,
        "gates": gates_out,
        "verdicts": verdicts,
        "screen_summary": {
            "baseline": baseline_key,
            "baseline_complete": baseline_complete,
            "passing_arms": passing_candidates,
        },
        "stop_rule": plan.get("stop_rule"),
    }
    emit = {
        "stage": stage,
        "emit_stage": True,
        "candidate_next_stage": passing_candidates,
        "passing_arms": passing_candidates,
    }
    return report, emit


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run4 validation summary, pre-registered gates and stage report."
    )
    parser.add_argument("--plan", required=True, help="Run4 plan JSON path")
    parser.add_argument(
        "--output-root",
        required=True,
        help="Tier output root (or tier root already ending in plan.version)",
    )
    parser.add_argument("--stage", default="screen", help="Stage name (default: screen)")
    parser.add_argument("--report", default=None, help="Report JSON output path")
    parser.add_argument(
        "--emit-stage",
        action="store_true",
        help="Print compact candidate-next-stage JSON line to stdout",
    )
    parser.add_argument(
        "--check-run",
        default=None,
        metavar="RUN",
        help="Validate one run and print a compact JSON verdict",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Allow an unapproved stage and mark report dry_run=true",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    plan_path = Path(args.plan)
    if not plan_path.is_file():
        print(f"ERROR: plan not found: {plan_path}", file=sys.stderr)
        return 2
    try:
        plan = load_json_file(plan_path)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot parse plan {plan_path}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(plan, dict):
        print(f"ERROR: plan must be a JSON object: {plan_path}", file=sys.stderr)
        return 2

    if args.check_run is not None:
        result = check_run_command(
            plan, plan_path, args.output_root, args.stage, args.check_run
        )
        print(compact_line(result))
        return 0 if result["ok"] else 2

    stages = plan.get("stages") if isinstance(plan.get("stages"), dict) else {}
    if args.stage not in stages or not isinstance(stages.get(args.stage), dict):
        print(f"ERROR: stage {args.stage!r} not found in plan", file=sys.stderr)
        return 2
    stage_obj = stages[args.stage]
    approved = bool(stage_obj.get("approved", False))
    if not approved and not args.dry_run:
        print(
            f"ERROR: stage {args.stage!r} is not approved in plan "
            "(use --dry-run for an unapproved draft report)",
            file=sys.stderr,
        )
        return 2

    report, emit = build_report(
        plan, plan_path, args.output_root, args.stage, bool(args.dry_run)
    )

    report_path = args.report
    if report_path is None:
        version = str(plan.get("version", ""))
        report_path = (
            tier_root(args.output_root, version)
            / f"Run4_{args.stage}_report.json"
        )
    try:
        atomic_write_json(Path(report_path), report)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot write report {report_path}: {exc}", file=sys.stderr)
        return 1

    if args.emit_stage:
        print(compact_line(emit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
