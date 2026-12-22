#!/usr/bin/env python3
"""Run6 strict validation summary -> run6-report-1 JSON (never reads test).

Reads the pre-registered ``docs/experiments/v1_tier/Run6_plan.json`` (schema
``run6-plan-1``) and the produced ``summary.json`` / ``train_log.csv`` files
under ``<output-root>/v1_tier/<run>/<dataset>/``.  Metrics are recomputed from
the full TP/FP/FN/TN counts in ``train_log.csv`` (unrounded F1 selects the best
epoch; ties keep the earlier epoch).  Gate values are computed per dataset with
the B arm of the same dataset as reference.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "run6-report-1"
PLAN_SCHEMA = "run6-plan-1"
TOOL = "tools/summarize_v6_val.py"
VERSION = "1.0"
IMPL_VERSION_STR = "run6-evidence-1"
SIX_METRICS = ("precision", "recall", "f1", "iou", "oa", "kappa")
METRIC_KEYS = ("recall", "precision", "oa", "f1", "iou", "kappa")
ARM_NAMES = ("B", "I", "E", "ALL")
ARM_ORDER = {name: i for i, name in enumerate(ARM_NAMES)}
DIAG_KINDS = ("best", "last", "epoch_010", "epoch_030", "epoch_059")


class SummaryError(Exception):
    pass


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SummaryError(f"file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SummaryError(f"invalid JSON in {path}: {exc}") from exc


def load_plan(plan_path: Path) -> Dict[str, Any]:
    plan = load_json(plan_path)
    if not isinstance(plan, dict):
        raise SummaryError("plan root must be an object")
    if plan.get("schema") != PLAN_SCHEMA:
        raise SummaryError(f"plan schema must be {PLAN_SCHEMA!r}, got {plan.get('schema')!r}")
    gpu = plan.get("gpu", 0)
    if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0:
        raise SummaryError("Run6 plan must set gpu to a non-negative integer")
    arms = plan.get("arms")
    if not isinstance(arms, list) or not arms:
        raise SummaryError("plan arms must be a non-empty list")
    seen: set[str] = set()
    datasets = plan.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise SummaryError("plan datasets must be a non-empty list")
    labels = plan.get("dataset_labels") or {}
    for a in arms:
        if not isinstance(a, dict) or not a.get("id") or not a.get("arm"):
            raise SummaryError("each plan arm needs id and arm")
        if a["id"] in seen:
            raise SummaryError(f"duplicate arm id {a['id']!r}")
        seen.add(a["id"])
        if a["arm"] not in ARM_NAMES:
            raise SummaryError(f"unknown arm name {a['arm']!r}")
        if a.get("dataset") not in datasets:
            raise SummaryError(f"arm {a['id']!r} dataset not in plan datasets")
        if labels.get(a["dataset"]) != a.get("label"):
            raise SummaryError(f"arm {a['id']!r} label does not match dataset_labels")
        _validate_arm_protocol(plan, a)
    stages = plan.get("stages")
    if not isinstance(stages, dict) or not stages:
        raise SummaryError("plan stages must be a non-empty object")
    return plan


def _validate_arm_protocol(plan: Dict[str, Any], arm: Dict[str, Any]) -> None:
    arm_name = arm["arm"]
    ictpd = str(arm.get("ictpd_mode"))
    ecsr = str(arm.get("ecsr_mode"))
    expected = {
        "B": ("off", "off", 0.0, 0.0),
        "E": ("off", "v6_full", 0.0, 0.025),
        "I": ("v6_full", "off", 0.025, 0.0),
        "ALL": ("v6_full", "v6_full", 0.025, 0.025),
    }[arm_name]
    if (ictpd, ecsr, float(arm.get("ictpd_weight", -1)), float(arm.get("ecsr_weight", -1))) != expected:
        raise SummaryError(
            f"arm {arm['id']!r} does not follow the Run6 2x2 protocol: "
            f"expected modes/weights {expected}"
        )
    if int(arm.get("ictpd_student_start", -1)) != 10 or int(arm.get("ecsr_student_start", -1)) != 5:
        raise SummaryError(f"arm {arm['id']!r} student starts must be ictpd=10 ecsr=5")


def stage_arms(plan: Dict[str, Any], stage: str) -> Tuple[List[Dict[str, Any]], bool]:
    stages = plan["stages"]
    if stage not in stages:
        raise SummaryError(f"stage {stage!r} not found in plan")
    spec = stages[stage]
    if not isinstance(spec, dict):
        raise SummaryError(f"stage {stage!r} must be an object")
    ids = spec.get("arms")
    if not isinstance(ids, list) or not ids:
        raise SummaryError(f"stage {stage!r} arms must be a non-empty list")
    arm_by_id = {a["id"]: a for a in plan["arms"]}
    out = []
    for aid in ids:
        if aid not in arm_by_id:
            raise SummaryError(f"stage {stage!r} references unknown arm id {aid!r}")
        out.append(arm_by_id[aid])
    ds_order = {str(ds): i for i, ds in enumerate(plan.get("datasets") or [])}
    out.sort(key=lambda a: (
        ds_order.get(str(a.get("dataset")), len(ds_order)),
        ARM_ORDER.get(str(a.get("arm")), len(ARM_ORDER)),
        str(a.get("id")),
    ))
    return out, bool(spec.get("approved", False))


def _float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    tp, fp, fn, tn = int(tp), int(fp), int(fn), int(tn)
    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)
    oa = (tp + tn) / (tp + fp + fn + tn + eps)
    iou = tp / (tp + fp + fn + eps)
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (
        (tp + fp + fn + tn + eps) ** 2
    )
    kappa = (oa - expected) / (1.0 - expected + eps)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "iou": iou, "oa": oa, "kappa": kappa,
    }


def parse_train_log(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if not path.is_file():
        return [], [f"train_log.csv not found: {path}"]
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return [], ["train_log.csv has no header"]
        needed = ("epoch", "tp", "fp", "fn", "tn")
        for col in needed:
            if col not in reader.fieldnames:
                errors.append(f"train_log.csv missing column {col!r}")
        if errors:
            return [], errors
        for line_no, raw in enumerate(reader, start=2):
            if not raw or not raw.get("epoch"):
                errors.append(f"train_log.csv line {line_no}: empty epoch")
                continue
            try:
                epoch = int(float(raw["epoch"]))
            except (TypeError, ValueError):
                errors.append(f"train_log.csv line {line_no}: bad epoch {raw.get('epoch')!r}")
                continue
            counts = {}
            bad = False
            for col in ("tp", "fp", "fn", "tn"):
                val = _float(raw.get(col))
                if val is None or val < 0 or abs(val - round(val)) > 1e-6:
                    errors.append(f"train_log.csv line {line_no}: bad count {col}={raw.get(col)!r}")
                    bad = True
                else:
                    counts[col] = int(round(val))
            if bad:
                continue
            row = {"epoch": epoch, "counts": counts}
            row.update(metrics_from_counts(counts["tp"], counts["fp"], counts["fn"], counts["tn"]))
            row["seconds"] = _float(raw.get("seconds"))
            row["eval_split"] = (raw.get("eval_split") or "").strip()
            row["protocol"] = (raw.get("protocol") or "").strip()
            rows.append(row)
    if not rows and not errors:
        errors.append("train_log.csv has no data rows")
    rows.sort(key=lambda r: r["epoch"])
    epochs = [r["epoch"] for r in rows]
    if len(set(epochs)) != len(epochs):
        errors.append("train_log.csv has duplicate epochs")
    return rows, errors


def _expected_run(plan: Dict[str, Any], arm: Dict[str, Any]) -> str:
    return str(arm.get("run") or f"Run6_{arm['arm']}_{arm['label']}_seed42_strict")


def _validate_identity(plan: Dict[str, Any], arm: Dict[str, Any], summary: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    proto = plan.get("protocol") or {}
    if summary.get("impl_version") != IMPL_VERSION_STR:
        errors.append(f"summary impl_version {summary.get('impl_version')!r} != {IMPL_VERSION_STR!r}")
    if str(summary.get("dataset")) != str(arm["dataset"]):
        errors.append(f"summary dataset {summary.get('dataset')!r} != {arm['dataset']!r}")
    expected_run = _expected_run(plan, arm)
    if summary.get("run") != expected_run:
        errors.append(f"summary run {summary.get('run')!r} != {expected_run!r}")
    if int(summary.get("seed", -1)) != int(plan.get("seed", 42)):
        errors.append(f"summary seed {summary.get('seed')!r} != {plan.get('seed')!r}")
    if summary.get("protocol") != "strict":
        errors.append(f"summary protocol {summary.get('protocol')!r} != 'strict'")
    if summary.get("eval_split") != "val":
        errors.append(f"summary eval_split {summary.get('eval_split')!r} != 'val'")
    if str(summary.get("router_mode")) != "off":
        errors.append(f"summary router_mode {summary.get('router_mode')!r} != 'off'")
    if int(summary.get("epochs_planned", -1)) != int(proto.get("epochs", 200)):
        errors.append("summary epochs_planned differs from plan protocol")
    if int(summary.get("epochs", -1)) != int(proto.get("epochs", 200)):
        errors.append(f"summary epochs={summary.get('epochs')!r} != {proto.get('epochs')!r}")
    innov = summary.get("innovation") or {}
    expected_innov = {
        "ictpd_mode": arm["ictpd_mode"],
        "ecsr_mode": arm["ecsr_mode"],
        "router_mode": "off",
        "policy": proto.get("innovation_policy", "pulse"),
        "start": proto.get("innovation_start", 5),
        "ramp": proto.get("innovation_ramp", 5),
        "decay_start": proto.get("innovation_decay_start", 30),
        "end": proto.get("innovation_end", 60),
        "ictpd_student_start": int(arm["ictpd_student_start"]),
        "ecsr_student_start": int(arm["ecsr_student_start"]),
        "evidence_start": proto.get("evidence_start", 10),
    }
    for key, want in expected_innov.items():
        got = innov.get(key)
        if isinstance(want, float):
            ok = got is not None and abs(float(got) - want) < 1e-9
        else:
            ok = got == want
        if not ok:
            errors.append(f"summary innovation.{key}={got!r} != {want!r}")
    for key in ("ictpd_weight", "ecsr_weight"):
        want = float(arm.get(key, 0.0))
        got = innov.get(key)
        if got is None or abs(float(got) - want) > 1e-9:
            errors.append(f"summary innovation.{key}={got!r} != {want!r}")
    if not rows:
        errors.append("no train_log rows")
    else:
        if len(rows) != int(proto.get("epochs", 200)):
            errors.append(f"train_log rows={len(rows)} != {proto.get('epochs', 200)}")
        for r in rows:
            if r["eval_split"] != "val" or r["protocol"] != "strict":
                errors.append(f"train_log epoch {r['epoch']}: eval_split/protocol not val/strict")
                break
    return errors


def analyze_run(plan: Dict[str, Any], arm: Dict[str, Any], output_root: Path) -> Dict[str, Any]:
    run = _expected_run(plan, arm)
    dataset = str(arm["dataset"])
    run_dir = Path(output_root) / "v1_tier" / run / dataset
    result: Dict[str, Any] = {
        "id": arm["id"], "arm": arm["arm"], "label": arm["label"], "dataset": dataset,
        "run": run, "output_dir": str(run_dir), "status": "missing",
        "errors": [], "warnings": [],
    }
    summary_path = run_dir / "summary.json"
    csv_path = run_dir / "train_log.csv"
    if not summary_path.is_file():
        result["errors"].append(f"summary.json not found: {summary_path}")
        return result
    try:
        summary = load_json(summary_path)
    except SummaryError as exc:
        result["errors"].append(str(exc))
        return result
    if not isinstance(summary, dict):
        result["errors"].append("summary.json root must be an object")
        return result
    rows, csv_errors = parse_train_log(csv_path)
    if not csv_errors:
        csv_errors = _validate_identity(plan, arm, summary, rows)
    result["errors"].extend(csv_errors)
    result["summary"] = {
        "best_f1": summary.get("best_f1"),
        "best_epoch": summary.get("best_epoch"),
        "best_checkpoint": summary.get("best_checkpoint"),
        "best_checkpoint_sha256": summary.get("best_checkpoint_sha256"),
        "epochs": summary.get("epochs"),
        "epochs_planned": summary.get("epochs_planned"),
        "seed": summary.get("seed"),
        "impl_version": summary.get("impl_version"),
        "protocol": summary.get("protocol"),
        "eval_split": summary.get("eval_split"),
        "router_mode": summary.get("router_mode"),
        "innovation": summary.get("innovation"),
        "params_m": summary.get("params_m"),
        "train_params_m": summary.get("train_params_m"),
        "flops_g": summary.get("flops_g"),
        "test_pending": summary.get("test_pending"),
        "finished": summary.get("finished"),
    }
    if not rows:
        result["errors"].append("no usable train_log rows")
        return result

    best = None
    for row in rows:
        if best is None or row["f1"] > best["f1"] or (row["f1"] == best["f1"] and row["epoch"] < best["epoch"]):
            best = row
    last = rows[-1]
    tail = rows[-20:]
    tail20 = sum(r["f1"] for r in tail) / len(tail) if tail else None
    result["best"] = {k: best[k] for k in ("epoch", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "iou", "oa", "kappa")}
    result["last"] = {k: last[k] for k in ("epoch", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "iou", "oa", "kappa")}
    result["tail20"] = {
        "epochs": [r["epoch"] for r in tail],
        "mean_f1": tail20,
    }
    seconds = [r["seconds"] for r in rows if isinstance(r["seconds"], (int, float))]
    result["cost"] = {
        "epochs_logged": len(rows),
        "seconds_total": sum(seconds) if len(seconds) == len(rows) else None,
        "seconds_mean": (sum(seconds) / len(seconds)) if seconds else None,
        "summary_peak_alloc_mb": summary.get("peak_alloc_mb"),
        "summary_peak_reserved_mb": summary.get("peak_reserved_mb"),
        "train_params_m": summary.get("train_params_m"),
        "flops_g": summary.get("flops_g"),
    }
    diag: Dict[str, Any] = {}
    for kind in DIAG_KINDS:
        p = run_dir / f"diagnostics_val_{kind}.json"
        if not p.is_file():
            diag[kind] = {"present": False, "path": str(p)}
            result["errors"].append(f"diagnostics_val_{kind}.json not found: {p}")
            continue
        try:
            d = load_json(p)
        except SummaryError as exc:
            diag[kind] = {"present": True, "path": str(p), "error": str(exc)}
            result["errors"].append(f"diagnostics_val_{kind}.json invalid: {exc}")
            continue
        subset = d.get("subset") if isinstance(d, dict) else None
        subset_size = subset.get("size") if isinstance(subset, dict) else None
        schema = d.get("schema") if isinstance(d, dict) else None
        ok = (
            isinstance(d, dict)
            and schema == "run6-diagnostics-1"
            and isinstance(subset_size, (int, float))
            and not isinstance(subset_size, bool)
            and subset_size > 0
        )
        diag[kind] = {
            "present": True, "path": str(p), "sha256": _sha256_file(p),
            "schema": schema, "subset_size": subset_size,
        }
        if not ok:
            result["errors"].append(
                f"diagnostics_val_{kind}.json is empty or malformed "
                f"(schema={schema!r}, subset_size={subset_size!r})"
            )
    result["diagnostics"] = diag

    summary_best_epoch = summary.get("best_epoch")
    summary_best_f1 = _float(summary.get("best_f1"))
    if summary_best_epoch is not None and int(summary_best_epoch) != int(best["epoch"]):
        result["errors"].append(
            f"summary best_epoch={summary_best_epoch} != recomputed best epoch {best['epoch']}"
        )
    if summary_best_f1 is not None and abs(summary_best_f1 - best["f1"]) > 1e-4:
        result["errors"].append(
            f"summary best_f1={summary_best_f1:.8f} != recomputed {best['f1']:.8f}"
        )
    if summary.get("finished") is None:
        result["errors"].append("summary.json has no finished marker (run unfinished)")

    result["status"] = "complete" if not result["errors"] else "incomplete"
    return result


def _delta(a: float, b: float) -> float:
    """a - b in percentage points (inputs are fractions 0..1)."""
    return (float(a) - float(b)) * 100.0


def _six_deltas(arm_best: Dict[str, Any], base_best: Dict[str, Any]) -> Dict[str, float]:
    return {k: _delta(arm_best[k], base_best[k]) for k in SIX_METRICS}


def _dataset_gates(plan: Dict[str, Any], arms: List[Dict[str, Any]], by_id: Dict[str, Any], label: str) -> Dict[str, Any]:
    gates_cfg = plan.get("gates") or {}
    perf_cfg = gates_cfg.get("performance") or {}
    f1_min = float(perf_cfg.get("f1_gain_pp_min", 0.5))
    tail_min = float(perf_cfg.get("tail20_delta_pp_min", -0.3))
    iou_positive = bool(perf_cfg.get("iou_delta_positive", True))
    arm_by_name = {a["arm"]: a for a in arms}
    runs = {a["arm"]: by_id[a["id"]] for a in arms}
    baseline_run = runs.get("B")
    gates: Dict[str, Any] = {"performance": {}, "six_metrics_all_positive": {}, "module_contribution": {}}
    if baseline_run is None or baseline_run.get("status") != "complete":
        gates["error"] = "baseline B arm is not complete; gates not evaluable"
        return {"gates": gates, "verdicts": {}}
    base = baseline_run["best"]
    base_tail = baseline_run["tail20"]["mean_f1"]
    for name in ARM_NAMES:
        run = runs.get(name)
        if run is None or run.get("status") != "complete":
            gates["performance"][name] = {"evaluable": False, "reason": "run incomplete"}
            gates["six_metrics_all_positive"][name] = {"evaluable": False}
            continue
        best = run["best"]
        tail = run["tail20"]["mean_f1"]
        df1 = _delta(best["f1"], base["f1"])
        diou = _delta(best["iou"], base["iou"])
        dtail = _delta(tail, base_tail)
        if name == "B":
            gates["performance"][name] = {
                "evaluable": True, "reference": True, "f1_delta_pp": 0.0, "iou_delta_pp": 0.0,
                "tail20_delta_pp": 0.0, "pass": True,
            }
            gates["six_metrics_all_positive"][name] = {
                "evaluable": True, "reference": True, "deltas_pp": {k: 0.0 for k in SIX_METRICS},
                "all_positive": False, "pass": False,
            }
            continue
        failures = []
        if not (df1 >= f1_min):
            failures.append(f"f1_delta_pp {df1:.4f} < {f1_min}")
        if iou_positive and not (diou > 0):
            failures.append(f"iou_delta_pp {diou:.4f} <= 0")
        if not (dtail >= tail_min):
            failures.append(f"tail20_delta_pp {dtail:.4f} < {tail_min}")
        gates["performance"][name] = {
            "evaluable": True, "reference": False,
            "f1_delta_pp": df1, "iou_delta_pp": diou, "tail20_delta_pp": dtail,
            "pass": len(failures) == 0, "failures": failures,
            "reference_arm": "B",
        }
        deltas = _six_deltas(best, base)
        bad = [k for k in SIX_METRICS if not (deltas[k] > 0.0)]
        gates["six_metrics_all_positive"][name] = {
            "evaluable": True, "reference": False, "deltas_pp": deltas,
            "all_positive": len(bad) == 0, "pass": len(bad) == 0,
            "non_positive_metrics": bad,
        }

    mc: Dict[str, Any] = {}
    complete_all = all(
        runs.get(n) is not None and runs[n].get("status") == "complete" for n in ARM_NAMES
    )
    if complete_all:
        f1 = {n: runs[n]["best"]["f1"] for n in ARM_NAMES}
        def d(a: str, b: str) -> float:
            return (f1[a] - f1[b]) * 100.0
        mc = {
            "evaluable": True,
            "deltas_pp": {
                "I_minus_B": d("I", "B"),
                "E_minus_B": d("E", "B"),
                "ALL_minus_E": d("ALL", "E"),
                "ALL_minus_I": d("ALL", "I"),
                "interaction_ALL_minus_I_minus_E_plus_B": (f1["ALL"] - f1["I"] - f1["E"] + f1["B"]) * 100.0,
            },
            "ictpd": {
                "single_delta_pp": d("I", "B"),
                "combined_increment_pp": d("ALL", "E"),
                "require_combined_increment_positive": True,
                "single_positive": d("I", "B") > 0,
                "pass": d("ALL", "E") > 0,
            },
            "ecsr": {
                "single_delta_pp": d("E", "B"),
                "combined_increment_pp": d("ALL", "I"),
                "require_combined_increment_positive": True,
                "single_positive": d("E", "B") > 0,
                "pass": d("ALL", "I") > 0,
            },
        }
    else:
        mc = {"evaluable": False, "reason": "all four B/E/I/ALL arms must be complete"}
    gates["module_contribution"] = mc

    verdicts: Dict[str, Any] = {}
    for name in ARM_NAMES:
        perf = gates["performance"].get(name, {})
        six = gates["six_metrics_all_positive"].get(name, {})
        verdicts[name] = {
            "performance_pass": bool(perf.get("pass")) if perf.get("evaluable") else None,
            "six_metrics_all_positive": bool(six.get("all_positive")) if six.get("evaluable") else None,
        }
    if mc.get("evaluable"):
        verdicts["module_contribution"] = {
            "ictpd_pass": bool(mc["ictpd"]["pass"]),
            "ecsr_pass": bool(mc["ecsr"]["pass"]),
        }
    return {"gates": gates, "verdicts": verdicts}


def build_report(plan: Dict[str, Any], plan_path: Path, output_root: Path, stage: str, dry_run: bool = False) -> Dict[str, Any]:
    arms, approved = stage_arms(plan, stage)
    run_results = [analyze_run(plan, a, output_root) for a in arms]
    by_id = {r["id"]: r for r in run_results}
    stage_ids = {a["id"] for a in arms}
    stage_missing_plan_arms = [a["id"] for a in plan["arms"] if a["id"] not in stage_ids]
    incomplete_arms = [r["id"] for r in run_results if r["status"] != "complete"]
    label_to_dataset = plan.get("dataset_labels") or {}
    datasets_out: Dict[str, Any] = {}
    for ds in plan.get("datasets", []):
        label = label_to_dataset.get(ds, ds)
        ds_arms = [a for a in arms if a["dataset"] == ds]
        if not ds_arms:
            continue
        ds_runs = [by_id[a["id"]] for a in ds_arms]
        ev = _dataset_gates(plan, ds_arms, by_id, label)
        datasets_out[ds] = {
            "label": label,
            "arms": {r["arm"]: r for r in ds_runs},
            "complete": all(r["status"] == "complete" for r in ds_runs),
            "required_arms": [a["arm"] for a in sorted(ds_arms, key=lambda a: ARM_ORDER.get(a["arm"], 99))],
            "missing_arms": [a["arm"] for a in sorted(ds_arms, key=lambda a: ARM_ORDER.get(a["arm"], 99))
                             if by_id[a["id"]]["status"] != "complete"],
            "gates": ev["gates"],
            "verdicts": ev["verdicts"],
        }
    complete = all(r["status"] == "complete" for r in run_results) and not stage_missing_plan_arms
    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "tool": TOOL,
        "tool_version": VERSION,
        "created_utc": _utc_now(),
        "dry_run": bool(dry_run),
        "plan": {
            "path": str(plan_path).replace("\\", "/"),
            "sha256": _sha256_file(plan_path),
            "schema": plan.get("schema"),
            "run": plan.get("run"),
        },
        "stage": stage,
        "stage_approved": bool(approved),
        "complete": bool(complete),
        "required_arms": [a["id"] for a in arms],
        "incomplete_arms": incomplete_arms,
        "missing_arms": incomplete_arms,
        "stage_missing_plan_arms": stage_missing_plan_arms,
        "arms": {r["id"]: r for r in run_results},
        "datasets": datasets_out,
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run6 strict-val summary and gate evaluation -> run6-report-1 JSON")
    p.add_argument("--plan", required=True, help="Run6_plan.json path")
    p.add_argument("--output-root", required=True, help="output root containing v1_tier/<run>/<dataset>/")
    p.add_argument("--stage", default="main", help="stage name in plan (default: main)")
    p.add_argument("--report", required=True, help="output report JSON path")
    p.add_argument("--dry-run", action="store_true", help="build report without requiring complete runs")
    p.add_argument("--emit-stage", action="store_true", help="print a compact stage summary to stdout")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan_path = Path(args.plan)
        plan = load_plan(plan_path)
        report = build_report(plan, plan_path, Path(args.output_root), args.stage, dry_run=args.dry_run)
    except SummaryError as exc:
        print(f"[summarize_v6_val] ERROR: {exc}", file=sys.stderr)
        return 2
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    if args.emit_stage:
        compact = {
            "schema": report["schema"], "stage": report["stage"],
            "stage_approved": report["stage_approved"], "complete": report["complete"],
            "datasets": {
                ds: {
                    "complete": info["complete"],
                    "arms": {n: {"status": r["status"], "errors": r["errors"]} for n, r in info["arms"].items()},
                    "verdicts": info["verdicts"],
                }
                for ds, info in report["datasets"].items()
            },
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))
    print(f"[summarize_v6_val] wrote {out}")
    if not args.dry_run and not report["complete"]:
        print(
            f"[summarize_v6_val] ERROR: stage {args.stage!r} is incomplete: "
            f"missing_arms={report['incomplete_arms']} stage_missing_plan_arms={report['stage_missing_plan_arms']}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
