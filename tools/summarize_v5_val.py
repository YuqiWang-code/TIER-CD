#!/usr/bin/env python3
"""Run5 validation summary, pre-registered gates and stage report.

Reads a ``run5-plan-1`` plan and each arm's Run5 outputs (``summary.json``,
``train_log.csv`` and optional ``diagnostics_val_{best,last}.json``) and writes a
``run5-screen-report-1`` JSON report.

Metrics are recomputed from the full-validation TP/FP/FN/TN counts stored in
``train_log.csv`` with the same eps terms as ``models.metrics.ConfusionMatrix``;
best epoch is selected by the highest unrounded recomputed F1 (earlier epoch wins
ties), matching the training loop's selection rule.  Gate evaluation follows the
Run5 pre-registration:

* ``performance`` (vs baseline B): best F1 >= B + f1_baseline_pp; IoU > B;
  Tail20 F1 >= B.tail20 + tail20_margin_pp.
* ``vs_control``: best F1 >= max(declared controls' best F1) + vs_control_pp.
* ``delivery_six_metrics_all_positive``: all six metric deltas vs B are > 0.

Only reasoning over saved outputs is performed; no training or validation data is
read by this tool.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(TOOLS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diagnose_v5 import metrics_from_counts  # noqa: E402

REPORT_SCHEMA = "run5-screen-report-1"
PLAN_SCHEMA = "run5-plan-1"
SIX_METRICS = ("precision", "recall", "f1", "iou", "oa", "kappa")
DEFAULT_BASELINE_ARM = "B"
DEFAULT_CONTROLS = ["P", "R"]
IMPL_VERSION_STRINGS = {
    2: "run2-pulse-1",
    3: "run3-router-1",
    4: "run4-router-1",
    5: "run5-evidence-1",
}
SCHEDULE_KEYS = (
    "start", "ramp", "decay_start", "end",
    "ecsr_student_start", "ictpd_student_start", "ictpd_weight", "ecsr_weight",
    "evidence_start",
)
SEED_SEPARATOR = "@seed"


class SummaryError(RuntimeError):
    pass


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:  # noqa: BLE001
        raise SummaryError(f"cannot read JSON {path}: {exc}") from exc


def load_plan(plan_path: Path) -> Dict[str, Any]:
    if not plan_path.is_file():
        raise SummaryError(f"plan not found: {plan_path}")
    plan = load_json(plan_path)
    if not isinstance(plan, dict):
        raise SummaryError(f"plan must be a JSON object: {plan_path}")
    if plan.get("schema") != PLAN_SCHEMA:
        raise SummaryError(f"plan schema must be {PLAN_SCHEMA!r}, got {plan.get('schema')!r}")
    if plan.get("gpu") != 1:
        raise SummaryError(f"plan gpu must be 1 (GPU1-only Run5), got {plan.get('gpu')!r}")
    if not str(plan.get("version") or "").strip():
        raise SummaryError("plan version missing")
    stages = plan.get("stages")
    if not isinstance(stages, dict) or not stages:
        raise SummaryError("plan stages missing/empty")
    return plan


def stage_arms(plan: Dict[str, Any], stage: str) -> List[Dict[str, Any]]:
    stages = plan.get("stages") or {}
    if stage not in stages:
        raise SummaryError(f"plan stage not found: {stage!r} (available: {sorted(stages)})")
    entry = stages[stage]
    if not isinstance(entry, dict):
        raise SummaryError(f"plan stage {stage!r} must be an object")
    arms_raw = entry.get("arms") or []
    if not isinstance(arms_raw, list):
        raise SummaryError(f"plan stage {stage!r} arms must be a list")
    arms: List[Dict[str, Any]] = []
    for idx, item in enumerate(arms_raw):
        if not isinstance(item, dict):
            raise SummaryError(f"stage {stage!r} arm #{idx} must be an object")
        arm = str(item.get("arm") or "").strip()
        if not arm:
            raise SummaryError(f"stage {stage!r} arm #{idx} has empty arm name")
        run = str(item.get("run") or "").strip()
        if not run:
            seed = item.get("seed", plan.get("seed", 42))
            run = f"Run5_{arm}_sysu_seed{seed}_strict"
        arms.append({**item, "arm": arm, "run": run})
    return arms


def parse_train_log(csv_path: Path) -> List[Dict[str, Any]]:
    """Parse train_log.csv into per-epoch metric rows (BOM tolerant)."""
    if not csv_path.is_file():
        raise SummaryError(f"train_log.csv not found: {csv_path}")
    rows: List[Dict[str, Any]] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise SummaryError(f"train_log.csv has no header: {csv_path}")
        if "epoch" not in reader.fieldnames:
            raise SummaryError(f"train_log.csv missing epoch column: {csv_path}")
        for raw in reader:
            epoch_s = str(raw.get("epoch") or "").strip()
            if not epoch_s:
                continue
            try:
                epoch = int(float(epoch_s))
            except ValueError:
                continue
            rec: Dict[str, Any] = {"epoch": epoch}
            for key in ("tp", "fp", "fn", "tn"):
                raw_val = str(raw.get(key) or "").strip()
                try:
                    rec[key] = int(float(raw_val))
                except ValueError:
                    rec[key] = 0
                    rec["_counts_missing"] = True
            for key in (
                "precision", "recall", "f1", "iou", "oa", "kappa",
                "seconds", "loss", "main_loss", "ictpd_loss", "ecsr_loss",
                "i_weight_eff", "e_weight_eff", "i_teacher_loss", "e_teacher_loss",
                "peak_alloc_mb", "peak_reserved_mb", "params_m", "flops_g",
                "innovation_ramp",
            ):
                val = str(raw.get(key) or "").strip()
                if val == "":
                    continue
                try:
                    rec[key] = float(val)
                except ValueError:
                    pass
            for key in ("best_f1", "eval_split", "protocol"):
                if raw.get(key) is not None:
                    rec[key] = str(raw.get(key)).strip()
            rows.append(rec)
    if not rows:
        raise SummaryError(f"train_log.csv has no epoch rows: {csv_path}")
    return rows


def recompute_row_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    m = metrics_from_counts(row["tp"], row["fp"], row["fn"], row["tn"])
    out = dict(row)
    out.update(m)
    return out


def _expected_impl_version(plan: Optional[Dict[str, Any]], arm: Dict[str, Any]) -> Optional[str]:
    if plan is None:
        return None
    value = arm.get("impl_version", plan.get("impl_version"))
    if isinstance(value, int) or (isinstance(value, float) and float(value).is_integer()):
        return IMPL_VERSION_STRINGS.get(int(value), str(int(value)))
    if isinstance(value, str) and value in IMPL_VERSION_STRINGS.values():
        return value
    if isinstance(value, str) and value.isdigit():
        return IMPL_VERSION_STRINGS.get(int(value), value)
    return None if value is None else str(value)


def _validate_run_identity(
    arm: Dict[str, Any],
    summary: Optional[Dict[str, Any]],
    plan: Optional[Dict[str, Any]],
) -> List[str]:
    """Check the saved run metadata against the frozen Run5 plan/protocol.

    A run that cannot be tied to the pre-registered protocol (dataset, split,
    seed, impl version, modes, schedule or epoch budget) can never be a valid
    Run5 evidence point, regardless of its F1.
    """
    if plan is None:
        return []
    errors: List[str] = []
    if not isinstance(summary, dict):
        return errors
    expected_seed = int(arm.get("seed", plan.get("seed", 42)))
    expected_protocol = str(plan.get("protocol") or "strict")
    expected_dataset = str(plan.get("dataset_dir") or "SYSU-CD-256")
    expected_epochs = int((plan.get("train") or {}).get("epochs", 200))
    expected_impl = _expected_impl_version(plan, arm)
    expected_router = str(arm.get("router_mode") or "off")
    expected_ictpd = str(arm.get("ictpd_mode") or "off")
    expected_ecsr = str(arm.get("ecsr_mode") or "off")

    def _check(label: str, got: Any, want: Any) -> None:
        if got != want:
            errors.append(f"identity mismatch: {label} summary={got!r} expected={want!r}")

    _check("run", summary.get("run"), arm.get("run"))
    _check("dataset", summary.get("dataset"), expected_dataset)
    _check("protocol", summary.get("protocol"), expected_protocol)
    _check("eval_split", summary.get("eval_split"), "val")
    _check("seed", summary.get("seed"), expected_seed)
    _check("impl_version", summary.get("impl_version"), expected_impl)
    _check("router_mode", summary.get("router_mode"), expected_router)
    _check("epochs_planned", summary.get("epochs_planned"), expected_epochs)
    _check("epochs", summary.get("epochs"), expected_epochs)
    finished = summary.get("finished")
    if not isinstance(finished, str) or not finished.strip():
        errors.append("run is not finished: summary.finished missing/empty")
    innov = summary.get("innovation")
    if not isinstance(innov, dict):
        errors.append("summary.innovation missing")
    else:
        _check("innovation.ictpd_mode", innov.get("ictpd_mode"), expected_ictpd)
        _check("innovation.ecsr_mode", innov.get("ecsr_mode"), expected_ecsr)
        _check("innovation.router_mode", innov.get("router_mode"), expected_router)
        _check(
            "innovation.policy",
            innov.get("policy"),
            str(arm.get("innovation_policy") or plan.get("innovation_policy") or "pulse"),
        )
        schedule = plan.get("schedule") or {}
        for key in SCHEDULE_KEYS:
            want = schedule.get(key)
            got = innov.get(key)
            if want is not None:
                try:
                    same = abs(float(got) - float(want)) <= 1e-12
                except (TypeError, ValueError):
                    same = False
                if not same:
                    errors.append(
                        f"identity mismatch: innovation.{key} summary={got!r} expected={want!r}"
                    )
    return errors


def analyze_run(
    arm: Dict[str, Any],
    run_dir: Path,
    baseline: Optional[Dict[str, Any]] = None,
    plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Recompute metrics/costs/diagnostics for one arm. Never raises for missing files."""
    arm_name = arm["arm"]
    out: Dict[str, Any] = {
        "arm": arm_name,
        "run": arm["run"],
        "run_dir": str(run_dir),
        "complete": False,
        "errors": [],
        "gates_requested": list(arm.get("gates") or []),
        "controls": list(arm.get("controls") or []),
    }
    summary_path = run_dir / "summary.json"
    csv_path = run_dir / "train_log.csv"
    summary: Optional[Dict[str, Any]] = None
    if summary_path.is_file():
        try:
            summary = load_json(summary_path)
        except SummaryError as exc:
            out["errors"].append(str(exc))
    else:
        out["errors"].append(f"missing summary.json: {summary_path}")
    if summary is not None and isinstance(summary, dict):
        out["summary"] = {
            k: summary.get(k) for k in (
                "dataset", "run", "protocol", "eval_split", "best_f1", "best_epoch",
                "best_checkpoint", "seed", "epochs_planned", "impl_version",
                "params_m", "train_params_m", "flops_g", "finished", "test_pending",
                "innovation",
            ) if k in summary
        }
    rows: List[Dict[str, Any]] = []
    try:
        raw_rows = parse_train_log(csv_path)
        rows = [recompute_row_metrics(r) for r in raw_rows]
    except SummaryError as exc:
        out["errors"].append(str(exc))

    if rows:
        missing_counts = [int(r["epoch"]) for r in rows if r.get("_counts_missing")]
        if missing_counts:
            out["errors"].append(
                "train_log missing TP/FP/FN/TN counts at epochs: "
                + ",".join(str(e) for e in missing_counts[:8])
            )
        if plan is not None:
            expected_epochs = int((plan.get("train") or {}).get("epochs", 200))
            expected_protocol = str(plan.get("protocol") or "strict")
            epochs = [int(r["epoch"]) for r in rows]
            if len(rows) != expected_epochs or epochs != list(range(expected_epochs)):
                out["errors"].append(
                    f"train_log epochs incomplete/out of order: got {len(rows)} rows "
                    f"(first={epochs[0]}, last={epochs[-1]}), expected 0..{expected_epochs - 1}"
                )
            bad_protocol = sorted({
                str(r.get("protocol", "")) for r in rows
                if str(r.get("protocol", "")) != expected_protocol
            })
            if bad_protocol:
                out["errors"].append(
                    f"train_log protocol mismatch: got {bad_protocol} expected {expected_protocol!r}"
                )
            bad_split = sorted({
                str(r.get("eval_split", "")) for r in rows
                if str(r.get("eval_split", "")) != "val"
            })
            if bad_split:
                out["errors"].append(
                    f"train_log eval_split mismatch: got {bad_split} expected 'val'"
                )
        # Re-select best epoch from unrounded recomputed counts (earlier wins ties).
        best_i = min(range(len(rows)), key=lambda i: (-float(rows[i]["f1"]), int(rows[i]["epoch"])))
        best = rows[best_i]
        tail = rows[-20:] if len(rows) >= 20 else rows
        tail20 = sum(float(r["f1"]) for r in tail) / len(tail)
        out["epochs"] = len(rows)
        out["best_epoch"] = int(best["epoch"])
        out["best_f1"] = float(best["f1"])
        out["best_metrics"] = {k: float(best[k]) for k in SIX_METRICS}
        out["best_counts"] = {k: int(best[k]) for k in ("tp", "fp", "fn", "tn")}
        out["best_precision_from_counts"] = float(best["precision"])
        out["best_recall_from_counts"] = float(best["recall"])
        out["best_f1_from_counts"] = float(best["f1"])
        out["tail20_f1"] = float(tail20)
        out["tail20_epochs"] = [int(r["epoch"]) for r in tail]
        out["last_epoch"] = int(rows[-1]["epoch"])
        out["last_f1"] = float(rows[-1]["f1"])
        out["params_m"] = float(rows[-1].get("params_m", 0.0))
        out["flops_g"] = float(rows[-1].get("flops_g", 0.0))
        total_seconds = sum(float(r.get("seconds", 0.0)) for r in rows)
        out["cost"] = {
            "total_train_seconds": float(total_seconds),
            "total_train_hours": float(total_seconds / 3600.0),
            "mean_epoch_seconds_best": float(best.get("seconds", 0.0)),
            "mean_epoch_seconds_last": float(rows[-1].get("seconds", 0.0)),
            "peak_alloc_mb": max((float(r.get("peak_alloc_mb", 0.0)) for r in rows), default=0.0),
            "peak_reserved_mb": max((float(r.get("peak_reserved_mb", 0.0)) for r in rows), default=0.0),
        }
        out["complete"] = not out["errors"]
        if summary and isinstance(summary, dict):
            s_best_epoch = summary.get("best_epoch")
            s_best_f1 = summary.get("best_f1")
            try:
                s_best_epoch_int = int(s_best_epoch) if s_best_epoch is not None else None
            except (TypeError, ValueError):
                s_best_epoch_int = None
            out["epoch_consistent"] = bool(s_best_epoch_int == out["best_epoch"])
            if s_best_epoch_int is None:
                out["errors"].append("summary.best_epoch missing/invalid")
            elif s_best_epoch_int != out["best_epoch"]:
                out["errors"].append(
                    f"summary.best_epoch {s_best_epoch_int} != recomputed best epoch {out['best_epoch']}"
                )
            try:
                s_best_f1_val = float(s_best_f1)
            except (TypeError, ValueError):
                s_best_f1_val = None
                out["errors"].append("summary.best_f1 missing/invalid")
            if s_best_f1_val is not None:
                delta = s_best_f1_val - float(best["f1"])
                out["summary_best_f1_delta"] = delta
                if abs(delta) > 1e-6:
                    out["errors"].append(
                        f"summary.best_f1 {s_best_f1_val:.9f} != recomputed best F1 "
                        f"{float(best['f1']):.9f} (delta={delta:.3e})"
                    )
        # Compact training schedule diagnostics from the best row.
        sched = {}
        for k in ("innovation_ramp", "i_weight_eff", "e_weight_eff",
                  "i_teacher_loss", "e_teacher_loss"):
            if k in best:
                sched[k] = float(best[k])
        out["best_schedule"] = sched
    else:
        out["complete"] = False

    out["errors"].extend(_validate_run_identity(arm, summary, plan))

    # Optional Run5 diagnostics
    out["diagnostics"] = {}
    diag_paths: Dict[str, Path] = {}
    for kind in ("best", "last"):
        diag_paths[kind] = run_dir / f"diagnostics_val_{kind}.json"
    for dpath in sorted(run_dir.glob("diagnostics_val_*.json")):
        kind = dpath.stem[len("diagnostics_val_"):]
        diag_paths.setdefault(kind, dpath)
    for kind, dpath in diag_paths.items():
        if not dpath.is_file():
            continue
        try:
            d = load_json(dpath)
        except SummaryError as exc:
            out["errors"].append(str(exc))
            continue
        if not isinstance(d, dict):
            continue
        diag: Dict[str, Any] = {
            "kind": kind,
            "schema": d.get("schema"),
            "subset": d.get("subset"),
            "backbone": {
                k: d.get("backbone", {}).get(k)
                for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1",
                          "iou", "oa", "kappa")
                if isinstance(d.get("backbone"), dict)
            },
            "error_groups": d.get("error_groups"),
        }
        if isinstance(d.get("ictpd_v5"), dict):
            diag["ictpd_v5"] = d["ictpd_v5"]
        if isinstance(d.get("ecsr_v5"), dict):
            diag["ecsr_v5"] = d["ecsr_v5"]
        if isinstance(d.get("local_perturbation"), dict):
            diag["local_perturbation"] = d["local_perturbation"]
        if isinstance(d.get("photometric_perturbation"), dict):
            diag["photometric_perturbation"] = d["photometric_perturbation"]
        if isinstance(d.get("reference_comparison"), dict):
            diag["reference_comparison"] = d["reference_comparison"]
        out["diagnostics"][kind] = diag
    out["complete"] = bool(rows) and not out["errors"]
    return out


def _metric_diff(arm_m: Dict[str, float], base_m: Dict[str, float]) -> Dict[str, Any]:
    diffs: Dict[str, Any] = {}
    for key in SIX_METRICS:
        raw = float(arm_m.get(key, 0.0)) - float(base_m.get(key, 0.0))
        diffs[key] = {"diff": raw, "diff_pp": raw * 100.0}
    diffs["six_all_positive"] = all(diffs[k]["diff"] > 0.0 for k in SIX_METRICS)
    return diffs


def evaluate_arm_gates(
    arm: Dict[str, Any],
    runs: Dict[str, Dict[str, Any]],
    plan: Dict[str, Any],
    baseline_arm: str,
) -> Dict[str, Any]:
    arm_name = arm["arm"]
    run = runs.get(arm_name, {})
    gate_spec = plan.get("gate_spec") or {}
    perf_spec = gate_spec.get("performance") or {}
    requested = [str(g) for g in (arm.get("gates") or [])]
    gates: Dict[str, Any] = {}

    complete = bool(run.get("complete"))
    baseline = runs.get(baseline_arm)
    if not requested:
        return gates

    if arm_name == baseline_arm:
        return {
            g: {"passed": False, "reasons": [f"{g} not evaluated for baseline arm {baseline_arm}"]}
            for g in requested
        }
    if not complete:
        reasons = run.get("errors") or ["run incomplete"]
        return {g: {"passed": False, "reasons": list(reasons)} for g in requested}
    if baseline_arm not in runs or not runs[baseline_arm].get("complete"):
        return {
            g: {"passed": False, "reasons": [f"baseline arm {baseline_arm!r} missing/incomplete"]}
            for g in requested
        }

    base = runs[baseline_arm]
    base_m = base["best_metrics"]
    arm_m = run["best_metrics"]
    diffs = _metric_diff(arm_m, base_m)
    run["diffs_vs_baseline"] = diffs

    for g in requested:
        if g == "performance":
            f1_thr = float(perf_spec.get("f1_baseline_pp", 0.5))
            tail_thr = float(perf_spec.get("tail20_margin_pp", -0.3))
            iou_dir = str(perf_spec.get("iou_direction", "positive"))
            f1_delta_pp = diffs["f1"]["diff_pp"]
            iou_delta = diffs["iou"]["diff"]
            tail_delta_pp = (float(run["tail20_f1"]) - float(base["tail20_f1"])) * 100.0
            checks = {
                "best_f1_delta_pp": {
                    "value": f1_delta_pp, "op": ">=", "threshold": f1_thr,
                    "passed": bool(f1_delta_pp >= f1_thr),
                },
                "iou_delta": {
                    "value": iou_delta, "op": ">" if iou_dir == "positive" else "<",
                    "threshold": 0.0,
                    "passed": bool(iou_delta > 0.0) if iou_dir == "positive" else bool(iou_delta < 0.0),
                },
                "tail20_delta_pp": {
                    "value": tail_delta_pp, "op": ">=", "threshold": tail_thr,
                    "passed": bool(tail_delta_pp >= tail_thr),
                },
            }
            reasons = []
            for name, chk in checks.items():
                if not chk["passed"]:
                    reasons.append(
                        f"{name} {chk['value']:.4f} {chk['op']} {chk['threshold']} failed"
                    )
            gates[g] = {
                "passed": not reasons,
                "reasons": reasons,
                "checks": checks,
                "baseline_arm": baseline_arm,
                "arm_best_f1": float(run["best_f1"]),
                "baseline_best_f1": float(base["best_f1"]),
                "arm_tail20_f1": float(run["tail20_f1"]),
                "baseline_tail20_f1": float(base["tail20_f1"]),
                "thresholds": {
                    "f1_baseline_pp": f1_thr,
                    "iou_direction": iou_dir,
                    "tail20_margin_pp": tail_thr,
                },
            }
        elif g == "vs_control":
            ctrl_names = list(arm.get("controls") or [])
            if not ctrl_names:
                ctrl_names = [c for c in DEFAULT_CONTROLS if c not in (arm_name, baseline_arm)]
            # Per-arm override lets the Run5 joint group use the spec's
            # "best single - 0.10 pp" tolerance without loosening normal arms.
            if arm.get("vs_control_pp") is not None:
                thr = float(arm["vs_control_pp"])
            else:
                thr = float(perf_spec.get("vs_control_pp", 0.2))
            available: List[Tuple[str, float]] = []
            missing: List[str] = []
            for c in ctrl_names:
                cr = runs.get(c)
                if cr and cr.get("complete"):
                    available.append((c, float(cr["best_f1"])))
                else:
                    missing.append(str(c))
            reasons = []
            if missing:
                reasons.append("controls missing/incomplete: " + ",".join(missing))
            if not available:
                reasons.append("no available controls")
                gates[g] = {
                    "passed": False, "reasons": reasons,
                    "threshold_pp": thr, "comparisons": [],
                }
            else:
                best_ctrl = max(available, key=lambda kv: kv[1])
                delta_pp = (float(run["best_f1"]) - best_ctrl[1]) * 100.0
                passed = bool(delta_pp >= thr) and not missing
                if delta_pp < thr:
                    reasons.append(
                        f"vs {best_ctrl[0]}: delta {delta_pp:.4f}pp < {thr}pp"
                    )
                comparisons = [
                    {
                        "control_arm": c, "control_best_f1": f,
                        "delta_pp": (float(run["best_f1"]) - f) * 100.0,
                        "threshold_pp": thr,
                        "passed": bool((float(run["best_f1"]) - f) * 100.0 >= thr),
                    }
                    for c, f in available
                ]
                gates[g] = {
                    "passed": passed,
                    "reasons": reasons,
                    "controls": ctrl_names,
                    "best_control_arm": best_ctrl[0],
                    "arm_best_f1": float(run["best_f1"]),
                    "best_control_best_f1": float(best_ctrl[1]),
                    "delta_pp": delta_pp,
                    "threshold_pp": thr,
                    "comparisons": comparisons,
                }
        elif g == "delivery_six_metrics_all_positive":
            checks = {}
            reasons = []
            for key in SIX_METRICS:
                diff = diffs[key]["diff"]
                ok = bool(diff > 0.0)
                checks[key] = {
                    "diff": diff, "diff_pp": diffs[key]["diff_pp"],
                    "op": ">", "threshold": 0.0, "passed": ok,
                }
                if not ok:
                    reasons.append(f"{key} diff {diff:.9f} <= 0")
            gates[g] = {
                "passed": not reasons,
                "reasons": reasons,
                "checks": checks,
                "baseline_arm": baseline_arm,
                "six_all_positive": diffs["six_all_positive"],
            }
        else:
            gates[g] = {
                "passed": False,
                "reasons": [f"unknown gate {g!r} (known: performance, vs_control, delivery_six_metrics_all_positive)"],
            }
    return gates


def _next_stage_name(plan: Dict[str, Any], stage: str) -> Optional[str]:
    stages = list((plan.get("stages") or {}).keys())
    if stage not in stages:
        return None
    idx = stages.index(stage)
    return stages[idx + 1] if idx + 1 < len(stages) else None


def _run_complete(runs: Dict[str, Dict[str, Any]], name: Optional[str]) -> bool:
    if not name:
        return False
    run = runs.get(str(name))
    return bool(isinstance(run, dict) and run.get("complete"))


def _run_best_f1(runs: Dict[str, Dict[str, Any]], name: str) -> float:
    return float(runs[name]["best_f1"])


def _photometric_rates(run: Optional[Dict[str, Any]]) -> Optional[Dict[str, Optional[float]]]:
    """Return global photometric-perturbation transition rates from best diagnostics."""
    if not isinstance(run, dict):
        return None
    diag = (run.get("diagnostics") or {}).get("best")
    if not isinstance(diag, dict):
        return None
    pp = diag.get("photometric_perturbation")
    if not isinstance(pp, dict) or not pp.get("available"):
        return None
    trans = ((pp.get("transitions") or {}).get("global"))
    if not isinstance(trans, dict):
        return None
    return {
        "tp_to_fn_rate": trans.get("tp_to_fn_rate"),
        "tn_to_fp_rate": trans.get("tn_to_fp_rate"),
    }


def evaluate_stop_rule(plan: Dict[str, Any], runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Apply the pre-registered R-vs-P stop rule.

    Spec (Run5 §4.1): if R's best F1 is at least 0.30 pp lower than P and both
    FP and FN increase, pause the two R-dependent groups (E5/I5) until coverage
    and protection are separated.  R and P are compared on the same full
    validation set from their recomputed best counts.
    """
    spec = plan.get("stop_rule")
    if not isinstance(spec, dict):
        return {
            "spec": spec,
            "evaluated": False,
            "action": "not_evaluated",
            "pause_module": False,
            "r_vs_p": None,
            "reasons": ["plan has no stop_rule object"],
        }
    drop_thr = float(spec.get("r_vs_p_drop_pp", 0.30))
    both_required = bool(spec.get("require_both_fp_and_fn_increase", True))
    if not (_run_complete(runs, "R") and _run_complete(runs, "P")):
        return {
            "spec": spec,
            "evaluated": False,
            "action": "not_evaluated",
            "pause_module": False,
            "r_vs_p": None,
            "reasons": ["R and/or P run missing/incomplete"],
        }
    r_run, p_run = runs["R"], runs["P"]
    delta_pp = (_run_best_f1(runs, "R") - _run_best_f1(runs, "P")) * 100.0
    rc = r_run.get("best_counts") or {}
    pc = p_run.get("best_counts") or {}
    fp_delta = int(rc.get("fp", 0)) - int(pc.get("fp", 0))
    fn_delta = int(rc.get("fn", 0)) - int(pc.get("fn", 0))
    fp_inc = fp_delta > 0
    fn_inc = fn_delta > 0
    inc_cond = (fp_inc and fn_inc) if both_required else (fp_inc or fn_inc)
    drop_cond = bool(delta_pp <= -drop_thr + 1e-12)
    pause = bool(drop_cond and inc_cond)
    reasons: List[str] = []
    if pause:
        reasons.append(
            f"R best F1 is {delta_pp:.4f}pp vs P (threshold -{drop_thr}pp) and "
            f"FP delta={fp_delta}, FN delta={fn_delta}"
        )
    else:
        if not drop_cond:
            reasons.append(f"R-vs-P F1 delta {delta_pp:.4f}pp is not <= -{drop_thr}pp")
        if not inc_cond:
            reasons.append(
                f"error counts do not satisfy increase condition "
                f"(FP delta={fp_delta}, FN delta={fn_delta})"
            )
    return {
        "spec": spec,
        "evaluated": True,
        "action": "pause_module" if pause else "continue",
        "pause_module": pause,
        "r_vs_p": {
            "delta_pp": delta_pp,
            "threshold_pp": -drop_thr,
            "fp_delta": fp_delta,
            "fn_delta": fn_delta,
            "fp_increased": fp_inc,
            "fn_increased": fn_inc,
            "require_both_fp_and_fn_increase": both_required,
        },
        "reasons": reasons,
    }


def evaluate_mechanisms(
    plan: Dict[str, Any],
    runs: Dict[str, Dict[str, Any]],
    branches: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Evaluate mechanism attribution for the passed screen/module branches.

    - Every branch must beat each of its pre-registered controls on best F1.
    - A branch requiring ``must_reduce_fp_fn_vs`` must reduce BOTH FP and FN
      relative to that reference arm on the same full validation set.
    - A branch requiring ``must_not_worsen_photometric`` must have neither its
      true-change->background rate nor its background->change rate (under the
      fixed +20% brightening) worse than each of its controls.
    """
    gate_spec = plan.get("gate_spec") or {}
    mapping = gate_spec.get("mechanism_controls") or {}
    reqs = gate_spec.get("mechanism_requirements") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for branch in branches:
        controls = [str(c) for c in (mapping.get(branch) or [])]
        result: Dict[str, Any] = {
            "arm": branch,
            "required_controls": controls,
            "checks": {},
            "evaluated": False,
            "passed": False,
            "reasons": [],
        }
        if not _run_complete(runs, branch):
            result["reasons"].append(f"module arm {branch} missing/incomplete")
            out[branch] = result
            continue
        if not controls:
            result["reasons"].append(f"no mechanism controls configured for {branch}")
            out[branch] = result
            continue
        all_evaluated = True
        ctrl_checks: Dict[str, Any] = {}
        for c in controls:
            if not _run_complete(runs, c):
                ctrl_checks[c] = {
                    "evaluated": False, "passed": False,
                    "reasons": [f"control {c} missing/incomplete"],
                }
                all_evaluated = False
                continue
            delta_pp = (_run_best_f1(runs, branch) - _run_best_f1(runs, c)) * 100.0
            passed = bool(delta_pp > 0.0)
            ctrl_checks[c] = {
                "evaluated": True,
                "passed": passed,
                "delta_pp": delta_pp,
                "arm_best_f1": _run_best_f1(runs, branch),
                "control_best_f1": _run_best_f1(runs, c),
                "reasons": [] if passed else [
                    f"{branch} best F1 delta {delta_pp:.4f}pp vs {c} is <= 0"
                ],
            }
        result["checks"]["controls"] = ctrl_checks
        run = runs[branch]
        req = reqs.get(branch) or {}
        ref_branch = req.get("must_reduce_fp_fn_vs")
        if ref_branch:
            ref_name = str(ref_branch)
            if not _run_complete(runs, ref_name):
                result["checks"]["net_error_reduction"] = {
                    "evaluated": False, "passed": False, "reference": ref_name,
                    "reasons": [f"reference {ref_name} missing/incomplete"],
                }
                all_evaluated = False
            else:
                ac = run.get("best_counts") or {}
                rc = runs[ref_name].get("best_counts") or {}
                fp_delta = int(ac.get("fp", 0)) - int(rc.get("fp", 0))
                fn_delta = int(ac.get("fn", 0)) - int(rc.get("fn", 0))
                passed = bool(fp_delta < 0 and fn_delta < 0)
                result["checks"]["net_error_reduction"] = {
                    "evaluated": True,
                    "passed": passed,
                    "reference": ref_name,
                    "fp_delta": fp_delta,
                    "fn_delta": fn_delta,
                    "arm_counts": ac,
                    "reference_counts": rc,
                    "reasons": [] if passed else [
                        f"vs {ref_name}: FP delta={fp_delta}, FN delta={fn_delta} "
                        "(both must be < 0)"
                    ],
                }
        if req.get("must_not_worsen_photometric"):
            comp: Dict[str, Any] = {}
            phot_eval = True
            arm_rates = _photometric_rates(run)
            for c in controls:
                ctrl_rates = _photometric_rates(runs.get(c))
                if arm_rates is None or ctrl_rates is None or not _run_complete(runs, c):
                    comp[c] = {
                        "evaluated": False, "passed": False,
                        "reasons": [f"photometric diagnostics missing for {branch} or {c}"],
                    }
                    phot_eval = False
                    continue
                row: Dict[str, Any] = {}
                ok = True
                for key in ("tp_to_fn_rate", "tn_to_fp_rate"):
                    av, cv = arm_rates.get(key), ctrl_rates.get(key)
                    if av is None or cv is None:
                        row[key] = {
                            "evaluated": False, "passed": False,
                            "arm": av, "control": cv,
                            "reasons": [f"{key} is null (empty denominator)"],
                        }
                        ok = False
                        phot_eval = False
                        continue
                    delta = float(av) - float(cv)
                    passed = bool(delta <= 1e-12)
                    row[key] = {
                        "evaluated": True, "passed": passed,
                        "arm": float(av), "control": float(cv),
                        "arm_pp": float(av) * 100.0, "control_pp": float(cv) * 100.0,
                        "delta": delta, "delta_pp": delta * 100.0,
                        "reasons": [] if passed else [
                            f"{key} worsened by {delta * 100.0:.4f}pp vs {c}"
                        ],
                    }
                    if not passed:
                        ok = False
                row["evaluated"] = ok  # partially evaluated rows still fail
                row["passed"] = ok
                comp[c] = row
            result["checks"]["photometric_no_worsen"] = {
                "evaluated": bool(phot_eval),
                "passed": bool(comp) and phot_eval and all(v.get("passed") for v in comp.values()),
                "comparisons": comp,
            }
        # Collect human-readable reasons.
        for name, chk in result["checks"].items():
            if name == "controls":
                for c, cchk in chk.items():
                    if not cchk.get("passed"):
                        result["reasons"].extend(
                            f"control {c}: {r}" for r in (cchk.get("reasons") or ["failed"])
                        )
            elif name == "photometric_no_worsen":
                for c, crow in (chk.get("comparisons") or {}).items():
                    if not crow.get("passed"):
                        detail_found = False
                        for key in ("tp_to_fn_rate", "tn_to_fp_rate"):
                            sub = crow.get(key)
                            if isinstance(sub, dict) and not sub.get("passed", True):
                                for r in (sub.get("reasons") or [f"{key} failed"]):
                                    result["reasons"].append(f"control {c}: {r}")
                                    detail_found = True
                        if not detail_found:
                            for r in (crow.get("reasons") or ["photometric check failed"]):
                                result["reasons"].append(f"control {c}: {r}")
            elif not chk.get("passed"):
                result["reasons"].extend(chk.get("reasons") or [f"{name} failed"])
        result["evaluated"] = bool(all_evaluated)
        result["passed"] = bool(result["evaluated"] and not result["reasons"])
        out[branch] = result
    return out


def evaluate_confirmation(
    plan: Dict[str, Any],
    runs: Dict[str, Dict[str, Any]],
    baseline_arm: str,
    candidate_bases: Sequence[str],
    required_seeds: Sequence[int],
) -> Dict[str, Any]:
    """Aggregate matched-seed confirmation (seed42 + seeds 43/44) against B."""
    spec = (plan.get("gate_spec") or {}).get("confirmation") or {}
    mean_thr = float(spec.get(
        "mean_delta_pp_vs_baseline",
        spec.get("mean_delta_f1_pp", spec.get("mean_f1_delta_pp", 0.5)),
    ))
    min_pos = int(spec.get("min_positive_seeds", 2))
    conf_seeds = [int(s) for s in spec.get("seeds", [43, 44])]
    conf: Dict[str, Any] = {
        "spec": spec,
        "baseline_arm": baseline_arm,
        "required_seeds": [int(s) for s in required_seeds],
        "confirmation_seeds": conf_seeds,
        "candidate_bases": list(candidate_bases),
        "candidates": {},
        "passed_candidates": [],
        "reasons": [],
    }
    base_labels = {seed: f"{baseline_arm}{SEED_SEPARATOR}{seed}" for seed in required_seeds}
    base_complete = True
    for seed in required_seeds:
        lbl = base_labels[seed]
        if not _run_complete(runs, lbl):
            base_complete = False
            conf["reasons"].append(f"baseline seed {seed} missing/incomplete ({lbl})")
    for base in candidate_bases:
        result: Dict[str, Any] = {
            "base_arm": base,
            "required_seeds": [int(s) for s in required_seeds],
            "per_seed": [],
            "reasons": [],
        }
        deltas: List[float] = []
        metric_vals: Dict[str, List[float]] = {k: [] for k in SIX_METRICS}
        valid = True
        for seed in required_seeds:
            lbl = f"{base}{SEED_SEPARATOR}{seed}"
            blbl = base_labels[seed]
            cand, base_run = runs.get(lbl), runs.get(blbl)
            if not (_run_complete(runs, lbl) and _run_complete(runs, blbl)):
                reason = (
                    f"seed {seed}: candidate {lbl} or baseline {blbl} missing/incomplete"
                )
                result["reasons"].append(reason)
                valid = False
                continue
            delta_pp = (
                float(cand["best_f1"]) - float(base_run["best_f1"])
            ) * 100.0
            diffs = _metric_diff(cand["best_metrics"], base_run["best_metrics"])
            deltas.append(delta_pp)
            for key in SIX_METRICS:
                metric_vals[key].append(diffs[key]["diff"])
            result["per_seed"].append({
                "seed": int(seed),
                "candidate_label": lbl,
                "baseline_label": blbl,
                "candidate_best_f1": float(cand["best_f1"]),
                "baseline_best_f1": float(base_run["best_f1"]),
                "delta_f1_pp": delta_pp,
                "metric_diffs": diffs,
                "candidate_best_epoch": cand.get("best_epoch"),
                "baseline_best_epoch": base_run.get("best_epoch"),
            })
        enough = len(deltas) == len(required_seeds) and valid
        mean_delta = statistics.mean(deltas) if enough else None
        std_delta = (
            statistics.pstdev(deltas) if len(deltas) >= 2 else (0.0 if len(deltas) == 1 else None)
        )
        positive = sum(1 for d in deltas if d > 0.0)
        six_mean: Dict[str, Any] = {}
        for key in SIX_METRICS:
            vals = metric_vals[key]
            if enough:
                m = statistics.mean(vals)
                six_mean[key] = {
                    "mean_diff": m,
                    "mean_diff_pp": m * 100.0,
                    "all_positive": bool(m > 0.0),
                    "seed_std": (
                        statistics.pstdev(vals) if len(vals) >= 2 else 0.0
                    ),
                }
            else:
                six_mean[key] = {
                    "mean_diff": None, "mean_diff_pp": None,
                    "all_positive": None, "seed_std": None,
                }
        traded = [
            k for k, v in six_mean.items()
            if v.get("mean_diff") is not None and v["mean_diff"] <= 0.0
        ]
        passed = bool(
            enough
            and base_complete
            and mean_delta is not None
            and mean_delta >= mean_thr - 1e-12
            and positive >= min_pos
        )
        if not base_complete and enough:
            result["reasons"].append("baseline seeds incomplete")
        if enough:
            if mean_delta is not None and mean_delta < mean_thr - 1e-12:
                result["reasons"].append(
                    f"mean delta F1 {mean_delta:.4f}pp < {mean_thr}pp"
                )
            if positive < min_pos:
                result["reasons"].append(
                    f"positive seeds {positive} < required {min_pos}"
                )
        result.update({
            "valid": bool(enough),
            "n_seeds": len(deltas),
            "mean_delta_f1_pp": mean_delta,
            "std_delta_f1_pp": std_delta,
            "positive_seeds": positive,
            "positive_seed_labels": [
                f"{base}{SEED_SEPARATOR}{required_seeds[i]}"
                for i, d in enumerate(deltas)
                if d > 0.0
            ] if enough else [],
            "six_metrics_mean": six_mean,
            "six_metrics_mean_all_positive": (
                all(v["all_positive"] for v in six_mean.values()) if enough else None
            ),
            "traded_metrics": traded,
            "passed": passed,
        })
        conf["candidates"][base] = result
        if passed:
            conf["passed_candidates"].append(base)
    return conf


def build_report(
    plan: Dict[str, Any],
    plan_path: Path,
    output_root: Path,
    stage: str,
    *,
    dry_run: bool = False,
    check_run: Optional[str] = None,
) -> Dict[str, Any]:
    stage_entry = (plan.get("stages") or {}).get(stage)
    if not isinstance(stage_entry, dict):
        raise SummaryError(f"plan stage missing: {stage!r}")
    approved = stage_entry.get("approved") is True
    if check_run is None and not approved and not dry_run:
        raise SummaryError(
            f"plan stage {stage!r} is not approved (approved={stage_entry.get('approved')!r}); "
            "review Run5_plan.json before summarizing"
        )

    version = str(plan["version"])
    output_root = Path(output_root)
    tier_root = output_root if output_root.name == version else output_root / version
    dataset_dir = str(plan.get("dataset_dir") or "SYSU-CD-256")
    baseline_arm = str(
        (plan.get("gate_spec") or {}).get("baseline_arm")
        or DEFAULT_BASELINE_ARM
    )
    plan_seed = int(plan.get("seed", 42))
    stages = plan.get("stages") or {}
    stage_names = [s for s in stages if isinstance(stages.get(s), dict)]
    if stage not in stage_names:
        raise SummaryError(f"plan stage missing: {stage!r}")
    prior_stage_names = stage_names[:stage_names.index(stage)]

    if check_run is None and not dry_run:
        for req in stage_entry.get("requires") or []:
            req_entry = stages.get(str(req))
            if not isinstance(req_entry, dict) or req_entry.get("approved") is not True:
                raise SummaryError(
                    f"plan stage {stage!r} requires approved stage {str(req)!r} "
                    f"(approved={req_entry.get('approved') if isinstance(req_entry, dict) else None!r})"
                )

    def _normalize_arm(item: Dict[str, Any]) -> Dict[str, Any]:
        arm_name = str(item.get("arm") or "").strip()
        if not arm_name:
            raise SummaryError("stage arm has empty arm name")
        run = str(item.get("run") or "").strip()
        if not run:
            seed = item.get("seed", plan.get("seed", 42))
            run = f"Run5_{arm_name}_sysu_seed{seed}_strict"
        return {**item, "arm": arm_name, "run": run}

    def _prior_arms_map(skip_seeds: bool = True) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for ps in prior_stage_names:
            if skip_seeds and ps == "seeds":
                continue
            p_entry = stages.get(ps) or {}
            for item in p_entry.get("arms") or []:
                if isinstance(item, dict) and str(item.get("arm") or "").strip():
                    a = _normalize_arm(item)
                    out.setdefault(a["arm"], a)
        return out

    seeds_mode = stage == "seeds"
    current_arms: List[Dict[str, Any]] = []
    current_order: List[str] = []
    arm_entries: List[Tuple[Dict[str, Any], Path, bool, str]] = []
    required_arms: List[str] = []
    optional_arms: List[str] = []
    required_branches: List[str] = []
    missing_required_controls: List[str] = []
    candidate_bases: List[str] = []
    required_seeds: List[int] = []
    confirmation: Optional[Dict[str, Any]] = None
    mechanisms: Dict[str, Dict[str, Any]] = {}
    stop_runs: Dict[str, Dict[str, Any]] = {}
    prior_passed_arms: set = set()
    required_labels: List[str] = []
    current_seed_labels: List[str] = []

    if check_run is not None:
        all_plan_arms: Dict[str, Dict[str, Any]] = {}
        for entry in stages.values():
            if not isinstance(entry, dict):
                continue
            for item in entry.get("arms") or []:
                if isinstance(item, dict) and str(item.get("arm") or "").strip():
                    name = str(item["arm"]).strip()
                    all_plan_arms.setdefault(name, item)
        matches = [
            a for a in all_plan_arms.values()
            if a.get("run") == check_run or a.get("arm") == check_run
        ]
        if not matches:
            raise SummaryError(f"run/arm {check_run!r} not found in plan stages")
        selected_arm = _normalize_arm(matches[0])
        current_arms = [selected_arm]
        names_to_load = [selected_arm["arm"]] + [
            str(c) for c in (selected_arm.get("controls") or []) if str(c) in all_plan_arms
        ]
        if baseline_arm in all_plan_arms and baseline_arm not in names_to_load:
            names_to_load.append(baseline_arm)
        arm_entries = []
        for name in names_to_load:
            item = selected_arm if name == selected_arm["arm"] else all_plan_arms[name]
            a = _normalize_arm(item)
            arm_entries.append((a, tier_root / a["run"] / dataset_dir, name == selected_arm["arm"], name))
        analyzed: Dict[str, Dict[str, Any]] = {}
        for a, run_dir, _is_current, key in arm_entries:
            analyzed[key] = analyze_run(a, run_dir, plan=plan)
        base_data = analyzed.get(baseline_arm)
        if base_data is not None and base_data.get("complete"):
            for _name, data in analyzed.items():
                if data.get("complete"):
                    data["diffs_vs_baseline"] = _metric_diff(
                        data["best_metrics"], base_data["best_metrics"]
                    )
        arm_name = current_arms[0]["arm"]
        gate_results = evaluate_arm_gates(current_arms[0], analyzed, plan, baseline_arm)
        requested = [str(g) for g in (current_arms[0].get("gates") or [])]
        if not requested:
            verdict = {"passed": None, "role": "baseline" if arm_name == baseline_arm else "reference"}
        else:
            failed = [g for g, res in gate_results.items() if not res.get("passed")]
            verdict = {
                "passed": len(failed) == 0,
                "failed_gates": failed,
                "role": "candidate",
            }
        return {
            "schema": "run5-check-run-1",
            "tool": "tools/summarize_v5_val.py",
            "run": current_arms[0].get("run", arm_name),
            "arm": arm_name,
            "baseline_arm": baseline_arm,
            "run_data": analyzed[arm_name],
            "gates": gate_results,
            "verdict": verdict,
        }

    prior_map = _prior_arms_map()
    if seeds_mode:
        raw_items = stage_arms(plan, stage)
        if not raw_items:
            raise SummaryError(f"plan stage {stage!r} has no arms")
        conf_spec = (plan.get("gate_spec") or {}).get("confirmation") or {}
        conf_seeds = [int(s) for s in conf_spec.get("seeds", [43, 44])]
        required_seeds = []
        for s in [plan_seed] + conf_seeds:
            if s not in required_seeds:
                required_seeds.append(int(s))
        seen_labels: set = set()
        current_seed_labels = []
        for item in raw_items:
            a = _normalize_arm(item)
            base = str(a["arm"])
            base_def = prior_map.get(base)
            if base_def is not None:
                for key in (
                    "router_mode", "ictpd_mode", "ecsr_mode",
                    "impl_version", "innovation_policy",
                ):
                    if a.get(key) is None and base_def.get(key) is not None:
                        a[key] = base_def[key]
            seed = int(a.get("seed", plan_seed))
            if seed == plan_seed:
                raise SummaryError(
                    f"seeds stage must not list baseline seed {plan_seed} for {base!r}; "
                    "it is taken from the earlier screen/module stage"
                )
            if seed not in required_seeds:
                raise SummaryError(
                    f"seeds stage arm {base!r} uses seed {seed} outside the "
                    f"pre-registered confirmation seeds {required_seeds}"
                )
            label = f"{base}{SEED_SEPARATOR}{seed}"
            if label in seen_labels:
                raise SummaryError(f"duplicate seeds-stage entry {label!r}")
            seen_labels.add(label)
            current_seed_labels.append(label)
            arm_entries.append((a, tier_root / a["run"] / dataset_dir, True, label))
        if baseline_arm not in {str(a["arm"]) for a, _, _, _ in arm_entries}:
            raise SummaryError(
                f"seeds stage arms must include the baseline arm {baseline_arm!r}"
            )
        candidate_bases = sorted({
            str(item.get("arm")) for item in raw_items
            if isinstance(item, dict) and str(item.get("arm") or "").strip()
        } - {baseline_arm})
        prior42: Dict[str, Dict[str, Any]] = {
            name: a for name, a in prior_map.items()
            if int(a.get("seed", plan_seed)) == plan_seed
        }
        for name, a in prior42.items():
            label = f"{name}{SEED_SEPARATOR}{plan_seed}"
            arm_entries.insert(
                0, (a, tier_root / a["run"] / dataset_dir, False, label)
            )
        required_labels = []
        for base in [baseline_arm] + candidate_bases:
            for seed in required_seeds:
                label = f"{base}{SEED_SEPARATOR}{seed}"
                if label not in required_labels:
                    required_labels.append(label)
        current_order = list(current_seed_labels)
    else:
        current_arms = [_normalize_arm(a) for a in stage_arms(plan, stage)]
        if not current_arms:
            raise SummaryError(f"plan stage {stage!r} has no arms")
        current_order = [a["arm"] for a in current_arms]
        duplicates = sorted({n for n in current_order if current_order.count(n) > 1})
        if duplicates:
            raise SummaryError(
                f"stage {stage!r} has duplicate arm names: {','.join(duplicates)}"
            )
        for name, a in prior_map.items():
            if name in current_order:
                continue
            arm_entries.append((a, tier_root / a["run"] / dataset_dir, False, name))
        for a in current_arms:
            arm_entries.append(
                (a, tier_root / a["run"] / dataset_dir, True, a["arm"])
            )

    analyzed = {}
    all_order = [key for _, _, _, key in arm_entries]
    for a, run_dir, _is_current, key in arm_entries:
        analyzed[key] = analyze_run(a, run_dir, plan=plan)

    if seeds_mode:
        for label, data in analyzed.items():
            if SEED_SEPARATOR not in label:
                continue
            base, seed_text = label.rsplit(SEED_SEPARATOR, 1)
            try:
                seed = int(seed_text)
            except ValueError:
                continue
            blabel = f"{baseline_arm}{SEED_SEPARATOR}{seed}"
            base_run = analyzed.get(blabel)
            if base_run and base_run.get("complete") and data.get("complete"):
                data["diffs_vs_baseline"] = _metric_diff(
                    data["best_metrics"], base_run["best_metrics"]
                )
        seed42_runs = {
            name: analyzed[f"{name}{SEED_SEPARATOR}{plan_seed}"]
            for name in prior42
            if f"{name}{SEED_SEPARATOR}{plan_seed}" in analyzed
        }
        confirmation = evaluate_confirmation(
            plan, analyzed, baseline_arm, candidate_bases, required_seeds
        )
        stop_runs = seed42_runs
    else:
        base_data = analyzed.get(baseline_arm)
        if base_data is not None and base_data.get("complete"):
            for _name, data in analyzed.items():
                if data.get("complete"):
                    data["diffs_vs_baseline"] = _metric_diff(
                        data["best_metrics"], base_data["best_metrics"]
                    )
        stop_runs = analyzed

    # Gate evaluation may require baseline or controls regardless of order.
    gates: Dict[str, Any] = {}
    verdicts: Dict[str, Any] = {}
    if seeds_mode:
        for key in current_order:
            verdicts[key] = {"passed": None, "role": "confirmation_seed"}
    else:
        for a in current_arms:
            arm_name = a["arm"]
            gates[arm_name] = evaluate_arm_gates(a, analyzed, plan, baseline_arm)
            requested = [str(g) for g in (a.get("gates") or [])]
            if not requested:
                verdicts[arm_name] = {
                    "passed": None,
                    "role": "baseline" if arm_name == baseline_arm else "reference",
                }
            else:
                failed = [
                    g for g, res in gates[arm_name].items() if not res.get("passed")
                ]
                verdicts[arm_name] = {
                    "passed": len(failed) == 0,
                    "failed_gates": failed,
                    "role": "candidate",
                }

    # Prior-stage gate results feed the controls stage's required branches.
    if not seeds_mode and stage in ("controls", "joint"):
        for ps in prior_stage_names:
            if ps == "seeds":
                continue
            p_entry = stages.get(ps) or {}
            for item in p_entry.get("arms") or []:
                if not isinstance(item, dict) or not str(item.get("arm") or "").strip():
                    continue
                pa = _normalize_arm(item)
                name = pa["arm"]
                if name not in analyzed or not analyzed[name].get("complete"):
                    continue
                if not pa.get("gates"):
                    continue
                pgates = evaluate_arm_gates(pa, analyzed, plan, baseline_arm)
                if pgates and all(bool(res.get("passed")) for res in pgates.values()):
                    prior_passed_arms.add(name)

    if stage == "controls":
        gate_spec = plan.get("gate_spec") or {}
        mapping = gate_spec.get("mechanism_controls") or {}
        required_branches = [
            str(b) for b in mapping if str(b) in prior_passed_arms
        ]
        needed_controls: List[str] = []
        for b in required_branches:
            for c in mapping.get(b) or []:
                cname = str(c)
                if cname not in needed_controls:
                    needed_controls.append(cname)
        name_set = set(current_order)
        missing_required_controls = [
            c for c in needed_controls if c not in name_set
        ]
        required_arms = []
        optional_arms = []
        for a in current_arms:
            for_arm = a.get("for_arm")
            needed = (
                str(for_arm) in required_branches
                if for_arm is not None
                else a["arm"] in needed_controls
            )
            (required_arms if needed else optional_arms).append(a["arm"])
        mechanisms = evaluate_mechanisms(plan, analyzed, required_branches)
    elif not seeds_mode:
        required_arms = list(current_order)
        optional_arms = []

    stop_result = evaluate_stop_rule(plan, stop_runs)

    if seeds_mode:
        missing_required = [lbl for lbl in required_labels if lbl not in analyzed]
        complete = bool(
            required_labels
            and not missing_required
            and all(bool(analyzed[lbl].get("complete")) for lbl in required_labels)
            and all(bool(analyzed[lbl].get("complete")) for lbl in current_order)
        )
        if missing_required:
            stop_result.setdefault("missing_required", missing_required)
    elif stage == "controls":
        complete = bool(
            required_arms
            and not missing_required_controls
            and all(bool(analyzed[n].get("complete")) for n in required_arms)
        )
    else:
        complete = all(bool(analyzed[n].get("complete")) for n in current_order)

    passed_arms = [
        name for name in required_arms
        if verdicts.get(name, {}).get("passed") is True
    ] if not seeds_mode else []

    next_stage = _next_stage_name(plan, stage)
    next_entry = stages.get(next_stage) if next_stage else None
    next_arms = [
        a for a in ((next_entry or {}).get("arms") or [])
        if isinstance(a, dict) and str(a.get("arm") or "").strip()
    ] if isinstance(next_entry, dict) else []
    blocked_reasons: List[str] = []
    if not approved:
        blocked_reasons.append(
            f"stage {stage!r} not approved (approved={stage_entry.get('approved')!r})"
        )
    for req in stage_entry.get("requires") or []:
        req_entry = stages.get(str(req))
        if not isinstance(req_entry, dict) or req_entry.get("approved") is not True:
            blocked_reasons.append(f"prerequisite stage {str(req)!r} not approved")
    if not complete:
        if stage == "controls" and missing_required_controls:
            blocked_reasons.append(
                "required controls missing from stage: "
                + ",".join(missing_required_controls)
            )
        else:
            blocked_reasons.append("required stage arms incomplete or missing")
    if not next_stage:
        blocked_reasons.append("no next stage in plan")
    elif not next_arms:
        blocked_reasons.append(f"next stage {next_stage!r} has no configured arms")
    if not seeds_mode and stage in ("screen", "module") and stop_result.get("pause_module"):
        blocked_reasons.append("stop rule paused R-dependent module arms (E5/I5)")
    if seeds_mode:
        if not (confirmation and confirmation.get("passed_candidates")):
            blocked_reasons.append("seeds: no candidate passed multi-seed confirmation")
    elif stage == "screen":
        if "R" not in passed_arms:
            blocked_reasons.append("screen: R did not pass all pre-registered gates")
    elif stage == "module":
        if not any(a in passed_arms for a in ("E5", "I5")):
            blocked_reasons.append("module: neither E5 nor I5 passed all gates")
    elif stage == "controls":
        if not required_branches:
            blocked_reasons.append("controls: no passed screen/module branch to attribute")
        else:
            failed_branches = [
                b for b in required_branches
                if not (mechanisms.get(b) or {}).get("passed")
            ]
            if failed_branches:
                blocked_reasons.append(
                    "controls: mechanism attribution failed for "
                    + ",".join(failed_branches)
                )
    else:
        if not passed_arms:
            blocked_reasons.append("no current arm passed all gates")
    allowed_next = not blocked_reasons

    runs_out = {name: analyzed[name] for name in all_order}
    current_set = set(current_order)
    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "plan": {
            "path": str(plan_path),
            "sha256": sha256_file(plan_path),
            "schema": plan.get("schema"),
            "version": version,
            "impl_version": plan.get("impl_version"),
            "dataset": plan.get("dataset"),
            "gpu": plan.get("gpu"),
        },
        "stage": stage,
        "stage_approved": bool(approved),
        "dry_run": bool(dry_run),
        "created_utc": _utc_now(),
        "tool": "tools/summarize_v5_val.py",
        "complete": bool(complete),
        "required_arms": list(required_arms),
        "optional_arms": list(optional_arms),
        "runs": runs_out,
        "gates": gates,
        "verdicts": verdicts,
        "mechanism": mechanisms,
        "confirmation": confirmation,
        "stop_rule": stop_result,
        "screen_summary": {
            "baseline_arm": baseline_arm,
            "arms": current_order,
            "reference_arms": [n for n in all_order if n not in current_set],
            "required_arms": list(required_arms),
            "optional_arms": list(optional_arms),
            "complete_arms": [n for n in current_order if analyzed[n].get("complete")],
            "passed_arms": passed_arms,
            "passed_branches": list(required_branches) if stage == "controls" else [],
            "mechanism_passed_branches": [
                b for b in required_branches
                if (mechanisms.get(b) or {}).get("passed")
            ] if stage == "controls" else [],
            "confirmation_passed_candidates": (
                list(confirmation.get("passed_candidates") or [])
                if confirmation is not None else []
            ),
            "missing_required_controls": list(missing_required_controls),
            "stop_rule_action": stop_result.get("action"),
            "stop_rule_pause_module": bool(stop_result.get("pause_module")),
            "best_f1_by_arm": {
                n: runs_out[n].get("best_f1") for n in all_order
            },
            "tail20_f1_by_arm": {
                n: runs_out[n].get("tail20_f1") for n in all_order
            },
            "candidate_next_stage_allowed": allowed_next,
            "next_stage": next_stage,
            "blocked_reasons": blocked_reasons,
        },
    }
    return report


def _write_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run5 validation summary, pre-registered gates and stage report."
    )
    p.add_argument("--plan", required=True, help="Run5 plan JSON path")
    p.add_argument("--output-root", required=True, help="Tier output root (or tier root ending in plan.version)")
    p.add_argument("--stage", default="screen", help="Stage name (default: screen)")
    p.add_argument("--report", default="", help="Report JSON output path")
    p.add_argument("--emit-stage", action="store_true", help="Print compact candidate-next-stage JSON line to stdout")
    p.add_argument("--check-run", default="", help="Validate one run (or arm) and print a compact JSON verdict")
    p.add_argument("--dry-run", action="store_true", help="Allow an unapproved stage and mark report dry_run=true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    plan_path = Path(args.plan)
    plan = load_plan(plan_path)
    output_root = Path(args.output_root)

    if args.check_run:
        report = build_report(
            plan, plan_path, output_root, args.stage, dry_run=True, check_run=args.check_run
        )
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        rd = report.get("run_data") or {}
        return 0 if rd.get("complete") else 5

    stage_entry = (plan.get("stages") or {}).get(args.stage)
    if not isinstance(stage_entry, dict):
        raise SummaryError(f"plan stage missing: {args.stage!r}")
    report = build_report(
        plan, plan_path, output_root, args.stage, dry_run=args.dry_run
    )
    if args.report:
        _write_report(Path(args.report), report)
    else:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))

    if args.emit_stage:
        compact = {
            "schema": "run5-candidate-next-stage-1",
            "stage": args.stage,
            "complete": report["complete"],
            "stage_approved": report["stage_approved"],
            "dry_run": report["dry_run"],
            "candidate_next_stage_allowed": report["screen_summary"]["candidate_next_stage_allowed"],
            "next_stage": report["screen_summary"]["next_stage"],
            "passed_arms": report["screen_summary"]["passed_arms"],
            "passed_branches": report["screen_summary"].get("passed_branches", []),
            "mechanism_passed_branches": report["screen_summary"].get("mechanism_passed_branches", []),
            "confirmation_passed_candidates": report["screen_summary"].get("confirmation_passed_candidates", []),
            "stop_rule_action": report["screen_summary"].get("stop_rule_action"),
            "stop_rule_pause_module": report["screen_summary"].get("stop_rule_pause_module"),
            "blocked_reasons": report["screen_summary"].get("blocked_reasons", []),
            "verdicts": report["verdicts"],
        }
        print(json.dumps(compact, ensure_ascii=False, allow_nan=False))
    if not args.dry_run and not report["complete"]:
        return 5
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SummaryError as exc:
        print(f"[summarize_v5_val] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
