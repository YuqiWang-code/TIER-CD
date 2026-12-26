#!/usr/bin/env python3
"""Run7 paired strict-val analysis. Only epoch logs and validation diagnostics are read."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.metrics import metrics_from_counts
from tools import summarize_v6_val as v6
from tools.queue_run7 import DIAG_KINDS, LABELS, PLAN, QueueError, load_plan, stage_arms

SCHEMA = "run7-report-1"
SummaryError = v6.SummaryError
SIX_METRICS = v6.SIX_METRICS
FIELDS = ("epoch", "tp", "fp", "fn", "tn", *SIX_METRICS)
INTERVALS = ((5, 10), (10, 30), (30, 60), (60, 100), (100, 180), (180, 200))


def read_rows(path, epochs):
    with path.open(encoding="utf-8", newline="") as f:
        rows = []
        for index, raw in enumerate(csv.DictReader(f)):
            if (raw["protocol"], raw["eval_split"], int(raw["epoch"])) != ("strict", "val", index):
                raise SummaryError(f"expected contiguous strict-val epochs at row {index}")
            counts = [int(raw[k]) for k in ("tp", "fp", "fn", "tn")]
            if min(counts) < 0 or not sum(counts):
                raise SummaryError(f"invalid confusion matrix at epoch {index}")
            item = metrics_from_counts(*counts)
            loss = float(raw["main_loss"])
            if not math.isfinite(loss):
                raise SummaryError(f"non-finite main loss at epoch {index}")
            item.update(epoch=index, main_loss=loss, pred_fg_ratio=(item["tp"] + item["fp"]) / sum(counts),
                        gt_fg_ratio=(item["tp"] + item["fn"]) / sum(counts))
            rows.append(item)
    if len(rows) != epochs:
        raise SummaryError(f"expected {epochs} logged epochs, got {len(rows)}")
    return rows


def read_summary(plan, arm, path):
    s = v6.load_json(path / "summary.json")
    proto = plan["protocol"]
    epochs = proto["prefix_epochs"] if arm["arm"] == "PREFIX" else proto["epochs"]
    required = dict(run=arm["run"], dataset=arm["dataset"], seed=plan["seed"], protocol="strict",
                    eval_split="val", router_mode="off", test_pending=True, impl_version="run7-evidence-1",
                    epochs=epochs, epochs_planned=proto["epochs"], pairing_ok=True,
                    prefix_run=f"Run7_PREFIX_{arm['label']}_seed42_strict")
    for key, value in required.items():
        if s.get(key) != value:
            raise SummaryError(f"summary {key}={s.get(key)!r}, expected {value!r}")
    if not s.get("finished"):
        raise SummaryError("summary lacks completion marker")
    expected = dict(policy="pulse", start=5, ramp=5, decay_start=30, end=60, evidence_start=10)
    for key in ("ictpd_mode", "ecsr_mode", "ictpd_weight", "ecsr_weight", "ictpd_student_start", "ecsr_student_start"):
        expected[key] = arm[key]
    for key, value in expected.items():
        if s["innovation"].get(key) != value:
            raise SummaryError(f"innovation.{key} must be {value!r}")
    rows = read_rows(path / "train_log.csv", epochs)
    best = max(rows, key=lambda r: r["f1"])  # first maximum wins
    if (s["best_epoch"] != best["epoch"] or s["prefix_best"] != (best["epoch"] < 5)
            or s["best_f1"] != best["f1"]):
        raise SummaryError("best epoch, prefix provenance or F1 differs from unrounded validation counts")
    return s, rows, best


def read_diagnostic(path, arm, kind, epoch, ref_epoch):
    d = v6.load_json(path / f"diagnostics_val_{kind}.json")
    if (d["schema"], d["run"], d["dataset"], d["split"]) != (
            "run7-diagnostics-1", arm["run"], arm["dataset"], "val"):
        raise SummaryError(f"{kind} diagnostic identity mismatch")
    if (d.get("errors") or (d["subset"]["size"], d["subset"]["seed"]) != (256, 42)
            or not d["subset"].get("fingerprint")):
        raise SummaryError(f"{kind} incomplete validation subset")
    if (d["checkpoint"]["kind"], d["checkpoint"]["epoch"]) != (kind, epoch):
        raise SummaryError(f"{kind} candidate checkpoint mismatch")
    ref = d["reference_comparison"]["reference"]
    if (ref["run"], ref["kind"], ref["epoch"]) != (f"Run7_B_{arm['label']}_seed42_strict", kind, ref_epoch):
        raise SummaryError(f"{kind} reference must be the corresponding B checkpoint")
    trans = d["reference_comparison"]["normal_transitions"]["global"]
    counts = {k: trans[k] for k in ("fn_to_tp", "tp_to_fn", "fp_to_tn", "tn_to_fp")}
    if arm["arm"] == "B" and any(counts.values()):
        raise SummaryError(f"B self-transitions must be zero for {kind}")
    photo = d["photometric_perturbation"]
    repair = d["ecsr_v7"]
    for role, section in (("candidate", repair), ("reference", d["reference_comparison"])):
        if not photo["available"] or not photo[role]["global"]:
            raise SummaryError(f"{kind} missing {role} photometric transitions")
        if not all(section["local_perturbation"][sign]["global"] for sign in ("plus", "minus")):
            raise SummaryError(f"{kind} missing {role} local transitions")
    if not d["error_subtypes"] or not repair["own_selection_coverage"]:
        raise SummaryError(f"{kind} missing error breakdown or coverage")
    if arm["ecsr_mode"] != "off" and epoch >= 5 and not (repair["available"] and repair["scalars"]):
        raise SummaryError(f"{kind} missing E7 repair statistics")
    if arm["ictpd_mode"] != "off" and epoch >= 10:
        strata = d["ictpd_v7"]["evidence_strata"]
        if not (strata["available"] and strata["student_weighting"] and strata["n_background_flip"]):
            raise SummaryError(f"{kind} missing I7 evidence diagnostics")
    return dict(epoch=epoch, reference_epoch=ref_epoch, transitions=counts,
                subset_fingerprint=d["subset"]["fingerprint"],
                net_fn_repaired=counts["fn_to_tp"] - counts["tp_to_fn"],
                net_fp_removed=counts["fp_to_tn"] - counts["tn_to_fp"],
                error_subtypes=d["error_subtypes"])


def read_gradients(folder, arm, epochs, steps):
    modules = [m for m in ("ictpd", "ecsr") if arm[m + "_mode"] != "off"]
    if not modules:
        return []
    with (folder / "grad_diag.jsonl").open(encoding="utf-8") as fh:
        probes = [json.loads(line) for line in fh]
    expected = [(e, s) for e in epochs for s in (0, steps // 2, steps - 1)]
    if [(p["epoch"], p["step"]) for p in probes] != expected:
        raise SummaryError("incomplete gradient probe schedule")
    keys = [m + suffix for m in modules for suffix in ("_ratio", "_cos")]
    if len(modules) == 2:
        keys.extend(("ictpd_ecsr_cos", "joint_fn_n", "joint_fp_n"))
    if not all(math.isfinite(p[k]) for p in probes for k in keys):
        raise SummaryError("non-finite gradient probe")
    return probes


def _paired_trajectory(rows, base):
    out = {}
    for start, end in INTERVALS:
        interval = rows[start:end]
        values = {k: statistics.mean(r[k] for r in interval)
                  for k in (*SIX_METRICS, "main_loss", "pred_fg_ratio", "gt_fg_ratio")}
        values["deltas_pp"] = {
            k: 100 * statistics.mean(rows[i][k] - base[i][k] for i in range(start, end))
            for k in (*SIX_METRICS, "pred_fg_ratio")}
        values["wins_f1_vs_B"] = sum(rows[i]["f1"] > base[i]["f1"] for i in range(start, end))
        out[f"{start}-{end-1}"] = values
    return out


def analyze_run(plan, arm, output_root, histories):
    folder = Path(output_root) / "v1_tier" / arm["run"] / arm["dataset"]
    result = {key: arm[key] for key in ("run", "id", "arm", "label", "dataset")}
    result.update(output_dir=str(folder), status="missing", errors=[])
    name, label = arm["arm"], arm["label"]
    try:
        if not (folder / "summary.json").is_file():
            raise SummaryError(f"missing {folder / 'summary.json'}")
        result["status"] = "incomplete"
        summary, rows, best = read_summary(plan, arm, folder)
        histories[arm["id"]] = rows
        result["summary"] = {k: summary[k] for k in ("seed", "epochs", "epochs_planned", "protocol",
                              "eval_split", "best_epoch", "best_f1", "impl_version", "innovation",
                              "prefix_run", "prefix_best", "pairing_ok", "test_pending")}
        result["best"] = {k: best[k] for k in FIELDS}
        result["last"] = {k: rows[-1][k] for k in FIELDS}
        cost = {k: summary[k] for k in ("prefix_seconds", "branch_seconds", "steps_per_epoch",
                                       "throughput_pairs_s", "peak_alloc_mb", "peak_reserved_mb",
                                       "params_m", "train_params_m", "flops_g")}
        cost["seconds_actual"] = cost["prefix_seconds" if name == "PREFIX" else "branch_seconds"]
        result["cost"] = cost
        if name != "PREFIX":
            if rows[:5] != histories[f"PREFIX_{label}"]:
                raise SummaryError("shared epoch 0–4 rows differ from PREFIX")
            if name in ("I", "ALL"):
                paired = "B" if name == "I" else "E"
                if rows[5:10] != histories[f"{paired}_{label}"][5:10]:
                    raise SummaryError(f"epoch 5–9 diverged from {paired} in teacher warmup")
            base = histories[f"B_{label}"]
            result["gradients"] = read_gradients(
                folder, arm, plan["diagnostics"]["grad_epochs"], summary["steps_per_epoch"])
            result["intervals"] = _paired_trajectory(rows, base)
            result["tail20"] = dict(epochs=list(range(180, 200)), mean_f1=result["intervals"]["180-199"]["f1"])
            fives = [statistics.mean(r["f1"] for r in rows[i:i+5]) for i in range(len(rows) - 4)]
            result["best5"] = dict(start_epoch=fives.index(max(fives)), mean_f1=max(fives))
            ref_best = max(base, key=lambda r: r["f1"])["epoch"]
            result["diagnostics"] = {}
            for kind in DIAG_KINDS:
                epoch = best["epoch"] if kind == "best" else 199 if kind == "last" else int(kind[6:])
                result["diagnostics"][kind] = read_diagnostic(
                    folder, arm, kind, epoch, ref_best if kind == "best" else epoch)
        result["status"] = "complete"
    except (KeyError, ValueError, TypeError, OSError, SummaryError) as exc:
        result["errors"].append(str(exc))
    return result


def _dataset_gates(plan, arms, by_id, label):
    # Preserve Run6's per-metric and performance rules, require both module increments in Run7.
    result = v6._dataset_gates(plan, arms, by_id, label)
    contribution = result["gates"]["module_contribution"]
    if contribution.get("evaluable"):
        for key in ("ictpd", "ecsr"):
            c = contribution[key]
            c["require_single_gain_positive"] = True
            c["pass"] = c["single_positive"] and c["combined_increment_pp"] > 0
            result["verdicts"]["module_contribution"][f"{key}_pass"] = c["pass"]
    return result


def build_report(plan, plan_path, output_root, stage="main", dry_run=False):
    arms = stage_arms(plan, stage, require_approved=False)
    histories = {}
    prefixes = {p["id"]: analyze_run(plan, p, output_root, histories) for p in plan["prefixes"]}
    by_id = {a["id"]: analyze_run(plan, a, output_root, histories) for a in arms}
    datasets = {}
    for ds, label in LABELS.items():
        ds_arms = [a for a in arms if a["dataset"] == ds]
        runs = {a["arm"]: by_id[a["id"]] for a in ds_arms}
        prefix = prefixes[f"PREFIX_{label}"]
        if runs["B"]["status"] == "complete":
            subset = runs["B"]["diagnostics"]["best"]["subset_fingerprint"]
            for run in runs.values():
                for kind, diag in run.get("diagnostics", {}).items():
                    if diag["subset_fingerprint"] != subset:
                        run["errors"].append(f"{kind} images differ from B validation subset")
                        run["status"] = "incomplete"
        ready = prefix["status"] == "complete" and all(r["status"] == "complete" for r in runs.values())
        decision = _dataset_gates(plan, ds_arms, by_id, label)
        all_ok = ready and all(decision["verdicts"]["ALL"][k] for k in
                               ("performance_pass", "six_metrics_all_positive"))
        total = None
        if ready:
            total = prefix["cost"]["seconds_actual"] + sum(r["cost"]["seconds_actual"] for r in runs.values())
        datasets[ds] = dict(label=label, complete=ready, arms=runs, prefix_id=prefix["id"],
                            all_performance_and_six_pass=all_ok, actual_training_seconds=total, **decision)
    incomplete = [k for k, r in by_id.items() if r["status"] != "complete"]
    missing_prefixes = [k for k, r in prefixes.items() if r["status"] != "complete"]
    return dict(schema=SCHEMA, tool="tools/summarize_v7_val.py", created_utc=v6._utc_now(),
                dry_run=dry_run, stage=stage, stage_approved=plan["stages"][stage]["approved"],
                plan=dict(path=str(plan_path), schema=plan["schema"], run=plan["run"]),
                complete=not (incomplete or missing_prefixes), incomplete_prefixes=missing_prefixes,
                required_arms=list(by_id), incomplete_arms=incomplete,
                all_pass_both_datasets=all(r["all_performance_and_six_pass"] for r in datasets.values()),
                prefixes=prefixes, arms=by_id, datasets=datasets)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--stage", default="main", choices=["main"])
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--report", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--emit-stage", action="store_true")
    args = p.parse_args(argv)
    try:
        plan = load_plan(args.plan)
        report = build_report(plan, args.plan, args.output_root, args.stage, args.dry_run)
        if not args.dry_run:
            path = args.report or args.output_root / "v1_tier/Run7_main_report.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            print(f"[Run7] wrote {path}")
        if args.emit_stage or args.dry_run:
            print(json.dumps(dict(schema=SCHEMA, complete=report["complete"],
                                  stage_approved=report["stage_approved"],
                                  incomplete_prefixes=report["incomplete_prefixes"],
                                  incomplete_arms=report["incomplete_arms"],
                                  verdicts={ds: r["verdicts"] for ds, r in report["datasets"].items()},
                                  all_pass_both_datasets=report["all_pass_both_datasets"]), indent=2))
        return 0 if args.dry_run or report["complete"] else 2
    except (OSError, KeyError, ValueError, QueueError, SummaryError) as exc:
        print(f"[Run7] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
