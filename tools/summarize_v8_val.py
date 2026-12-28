#!/usr/bin/env python3
"""Run8 paired strict-val analysis. Only epoch logs and validation diagnostics are read."""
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

from models.innovations.common import InnovationStats
from models.innovations.ecsr_v7 import GROUP_NAMES
from models.innovations.ecsr_v8 import E8_MODULE_FIELDS, summarize_e8_stats
from models.innovations.ictpd_v8 import I8_MODULE_FIELDS, summarize_i8_stats
from models.metrics import metrics_from_counts
from tools import summarize_v6_val as v6
from tools.queue_run8 import (DIAG_KINDS, ERROR_FIELDS, LABELS, PLAN, PREVIOUS_KIND,
                              QueueError, load_plan, stage_arms)
from tools.summarize_v7_val import _dataset_gates, read_rows as read_run7_rows

SCHEMA = "run8-report-1"
SummaryError = v6.SummaryError
SIX_METRICS = v6.SIX_METRICS
FIELDS = ("epoch", "tp", "fp", "fn", "tn", *SIX_METRICS, *ERROR_FIELDS)
INTERVALS = ((5, 10), (10, 30), (30, 60), (60, 100), (100, 180), (180, 200))
I_DIRECTION_FIELDS = tuple(k for k in I8_MODULE_FIELDS if k.startswith(("i8_fn_", "i8_fp_", "joint_"))) + (
    "i8_fn_weighted_margin_grad_sum", "i8_fp_weighted_margin_grad_sum",
)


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
            errors = {k: int(raw[k]) for k in ERROR_FIELDS}
            if (min(errors.values()) < 0 or errors["fn_interior"] + errors["fn_edge"] != item["fn"]
                    or errors["fp_1px"] + errors["fp_2_4px"] + errors["fp_far"] != item["fp"]
                    or errors["fp_empty"] > errors["fp_far"]):
                raise SummaryError(f"error partition does not match validation counts at epoch {index}")
            item.update(errors)
            rows.append(item)
    if len(rows) != epochs:
        raise SummaryError(f"expected {epochs} logged epochs, got {len(rows)}")
    return rows


def read_summary(plan, arm, path):
    s = v6.load_json(path / "summary.json")
    proto = plan["protocol"]
    epochs = proto["prefix_epochs"] if arm["arm"] == "PREFIX" else proto["epochs"]
    required = dict(run=arm["run"], dataset=arm["dataset"], seed=plan["seed"], protocol="strict",
                    eval_split="val", router_mode="off", test_pending=True, impl_version=plan["impl_version"],
                    epochs=epochs, epochs_planned=proto["epochs"], pairing_ok=True,
                    prefix_run=f"{plan['run']}_PREFIX_{arm['label']}_seed42_strict")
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


CONFUSION = ("tp", "fp", "fn", "tn")
TRANSITIONS = ("fn_to_tp", "tp_to_fn", "fp_to_tn", "tn_to_fp")
REGIONS = ("selected_errors", "region_remainder", "outside_region")


def _check_reference(section, run, kind, epoch):
    ref = section["reference"]
    if (ref["run"], ref["kind"], ref["epoch"]) != (run, kind, epoch):
        raise SummaryError(f"reference must match {run} {kind} epoch {epoch}")


def _check_transitions(parts, target):
    """Recover independent reference counts from the regions and error groups."""
    trans = parts["global"]
    for key in (*TRANSITIONS, "base_tp", "base_tn", "base_fp", "base_fn"):
        if sum(parts[r][key] for r in REGIONS) != trans[key]:
            raise SummaryError(f"reference regions do not partition {key}")
    delta_tp = trans["fn_to_tp"] - trans["tp_to_fn"]
    delta_fp = trans["tn_to_fp"] - trans["fp_to_tn"]
    for key, delta in (("tp", delta_tp), ("fn", -delta_tp), ("fp", delta_fp), ("tn", -delta_fp)):
        if trans["base_" + key] + delta != target[key]:
            raise SummaryError(f"inconsistent {key} transition count")
    base = {k: trans["base_" + k] for k in CONFUSION}
    for side, repaired in (("fn", "fn_to_tp"), ("fp", "fp_to_tn")):
        groups = [parts[g] for g in GROUP_NAMES if g.startswith(side)]
        if (sum(group["base_" + side] for group in groups) != base[side]
                or sum(group[repaired] for group in groups) != trans[repaired]):
            raise SummaryError(f"inconsistent {side} error-group transitions")
    return {**base, **{g: parts[g]["base_" + g[:2]] for g in GROUP_NAMES}}


def _support_bins(section, source, temporal=False):
    """The three evidence signs partition each margin band before and after E."""
    bins = section["support_comparison"]["bins"]
    for group in ("fn_interior", "fp_far"):
        total = 0
        for band in ("lt1", "1_to_2", "ge2"):
            rows = [bins[f"{name}/{group}/{band}"] for name in ("support", "opposite", "zero", "i7")]
            n = rows[0]["eligible"]
            remaining = rows[0]["remaining_eligible"]
            if (any((r["eligible"], r["remaining_eligible"]) != (n, remaining) for r in rows)
                    or sum(r["positive"] for r in rows[:3]) != n
                    or sum(r["residual"] for r in rows[:3]) != remaining
                    or temporal and any(not 0 <= r["corrected"] <= r["residual"] for r in rows)):
                raise SummaryError(f"inconsistent evidence partition for {group}/{band}")
            total += n
        if total != source[group]:
            raise SummaryError(f"{group} evidence bands do not match reference errors")
    return bins


def read_diagnostic(path, arm, kind, epoch, ref_epoch, e_epoch=None):
    d = v6.load_json(path / f"diagnostics_val_{kind}.json")
    return _diagnostic_data(d, arm, kind, epoch, ref_epoch, e_epoch, version=8)


def _diagnostic_data(d, arm, kind, epoch, ref_epoch, e_epoch, version):
    if (d["schema"], d["run"], d["dataset"], d["split"]) != (
            f"run{version}-diagnostics-1", arm["run"], arm["dataset"], "val"):
        raise SummaryError(f"{kind} diagnostic identity mismatch")
    if (d.get("errors") or (d["subset"]["size"], d["subset"]["seed"]) != (256, 42)
            or not d["subset"].get("fingerprint")):
        raise SummaryError(f"{kind} incomplete validation subset")
    if (d["checkpoint"]["kind"], d["checkpoint"]["epoch"]) != (kind, epoch):
        raise SummaryError(f"{kind} candidate checkpoint mismatch")
    _check_reference(d["reference_comparison"], f"Run{version}_B_{arm['label']}_seed42_strict", kind, ref_epoch)
    trans = d["reference_comparison"]["normal_transitions"]["global"]
    backbone = {k: d["backbone"][k] for k in CONFUSION}
    groups = {g: d["error_groups"][g] for g in GROUP_NAMES}
    if (groups["fn_interior"] + groups["fn_edge"] != backbone["fn"]
            or groups["fp_near"] + groups["fp_far"] != backbone["fp"]):
        raise SummaryError(f"{kind} error groups differ from candidate counts")
    sources = {"B": _check_transitions(d["reference_comparison"]["normal_transitions"], backbone)}
    counts = {k: trans[k] for k in TRANSITIONS}
    extra = dict(backbone=backbone, error_groups=groups, reference_counts=sources)
    e = d["e_reference_comparison"]
    if e["available"] != (arm["arm"] == "ALL"):
        raise SummaryError(f"{kind} only ALL must compare against E")
    if e["available"]:
        _check_reference(e, f"Run{version}_E_{arm['label']}_seed42_strict", kind, e_epoch)
        parts = e["normal_transitions"]
        sources["E"] = _check_transitions(parts, backbone)
        extra["e_reference_epoch"] = e_epoch
        extra["e_transitions"] = {k: parts[k] for k in ("global", *REGIONS)}
    previous = d["cross_epoch"]
    if previous["available"] != (kind in PREVIOUS_KIND):
        raise SummaryError(f"{kind} incorrect previous checkpoint availability")
    if previous["available"]:
        pk = PREVIOUS_KIND[kind]
        _check_reference(previous, arm["run"], pk, int(pk[6:]))
        sources["previous"] = _check_transitions(previous["normal_transitions"], backbone)
        extra["previous_epoch"] = int(pk[6:])
    if arm["arm"] == "B" and any(counts.values()):
        raise SummaryError(f"B self-transitions must be zero for {kind}")
    photo = d["photometric_perturbation"]
    repair = d[f"ecsr_v{version}"]
    for role, section in (("candidate", repair), ("reference", d["reference_comparison"])):
        if not photo["available"] or not photo[role]["global"]:
            raise SummaryError(f"{kind} missing {role} photometric transitions")
        if not all(section["local_perturbation"][sign]["global"] for sign in ("plus", "minus")):
            raise SummaryError(f"{kind} missing {role} local transitions")
    if not d["error_subtypes"] or not repair["own_selection_coverage"]:
        raise SummaryError(f"{kind} missing error breakdown or coverage")
    if arm["ecsr_mode"] != "off" and epoch >= 5:
        fields = (f"e{version}_boundary_pairs_1px_n", f"e{version}_boundary_pairs_2_4px_n",
                  f"e{version}_fp_2_4px_sel_n", f"e{version}_fp_2_4px_paired_n",
                  f"e{version}_interior_1_4_supported_n", f"e{version}_interior_5_8_supported_n")
        if not repair["available"] or not all(k in repair["scalars"] for k in fields):
            raise SummaryError(f"{kind} missing E{version} repair statistics")
        extra["structure"] = {k: repair["scalars"][k] for k in fields}
    if arm["ictpd_mode"] != "off" and epoch >= 10:
        strata = d[f"ictpd_v{version}"]["evidence_strata"]
        if not (strata["available"] and strata["student_weighting"] and strata["n_background_flip"]):
            raise SummaryError(f"{kind} missing I{version} evidence diagnostics")
        extra["support_bins"] = _support_bins(strata, groups)
        if previous["available"]:
            extra["previous_support_bins"] = _support_bins(previous, sources["previous"], temporal=True)
    return dict(epoch=epoch, reference_epoch=ref_epoch, transitions=counts,
                subset_fingerprint=d["subset"]["fingerprint"],
                net_fn_repaired=counts["fn_to_tp"] - counts["tp_to_fn"],
                net_fp_removed=counts["fp_to_tn"] - counts["tn_to_fp"],
                error_subtypes=d["error_subtypes"], elapsed_seconds=float(d["elapsed_seconds"]), **extra)


def read_gradients(folder, arm, epochs, steps):
    modules = [m for m in ("ictpd", "ecsr") if arm[m + "_mode"] != "off"]
    if not modules:
        return []
    with (folder / "grad_diag.jsonl").open(encoding="utf-8") as fh:
        probes = [json.loads(line) for line in fh]
    expected = [(e, s) for e in epochs for s in (0, steps // 2, steps - 1)]
    if [(p["epoch"], p["step"]) for p in probes] != expected:
        raise SummaryError("incomplete gradient probe schedule")
    for p in probes:
        for m in modules:
            ratio, cosine = p[m + "_ratio"], p[m + "_cos"]
            if not math.isfinite(ratio) or (cosine is not None and not math.isfinite(cosine)):
                raise SummaryError("non-finite gradient probe")
            if cosine is None and ratio > 0 and p["main_grad_norm"] > 0:
                raise SummaryError(f"missing {m} cosine for nonzero probe")
        if len(modules) == 2:
            cosine = p["ictpd_ecsr_cos"]
            if cosine is None:
                if min(p["ictpd_ratio"], p["ecsr_ratio"]) > 0:
                    raise SummaryError("missing I/E cosine for nonzero probe")
            elif not math.isfinite(cosine):
                raise SummaryError("non-finite I/E gradient cosine")
    return probes


def _gradient_medians(probes):
    keys = sorted({key for p in probes for key in p if key.endswith(("_cos", "_ratio"))})
    return {k: statistics.median(values) if (values := [p[k] for p in probes if p[k] is not None]) else None
            for k in keys}


def _training_intervals(folder, arm, probes):
    """Pool raw totals first. Every epoch in one branch has the same number of batches."""
    use_i, use_e = arm["ictpd_mode"] != "off", arm["ecsr_mode"] != "off"
    if not (use_i or use_e):
        return {}
    first = 5 if use_e else 10
    with (folder / "innovation_stats.jsonl").open(encoding="utf-8") as f:
        active = [row for row in map(json.loads, f) if first <= row["epoch"] < 60]
    if [r["epoch"] for r in active] != list(range(first, 60)):
        raise SummaryError("incomplete active training statistics")

    def pool(rows, fields):
        stats = InnovationStats()
        for row in rows:
            stats.update({k: row[k] for k in fields})
        return stats

    out = {}
    for start, end in INTERVALS[:3]:
        if start < first:
            continue
        rows = active[start-first:end-first]
        samples = [p for p in probes if start <= p["epoch"] < end]
        section = dict(probe_count=len(samples), gradient_medians=_gradient_medians(samples))
        if use_i and start >= 10:
            section["ictpd"] = summarize_i8_stats(pool(rows, I_DIRECTION_FIELDS))
        if use_e:
            e = summarize_e8_stats(pool(rows, E8_MODULE_FIELDS))
            keep = e["e8_protect_grad_share"]
            e["e8_repair_grad_share"] = 1 - keep if keep is not None else None
            section["ecsr"] = e
        out[f"{start}-{end-1}"] = section
    return out


def _historical_reference(root, ds, label, runs):
    """Strict-val context for the baseline change, separate from all gates."""
    reference = {}
    for name in ("B", "E", "ALL"):
        path = Path(root) / "v1_tier" / f"Run7_{name}_{label}_seed42_strict" / ds / "train_log.csv"
        if not path.is_file():
            reference[name] = {"available": False}
            continue
        prior = read_run7_rows(path, 200)
        best = max(prior, key=lambda row: row["f1"])
        ref = dict(available=True, best_epoch=best["epoch"], best_f1=best["f1"],
                   all8_delta_pp=v6._six_deltas(runs["ALL"]["best"], best))
        if name == "B":
            early = max(prior[:60], key=lambda row: row["f1"])
            ref.update(b8_delta_pp=v6._six_deltas(runs["B"]["best"], best),
                       best_0_59_epoch=early["epoch"], best_0_59_f1=early["f1"],
                       b8_0_59_delta_pp=v6._six_deltas(runs["B"]["phase_best"]["0-59"], early),
                       b8_tail20_delta_pp=100 * (runs["B"]["tail20"]["mean_f1"]
                                                 - statistics.mean(r["f1"] for r in prior[-20:])))
        reference[name] = ref
    return reference


def _same_history(rows, ref):
    # Training time and memory can differ even when all predictions match.
    return len(rows) == len(ref) and all(
        a[k] == b[k] for a, b in zip(rows, ref) for k in (*FIELDS, "main_loss"))


def _paired_trajectory(rows, base, reference="B"):
    out = {}
    for start, end in INTERVALS:
        interval = rows[start:end]
        values = {k: statistics.mean(r[k] for r in interval)
                  for k in (*SIX_METRICS, "main_loss", "pred_fg_ratio", "gt_fg_ratio", "fp", "fn", *ERROR_FIELDS)}
        values["deltas_pp"] = {
            k: 100 * statistics.mean(rows[i][k] - base[i][k] for i in range(start, end))
            for k in (*SIX_METRICS, "pred_fg_ratio")}
        values["deltas_px"] = {k: statistics.mean(rows[i][k] - base[i][k] for i in range(start, end))
                               for k in ("fp", "fn", *ERROR_FIELDS)}
        values[f"wins_f1_vs_{reference}"] = sum(rows[i]["f1"] > base[i]["f1"] for i in range(start, end))
        out[f"{start}-{end-1}"] = values
    return out


def analyze_run(plan, arm, output_root, histories, *, training_stats=_training_intervals,
                diagnostic=read_diagnostic):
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
            if not _same_history(rows[:5], histories[f"PREFIX_{label}"]):
                raise SummaryError("shared epoch 0–4 rows differ from PREFIX")
            if name in ("I", "ALL"):
                paired = "B" if name == "I" else "E"
                if not _same_history(rows[5:10], histories[f"{paired}_{label}"][5:10]):
                    raise SummaryError(f"epoch 5–9 diverged from {paired} in teacher warmup")
            base = histories[f"B_{label}"]
            result["gradients"] = read_gradients(
                folder, arm, plan["diagnostics"]["grad_epochs"], summary["steps_per_epoch"])
            result["gradient_medians"] = _gradient_medians(result["gradients"])
            result["gradient_medians_by_epoch"] = {
                str(e): _gradient_medians([p for p in result["gradients"] if p["epoch"] == e])
                for e in sorted({p["epoch"] for p in result["gradients"]})
            }
            result["training_intervals"] = training_stats(folder, arm, result["gradients"])
            result["intervals"] = _paired_trajectory(rows, base)
            result["phase_best"] = {
                span: max(part, key=lambda r: r["f1"]) for span, part in
                (("0-59", rows[:60]), ("60-199", rows[60:]))}
            cost["phases"] = {span.replace("_", "-"): summary["phase_costs"][span]
                              for span in ("5_9", "10_59", "60_199")}
            e_best = None
            if name == "ALL":
                e_rows = histories[f"E_{label}"]
                result["intervals_vs_E"] = _paired_trajectory(rows, e_rows, "E")
                e_best = max(e_rows, key=lambda r: r["f1"])["epoch"]
                b = max(base, key=lambda r: r["f1"])
                x, z = best["tp"] - b["tp"], best["fp"] - b["fp"]
                allowed = (b["fp"] * x - 1) // b["tp"] if b["tp"] else None
                result["precision_budget"] = dict(delta_tp=x, delta_fp=z, maximum_delta_fp=allowed,
                    extra_fp_to_remove=max(0, z - allowed) if allowed is not None else None)
            result["tail20"] = dict(epochs=list(range(180, 200)), mean_f1=result["intervals"]["180-199"]["f1"])
            fives = [statistics.mean(r["f1"] for r in rows[i:i+5]) for i in range(len(rows) - 4)]
            result["best5"] = dict(start_epoch=fives.index(max(fives)), mean_f1=max(fives))
            ref_best = max(base, key=lambda r: r["f1"])["epoch"]
            result["diagnostics"] = {}
            for kind in DIAG_KINDS:
                epoch = best["epoch"] if kind == "best" else 199 if kind == "last" else int(kind[6:])
                result["diagnostics"][kind] = diagnostic(
                    folder, arm, kind, epoch, ref_best if kind == "best" else epoch,
                    e_best if kind == "best" else epoch)
            cost["diagnostic_seconds"] = sum(d["elapsed_seconds"] for d in result["diagnostics"].values())
        result["status"] = "complete"
    except (KeyError, ValueError, TypeError, OSError, SummaryError) as exc:
        result["errors"].append(str(exc))
    return result


def build_report(plan, plan_path, output_root, stage="main", dry_run=False, *, analyzer=analyze_run,
                 history=None):
    version = plan["protocol"]["impl_version"]
    arms = stage_arms(plan, stage, require_approved=False)
    histories = {}
    prefixes = {p["id"]: analyzer(plan, p, output_root, histories) for p in plan["prefixes"]}
    by_id = {a["id"]: analyzer(plan, a, output_root, histories) for a in arms}
    datasets = {}
    for ds, label in LABELS.items():
        ds_arms = [a for a in arms if a["dataset"] == ds]
        runs = {a["arm"]: by_id[a["id"]] for a in ds_arms}
        prefix = prefixes[f"PREFIX_{label}"]
        # Each reference must agree with that model's own measurement on these images.
        b_best = runs["B"].get("diagnostics", {}).get("best")
        for run in runs.values():
            for kind, diag in run.get("diagnostics", {}).items():
                for role, counts in diag.pop("reference_counts").items():
                    source, key = (run, PREVIOUS_KIND[kind]) if role == "previous" else (runs[role], kind)
                    ref = source.get("diagnostics", {}).get(key)
                    if ref and counts != {**ref["backbone"], **ref["error_groups"]}:
                        run["errors"].append(f"{kind} {role} counts differ from {source['run']} {key}")
                        run["status"] = "incomplete"
                if b_best and diag["subset_fingerprint"] != b_best["subset_fingerprint"]:
                    run["errors"].append(f"{kind} images differ from B validation subset")
                    run["status"] = "incomplete"
        ready = prefix["status"] == "complete" and all(r["status"] == "complete" for r in runs.values())
        decision = _dataset_gates(plan, ds_arms, by_id, label)
        all_ok = ready and all(decision["verdicts"]["ALL"][k] for k in
                               ("performance_pass", "six_metrics_all_positive"))
        total = None
        if ready:
            total = prefix["cost"]["seconds_actual"] + sum(r["cost"]["seconds_actual"] for r in runs.values())
        both_modules = ready and all(decision["verdicts"]["module_contribution"].values())
        diag_time = sum(r["cost"]["diagnostic_seconds"] for r in runs.values()) if ready else None
        datasets[ds] = dict(label=label, complete=ready, arms=runs, prefix_id=prefix["id"],
                            all_performance_and_six_pass=all_ok, both_modules_pass=both_modules,
                            actual_training_seconds=total, diagnostic_seconds=diag_time, **decision)
        if history is None:
            datasets[ds]["run7_reference"] = _historical_reference(output_root, ds, label, runs) if ready else {}
        elif ready:
            datasets[ds].update(history(output_root, ds, label, runs, histories))
    incomplete = [k for k, r in by_id.items() if r["status"] != "complete"]
    missing_prefixes = [k for k, r in prefixes.items() if r["status"] != "complete"]
    return dict(schema=f"run{version}-report-1", tool=f"tools/summarize_v{version}_val.py", created_utc=v6._utc_now(),
                dry_run=dry_run, stage=stage, stage_approved=plan["stages"][stage]["approved"],
                plan=dict(path=str(plan_path), schema=plan["schema"], run=plan["run"]),
                complete=not (incomplete or missing_prefixes), incomplete_prefixes=missing_prefixes,
                required_arms=list(by_id), incomplete_arms=incomplete,
                all_pass_both_datasets=all(r["all_performance_and_six_pass"] for r in datasets.values()),
                recommend_seed_confirmation=all(r["all_performance_and_six_pass"] and r["both_modules_pass"]
                                                for r in datasets.values()),
                prefixes=prefixes, arms=by_id, datasets=datasets)


def main(argv=None):
    return summary_main(argv, "Run8", __doc__, PLAN, load_plan, build_report)


def summary_main(argv, run, description, plan_path, plan_loader, report_fn):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--plan", type=Path, default=plan_path)
    p.add_argument("--stage", default="main", choices=["main"])
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--report", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--emit-stage", action="store_true")
    args = p.parse_args(argv)
    try:
        plan = plan_loader(args.plan)
        report = report_fn(plan, args.plan, args.output_root, args.stage, args.dry_run)
        if not args.dry_run:
            path = args.report or args.output_root / f"v1_tier/{run}_main_report.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            print(f"[{run}] wrote {path}")
        if args.emit_stage or args.dry_run:
            print(json.dumps(dict(schema=report["schema"], complete=report["complete"],
                                  stage_approved=report["stage_approved"],
                                  incomplete_prefixes=report["incomplete_prefixes"],
                                  incomplete_arms=report["incomplete_arms"],
                                  verdicts={ds: r["verdicts"] for ds, r in report["datasets"].items()},
                                  all_pass_both_datasets=report["all_pass_both_datasets"],
                                  recommend_seed_confirmation=report["recommend_seed_confirmation"]), indent=2))
        return 0 if args.dry_run or report["complete"] else 2
    except (OSError, KeyError, ValueError, QueueError, SummaryError) as exc:
        print(f"[{run}] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
