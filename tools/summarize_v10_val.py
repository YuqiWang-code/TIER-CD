"""Run10 strict validation, counterfactual and detail diagnostics, and paired stability control."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import run10
from models.innovations.common import pulse_schedule
from tools import summarize_v6_val as v6, summarize_v8_val as v8, summarize_v9_val as v9
from tools.queue_run10 import DIAG_KINDS, PLAN, PREVIOUS_KIND, QueueError, load_plan, stage_labels
from tools.summarize_v7_val import _dataset_gates

SCHEMA = "run10-report-2"
SummaryError = v6.SummaryError
PERIODS = ((5, 10), (10, 30), (30, 60), (60, 120), (120, 200), (180, 200))
CM = ("tp", "fp", "fn", "tn")
SUPPORT_FIELDS = (
    "i10_pos_n", "i10_neg_n", "i10_gap_hit_n", "i10_q_n", "i10_q_pixels_n", "i10_q_gap_hit_n",
    "i10_active_q_n", "i10_pool_n", "i10_pool_pos_n", "i10_pool_no_p_pos_n", "i10_sample_n",
    "i10_sample_pos_n", "i10_sample_no_p_pos_n", "i10_shadow_n", "e10_edges_n", "e10_cross_edges_n",
    "e10_protect_pos_n", "e10_protect_neg_n", "e10_protect_active_n",
)
START = ("both_wrong", "both_correct", "candidate_only_correct", "reference_only_correct")


def _require(ok, reason):
    if not ok:
        raise SummaryError(reason)


def _counts(metrics):
    return [metrics[k] for k in CM]


def _flips(before, after, changes):
    a, b, c, d = (changes[k] for k in run10.FLIPS)
    tp, fp, fn, tn = _counts(before)
    _require(min(a, b, c, d) >= 0 and a <= fn and b <= tp and c <= fp and d <= tn
             and [tp+a-b, fp-c+d, fn-a+b, tn+c-d] == _counts(after), "inconsistent flip counts")


def _check_transitions(table, before, after, *, partition=False):
    row = table["global"]
    _require([row["base_" + k] for k in CM] == _counts(before), "reference counts differ")
    _flips(before, after, row)
    if partition:
        for k in (*run10.FLIPS, *("base_" + k for k in CM)):
            _require(sum(table[g][k] for g in START) == row[k], f"start partition differs for {k}")


def _read_training(arm, folder, rows):
    stats = [json.loads(line) for line in (folder / "innovation_stats.jsonl").read_text().splitlines()]
    _require(len(stats) == len(rows), "training statistics missing epochs")
    sysu = arm["label"] == "SYSU" and arm["arm"] != "RAW"
    with (folder / "train_log.csv").open(newline="") as f:
        for e, (item, raw, stat) in enumerate(zip(rows, csv.DictReader(f), stats, strict=True)):
            w = pulse_schedule(e, 5, 5, 60, 120)
            conf = .01 * min(1., max(0., (e - 19)/10)) if sysu else 0.
            _require(e == stat["epoch"] and math.isclose(stat["confidence_weight"], conf, abs_tol=1e-10),
                     f"wrong confidence schedule at epoch {e}")
            total = stat["main_loss"] + conf * stat["confidence_loss"]
            for name, code in (("ictpd", "i"), ("ecsr", "e")):
                weight = w * arm[name + "_weight"]
                loss = stat[name + "_loss"]
                _require(math.isclose(stat[code + "_weight_eff"], weight, abs_tol=1e-10)
                         and (loss is not None) == bool(weight), f"wrong {name} activity at epoch {e}")
                total += weight * (loss or 0.)
            _require(abs(total - stat["total_loss"]) < 1e-4 and math.isfinite(total),
                     f"inconsistent objective at epoch {e}")
            for k in run10.VAL_FIELDS:
                item[k] = float(raw[k]) if k in ("region_f1", "balanced_brier", "detail_mean_abs_max") else int(raw[k])
                _require(math.isfinite(item[k]), f"invalid {k} at epoch {e}")
            region = {k: item["region_" + k] for k in CM}
            _flips(region, item, item)
            _require(math.isclose(item["region_f1"], v8.metrics_from_counts(*_counts(region))["f1"]),
                     f"region F1 differs from its confusion matrix at epoch {e}")
            groups = stat["detail_groups"]
            for key in run10.FLIPS:
                _require(len(groups["phase"]) == 16 and sum(p[key] for p in groups["phase"]) == item[key],
                         f"detail phases differ at epoch {e}")
    intervals = {}
    for lo, hi in PERIODS:
        if hi > len(rows):
            continue
        part = stats[lo:hi]
        section = {k: statistics.mean(s[k] for s in part)
                   for k in ("clip_fraction", "clipped_grad_norm", "confidence_weight", "confidence_loss")}
        for k in SUPPORT_FIELDS:
            section[k] = sum(s[k] for s in part)
        for k in ("i10_loss_q", "i10_spectral_delta", "e10_loss_protect"):
            values = [s[k] for s in part if s[k] is not None]
            section[k] = statistics.mean(values) if values else None
        section.update({k: statistics.mean(r[k] for r in rows[lo:hi])
                        for k in ("region_f1", "balanced_brier", "extreme_fn", "extreme_fp", *run10.FLIPS)})
        intervals[f"{lo}-{hi-1}"] = section
    return intervals


def read_gradients(folder, arm, epochs, steps):
    if arm["arm"] not in ("I", "E", "ALL"):
        return []
    probes = [json.loads(x) for x in (folder / "grad_diag.jsonl").read_text().splitlines()]
    _require([(p["epoch"], p["step"]) for p in probes] ==
             [(e, s) for e in epochs for s in (0, steps // 2, steps-1)], "missing or repeated gradient probe")
    for p in probes:
        _require(p["ictpd_ecsr_cos"] is None and 0 <= p["after_clip"] <= 1
                 and math.isfinite(p["before_clip"]), "invalid branch isolation or clipping")
        for k in ("ictpd", "ecsr"):
            if arm[k + "_weight"]:
                norm, main = p[k + "_grad_norm"], p[k + "_main_grad_norm"]
                _require(0 <= norm < math.inf and 0 <= main < math.inf and
                         (math.isclose(p[k + "_ratio"], norm/main) if main else p[k + "_ratio"] is None),
                         f"invalid {k} gradient")
    return probes


def read_summary(plan, arm, folder):
    s = v6.load_json(folder / "summary.json")
    name = arm["arm"]
    raw = name == "RAW"
    epochs = 5 if name == "PREFIX" else 200
    parent = "B" if raw else "PREFIX"
    ema = plan["protocol"]["sysu_ema"] if arm["label"] == "SYSU" else None
    expected = dict(sysu_ema=ema, architecture="C10", run10_raw=raw, run=arm["run"], dataset=arm["dataset"],
                    seed=42, protocol="strict", eval_split="val", test_pending=True,
                    epochs=epochs, epochs_planned=200, impl_version=plan["impl_version"],
                    prefix_run=f"Run10_{parent}_{arm['label']}_seed42_strict", pairing_ok=True,
                    params_m=run10.PARAMS / 1e6, train_params_m=run10.PARAMS / 1e6)
    for key, value in expected.items():
        _require(s[key] == value, f"summary.{key} must equal {value}")
    _require(s["finished"] and 0 < s["flops_g"] <= run10.MAX_GFLOPS, "unfinished or over FLOPs budget")
    protocol = dict(policy="pulse", start=5, ramp=5, decay_start=60, end=120, evidence_start=5)
    protocol.update({k: arm[k] for k in ("ictpd_mode", "ecsr_mode", "ictpd_weight", "ecsr_weight",
                                         "ictpd_student_start", "ecsr_student_start")})
    _require(all(s["innovation"][k] == v for k, v in protocol.items()), "innovation configuration mismatch")
    rows = v8.read_rows(folder / "train_log.csv", epochs)
    best = max(rows, key=lambda x: x["f1"])
    _require((s["best_epoch"], s["best_f1"], s["prefix_best"]) ==
             (best["epoch"], best["f1"], best["epoch"] < (20 if raw else 5)),
             "best differs from first unrounded strict-val maximum")
    weights = "ema" if ema and best["epoch"] >= ema["start"] else "online"
    _require(s["validation_weights"] == weights, "best checkpoint uses the wrong validation weights")
    return s, rows, best


def _check_record(record, arm, kind, epoch):
    expected = "ema" if arm["label"] == "SYSU" and epoch >= 5 else "online"
    _require(record["validation_weights"] == expected, f"{kind} expected {expected} validation weights")
    _require((record["run"], record["arm"], record["kind"], record["epoch"]) ==
             (arm["run"], arm["arm"], kind, epoch), f"expected {arm['run']} {kind} at epoch {epoch}")


def read_diagnostics(folder, arm, best, runs, subset):
    name = arm["arm"]
    refs = ("B", "I", "E") if name == "ALL" else ("B",)
    files = {kind: v6.load_json(folder / f"diagnostics_val_{kind}.json") for kind in DIAG_KINDS}
    result = {}
    for kind, d in files.items():
        epoch = best["epoch"] if kind == "best" else 199 if kind == "last" else int(kind[6:])
        _check_record(d["checkpoint"], arm, kind, epoch)
        _require(d["schema"] == "run10-diagnostics-2" and not d["errors"] and d["split"] == "val"
                 and d["dataset"] == arm["dataset"] and d["config"]["architecture"] == "C10"
                 and d["config"]["impl_version"] == "run10-evidence-2", f"{kind} protocol mismatch")
        sample = d["subset"]
        _require(sample["seed"] == 42 and sample["size"] == 256 and len(set(sample["indices"])) == 256
                 and len(sample["names"]) == 256 and not sample["is_full_val"], f"{kind} invalid subset")
        if not subset:
            subset.update(indices=sample["indices"], names=sample["names"])
        _require(all(sample[k] == v for k, v in subset.items()), f"{kind} images differ from B")
        current = d["backbone"]
        _require(set(d["views"]) == {"normal", "photometric", "shift_1px", "same_source"}
                 and _counts(d["views"]["normal"]["metrics"]) == _counts(current), "missing or unequal views")
        _check_transitions(d["detail_transitions"], d["region"], current)
        cross = d["cross_epoch"]
        prior = PREVIOUS_KIND.get(kind)
        _require(bool(cross["available"]) == bool(prior), f"wrong cross-epoch availability {kind}")
        if prior:
            _check_record(cross["reference"], arm, prior, int(prior[6:]))
            _check_transitions(cross["normal_transitions"], files[prior]["backbone"], current)
        _require(set(cross["paired"]) == (set(refs) if prior and name != "B" else set()),
                 f"{kind} missing cross-epoch reference")
        comparisons = {}
        for ref in refs:
            control = runs[ref] if ref != name else None
            ref_epoch = control["best"]["epoch"] if control and kind == "best" else epoch
            ref_cm = control["diagnostics"][kind]["backbone"] if control else current
            key = ("reference" if ref == "B" else ref.lower() + "_reference") + "_comparison"
            comp = d[key]
            _check_record(comp["reference"], control or arm, kind, ref_epoch)
            _check_transitions(comp["normal_transitions"], ref_cm, current)
            comparisons[ref] = dict(global_flips=comp["normal_transitions"]["global"], objects=comp["objects"])
            if prior and control:
                pair = cross["paired"][ref]
                _check_record(pair["start_reference"], control, prior, int(prior[6:]))
                _check_record(pair["end_reference"], control, kind, epoch)
                _check_transitions(pair["transitions"], ref_cm, current, partition=True)
                _check_transitions(pair["candidate_transitions"], files[prior]["backbone"], current, partition=True)
                _check_transitions(pair["reference_transitions"],
                                   control["diagnostics"][prior]["backbone"], ref_cm, partition=True)
        result[kind] = {k: d[k] for k in ("elapsed_seconds", "backbone", "region", "confidence",
                         "error_groups", "error_subtypes", "views", "ictpd_v10", "ecsr_v10", "detail_objects")}
        result[kind].update(epoch=epoch, comparisons=comparisons, paired=cross["paired"],
                            detail_flips=d["detail_transitions"]["global"])
    return result


def analyze_run(plan, arm, root, histories, runs, subset):
    name = arm["arm"]
    path = Path(root) / "v1_tier" / arm["run"] / arm["dataset"]
    report = {k: arm[k] for k in ("id", "arm", "label", "run", "dataset")}
    report.update(status="missing", errors=[], output_dir=str(path))
    try:
        _require((path / "summary.json").is_file(), "missing summary.json")
        report["status"] = "incomplete"
        s, rows, best = read_summary(plan, arm, path)
        report["training_intervals"] = _read_training(arm, path, rows)
        report.update(summary=s, best=best, last=rows[-1])
        report["cost"] = dict(seconds_actual=s["prefix_seconds" if name == "PREFIX" else "branch_seconds"],
                              peaks_mib=s["peak_alloc_mb"], phases=s["phase_costs"])
        if name != "PREFIX":
            length, source = (20, "B") if name == "RAW" else (5, "PREFIX")
            _require(v8._same_history(rows[:length], histories[source][:length]), "prefix history mismatch")
            report["tail20"] = dict(mean_f1=statistics.mean(r["f1"] for r in rows[-20:]))
            report["gradients"] = read_gradients(path, arm, run10.PROBE_EPOCHS, s["steps_per_epoch"])
            report["gradient_medians"] = {
                key: statistics.median(values) for key in ("ictpd_ratio", "ecsr_ratio", "ictpd_cos", "ecsr_cos")
                if (values := [p[key] for p in report["gradients"] if p.get(key) is not None])}
            report["trajectory"] = {}
            for key in (("B", "I", "E") if name == "ALL" else ("B",)):
                ref = rows if key == name else histories[key]
                report["trajectory"][key] = {f"{a}-{b-1}": v9._interval(rows, ref, a, b)
                                              for a, b in PERIODS}
            if name != "RAW":
                report["diagnostics"] = read_diagnostics(path, arm, best, runs, subset)
                report["cost"]["diagnostic_seconds"] = sum(d["elapsed_seconds"]
                                                            for d in report["diagnostics"].values())
        histories[name] = rows
        report["status"] = "complete"
    except (ValueError, OSError, SummaryError, KeyError, IndexError, TypeError) as exc:
        report["errors"].append(str(exc))
    return report


def historical(root, label, runs):
    """Matched protocol comparisons only. Prior reports are optional on a fresh server."""
    result, singles, prior_f1 = {}, [], []
    ds = runs["ALL"]["dataset"]
    for version in (7, 8, 9):
        paths = [Path(root) / "v1_tier", PLAN.parent]
        report_file = next((p for base in paths if (p := base / f"Run{version}_main_report.json").is_file()), None)
        if report_file is None:
            continue
        previous_ds = v6.load_json(report_file)["datasets"].get(ds)
        if not previous_ds:
            continue
        previous = previous_ds["arms"]
        for name in ("B", "I", "E", "ALL"):
            prior_f1.append((previous[name]["best"]["f1"], f"Run{version}_{name}"))
        for name in ("I", "E"):
            singles.append((previous[name]["best"]["f1"], f"Run{version}_{name}"))
        for name in ("ALL", "B"):
            prior = previous[name]["best"]
            result[f"vs_Run{version}_{name}"] = dict(reference_f1=prior["f1"],
                                                    delta_pp=v6._six_deltas(runs[name]["best"], prior))
    if singles:
        peak, winner = max(prior_f1)
        current = runs["ALL"]["best"]["f1"]
        result["best_prior"] = dict(source=winner, f1=peak, all_delta_pp=100*(current - peak),
                                    all_above_history=current > peak)
        f1, source = max(singles)
        result["best_prior_single"] = dict(source=source, f1=f1,
                                          all_delta_pp=100*(runs["ALL"]["best"]["f1"] - f1))
    return result


def _raw_report(plan, root, base):
    arm = plan["raw"]
    b = next(a for a in plan["arms"] if a["id"] == "B_SYSU")
    if base["dry_run"] and not (Path(root) / "v1_tier" / arm["run"]).exists():
        return dict(base, complete=False, support=None, errors=["missing RAW_SYSU"])
    try:
        def folder(a):
            return Path(root) / "v1_tier" / a["run"] / a["dataset"]

        _, baseline, peak = read_summary(plan, b, folder(b))
        _read_training(b, folder(b), baseline)
        _, raw, raw_peak = read_summary(plan, arm, folder(arm))
        _read_training(arm, folder(arm), raw)
        _require(v8._same_history(baseline[:20], raw[:20])
                 and v9._same_sampling(folder(b) / "config.json", folder(arm) / "config.json"),
                 "SYSU raw control does not share sampling or epoch 0-19")
        tail = v9._interval(baseline, raw, 180, 200)
        pp, px = tail["mean_delta_pp"], tail["mean_delta_px"]
        for k in ("extreme_fn", "extreme_fp", "balanced_brier"):
            tail[k + "_delta"] = statistics.mean(a[k] - b[k] for a, b in zip(baseline[-20:], raw[-20:]))
        supported = (peak["f1"] >= raw_peak["f1"] and pp["f1"] > 0 and pp["recall"] > 0
                     and all(pp[k] >= 0 for k in ("precision", "oa", "iou", "kappa"))
                     and px["fn_interior"] < 0 and px["fp"] <= 0 and px["fp_far"] <= 0)
        return dict(base, complete=True, support=supported, tail20=tail, best_delta_pp=v6._six_deltas(peak, raw_peak))
    except (OSError, SummaryError, ValueError, TypeError, KeyError) as exc:
        return dict(base, complete=False, support=None, errors=[str(exc)])


def build_report(plan, plan_path, output_root, stage="main", dry_run=False):
    report = dict(schema=SCHEMA, stage=stage, stage_approved=plan["stages"][stage]["approved"],
                  tool="tools/summarize_v10_val.py", created_utc=v6._utc_now(), dry_run=dry_run,
                  plan=dict(path=str(plan_path), schema=plan["schema"], run=plan["run"]))
    if stage == "raw":
        return _raw_report(plan, output_root, report)
    datasets, by_id, prefixes = {}, {}, {}
    for ds, label in stage_labels(plan, stage).items():
        history, runs, subset = {}, {}, {}
        prefix = next(a for a in plan["prefixes"] if a["dataset"] == ds)
        prefix_run = prefixes[prefix["id"]] = analyze_run(plan, prefix, output_root, history, runs, subset)
        arms = [a for a in plan["arms"] if a["dataset"] == ds]
        for arm in arms:
            run = analyze_run(plan, arm, output_root, history, runs, subset)
            by_id[arm["id"]] = runs[arm["arm"]] = run
        ready = prefix_run["status"] == "complete" and all(r["status"] == "complete" for r in runs.values())
        decision = _dataset_gates(plan, arms, by_id, label)
        verdict = decision["verdicts"]
        passed = ready and verdict["ALL"]["performance_pass"] and verdict["ALL"]["six_metrics_all_positive"]
        both = ready and all(verdict["module_contribution"].values())
        result = datasets[ds] = dict(label=label, arms=runs, complete=ready, prefix_id=prefix["id"],
                                    all_performance_and_six_pass=passed, both_modules_pass=both,
                                    subset=subset, **decision)
        if ready:
            result["history"] = historical(output_root, label, runs)
            goal = plan["targets"][ds]
            result["target"] = dict(metric=plan["target_metric"], threshold_percent=goal, test_pass=None,
                                    all_val_minus_target_pp=100 * runs["ALL"]["best"]["f1"] - goal)
            result["best_error_delta_px"] = {
                name: {key: runs[name]["best"][key] - runs["B"]["best"][key] for key in ("fn", "fp")}
                for name in ("I", "E", "ALL")}
            if label == "SYSU":
                result["confidence_control"] = dict(support=None, separate_report="Run10_raw_report.json")
            result["actual_training_seconds"] = prefix_run["cost"]["seconds_actual"] + sum(
                r["cost"]["seconds_actual"] for r in runs.values())
            result["diagnostic_seconds"] = sum(r["cost"]["diagnostic_seconds"] for r in runs.values())
    incomplete = [k for k, r in by_id.items() if r["status"] != "complete"]
    missing_prefixes = [k for k, r in prefixes.items() if r["status"] != "complete"]
    ok = all(r["all_performance_and_six_pass"] for r in datasets.values())
    return dict(report, complete=not (incomplete or missing_prefixes), prefixes=prefixes, arms=by_id,
                required_arms=list(by_id), datasets=datasets, incomplete_prefixes=missing_prefixes,
                incomplete_arms=incomplete, all_pass_both_datasets=ok,
                recommend_seed_confirmation=ok and all(r["both_modules_pass"] for r in datasets.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--stage", choices=("main", "extension", "raw"), default="main")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--emit-stage", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_report(load_plan(args.plan), args.plan, args.output_root, args.stage, args.dry_run)
        if not args.dry_run:
            path = args.report or args.output_root / f"v1_tier/Run10_{args.stage}_report.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            print(f"[Run10] wrote {path}")
        if args.emit_stage or args.dry_run:
            compact = {k: v for k, v in report.items() if k not in ("arms", "datasets", "prefixes")}
            compact["targets"] = {ds: r.get("target") for ds, r in report.get("datasets", {}).items()}
            compact["verdicts"] = {ds: r["verdicts"] for ds, r in report.get("datasets", {}).items()}
            print(json.dumps(compact, indent=2))
        return 0 if args.dry_run or report["complete"] else 2
    except (OSError, ValueError, QueueError, SummaryError, KeyError) as exc:
        print(f"[Run10] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
