#!/usr/bin/env python3
"""Run9 strict-val gates, transfer diagnostics and paired historical comparisons."""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.innovations.common import InnovationStats
from models.innovations.ecsr_v9 import E9_MODULE_FIELDS, summarize_e9_stats
from models.innovations.ictpd_v9 import I9_MODULE_FIELDS, summarize_i9_stats
from tools import summarize_v6_val as v6
from tools import summarize_v8_val as v8
from tools.queue_run9 import PLAN, PREVIOUS_KIND, load_plan

SCHEMA = "run9-report-1"
SummaryError = v8.SummaryError
I_DIRECTION_FIELDS = tuple(k for k in I9_MODULE_FIELDS if k.startswith(("i9_fn_", "i9_fp_", "joint_"))) + (
    "i9_fn_weighted_margin_grad_sum", "i9_fp_weighted_margin_grad_sum",
)
START_GROUPS = ("both_wrong", "both_correct", "candidate_only_correct", "reference_only_correct")
REPAIR_GROUPS = ("selected_errors", "added_errors", "region_remainder", "outside_region")
COUNT_FIELDS = (*v8.TRANSITIONS, "base_tp", "base_fp", "base_fn", "base_tn")


def _partition(parts, keys, expected):
    """Every fixed start partition must recover the same endpoint transitions."""
    total = parts["global"]
    for key in COUNT_FIELDS:
        if total[key] != expected[key] or sum(parts[group][key] for group in keys) != total[key]:
            raise SummaryError(f"paired start regions do not recover endpoint {key}")


def _paired_diagnostic(d, arm, kind, result):
    row = d["cross_epoch"]["paired"]
    control = "E" if arm["arm"] == "ALL" else "B"
    prior = PREVIOUS_KIND[kind]
    for ref, checkpoint in (("start_reference", prior), ("end_reference", kind)):
        target = row[ref]
        epoch = 199 if checkpoint == "last" else int(checkpoint[6:])
        if ((target["run"], target["kind"], target["epoch"])
                != (f"Run9_{control}_{arm['label']}_seed42_strict", checkpoint, epoch)):
            raise SummaryError(f"{kind} paired {ref} must use {control} {checkpoint}")

    comparison = d["e_reference_comparison" if control == "E" else "reference_comparison"]
    endpoint = comparison["normal_transitions"]["global"]
    _partition(row["transitions"], START_GROUPS, endpoint)
    candidate = d["cross_epoch"]["normal_transitions"]["global"]
    _partition(row["candidate_transitions"], START_GROUPS, candidate)
    ref = row["reference_transitions"]["global"]
    _partition(row["reference_transitions"], START_GROUPS, ref)
    dx = ref["fn_to_tp"] - ref["tp_to_fn"]
    dy = ref["fp_to_tn"] - ref["tn_to_fp"]
    for key, delta in (("tp", dx), ("fp", -dy), ("fn", -dx), ("tn", dy)):
        if ref["base_" + key] + delta != endpoint["base_" + key]:
            raise SummaryError(f"{kind} paired reference endpoint mismatch for {key}")
    if arm["ictpd_mode"] != "off":
        for key, origin in result["previous_support_bins"].items():
            if key.startswith("i7/"):
                continue
            cell = row["support_bins"][key]
            fixed, lost = cell["candidate_only_fixed"], cell["reference_only_fixed"]
            if (cell["pixels"] != origin["residual"]
                    or not 0 <= fixed + lost <= cell["both_wrong"] <= cell["pixels"]
                    or cell["net_fixed"] != fixed - lost):
                raise SummaryError(f"{kind} inconsistent paired evidence counts for {key}")
    if arm["ecsr_mode"] != "off":
        _partition(row["repair_regions"], REPAIR_GROUPS, endpoint)
        for role in ("candidate_transitions", "reference_transitions"):
            _partition(row[role], REPAIR_GROUPS, row[role]["global"])
            for name in ("weak_tp_adjacent", "weak_tp_other"):
                weak = row[role][name]
                if weak["tp_to_fn"] > weak["base_tp"]:
                    raise SummaryError(f"{kind} inconsistent weak TP damage")
    return row


def read_diagnostic(path, arm, kind, epoch, ref_epoch, e_epoch=None):
    d = v6.load_json(path / f"diagnostics_val_{kind}.json")
    result = v8._diagnostic_data(d, arm, kind, epoch, ref_epoch, e_epoch, version=9)
    if arm["ecsr_mode"] != "off" and epoch >= 5:
        raw = d["ecsr_v9"]["scalars"]
        result["structure"].update({k: raw[k] for k in E9_MODULE_FIELDS if k.endswith((
            "_added_n", "_excluded_n", "_excluded_images_n", "_transfer_sum", "_added_owned_overlap_n",
            "_added_outside_n", "_weak_tp_neighbours_n", "_donor_n", "_transferred_images_n"))})
        if raw["e9_fn_added_owned_overlap_n"] or raw["e9_fp_added_owned_overlap_n"]:
            raise SummaryError(f"{kind} ECSR additions overlap ICTPD")
    if arm["ictpd_mode"] != "off" and epoch >= 10:
        weights = d["ictpd_v9"]["evidence_strata"]["student_weighting"]
        result["evidence_transfer"] = {
            g: {k: weights[g][k] for k in ("transfer_sum", "no_receiver_images_n", "transferred_images_n")}
            for g in ("fn_interior", "fp_far")
        }
    if arm["arm"] != "B" and kind in PREVIOUS_KIND:
        result["paired"] = _paired_diagnostic(d, arm, kind, result)
    return result


def _check_head_probes(probes, arm):
    active = [k for k in ("ictpd", "ecsr") if arm[k + "_mode"] != "off"]
    if len(active) == 2:
        active.append("joint")
    for row in probes:
        main = row["head_main_grad_norm"]
        for key in active:
            prefix = f"head_{key}_delta_"
            norm, ratio, cosine = (row[prefix + field] for field in ("grad_norm", "ratio", "cos"))
            if (not all(math.isfinite(v) and v >= 0 for v in (main, norm))
                    or (ratio is None) != (main == 0)
                    or ratio is not None and (not math.isfinite(ratio) or ratio < 0)):
                raise SummaryError(f"invalid {key} head gradient")
            if (cosine is None) != (main == 0 or norm == 0) or cosine is not None and not math.isfinite(cosine):
                raise SummaryError(f"invalid {key} head gradient cosine")


def _probe_stats(probes):
    keys = sorted({k for p in probes for k in p if k.endswith(("_grad_norm", "_ratio", "_cos"))})
    values = {k: [p[k] for p in probes if p[k] is not None] for k in keys}
    return ({k: statistics.median(v) if v else None for k, v in values.items()},
            {k: len(v) for k, v in values.items()})


def _training_intervals(folder, arm, probes):
    """Pool raw totals first. Every epoch in one branch has the same number of batches."""
    use_i, use_e = arm["ictpd_mode"] != "off", arm["ecsr_mode"] != "off"
    if not (use_i or use_e):
        return {}
    _check_head_probes(probes, arm)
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
    for start, end in v8.INTERVALS[:3]:
        if start < first:
            continue
        rows = active[start-first:end-first]
        samples = [p for p in probes if start <= p["epoch"] < end]
        medians, counts = _probe_stats(samples)
        section = dict(probe_count=len(samples), gradient_medians=medians, gradient_valid_counts=counts)
        if use_i and start >= 10:
            section["ictpd"] = summarize_i9_stats(pool(rows, I_DIRECTION_FIELDS))
        if use_e:
            e = summarize_e9_stats(pool(rows, E9_MODULE_FIELDS))
            keep = e["e9_protect_grad_share"]
            e["e9_repair_grad_share"] = 1 - keep if keep is not None else None
            if e["e9_fn_added_owned_overlap_n"] or e["e9_fp_added_owned_overlap_n"]:
                raise SummaryError("ECSR additions overlap ICTPD in training")
            e["e9_fn_unrestricted_minus_actual"] = e["e9_fn_unrestricted_transfer_sum"] - e["e9_fn_transfer_sum"]
            section["ecsr"] = e
        out[f"{start}-{end-1}"] = section
    return out


def _interval(rows, reference, start, end):
    left, right = rows[start:end], reference[start:end]
    diffs = [a["f1"] - b["f1"] for a, b in zip(left, right)]
    stats = dict(f1_wins=sum(v > 0 for v in diffs),
                 median_f1_delta_pp=100 * statistics.median(diffs),
                 mean_delta_pp={k: 100 * statistics.mean(a[k] - b[k] for a, b in zip(left, right))
                                for k in v8.SIX_METRICS})
    if "fn_interior" in right[0]:
        stats["mean_delta_px"] = {
            k: statistics.mean(a[k] - b[k] for a, b in zip(left, right))
            for k in ("fn", "fp", *v8.ERROR_FIELDS)
        }
    return stats


def _compare(rows, reference):
    """Pair by epoch for stability and by the respective F1 peaks for selection."""
    periods = ((0, 60), (10, 60), (60, 200), (180, 200))
    best = max(rows, key=lambda r: r["f1"])
    prior = max(reference, key=lambda r: r["f1"])
    return dict(reference_best=prior, best_delta_pp=v6._six_deltas(best, prior),
                intervals={f"{start}-{end-1}": _interval(rows, reference, start, end)
                           for start, end in periods})


def _sysu_stability(comp, paired, sampling):
    """Descriptive Run8 comparison only. Never changes the within-Run9 gates."""
    tail = comp["intervals"]["180-199"]
    pp, px = tail["mean_delta_pp"], tail["mean_delta_px"]
    recovery = pp["recall"] > 0 and px["fn_interior"] < 0
    comparable = paired and sampling is True
    no_tradeoff = px["fp"] <= 0 and all(pp[k] >= 0 for k in ("precision", "oa", "kappa"))
    supported = (comparable and recovery and no_tradeoff and pp["f1"] > 0
                 and pp["iou"] >= 0 and comp["best_delta_pp"]["f1"] >= 0)
    # Only one paired LR contrast is relevant, even if both triggers fire.
    anchor = "B8-59" if not comparable else ("B9-59" if not recovery else None)
    return dict(tail_recall_recovered=recovery, tail_fp_tradeoff_clear=no_tradeoff,
                supports_stabilization=supported, requires_same_59_control=anchor is not None,
                control_anchor=anchor)


def _same_sampling(prior, current):
    """Compare the existing split metadata and inputs to the paired epoch sampler."""
    if not (prior.is_file() and current.is_file()):
        return None
    old, new = v6.load_json(prior), v6.load_json(current)
    fields = ("seed", "batch_size", "workers", "world_size", "steps_per_epoch",
              "crop_size", "aug", "limit_train", "cutmix_prob")
    if not all(key in c for c in (old, new) for key in fields):
        return None
    splits = [c.get("split_fingerprints", {}) for c in (old, new)]
    if not all(meta.get(split) for meta in splits for split in ("train", "val")):
        return None
    return (all(old[key] == new[key] for key in fields)
            and all(splits[0][key] == splits[1][key] for key in ("train", "val")))


def _history(root, ds, label, runs, histories):
    """Historical results explain drift, but never determine a main or contribution gate."""
    def history(version, name):
        csv = Path(root) / "v1_tier" / f"Run{version}_{name}_{label}_seed42_strict" / ds / "train_log.csv"
        if not csv.is_file():
            return None
        reader = v8.read_rows if version == 8 else v8.read_run7_rows
        return reader(csv, 200)

    refs = {}
    current = {name: histories[f"{name}_{label}"] for name in ("B", "ALL")}
    for name, rows in current.items():
        prior = history(8, name)
        if not prior:
            refs[name] = dict(available=False)
            continue
        comp = _compare(rows, prior)
        if name == "B":
            paired = v8._same_history(rows[:60], prior[:60])
            comp["history_0_59_matches"] = paired
            old_config = Path(root) / "v1_tier" / f"Run8_B_{label}_seed42_strict" / ds / "config.json"
            sampling = _same_sampling(old_config, Path(runs["B"]["output_dir"]) / "config.json")
            comp["sampling_inputs_match"] = sampling
            if label == "SYSU":
                comp.update(_sysu_stability(comp, paired, sampling))
        refs[name] = dict(available=True, **comp)
    singles = {name: history(7, name) for name in ("I", "E")}
    single = dict(available=False)
    if all(singles.values()):
        best = max(singles, key=lambda name: max(r["f1"] for r in singles[name]))
        single = dict(available=True, arm=best,
                      comparisons={name: _compare(rows, singles[best]) for name, rows in current.items()})
    return {"run8_reference": refs, "run7_best_single": single}


def analyze_run(plan, arm, output_root, histories):
    result = v8.analyze_run(plan, arm, output_root, histories,
                            training_stats=_training_intervals, diagnostic=read_diagnostic)
    if result["status"] != "complete" or arm["arm"] == "PREFIX":
        return result
    probes = result["gradients"]
    result["gradient_medians"], result["gradient_valid_counts"] = _probe_stats(probes)
    result["gradient_valid_counts_by_epoch"] = {}
    for key in result["gradient_medians_by_epoch"]:
        medians, counts = _probe_stats([p for p in probes if p["epoch"] == int(key)])
        result["gradient_medians_by_epoch"][key] = medians
        result["gradient_valid_counts_by_epoch"][key] = counts
    rows = histories[arm["id"]]
    base = histories[f"B_{arm['label']}"]
    peak = max(base, key=lambda r: r["f1"])
    result["epochs_six_positive_vs_B_best"] = [
        r["epoch"] for r in rows if all(r[k] > peak[k] for k in v8.SIX_METRICS)
    ]
    for key, control in (("intervals", "B"), ("intervals_vs_E", "E")):
        if key not in result:
            continue
        ref = histories[f"{control}_{arm['label']}"]
        for start, end in v8.INTERVALS:
            delta = (rows[i]["f1"] - ref[i]["f1"] for i in range(start, end))
            result[key][f"{start}-{end-1}"]["median_f1_delta_pp"] = 100 * statistics.median(delta)
        result[f"trajectory_vs_{control}"] = _compare(rows, ref)
    target = peak["f1"] + plan["gates"]["performance"]["f1_gain_pp_min"] / 100
    for diag in result["diagnostics"].values():
        paired = diag.get("paired")
        if not paired:
            continue
        paired["target_f1"] = target
        for field in ("transitions", "repair_regions"):
            for row in paired.get(field, {}).values():
                x = row["fn_to_tp"] - row["tp_to_fn"]
                y = row["fp_to_tn"] - row["tn_to_fp"]
                row["target_margin_delta"] = (2 - target) * x + target * y
    return result


def build_report(plan, plan_path, output_root, stage="main", dry_run=False):
    return v8.build_report(plan, plan_path, output_root, stage, dry_run,
                           analyzer=analyze_run, history=_history)


def main(argv=None):
    return v8.summary_main(argv, "Run9", __doc__, PLAN, load_plan, build_report)


if __name__ == "__main__":
    raise SystemExit(main())
