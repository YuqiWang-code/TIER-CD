#!/usr/bin/env python3
"""Paired Run7 validation diagnostics on the fixed 256-image subset.

A checkpoint is compared with B of the same kind. Both use B's windows for
perturbation measurements. Coverage uses the candidate's own windows.
"""

from __future__ import annotations

import datetime as dt
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import diagnose_v6 as d6
from diagnose_v4 import binary_confusion_from_logits
from diagnose_v5 import (
    ERROR_SUBTYPE_DEFINITIONS, ToolError, _gt_component_labels,
    add_transitions, build_eval_dataset, canonical_dataset,
    checkpoint_kind, device_from_arg, encode_forward, finalize_transitions,
    metrics_from_counts, photometric, select_samples, transitions_from_masks,
    write_json_atomic,
)
from models.innovations.common import InnovationStats
from models.innovations.ecsr_v7 import ECSRV7, GROUP_NAMES, interior_mask
from models.innovations.ictpd_v7 import REGIONS
from models import run7

SCHEMA = "run7-diagnostics-1"
TOOL_VERSION = "diagnose_v7-1"
IMPL_VERSION = "run7-evidence-1"


def build_parser():
    parser = d6.build_parser()
    parser.description = "Run7 paired diagnostics on val with a matching B checkpoint."
    return parser


def _checkpoint_info(record, dataset):
    cfg, saved, ckpt = record["config"], record["args"], record["ckpt"]
    modes = record["modes"]
    version = cfg.get("impl_version", saved.get("impl_version"))
    if version not in (IMPL_VERSION, 7, "7"):
        raise ToolError(f"expected a Run7 checkpoint, got {version!r}")
    if modes["router_mode"] != "off" or any(
        modes[k] not in ("off", "v7_full") for k in ("ictpd_mode", "ecsr_mode")
    ):
        raise ToolError("Run7 requires router_mode=off and v7_full/off auxiliary modes")
    run = cfg.get("run") or saved.get("run")
    seed = int(cfg.get("seed", saved.get("seed", 42)))
    if int(saved.get("seed", seed)) != seed:
        raise ToolError("checkpoint seed differs from config")
    for source in (cfg, saved):
        if canonical_dataset(source.get("dataset", dataset)) != dataset:
            raise ToolError("checkpoint dataset differs from --dataset")
        if source.get("run", run) != run:
            raise ToolError("checkpoint run differs from config")
        if source.get("protocol", "strict") != "strict":
            raise ToolError("Run7 diagnostics require strict validation")
    kind = checkpoint_kind(record["path"]).removeprefix("diagnostic_")
    epoch = int(ckpt["epoch"])
    if kind not in ("best", "last", "epoch_010", "epoch_030", "epoch_059"):
        raise ToolError(f"unknown Run7 checkpoint kind {kind!r}")
    if kind.startswith("epoch_") and kind != f"epoch_{epoch:03d}":
        raise ToolError(f"checkpoint {kind} contains epoch {epoch}")
    return {
        "path": str(record["path"]), "config_path": str(record["config_path"]),
        "run": run, "kind": kind, "epoch": epoch, "best_f1": ckpt.get("best_f1"),
        "prefix_best": bool(ckpt.get("prefix_best") or (kind == "best" and epoch < 5)),
        "impl_version": IMPL_VERSION, "impl_version_num": 7,
        "seed": seed,
        **{k: modes[k] for k in ("ictpd_mode", "ecsr_mode", "router_mode")},
    }


def _validate_pair(candidate, reference):
    if not str(reference["run"]).startswith("Run7_B_") or any(
        reference[k] != "off" for k in ("ictpd_mode", "ecsr_mode")
    ):
        raise ToolError("reference must be the Run7 baseline B")
    if candidate["seed"] != reference["seed"]:
        raise ToolError("candidate and B need the same training seed")
    if candidate["kind"] != reference["kind"]:
        raise ToolError("candidate and B must use the same checkpoint kind")
    if candidate["kind"] != "best" and candidate["epoch"] != reference["epoch"]:
        raise ToolError("candidate and B checkpoints must have the same epoch")


def _n_background_flip(chunks):
    """Compute one N quantile across all far-background pixels of the subset."""
    if not chunks:
        return {"available": False, "reason": "no photometric evidence"}
    n, pred, pert = (np.concatenate(x) for x in zip(*chunks))
    if not n.size:
        return {"available": False, "reason": "empty far background"}
    q90 = float(np.percentile(n, 90))
    # Do not split equal values. If most N values tie at the minimum, keep
    # that whole block in the low group and the strictly larger values high.
    high = n >= q90 if q90 > n.min() else n > q90
    populated = bool(high.any() and (~high).any())
    out = {"available": populated, "q90": q90, "threshold_rule": ">=" if q90 > n.min() else ">"}
    if not populated:
        out["reason"] = "constant N across the far background"
    for name, group in (("high", high), ("low", ~high)):
        tn = group & ~pred
        base = int(tn.sum())
        new = int((tn & pert).sum())
        out[name] = {
            "background_pixels": int(group.sum()), "base_tn": base,
            "new_fp_px": new, "new_fp_rate": new / base if populated and base else None,
        }
    return out


class Evidence:
    """Pixel aggregates of I7 supervision and its normal-margin derivative."""

    def __init__(self):
        self.stats = InnovationStats()
        self.strata = {}
        self.flips = []

    def add(self, model, mask, main, evidence, teacher_stats, groups, ph_pred):
        teacher = model.ictpd
        _, student_stats = teacher.student_loss(main, mask, evidence, mode="v7_full")
        self.stats.update({**teacher_stats, **student_stats})
        c, v, n = (x[:, 0].float().cpu() for x in teacher.evidence_maps(mask, evidence))
        m = d6._margin(main).cpu()
        gt = (mask == 1).cpu()
        far = (mask == 0).cpu() & ~d6._dilate(gt, 4)
        h1, h0 = gt & (m < 1), far & (m > -1)
        pred = m > 0
        regions = {
            "real_change": gt, "far_background": far, "H1": h1, "H0": h0,
            "weak_tp": h1 & pred, "weak_tn": h0 & ~pred, **groups,
        }
        for key, area in regions.items():
            acc = self.strata.setdefault(key, d6._new_stratum())
            d6._accumulate_stratum(acc, c, v, n, area)

        if ph_pred is not None:
            self.flips.append((n[far].numpy(), pred[far].numpy(), ph_pred[far].numpy()))

    def report(self, info, teacher):
        available = bool(self.strata)
        weights = {}
        stats = self.stats.as_dict()
        for key in (REGIONS if available else ()):
            prefix = "i7_" + key + "_"
            count = int(stats[prefix + "n"])
            weights[key] = {
                "pixels": count,
                "mean_increment": stats[prefix + "boost_sum"] / count if count else None,
                "nonzero_fraction": stats[prefix + "boost_n"] / count if count else None,
                "normalized_weight_share": stats[prefix + "weight_share"],
                "abs_margin_gradient_sum": stats[prefix + "abs_margin_grad_sum"],
            }
        return {
            "available": available,
            "mode": info["ictpd_mode"],
            "student_active_at_checkpoint": info["ictpd_mode"] == "v7_full" and 10 <= info["epoch"] < 60,
            "scalars": stats,
            "reference_state": teacher.reference_state() if available else None,
            "evidence_strata": {
                "available": available,
                "regions": {k: d6._finalize_stratum(x) for k, x in self.strata.items()},
                "student_weighting": weights,
                "weight_share": "batch mean including the class factor 0.5, empty classes contribute zero",
                "gradient": "sum of absolute d(L_I7)/d(m_normal) with no pulse coefficient",
                "n_background_flip": _n_background_flip(self.flips),
            },
        }


def _component_masks(gt, pred, threshold):
    """Whole-miss and small-target masks from true 8-connected components."""
    small, whole = torch.zeros_like(gt), torch.zeros_like(gt)
    for i, (y, p) in enumerate(zip(gt.numpy(), pred.numpy())):
        labels, count = _gt_component_labels(y)
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        hits = np.bincount(labels[p], minlength=count + 1)
        small[i] = torch.from_numpy(y & (areas[labels] <= threshold))
        whole[i] = torch.from_numpy(y & (hits[labels] == 0))
    return small, whole


def _add_coverage(acc, gt, pred, state, threshold):
    small, whole = _component_masks(gt, pred, threshold)
    core = interior_mask(gt)
    fn = gt & ~pred
    selected = state["selected"][:, :2].any(dim=1).cpu()
    for name, area in (
        ("small_objects", small), ("whole_miss", whole),
        ("detected_interior", ~whole & core), ("detected_edge", ~whole & ~core),
        ("all_edge", ~core),
    ):
        region = area & fn
        acc[name] += int(region.sum())
        acc[name + "_selected"] += int((region & selected).sum())


def _coverage_report(acc):
    return {
        name: {"error_pixels": n, "selected_pixels": acc[name + "_selected"],
               "coverage": acc[name + "_selected"] / n if n else None}
        for name, n in acc.items() if not name.endswith("_selected")
    }


def _groups(state):
    return {key: state["groups"][:, i].bool().cpu() for i, key in enumerate(GROUP_NAMES)}


def _local_report(acc):
    out = {}
    for sign, table in acc.items():
        trans = finalize_transitions(table)
        out[sign] = trans
        out[sign + "_by_group"] = {key: trans[key] for key in GROUP_NAMES}
        out[sign + "_by_selected_region"] = {"selected_region": trans["selected_region"]}
    return out


def _both_perturbed(candidate, reference):
    out = {}
    for name, table in (("cand", candidate), ("ref", reference)):
        plus, minus = table["plus"]["global"], table["minus"]["global"]
        for key in ("base_tp", "base_tn", "base_fp", "base_fn"):
            out[f"{name}_{key}"] = plus[key]
        for label, row, metric in (("plus_new_fp", plus, "tn_to_fp"), ("minus_new_fn", minus, "tp_to_fn")):
            out[f"{name}_{label}"] = row[metric]
            out[f"{name}_{label}_rate"] = row[metric + "_rate"]
    return out


def _seeded(device, seed, index, offset):
    return torch.Generator(device=device).manual_seed(seed * 1000003 + index * 7919 + offset)


def _foreground(logits):
    return (d6._margin(logits) > 0).cpu()


@torch.no_grad()
def run_diagnostics(args):
    if args.split != "val":
        raise ToolError("Run7 diagnostics only allow --split val")
    if args.batch_size <= 0 or args.workers < 0 or args.num_images <= 0:
        raise ToolError("positive batch size and subset size and nonnegative workers required")
    if not args.reference_checkpoint:
        raise ToolError("Run7 requires --reference-checkpoint")
    device = device_from_arg(args.device)
    amp = device.type == "cuda" and not args.no_amp
    dataset = canonical_dataset(args.dataset)

    def load(path, config):
        path = Path(path)
        cfg_path = d6._resolve_config_path(config, path, args.output_root)
        record = d6._load_checkpoint(path, cfg_path, device)
        return record["model"], _checkpoint_info(record, dataset)

    model, info = load(args.checkpoint, args.config)
    baseline, ref = load(args.reference_checkpoint, args.reference_config)
    _validate_pair(info, ref)
    if args.run and args.run != info["run"]:
        raise ToolError("requested run differs from candidate checkpoint")
    use_i = info["ictpd_mode"] == "v7_full" and info["epoch"] >= 10 and not args.no_photometric
    use_e = info["ecsr_mode"] == "v7_full" and info["epoch"] >= 5
    threshold = d6._resolve_small_object_threshold(args)
    area = threshold["threshold_px"]
    data = build_eval_dataset(args.data_root, args.dataset, "val", args.limit, 256)
    indices, _, fingerprint, full = select_samples(data.records, args.num_images, args.seed)
    loader = DataLoader(
        Subset(data, indices), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=amp,
    )

    selector = ECSRV7("v7_full")
    normal, photos = {}, {"candidate": {}, "reference": {}}
    local = {role: {"plus": {}, "minus": {}} for role in photos}
    empty = {role: d6._new_empty_acc() for role in photos}
    components = {role: d6._new_component_acc() for role in photos}
    own, shared = InnovationStats(), InnovationStats()
    coverage, subtypes, group_counts = Counter(), Counter(), Counter()
    evidence = Evidence()
    counts = np.zeros(4, dtype=np.int64)
    sweep = {t: np.zeros_like(counts) for t in d6.THRESHOLDS}

    for index, (t1, t2, mask, _) in enumerate(loader):
        t1, t2, mask = t1.to(device), t2.to(device), mask.to(device)
        # Restart the same stream for candidate and B so identical predictions
        # resolve equal-score windows identically, including B versus itself.
        def select(logits):
            return selector.select(logits, mask, generator=_seeded(device, args.seed, index, 17))

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            candidate = encode_forward(model, t1, t2)
            reference = encode_forward(baseline, t1, t2)
            main, bmain = candidate[-1], reference[-1]
            state, bstate = select(main), select(bmain)
            replay = model._v6_replay_logits(*candidate[:3], mask, bstate)
            breplay = baseline._v6_replay_logits(*reference[:3], mask, bstate)
            own_stats = selector.select_stats(state)
            if use_e:
                views = model._v6_replay_logits(*candidate[:3], mask, state)
                _, stats = selector.region_loss((main, views["plus"], views["minus"]), mask, state)
                own_stats.update(stats)
            own.update(own_stats)
            shared.update(selector.select_stats(bstate))
            ph_pred = {}
            if not args.no_photometric:
                rng = _seeded(device, args.seed, index, 211)
                pt1, pt2 = photometric(t1, rng), photometric(t2, rng)
                ph_pred["candidate"] = _foreground(encode_forward(model, pt1, pt2)[-1])
                ph_pred["reference"] = _foreground(encode_forward(baseline, pt1, pt2)[-1])
                if use_i:
                    features = d6.clean_and_view_features_v6(model, t1, t2, pt1, pt2)
                    _, _, teacher_stats, maps = model.ictpd.teacher_evidence(
                        t1, t2, *candidate[:2], *features, mask, mode="v7_full"
                    )

        # Transfer masks before intersecting them with connected components
        # or stratifying evidence. Only the forward pass needs the GPU.
        cpu_mask = mask.cpu()
        gt, valid = cpu_mask == 1, cpu_mask != 255
        margin = d6._margin(main).cpu()
        pred, bpred = (margin > 0) & valid, _foreground(bmain) & valid
        groups, bgroups = _groups(state), _groups(bstate)
        group_counts.update({key: int(value.sum()) for key, value in groups.items()})
        subtypes.update(d6.error_subtypes_from_margin(margin, cpu_mask))
        _add_coverage(coverage, gt, pred, state, area)
        if use_i:
            evidence.add(model, mask, main, maps, teacher_stats, groups, ph_pred["candidate"])
        tp, fp, fn, tn = binary_confusion_from_logits(main.cpu(), cpu_mask)
        counts += [tp, fp, fn, tn]
        positives, negatives = tp + fn, tn + fp
        prob = margin.sigmoid()
        for t in d6.THRESHOLDS:
            positive = (prob > t) & valid
            tp, fp = int((positive & gt).sum()), int((positive & ~gt).sum())
            sweep[t] += [tp, fp, positives - tp, negatives - fp]

        bgroups["selected_region"] = bstate["intervention_region"].cpu()
        add_transitions(normal, transitions_from_masks(bpred, pred, valid, gt, bgroups))
        for role, clean, perturb in (("candidate", pred, replay), ("reference", bpred, breplay)):
            d6._accumulate_empty(empty[role], gt, clean, valid)
            d6._accumulate_components(components[role], gt, clean, area)
            for sign in ("plus", "minus"):
                change = transitions_from_masks(clean, _foreground(perturb[sign]), valid, gt, bgroups)
                add_transitions(local[role][sign], change)
            if role in ph_pred:
                add_transitions(photos[role], transitions_from_masks(clean, ph_pred[role], valid, gt, bgroups))

    transitions = finalize_transitions(normal)
    total = transitions["global"]
    if info["run"] == ref["run"] and any(total[k] for k in ("fn_to_tp", "tp_to_fn", "tn_to_fp", "fp_to_tn")):
        raise ToolError("B versus itself produced nonzero normal transitions")
    candidate_local, baseline_local = _local_report(local["candidate"]), _local_report(local["reference"])
    backbone = metrics_from_counts(*counts)
    return {
        "schema": SCHEMA, "tool_version": TOOL_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run": info["run"], "dataset": dataset, "split": "val",
        "diagnostic_protocol": {
            "reference_checkpoint_required": True, "matching_kind": True,
            "window_source": "reference_B", "shared_windows_for_all_models": True,
            "shared_photometric_view": not args.no_photometric,
            "amp": "bf16_autocast" if amp else "fp32",
            "local_replay": "+/-20% D at stages 2/3 on matching B windows, all views in eval including BN",
        },
        "checkpoint": info,
        "config": {
            **{key: info[key] for key in ("impl_version", "impl_version_num", "seed",
                                           "router_mode", "ictpd_mode", "ecsr_mode")},
            "batch_size": args.batch_size,
        },
        "subset": {
            "size": len(indices), "seed": args.seed, "fingerprint": fingerprint,
            "is_full_val": full, "mode": "full" if full else "subset", "num_batches": len(loader),
        },
        "backbone": backbone,
        "threshold_sweep": {
            "thresholds": list(sweep), "default_argmax": backbone,
            "points": [{"threshold": t, **metrics_from_counts(*v)} for t, v in sweep.items()],
        },
        "error_groups": {
            **group_counts, "valid_pixels": int(counts.sum()), "total_error_pixels": sum(group_counts.values()),
        },
        "error_subtypes": {**subtypes, "definitions": ERROR_SUBTYPE_DEFINITIONS},
        "ictpd_v7": evidence.report(info, getattr(model, "ictpd", None)),
        "ecsr_v7": {
            "available": use_e, "mode": info["ecsr_mode"],
            "student_active_at_checkpoint": use_e and info["epoch"] < 60,
            "strength": d6.INTERVENTION_STRENGTH, "protect_radius": d6.PROTECT_RADIUS,
            "window_source": "reference_B", "shared_window_selection_scalars": shared.as_dict(),
            "scalars": own.as_dict(), "own_selection_coverage": _coverage_report(coverage),
            "coverage_definition": "E7 applied to each candidate's normal errors, including off arms. "
                                   "Small-object and geometry regions can overlap.",
            "local_perturbation": candidate_local,
        },
        "reference_comparison": {
            "available": True, "reference": ref, "checkpoint": ref["path"],
            "normal_transitions": transitions,
            "normal_transitions_by_group": {k: transitions[k] for k in GROUP_NAMES},
            "local_perturbation": baseline_local,
            "both_perturbed": _both_perturbed(candidate_local, baseline_local),
            "net_fn_recovered": total["fn_to_tp"] - total["tp_to_fn"],
            "net_fp_removed": total["fp_to_tn"] - total["tn_to_fp"],
        },
        "photometric_perturbation": {
            "available": not args.no_photometric, **{k: finalize_transitions(v) for k, v in photos.items()},
        },
        "special_error_analysis": {
            "empty_images": {k: d6._finalize_empty(v) for k, v in empty.items()},
            "small_objects": {
                "threshold_info": threshold,
                **{k: d6._finalize_components(v, area, threshold) for k, v in components.items()},
            },
        },
        "errors": [], "warnings": ["photometric view disabled"] if args.no_photometric else [],
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    run7.deterministic_setup()
    torch.use_deterministic_algorithms(True)
    try:
        report = run_diagnostics(args)
    except ToolError as exc:
        print(f"[diagnose_v7] ERROR: {exc}", file=sys.stderr)
        return 2
    write_json_atomic(args.output, report)
    print(f"[diagnose_v7] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
