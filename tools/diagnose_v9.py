#!/usr/bin/env python3
"""Paired Run9 validation diagnostics on the fixed 256-image subset.

Perturbations use B's windows. The candidate's earlier allocation fixes
repair regions for both endpoint predictions. ALL uses E as its paired
control and the single modules use B.
"""

from __future__ import annotations

import datetime as dt
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import diagnose_v6 as d6
import diagnose_v7 as d7
import diagnose_v8 as d8
from diagnose_v8 import (
    PREVIOUS, ObjectPairs, SupportComparison, _add_coverage, _comparison,
    _net_transitions, _ratio, _regions, _reserved, _signals,
)
from diagnose_v4 import binary_confusion_from_logits
from diagnose_v5 import (
    ERROR_SUBTYPE_DEFINITIONS, ToolError,
    add_transitions, build_eval_dataset, canonical_dataset,
    checkpoint_kind, device_from_arg, encode_forward, finalize_transitions,
    metrics_from_counts, photometric, select_samples, transitions_from_masks,
    write_json_atomic,
)
from models.innovations.common import InnovationStats
from models.innovations.ecsr_v7 import ECSRV7, GROUP_NAMES
from models.innovations.ecsr_v9 import ECSRV9, summarize_e9_stats
from models.innovations.ictpd_v9 import summarize_i9_stats
from models.run7 import deterministic_setup

SCHEMA = "run9-diagnostics-1"
TOOL_VERSION = "diagnose_v9-1"
IMPL_VERSION = "run9-evidence-1"


def build_parser():
    parser = d8.build_parser()
    parser.description = "Run9 paired diagnostics on val with a matching B checkpoint."
    return parser


def _checkpoint_info(record, dataset):
    cfg, saved, ckpt = record["config"], record["args"], record["ckpt"]
    modes = record["modes"]
    for version in (cfg.get("impl_version"), saved.get("impl_version")):
        if version != IMPL_VERSION:
            raise ToolError(f"expected {IMPL_VERSION} in config and checkpoint, got {version!r}")
    if modes["router_mode"] != "off" or any(
        modes[k] not in ("off", "v9_full") for k in ("ictpd_mode", "ecsr_mode")
    ):
        raise ToolError("Run9 requires router_mode=off and v9_full/off auxiliary modes")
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
            raise ToolError("Run9 diagnostics require strict validation")
    arm = {("off", "off"): "B", ("v9_full", "off"): "I",
           ("off", "v9_full"): "E", ("v9_full", "v9_full"): "ALL"}[
        modes["ictpd_mode"], modes["ecsr_mode"]]
    if run != f"Run9_{arm}_{dataset.split('-')[0]}_seed{seed}_strict":
        raise ToolError("Run9 run name does not match dataset, modes and seed")
    kind = checkpoint_kind(record["path"]).removeprefix("diagnostic_")
    epoch = int(ckpt["epoch"])
    if kind not in ("best", "last", "epoch_010", "epoch_030", "epoch_059"):
        raise ToolError(f"unknown Run9 checkpoint kind {kind!r}")
    if kind == "last" and epoch != 199:
        raise ToolError("Run9 last must contain epoch 199")
    if kind.startswith("epoch_") and kind != f"epoch_{epoch:03d}":
        raise ToolError(f"checkpoint {kind} contains epoch {epoch}")
    return {
        "path": str(record["path"]), "config_path": str(record["config_path"]),
        "run": run, "arm": arm, "kind": kind, "epoch": epoch, "best_f1": ckpt.get("best_f1"),
        "prefix_best": bool(ckpt.get("prefix_best") or (kind == "best" and epoch < 5)),
        "impl_version": IMPL_VERSION, "impl_version_num": 9,
        "seed": seed,
        **{k: modes[k] for k in ("ictpd_mode", "ecsr_mode", "router_mode")},
    }


def _validate_pair(candidate, reference, arm="B"):
    if reference["arm"] != arm:
        raise ToolError(f"expected Run9 {arm} reference")
    if candidate["seed"] != reference["seed"]:
        raise ToolError("candidate and reference need the same training seed")
    if candidate["kind"] != reference["kind"]:
        raise ToolError("candidate and reference must use the same checkpoint kind")
    if candidate["kind"] != "best" and candidate["epoch"] != reference["epoch"]:
        raise ToolError("fixed candidate and reference epochs differ")


def _load_models(args, device, dataset):
    def load(path, config):
        path = Path(path)
        cfg_path = d6._resolve_config_path(config, path, args.output_root)
        record = d6._load_checkpoint(path, cfg_path, device)
        return record["model"], _checkpoint_info(record, dataset)

    model, info = load(args.checkpoint, args.config)
    if args.run and args.run != info["run"]:
        raise ToolError("requested run differs from candidate checkpoint")
    baseline, ref = load(args.reference_checkpoint, args.reference_config)
    _validate_pair(info, ref)
    e_model = e_ref = previous = prior = None
    if info["arm"] == "ALL":
        if not args.e_reference_checkpoint:
            raise ToolError("ALL requires --e-reference-checkpoint")
        e_model, e_ref = load(args.e_reference_checkpoint, args.e_reference_config)
        _validate_pair(info, e_ref, "E")
    if info["kind"] in PREVIOUS:
        if not args.previous_checkpoint:
            raise ToolError(f"{info['kind']} requires --previous-checkpoint")
        previous, prior = load(args.previous_checkpoint, info["config_path"])
        if prior["run"] != info["run"] or prior["kind"] != PREVIOUS[info["kind"]]:
            raise ToolError("previous checkpoint must be the same arm at the preceding fixed epoch")
    paired_model = paired_start = None
    if prior and info["arm"] != "B":
        control = e_ref or ref
        path = Path(control["path"]).with_name(f"diagnostic_{prior['kind']}.pth")
        paired_model, paired_start = load(path, control["config_path"])
        _validate_pair(prior, paired_start, control["arm"])
    return model, info, baseline, ref, e_model, e_ref, previous, prior, paired_model, paired_start


START_GROUPS = ("both_wrong", "both_correct", "candidate_only_correct", "reference_only_correct")
REPAIR_GROUPS = ("selected_errors", "added_errors", "region_remainder", "outside_region")


def _repair_regions(state, added):
    """Partition by the candidate's earlier selection and positive E9 transfers."""
    selected = state["selected"].any(1).cpu()
    extra = added.any(1).cpu() & ~selected
    rest = ~(selected | extra)
    region = state["intervention_region"].cpu()
    return {
        "selected_errors": selected, "added_errors": extra,
        "region_remainder": rest & region, "outside_region": rest & ~region,
    }


class PairedInterval:
    """Compare both endpoints on the same subsets fixed at the earlier epoch."""

    def __init__(self):
        self.endpoint, self.candidate, self.reference = {}, {}, {}
        self.bins = {}
        self.objects = ObjectPairs()

    def _support_bins(self, state, margin, signals, subtract_e, shared_wrong, hit, ref_hit):
        # On an I support every candidate was wrong initially. Split off locations
        # where the control was already right before counting new corrections.
        union = torch.zeros_like(hit)
        bands = {"lt1": margin < 1, "1_to_2": (margin >= 1) & (margin < 2), "ge2": margin >= 2}
        for side, g in enumerate((0, 3)):
            eligible = state["groups"][:, g].cpu()
            if subtract_e:
                eligible = eligible & ~state["selected"][:, g].cpu()
            for name in ("support", "opposite", "zero"):
                signed = eligible & (signals[name][side].cpu() > 0)
                if name == "support":
                    union |= signed
                for label, band in bands.items():
                    mask = signed & band
                    joint = mask & shared_wrong
                    row = self.bins.setdefault(f"{name}/{GROUP_NAMES[g]}/{label}", Counter())
                    row.update(
                        pixels=int(mask.sum()), both_wrong=int(joint.sum()),
                        candidate_only_fixed=int((joint & hit & ~ref_hit).sum()),
                        reference_only_fixed=int((joint & ~hit & ref_hit).sum()),
                        both_fixed=int((joint & hit & ref_hit).sum()),
                        caught_up=int((mask & ~shared_wrong & hit & ref_hit).sum()),
                        overtook=int((mask & ~shared_wrong & hit & ~ref_hit).sum()),
                    )
        return union

    def add(self, state, margin, ref_start, pred, ref_end, area, signals=None, repair=None):
        gt, valid = state["y"].cpu(), state["valid"].cpu()
        start = state["pred"].cpu() & valid
        a, b = start == gt, ref_start == gt
        groups = {
            "both_wrong": ~a & ~b, "both_correct": a & b,
            "candidate_only_correct": a & ~b, "reference_only_correct": ~a & b,
        }
        if signals is not None:
            support = self._support_bins(state, margin.abs(), signals, repair is not None,
                                         groups["both_wrong"], pred == gt, ref_end == gt)
            inside = d6._dilate(support, 4)
            groups.update(i_support=support, i_inside_4px=inside, i_outside_4px=~inside)
        if repair is not None:
            added = repair["added"].cpu()
            near = d6._dilate(added[:, 1], 1)
            weak = gt & start & (margin < 1)
            one = d6._dilate(gt, 1)
            around = d6._dilate(added.any(1), 4)
            groups.update(_repair_regions(state, added))
            groups.update(
                donor_errors=repair["donor"].any(1).cpu(), added_fn=added[:, 0],
                added_fp_1px=added[:, 1] & one, added_fp_2_4px=added[:, 1] & ~one,
                weak_tp_adjacent=weak & near, weak_tp_other=weak & ~near,
                shared_tp_weak_adjacent=weak & near & ref_start,
                shared_tp_weak_other=weak & ~near & ref_start,
                added_inside_4px=around, added_outside_4px=~around,
            )
            if signals is not None:
                groups["fn_given_to_i"] = repair["excluded"].cpu()

        # Endpoint rows compare reference -> candidate. Arm rows compare the
        # same pixels through time, including TP and TN that both arms damage.
        for rows, left, right in ((self.endpoint, ref_end, pred),
                                  (self.candidate, start, pred),
                                  (self.reference, ref_start, ref_end)):
            add_transitions(rows, transitions_from_masks(left, right, valid, gt, groups))
        self.objects.add(gt, valid, ref_end, pred, _reserved(state), area)

    def report(self, start_ref, end_ref):
        endpoint = _net_transitions(self.endpoint)
        result = {
            "start_reference": start_ref, "end_reference": end_ref,
            "transitions": {k: endpoint[k] for k in ("global", *START_GROUPS)},
            "candidate_transitions": _net_transitions(self.candidate),
            "reference_transitions": _net_transitions(self.reference),
            "objects": self.objects.report(),
        }
        if "added_errors" in endpoint:
            result["repair_regions"] = {k: endpoint[k] for k in ("global", *REPAIR_GROUPS)}
        result["subgroups"] = {k: v for k, v in endpoint.items()
                               if k not in ("global", *START_GROUPS, *REPAIR_GROUPS)}
        if self.bins:
            bins = {}
            for key, row in self.bins.items():
                n = row["both_wrong"]
                net = row["candidate_only_fixed"] - row["reference_only_fixed"]
                bins[key] = {
                    **row, "net_fixed": net, "net_rate": _ratio(net, n),
                    "candidate_rate": _ratio(row["candidate_only_fixed"] + row["both_fixed"], n),
                    "reference_rate": _ratio(row["reference_only_fixed"] + row["both_fixed"], n),
                    "reference_only_correct": row["pixels"] - n,
                }
            result["support_bins"] = bins
        return result


def _teacher(model, clean, t1, t2, photo, mask):
    features = d6.clean_and_view_features_v6(model, t1, t2, *photo)
    with torch.autocast(device_type=t1.device.type, enabled=False):
        _, _, stats, evidence = model.ictpd.teacher_evidence(
            t1, t2, *clean[:2], *features, mask, mode="v9_full")
    return stats, evidence


class Evidence:
    """Report both the view used to construct N and an independent intervention."""

    def __init__(self):
        self.stats = InnovationStats()
        self.strata = {}
        self.support = SupportComparison()
        self.flips = {"same": [], "independent": []}

    def add(self, model, mask, main, state, use_e, teacher_stats, maps, photo, independent):
        teacher = model.ictpd
        selected = state["selected"] if use_e else None
        _, student, owned, _ = teacher.student_loss(main, mask, maps, selected=selected)
        self.stats.update({**teacher_stats, **student})
        self.support.add(main, state, _signals(teacher, mask, maps), use_e)
        c, v, n = (x[:, 0].float().cpu() for x in teacher.evidence_maps(mask, maps))
        gt = (mask == 1).cpu()
        far = (mask == 0).cpu() & ~d6._dilate(gt, 4)
        m = d6._margin(main).cpu()
        pred = m > 0
        h1, h0 = gt & (m < 1), far & (m > -1)
        regions = {
            "real_change": gt, "far_background": far, "H1": h1, "H0": h0,
            "weak_tp": h1 & pred, "weak_tn": h0 & ~pred, **d7._groups(state),
        }
        for key, area in regions.items():
            d6._accumulate_stratum(self.strata.setdefault(key, d6._new_stratum()), c, v, n, area)
        evidence_n, normal = n[far].numpy(), pred[far].numpy()
        for name, perturbed in (("same", photo), ("independent", independent)):
            if perturbed is not None:
                self.flips[name].append((evidence_n, normal, perturbed[far].numpy()))
        return owned

    def report(self, info, teacher):
        available = bool(self.strata)
        stats = summarize_i9_stats(self.stats) if available else {}
        weights = {}
        if available:
            for group, side in (("fn_interior", "fn"), ("fp_far", "fp")):
                prefix = f"i9_{side}_"
                weights[group] = {k[len(prefix):]: v for k, v in stats.items() if k.startswith(prefix)}
        return {
            "available": available, "mode": info["ictpd_mode"],
            "student_active_at_checkpoint": info["ictpd_mode"] == "v9_full" and 10 <= info["epoch"] < 60,
            "scalars": stats, "reference_state": teacher.reference_state() if available else None,
            "evidence_strata": {
                "available": available, "student_weighting": weights,
                "regions": {k: d6._finalize_stratum(x) for k, x in self.strata.items()},
                "support_comparison": self.support.report(),
                "n_background_flip": d7._n_background_flip(self.flips["independent"]),
                "n_background_flip_same_view": d7._n_background_flip(self.flips["same"]),
            },
        }


@torch.no_grad()
def run_diagnostics(args):
    started = time.perf_counter()
    if args.split != "val":
        raise ToolError("Run9 diagnostics only allow --split val")
    if args.batch_size <= 0 or args.workers < 0 or args.num_images <= 0:
        raise ToolError("positive batch size and subset size and nonnegative workers required")
    if not args.reference_checkpoint:
        raise ToolError("Run9 requires --reference-checkpoint")
    device = device_from_arg(args.device)
    amp = device.type == "cuda" and not args.no_amp
    dataset = canonical_dataset(args.dataset)
    (model, info, baseline, ref, e_model, e_ref, previous, prior,
     paired_model, paired_start) = _load_models(args, device, dataset)
    use_i = info["ictpd_mode"] == "v9_full" and info["epoch"] >= 10
    use_e = info["ecsr_mode"] == "v9_full" and info["epoch"] >= 5
    threshold = d6._resolve_small_object_threshold(args)
    area = threshold["threshold_px"]
    data = build_eval_dataset(args.data_root, args.dataset, "val", args.limit, 256)
    indices, _, fingerprint, full = select_samples(data.records, args.num_images, args.seed)
    loader = DataLoader(
        Subset(data, indices), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=amp,
    )

    selector, old_selector = ECSRV9(), ECSRV7()
    normal, e_trans, temporal = {}, {}, {}
    objects_b, objects_e, objects_prior = ObjectPairs(), ObjectPairs(), ObjectPairs()
    prior_support = SupportComparison()
    paired = PairedInterval()
    photos = {"candidate": {}, "reference": {}}
    local = {role: {"plus": {}, "minus": {}} for role in photos}
    empty = {role: d6._new_empty_acc() for role in photos}
    components = {role: d6._new_component_acc() for role in photos}
    own, shared, rebuilt = InnovationStats(), InnovationStats(), InnovationStats()
    coverage, old_coverage, subtypes, group_counts = Counter(), Counter(), Counter(), Counter()
    evidence = Evidence()
    counts = np.zeros(4, dtype=np.int64)
    sweep = {t: np.zeros_like(counts) for t in d6.THRESHOLDS}

    for index, (t1, t2, mask, _) in enumerate(loader):
        t1, t2, mask = t1.to(device), t2.to(device), mask.to(device)
        cpu_mask = mask.cpu()
        gt, valid = cpu_mask == 1, cpu_mask != 255

        def select(logits, algorithm=selector):
            # Use identical random tie breaks for old and new quotas on this batch.
            return algorithm.select(logits, mask, generator=d7._seeded(device, args.seed, index, 17))

        def photo_pair(offset):
            rng = d7._seeded(device, args.seed, index, offset)
            return photometric(t1, rng), photometric(t2, rng)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            candidate = encode_forward(model, t1, t2)
            reference = encode_forward(baseline, t1, t2)
            main, bmain = candidate[-1], reference[-1]
            state, bstate = select(main), select(bmain)
            old = select(main, old_selector)
            pred = state["pred"].cpu() & valid
            bpred = bstate["pred"].cpu() & valid
            ph_pred = {}
            independent = owned = common_owned = None
            if use_i or not args.no_photometric:
                photo = photo_pair(211)
            if not args.no_photometric:
                ph_pred["candidate"] = d7._foreground(encode_forward(model, *photo)[-1])
                ph_pred["reference"] = d7._foreground(encode_forward(baseline, *photo)[-1])
                if use_i:
                    independent = d7._foreground(encode_forward(model, *photo_pair(307))[-1])
            common = selector.on_windows(main, mask, bstate)
            if use_i:
                teacher_stats, maps = _teacher(model, candidate, t1, t2, photo, mask)
                owned = evidence.add(model, mask, main, state, use_e, teacher_stats, maps,
                                     ph_pred.get("candidate"), independent)
                if use_e:
                    # B and the candidate may select different directions at the same pixel.
                    _, _, common_owned, _ = model.ictpd.student_loss(
                        main, mask, maps, selected=common["selected"])

            replay = model._v6_replay_logits(*candidate[:3], mask, common)
            breplay = baseline._v6_replay_logits(*reference[:3], mask, bstate)
            _, shared_repair, _ = selector.region_loss(
                (main, replay["plus"], replay["minus"]), mask, common, i_owned=common_owned)
            rebuilt.update({**selector.select_stats(common), **shared_repair})
            shared.update(selector.select_stats(bstate))
            own_stats = selector.select_stats(state)
            if use_e:
                views = model._v6_replay_logits(*candidate[:3], mask, state)
                _, stats, _ = selector.region_loss(
                    (main, views["plus"], views["minus"]), mask, state, i_owned=owned)
                own_stats.update(stats)
            own.update(own_stats)

            if e_model is not None:
                estate = select(encode_forward(e_model, t1, t2)[-1])
                epred = estate["pred"].cpu() & valid
                groups = {**d7._groups(estate), **_regions(estate)}
                add_transitions(e_trans, transitions_from_masks(epred, pred, valid, gt, groups))
                objects_e.add(gt, valid, epred, pred, _reserved(estate), area)

            if previous is not None:
                origin = encode_forward(previous, t1, t2)
                ostate = select(origin[-1])
                opred = ostate["pred"].cpu() & valid
                groups = {**d7._groups(ostate), **_regions(ostate)}
                add_transitions(temporal, transitions_from_masks(opred, pred, valid, gt, groups))
                objects_prior.add(gt, valid, opred, pred, _reserved(ostate), area)
                signs = prior_owned = repair = None
                if use_i:
                    _, prior_maps = _teacher(previous, origin, t1, t2, photo, mask)
                    signs = _signals(previous.ictpd, mask, prior_maps)
                    prior_support.add(origin[-1], ostate, signs, use_e, state["pred"])
                    if use_e:
                        _, _, prior_owned, _ = previous.ictpd.student_loss(
                            origin[-1], mask, prior_maps, selected=ostate["selected"])
                if use_e:
                    repair = {}
                    prior_views = previous._v6_replay_logits(*origin[:3], mask, ostate)
                    selector.region_loss((origin[-1], prior_views["plus"], prior_views["minus"]),
                                         mask, ostate, i_owned=prior_owned, details=repair)
                if paired_model is not None:
                    ref_start = d7._foreground(encode_forward(paired_model, t1, t2)[-1]) & valid
                    paired.add(ostate, d6._margin(origin[-1]).cpu(), ref_start, pred,
                               epred if e_model is not None else bpred, area, signs, repair)

        margin = d6._margin(main).cpu()
        groups, bgroups = d7._groups(state), d7._groups(bstate)
        group_counts.update({key: int(value.sum()) for key, value in groups.items()})
        subtypes.update(d6.error_subtypes_from_margin(margin, cpu_mask))
        objects_b.add(gt, valid, bpred, pred, _reserved(bstate), area)
        _add_coverage(coverage, gt, pred, state, area)
        _add_coverage(old_coverage, gt, pred, old, area)
        tp, fp, fn, tn = binary_confusion_from_logits(main.cpu(), cpu_mask)
        counts += [tp, fp, fn, tn]
        positives, negatives = tp + fn, tn + fp
        prob = margin.sigmoid()
        for t in d6.THRESHOLDS:
            positive = (prob > t) & valid
            tp, fp = int((positive & gt).sum()), int((positive & ~gt).sum())
            sweep[t] += [tp, fp, positives - tp, negatives - fp]

        bgroups.update(_regions(bstate))
        bgroups["selected_region"] = bstate["intervention_region"].cpu()
        add_transitions(normal, transitions_from_masks(bpred, pred, valid, gt, bgroups))
        for role, clean, perturb in (("candidate", pred, replay), ("reference", bpred, breplay)):
            d6._accumulate_empty(empty[role], gt, clean, valid)
            d6._accumulate_components(components[role], gt, clean, area)
            for sign in ("plus", "minus"):
                change = transitions_from_masks(clean, d7._foreground(perturb[sign]), valid, gt, bgroups)
                add_transitions(local[role][sign], change)
            if role in ph_pred:
                add_transitions(photos[role], transitions_from_masks(clean, ph_pred[role], valid, gt, bgroups))

    transitions = _net_transitions(normal)
    total = transitions["global"]
    if info["run"] == ref["run"] and any(total[k] for k in ("fn_to_tp", "tp_to_fn", "tn_to_fp", "fp_to_tn")):
        raise ToolError("B versus itself produced nonzero normal transitions")
    candidate_local = d7._local_report(local["candidate"])
    baseline_local = d7._local_report(local["reference"])
    backbone = metrics_from_counts(*counts)
    cross = _comparison(prior, temporal, objects_prior)
    if prior is not None:
        cross["support_comparison"] = prior_support.report()
        if paired_start is not None:
            cross["paired"] = paired.report(paired_start, e_ref or ref)
    ictpd = evidence.report(info, getattr(model, "ictpd", None))
    return {
        "elapsed_seconds": time.perf_counter() - started,
        "schema": SCHEMA, "tool_version": TOOL_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run": info["run"], "dataset": dataset, "split": "val",
        "diagnostic_protocol": {
            "reference_checkpoint_required": True, "matching_kind": True,
            "window_source": "reference_B", "shared_windows_for_all_models": True,
            "independent_n_view": use_i and not args.no_photometric,
            "paired_regions": "candidate start, original selection then actual transfers then rest",
            "paired_transitions": "control end to candidate end on fixed start pixels",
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
        "ictpd_v9": ictpd,
        "ecsr_v9": {
            "available": use_e, "mode": info["ecsr_mode"],
            "student_active_at_checkpoint": use_e and info["epoch"] < 60,
            "strength": d6.INTERVENTION_STRENGTH, "protect_radius": d6.PROTECT_RADIUS,
            "window_source": "reference_B", "shared_window_selection_scalars": shared.as_dict(),
            "shared_candidate_scalars": summarize_e9_stats(rebuilt),
            "scalars": summarize_e9_stats(own) if use_e else own.as_dict(),
            "own_selection_coverage": d7._coverage_report(coverage),
            "pixel_quota_coverage": d7._coverage_report(old_coverage),
            "coverage_definition": "Square-root and pixel quotas use the same candidate errors and ties. "
                                   "Coverage is hypothetical for inactive E.",
            "local_perturbation": candidate_local,
        },
        "e_reference_comparison": _comparison(e_ref, e_trans, objects_e),
        "cross_epoch": cross,
        "reference_comparison": {
            "available": True, "reference": ref, "checkpoint": ref["path"],
            "normal_transitions": transitions, "objects": objects_b.report(),
            "normal_transitions_by_group": {k: transitions[k] for k in GROUP_NAMES},
            "local_perturbation": baseline_local,
            "both_perturbed": d7._both_perturbed(candidate_local, baseline_local),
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
    deterministic_setup()
    torch.use_deterministic_algorithms(True)
    try:
        report = run_diagnostics(args)
    except ToolError as exc:
        print(f"[diagnose_v9] ERROR: {exc}", file=sys.stderr)
        return 2
    write_json_atomic(args.output, report)
    print(f"[diagnose_v9] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
