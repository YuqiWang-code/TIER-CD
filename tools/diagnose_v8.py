#!/usr/bin/env python3
"""Paired Run8 validation diagnostics on the fixed 256-image subset.

A checkpoint is compared with B of the same kind. Both use B's windows for
perturbation measurements. Coverage uses the candidate's own windows.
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
from diagnose_v4 import binary_confusion_from_logits
from diagnose_v5 import (
    ERROR_SUBTYPE_DEFINITIONS, ToolError, _gt_component_labels,
    add_transitions, build_eval_dataset, canonical_dataset,
    checkpoint_kind, device_from_arg, encode_forward, finalize_transitions,
    metrics_from_counts, photometric, select_samples, transitions_from_masks,
    write_json_atomic,
)
from models.innovations.common import InnovationStats
from models.innovations.ecsr_v5 import _grid_to_pixels
from models.innovations.ecsr_v7 import ECSRV7, GROUP_NAMES, interior_mask
from models.innovations.ecsr_v8 import ECSRV8, summarize_e8_stats
from models.innovations.ictpd_v8 import summarize_i8_stats
from models.run7 import deterministic_setup

SCHEMA = "run8-diagnostics-1"
TOOL_VERSION = "diagnose_v8-2"
IMPL_VERSION = "run8-evidence-2"
PREVIOUS = {"epoch_030": "epoch_010", "epoch_059": "epoch_030", "last": "epoch_059"}


def build_parser():
    parser = d6.build_parser()
    parser.description = "Run8 paired diagnostics on val with a matching B checkpoint."
    parser.add_argument("--e-reference-checkpoint", help="matching E checkpoint for ALL")
    parser.add_argument("--e-reference-config", default="", help="config.json of the E reference")
    parser.add_argument("--previous-checkpoint", help="same arm at the previous fixed diagnostic epoch")
    return parser


def _checkpoint_info(record, dataset):
    cfg, saved, ckpt = record["config"], record["args"], record["ckpt"]
    modes = record["modes"]
    for version in (cfg.get("impl_version"), saved.get("impl_version")):
        if version != IMPL_VERSION:
            raise ToolError(f"expected {IMPL_VERSION} in config and checkpoint, got {version!r}")
    if modes["router_mode"] != "off" or any(
        modes[k] not in ("off", "v8_full") for k in ("ictpd_mode", "ecsr_mode")
    ):
        raise ToolError("Run8 requires router_mode=off and v8_full/off auxiliary modes")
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
            raise ToolError("Run8 diagnostics require strict validation")
    arm = {("off", "off"): "B", ("v8_full", "off"): "I",
           ("off", "v8_full"): "E", ("v8_full", "v8_full"): "ALL"}[
        modes["ictpd_mode"], modes["ecsr_mode"]]
    if run != f"Run8_{arm}_{dataset.split('-')[0]}_seed{seed}_strict":
        raise ToolError("Run8 run name does not match dataset, modes and seed")
    kind = checkpoint_kind(record["path"]).removeprefix("diagnostic_")
    epoch = int(ckpt["epoch"])
    if kind not in ("best", "last", "epoch_010", "epoch_030", "epoch_059"):
        raise ToolError(f"unknown Run8 checkpoint kind {kind!r}")
    if kind == "last" and epoch != 199:
        raise ToolError("Run8 last must contain epoch 199")
    if kind.startswith("epoch_") and kind != f"epoch_{epoch:03d}":
        raise ToolError(f"checkpoint {kind} contains epoch {epoch}")
    return {
        "path": str(record["path"]), "config_path": str(record["config_path"]),
        "run": run, "arm": arm, "kind": kind, "epoch": epoch, "best_f1": ckpt.get("best_f1"),
        "prefix_best": bool(ckpt.get("prefix_best") or (kind == "best" and epoch < 5)),
        "impl_version": IMPL_VERSION, "impl_version_num": 8,
        "seed": seed,
        **{k: modes[k] for k in ("ictpd_mode", "ecsr_mode", "router_mode")},
    }


def _validate_pair(candidate, reference, arm="B"):
    if reference["arm"] != arm:
        raise ToolError(f"expected Run8 {arm} reference")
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
    return model, info, baseline, ref, e_model, e_ref, previous, prior


def _ratio(num, den):
    return num / den if den else None


def _net_transitions(acc):
    rows = finalize_transitions(acc)
    for row in rows.values():
        row["pixels"] = sum(row["base_" + k] for k in ("tp", "tn", "fp", "fn"))
        row["net_fn_recovered"] = row["fn_to_tp"] - row["tp_to_fn"]
        row["net_fp_removed"] = row["fp_to_tn"] - row["tn_to_fp"]
    return rows


def _regions(state):
    selected = state["selected"].any(1).cpu()
    region = state["intervention_region"].cpu()
    return {"selected_errors": selected, "region_remainder": region & ~selected,
            "outside_region": ~region}


class ObjectPairs:
    """Use fixed GT labels for both sides, even when a whole miss becomes a partial hit."""

    def __init__(self):
        self.groups = {name: Counter() for name in ("all", "small", "reserved_small")}

    def add(self, gt, valid, base, candidate, reserved, threshold):
        core = interior_mask(gt).numpy()
        for i, y in enumerate(gt.numpy()):
            labels, n = _gt_component_labels(y)
            size = np.bincount(labels.ravel(), minlength=n + 1)
            exists = np.arange(n + 1) > 0
            small = exists & (size <= threshold)
            touched = np.bincount(labels[reserved[i].numpy()], minlength=n + 1) > 0
            a, b = base[i].numpy(), candidate[i].numpy()
            ha = np.bincount(labels[a], minlength=n + 1)
            hb = np.bincount(labels[b], minlength=n + 1)
            for key, ids in (("all", exists), ("small", small), ("reserved_small", small & touched)):
                out = self.groups[key]
                found = ids & (ha == 0) & (hb > 0)
                lost = ids & (ha > 0) & (hb == 0)
                common = ids & (ha > 0) & (hb > 0)
                out["objects"] += int(ids.sum())
                out["area_px"] += int(size[ids].sum())
                out["recovered_objects"] += int(found.sum())
                out["new_whole_misses"] += int(lost.sum())
                out["recovered_object_area_px"] += int(size[found].sum())
                out["new_missed_area_px"] += int(size[lost].sum())
                out["common_hit_objects"] += int(common.sum())
                interior = core[i] & common[labels]
                out["common_interior_px"] += int(interior.sum())
                # Do not count another GT component in a small object's exterior band.
                band = d6._dilate(torch.from_numpy(ids[labels])[None], 4)[0].numpy()
                band &= ~y & valid[i].numpy()
                for side, hits, pred in (("reference", ha, a), ("candidate", hb, b)):
                    missed = ids & (hits == 0)
                    out[side + "_whole_misses"] += int(missed.sum())
                    out[side + "_missed_area_px"] += int(size[missed].sum())
                    out[side + "_tp"] += int(hits[ids].sum())
                    out[side + "_band_fp"] += int((band & pred).sum())
                    out[side + "_common_interior_fn"] += int((interior & ~pred).sum())

    def report(self):
        return {key: {**row, **{
            side + "_recall": _ratio(row[side + "_tp"], row["area_px"])
            for side in ("reference", "candidate")
        }} for key, row in self.groups.items()}


def _reserved(state):
    return _grid_to_pixels(state["reserved"], state["pred"].shape[-2:]).bool().cpu()


def _add_coverage(acc, gt, pred, state, area):
    d7._add_coverage(acc, gt, pred, state, area)
    errors = state["groups"].sum(dim=(0, 2, 3)).tolist()
    selected = state["selected"].sum(dim=(0, 2, 3)).tolist()
    for name, n, kept in zip(GROUP_NAMES, errors, selected):
        acc[name] += n
        acc[name + "_selected"] += kept


class SupportComparison:
    """Freeze error type, absolute margin and teacher signal at the start of each interval."""

    def __init__(self):
        self.bins = {}
        self.neighborhoods = {}

    def add(self, main, state, signals, subtract_e, next_pred=None):
        valid, gt = state["valid"], state["y"]

        def track_region(key, support):
            region = d6._dilate(support, 4)
            add_transitions(self.neighborhoods.setdefault(key, {}), transitions_from_masks(
                state["pred"], next_pred, valid, gt, {"inside": region, "outside": ~region}
            ))

        margin = d6._margin(main).abs()
        bands = {"lt1": margin < 1, "1_to_2": (margin >= 1) & (margin < 2), "ge2": margin >= 2}
        for name, maps in signals.items():
            union = torch.zeros_like(valid)
            for idx, g in enumerate((0, 3)):
                eligible = state["groups"][:, g]
                remaining = eligible & ~state["selected"][:, g] if subtract_e else eligible
                raw = eligible & (maps[idx] > 0)
                residual = raw & remaining
                union |= residual
                for label, band in bands.items():
                    key = f"{name}/{GROUP_NAMES[g]}/{label}"
                    row = self.bins.setdefault(key, Counter())
                    support = residual & band
                    row["eligible"] += int((eligible & band).sum())
                    row["remaining_eligible"] += int((remaining & band).sum())
                    row["positive"] += int((raw & band).sum())
                    row["residual"] += int(support.sum())
                    # The zero control has members but no evidence mass.
                    row["residual_mass"] += 0. if name == "zero" else float((maps[idx] * support).sum())
                    if next_pred is not None:
                        row["corrected"] += int((support & (next_pred == gt)).sum())
                        track_region(key, support)
            if next_pred is not None:
                # Recompute the union because neighborhoods of different bins may overlap.
                track_region(name, union)

    def report(self):
        bins = {}
        for key, row in self.bins.items():
            bins[key] = {
                **row, "raw_coverage": _ratio(row["positive"], row["eligible"]),
                "residual_coverage": _ratio(row["residual"], row["eligible"]),
                "conditional_coverage": _ratio(row["residual"], row["remaining_eligible"]),
            }
            if "corrected" in row:
                bins[key]["correction_rate"] = _ratio(row["corrected"], row["residual"])
        return {"bins": bins, "neighborhoods": {
            name: _net_transitions(trans) for name, trans in self.neighborhoods.items()
        }}


def _teacher(model, clean, t1, t2, photo, mask):
    features = d6.clean_and_view_features_v6(model, t1, t2, *photo)
    _, _, stats, evidence = model.ictpd.teacher_evidence(
        t1, t2, *clean[:2], *features, mask, mode="v8_full")
    return stats, evidence


def _signals(teacher, mask, evidence):
    old = tuple(x[:, 0] for x in teacher.conflict_maps(mask, evidence))
    fn, fp = (x[:, 0] for x in teacher.support_maps(mask, evidence))
    zero = (fn == 0) & (fp == 0)
    return {"i7": old, "support": (fn, fp), "opposite": (fp, fn), "zero": (zero, zero)}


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
        _, student = teacher.student_loss(main, mask, maps, selected=selected)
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
            self.flips[name].append((evidence_n, normal, perturbed[far].numpy()))

    def report(self, info, teacher):
        available = bool(self.strata)
        stats = summarize_i8_stats(self.stats) if available else {}
        weights = {}
        if available:
            for group, side in (("fn_interior", "fn"), ("fp_far", "fp")):
                prefix = f"i8_{side}_"
                weights[group] = {k[len(prefix):]: v for k, v in stats.items() if k.startswith(prefix)}
        return {
            "available": available, "mode": info["ictpd_mode"],
            "student_active_at_checkpoint": info["ictpd_mode"] == "v8_full" and 10 <= info["epoch"] < 60,
            "scalars": stats, "reference_state": teacher.reference_state() if available else None,
            "evidence_strata": {
                "available": available, "student_weighting": weights,
                "regions": {k: d6._finalize_stratum(x) for k, x in self.strata.items()},
                "support_comparison": self.support.report(),
                "n_background_flip": d7._n_background_flip(self.flips["independent"]),
                "n_background_flip_same_view": d7._n_background_flip(self.flips["same"]),
            },
        }


def _comparison(reference, transitions, objects):
    if reference is None:
        return {"available": False}
    return {"available": True, "reference": reference,
            "normal_transitions": _net_transitions(transitions), "objects": objects.report()}


@torch.no_grad()
def run_diagnostics(args):
    started = time.perf_counter()
    if args.split != "val":
        raise ToolError("Run8 diagnostics only allow --split val")
    if args.batch_size <= 0 or args.workers < 0 or args.num_images <= 0:
        raise ToolError("positive batch size and subset size and nonnegative workers required")
    if not args.reference_checkpoint:
        raise ToolError("Run8 requires --reference-checkpoint")
    device = device_from_arg(args.device)
    amp = device.type == "cuda" and not args.no_amp
    dataset = canonical_dataset(args.dataset)
    model, info, baseline, ref, e_model, e_ref, previous, prior = _load_models(args, device, dataset)
    use_i = info["ictpd_mode"] == "v8_full" and info["epoch"] >= 10 and not args.no_photometric
    use_e = info["ecsr_mode"] == "v8_full" and info["epoch"] >= 5
    threshold = d6._resolve_small_object_threshold(args)
    area = threshold["threshold_px"]
    data = build_eval_dataset(args.data_root, args.dataset, "val", args.limit, 256)
    indices, _, fingerprint, full = select_samples(data.records, args.num_images, args.seed)
    loader = DataLoader(
        Subset(data, indices), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=amp,
    )

    selector, old_selector = ECSRV8(), ECSRV7()
    normal, e_trans, temporal = {}, {}, {}
    objects_b, objects_e, objects_prior = ObjectPairs(), ObjectPairs(), ObjectPairs()
    prior_support = SupportComparison()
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
            # Replay exactly B's directional windows, but count this model's own errors in them.
            common = selector.on_windows(main, mask, bstate)
            replay = model._v6_replay_logits(*candidate[:3], mask, common)
            breplay = baseline._v6_replay_logits(*reference[:3], mask, bstate)
            _, shared_repair = selector.region_loss((main, replay["plus"], replay["minus"]), mask, common)
            rebuilt.update({**selector.select_stats(common), **shared_repair})
            shared.update(selector.select_stats(bstate))
            own_stats = selector.select_stats(state)
            if use_e:
                views = model._v6_replay_logits(*candidate[:3], mask, state)
                _, stats = selector.region_loss((main, views["plus"], views["minus"]), mask, state)
                own_stats.update(stats)
            own.update(own_stats)
            ph_pred = {}
            if not args.no_photometric:
                photo = photo_pair(211)
                ph_pred["candidate"] = d7._foreground(encode_forward(model, *photo)[-1])
                ph_pred["reference"] = d7._foreground(encode_forward(baseline, *photo)[-1])
                if use_i:
                    teacher_stats, maps = _teacher(model, candidate, t1, t2, photo, mask)
                    independent = d7._foreground(encode_forward(model, *photo_pair(307))[-1])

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
                if use_i:
                    _, prior_maps = _teacher(previous, origin, t1, t2, photo, mask)
                    signs = _signals(previous.ictpd, mask, prior_maps)
                    prior_support.add(origin[-1], ostate, signs, use_e, state["pred"])

        margin = d6._margin(main).cpu()
        groups, bgroups = d7._groups(state), d7._groups(bstate)
        group_counts.update({key: int(value.sum()) for key, value in groups.items()})
        subtypes.update(d6.error_subtypes_from_margin(margin, cpu_mask))
        objects_b.add(gt, valid, bpred, pred, _reserved(bstate), area)
        _add_coverage(coverage, gt, pred, state, area)
        _add_coverage(old_coverage, gt, pred, old, area)
        if use_i:
            evidence.add(model, mask, main, state, use_e, teacher_stats, maps, ph_pred["candidate"], independent)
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
    ictpd = evidence.report(info, getattr(model, "ictpd", None))
    return {
        "elapsed_seconds": time.perf_counter() - started,
        "schema": SCHEMA, "tool_version": TOOL_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run": info["run"], "dataset": dataset, "split": "val",
        "diagnostic_protocol": {
            "reference_checkpoint_required": True, "matching_kind": True,
            "window_source": "reference_B", "shared_windows_for_all_models": True,
            "independent_n_view": use_i,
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
        "ictpd_v8": ictpd,
        "ecsr_v8": {
            "available": use_e, "mode": info["ecsr_mode"],
            "student_active_at_checkpoint": use_e and info["epoch"] < 60,
            "strength": d6.INTERVENTION_STRENGTH, "protect_radius": d6.PROTECT_RADIUS,
            "window_source": "reference_B", "shared_window_selection_scalars": shared.as_dict(),
            "shared_candidate_scalars": summarize_e8_stats(rebuilt),
            "scalars": summarize_e8_stats(own) if use_e else own.as_dict(),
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
        print(f"[diagnose_v8] ERROR: {exc}", file=sys.stderr)
        return 2
    write_json_atomic(args.output, report)
    print(f"[diagnose_v8] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
