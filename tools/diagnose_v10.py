#!/usr/bin/env python3
"""Run10 strict-val diagnostics for C10 and its paired training branches."""

from __future__ import annotations

import argparse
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
from diagnose_v5 import (
    DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT, ERROR_SUBTYPE_DEFINITIONS, THRESHOLDS, ToolError,
    add_transitions, build_eval_dataset, canonical_dataset, checkpoint_kind, device_from_arg,
    error_subtypes_from_margin, metrics_from_counts, select_samples,
    write_json_atomic,
)
from diagnose_v8 import PREVIOUS, _net_transitions, _ratio
from models.innovations.ecsr_v7 import interior_mask
from models.innovations.ecsr_v10 import interior_masks, protection_masks
from models.innovations.ictpd_v10 import block_mean, foreground_mean, make_views, region_masks
from models.run7 import deterministic_setup
from models.run10_objects import Components, SMALL_AREA

SCHEMA = "run10-diagnostics-2"
IMPL_VERSION = "run10-evidence-2"
START_GROUPS = ("both_wrong", "both_correct", "candidate_only_correct", "reference_only_correct")
VIEWS = ("normal", "same_source", "photometric", "shift_1px")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="")
    p.add_argument("--run", default="")
    for name in ("reference", "i-reference", "e-reference"):
        p.add_argument(f"--{name}-checkpoint", required=name == "reference")
        p.add_argument(f"--{name}-config", default="")
    p.add_argument("--previous-checkpoint", help="candidate at the preceding fixed epoch")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--project-root", default="")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--num-images", "--subset", type=int, default=256)
    p.add_argument("--seed", "--subset-seed", type=int, default=42)
    p.add_argument("--small-object-threshold-px", type=float, help="override training Q25 for debugging")
    return p


def _checkpoint_info(record, dataset):
    cfg, saved, ckpt, modes = (record[key] for key in ("config", "args", "ckpt", "modes"))
    for source in (cfg, saved):
        if (source.get("impl_version"), source.get("impl_version_num")) != (IMPL_VERSION, 10):
            raise ToolError(f"expected {IMPL_VERSION} in config and checkpoint")
        if source.get("architecture") != "C10" or source.get("protocol") != "strict":
            raise ToolError("Run10 requires C10 and strict validation")
        if canonical_dataset(source["dataset"]) != dataset or source["seed"] != 42:
            raise ToolError("Run10 dataset or seed mismatch")
    arm = {("off", "off"): "B", ("v10_full", "off"): "I",
           ("off", "v10_full"): "E", ("v10_full", "v10_full"): "ALL"}.get(
               (modes["ictpd_mode"], modes["ecsr_mode"]))
    if not arm or modes["router_mode"] != "off":
        raise ToolError("Run10 requires v10_full/off and router_mode=off")
    run = f"Run10_{arm}_{dataset.split('-')[0]}_seed42_strict"
    if cfg["run"] != run or saved["run"] != run:
        raise ToolError(f"expected {run} in both checkpoint and config")
    kind = checkpoint_kind(record["path"]).removeprefix("diagnostic_")
    epoch = int(ckpt["epoch"])
    fixed = {"epoch_010": 10, "epoch_030": 30, "epoch_059": 59, "last": 199}
    if kind != "best" and fixed.get(kind) != epoch:
        raise ToolError(f"invalid Run10 checkpoint {kind} at epoch {epoch}")
    return {
        "path": str(record["path"]), "config_path": str(record["config_path"]),
        "run": run, "arm": arm, "epoch": epoch, "kind": kind, "best_f1": ckpt.get("best_f1"),
        "prefix_best": kind == "best" and epoch < 5, "seed": 42, "architecture": "C10",
        "validation_weights": "ema" if cfg.get("sysu_ema") and epoch >= cfg["sysu_ema"]["start"] else "online",
        "impl_version": IMPL_VERSION, "impl_version_num": 10,
        **{key: modes[key] for key in ("ictpd_mode", "ecsr_mode", "router_mode")},
    }


def _load_models(args, device, dataset):
    def load(path, config):
        path = Path(path)
        cfg = d6._resolve_config_path(config, path, args.output_root)
        record = d6._load_checkpoint(path, cfg, device)
        return record["model"], _checkpoint_info(record, dataset)

    model, info = load(args.checkpoint, args.config)
    if args.run and info["run"] != args.run:
        raise ToolError("requested run differs from candidate checkpoint")
    refs = ("B", "I", "E") if info["arm"] == "ALL" else ("B",)
    current, previous = {"candidate": (model, info)}, {}
    for key in refs:
        prefix = "reference" if key == "B" else key.lower() + "_reference"
        path = getattr(args, prefix + "_checkpoint")
        if not path:
            raise ToolError(f"ALL requires --{prefix.replace('_', '-')}-checkpoint")
        if key == "B" and info["arm"] == "B" and Path(path) == Path(args.checkpoint):
            current[key] = current["candidate"]
        else:
            current[key] = load(path, getattr(args, prefix + "_config"))
        ref = current[key][1]
        if ref["arm"] != key or ref["kind"] != info["kind"]:
            raise ToolError(f"expected Run10 {key} reference of the same checkpoint kind")
    prior_kind = PREVIOUS.get(info["kind"])
    if prior_kind:
        if not args.previous_checkpoint:
            raise ToolError(f"{info['kind']} requires --previous-checkpoint")
        for key, (_, end) in current.items():
            if key == info["arm"]:
                continue
            path = args.previous_checkpoint if key == "candidate" else (
                Path(end["path"]).with_name(f"diagnostic_{prior_kind}.pth"))
            previous[key] = load(path, end["config_path"])
            start = previous[key][1]
            if start["run"] != end["run"] or start["kind"] != prior_kind:
                raise ToolError(f"expected {end['run']} at {prior_kind}")
    return current, previous


class Confidence:
    """One histogram for the probability sweep, reliability and extreme errors."""

    def __init__(self):
        self.counts = np.zeros((2, len(THRESHOLDS) + 1), dtype=np.int64)
        self.probability = np.zeros(self.counts.shape[1], np.float64)
        self.squared = np.zeros(2, np.float64)

    def add(self, probability, mask):
        # Right-closed bins implement the strict p > t rule at every threshold.
        for cls in (0, 1):
            p = probability[mask == cls].numpy()
            bins = np.searchsorted(np.asarray(THRESHOLDS, np.float32), p, side="left")
            n = len(self.probability)
            self.counts[cls] += np.bincount(bins, minlength=n)
            self.probability += np.bincount(bins, weights=p, minlength=n)
            self.squared[cls] += np.square(p - cls).sum(dtype=np.float64)

    def report(self, backbone):
        negatives, positives = self.counts.sum(1).tolist()
        points, reliability = [], []
        tn = fn = 0
        for index, (neg, pos) in enumerate(self.counts.T.tolist()):
            n = neg + pos
            tn, fn = tn + neg, fn + pos
            reliability.append({
                "lower": THRESHOLDS[index - 1] if index else 0,
                "upper": THRESHOLDS[index] if index < len(THRESHOLDS) else 1,
                "pixels": n, "mean_probability": _ratio(float(self.probability[index]), n),
                "foreground_rate": _ratio(pos, n),
            })
            if index < len(THRESHOLDS):
                cm = metrics_from_counts(positives - fn, negatives - tn, fn, tn)
                points.append({"threshold": THRESHOLDS[index], **cm})
        sweep = {"thresholds": list(THRESHOLDS), "default_argmax": backbone, "points": points}
        extreme_fn, extreme_fp = points[0]["fn"], points[-1]["fp"]
        brier = [_ratio(float(s), n) for s, n in zip(self.squared, (negatives, positives))]
        return sweep, {
            "extreme_fn": extreme_fn, "extreme_fp": extreme_fp,
            "extreme_error_rate": _ratio(extreme_fn + extreme_fp, backbone["fn"] + backbone["fp"]),
            "brier_background": brier[0], "brier_foreground": brier[1],
            "balanced_brier": sum(brier) / 2 if None not in brier else None,
            "reliability": reliability,
        }


def _quantiles(values):
    levels = (5, 25, 50, 75, 95)
    numbers = np.percentile(values, levels).tolist() if values.size else [None] * len(levels)
    return dict(zip((f"q{v:02}" for v in levels), numbers))


class Evidence:
    """Report clean and weak-photometric regional decisions on the same GT blocks."""

    def __init__(self):
        self.blocks = {"P": [], "N": [], "Q": []}
        self.samples, self.perturbation, self.clipping = 0, 0., 0.
        self.spectral_delta, self.shadow_images, self.q_pixels = 0., 0, 0

    def add(self, targets, normal, photo, same, stats):
        self.samples += len(normal)
        self.perturbation += float(stats["i10_perturbation"]) * len(normal)
        self.clipping += float(stats["i10_clip_fraction"]) * len(normal)
        self.spectral_delta += float(stats["i10_spectral_delta"]) * len(normal)
        self.shadow_images += int(stats["i10_shadow_n"])
        scores = torch.stack([block_mean(m) for m in (normal, photo, same)])
        pos, neg = targets.regions
        self.blocks["P"].append(scores[:, pos].numpy())
        self.blocks["N"].append(scores[:, neg].numpy())
        pixels = 16 * block_mean(targets.gt)
        q = (pixels > 0) & ~pos
        self.q_pixels += int(pixels[q].sum())
        sparse = torch.stack([foreground_mean(m, targets.gt) for m in (normal, photo, same)])
        self.blocks["Q"].append(sparse[:, q].numpy())

    def report(self):
        out = {"perturbation": self.perturbation / self.samples,
               "clip_fraction": self.clipping / self.samples,
               "spectral_delta": self.spectral_delta / self.samples, "shadow_images": self.shadow_images}
        for name, rows in self.blocks.items():
            s, sp, n = np.concatenate(rows, axis=1)
            lo, hi = np.minimum(s, sp), np.maximum(s, sp)
            wrong = (lo > 0) if name == "N" else (hi <= 0)
            total = len(s)
            out[name] = {
                "blocks": total, "L": _quantiles(lo), "V": _quantiles(hi), "n": _quantiles(n),
                "gap_ge_2_rate": _ratio(int((lo - n >= 2).sum()), total),
                "both_wrong": int(wrong.sum()), "both_wrong_rate": _ratio(int(wrong.sum()), total),
                "same_source_fp_rate": _ratio(int((n > 0).sum()), total),
            }
        out["Q"]["foreground_pixels"] = self.q_pixels
        return out


def _expanded(blocks):
    return blocks.repeat_interleave(4, -2).repeat_interleave(4, -1)


def _origin_groups(hit, ref_hit):
    return dict(zip(START_GROUPS, (~hit & ~ref_hit, hit & ref_hit, hit & ~ref_hit, ~hit & ref_hit)))


class Targets:
    """Reuse GT neighborhoods and component labels across all predictions of a batch."""

    def __init__(self, mask, threshold):
        self.mask, self.gt, self.valid = mask, mask == 1, mask != 255
        self.regions = region_masks(mask)
        self.components = [Components(m, threshold) for m in mask.numpy()]
        self.interior = interior_mask(self.gt)
        self.touch, self.near = (d6._dilate(self.gt, radius) for radius in (1, 4))
        self.empty = ~self.gt.any((-2, -1), keepdim=True)
        self.positive = _expanded(self.regions[0]).numpy()
        self.tiny = []
        for obj, positives in zip(self.components, self.positive):
            self.tiny.append(obj.exists & (obj.area < 12) & (obj.hits(positives) == 0))

    def errors(self, pred):
        fn, fp = self.gt & ~pred, (self.mask == 0) & pred
        return {
            "fn_interior": fn & self.interior, "fn_edge": fn & ~self.interior,
            "fp_near": fp & self.near, "fp_far": fp & ~self.near,
            "fp_1px": fp & self.touch, "fp_2_4px": fp & self.near & ~self.touch,
            "fp_empty": fp & self.empty,
        }

    def detail_groups(self, base):
        q, labeled = block_mean(self.gt), block_mean(self.valid) == 1
        pure = (q == 0) | (q == 1)
        groups = {
            "pure": _expanded(pure & labeled), "mixed": _expanded(~pure & labeled),
            "interior": self.interior, "edge": self.gt & ~self.interior,
            "background_1px": ~self.gt & self.touch,
            "background_2_4px": self.near & ~self.touch,
            "far_background": ~self.near, "empty": self.empty,
        }
        rows, cols = self.gt.shape[-2:]
        phase = (torch.arange(rows)[:, None] % 4) * 4 + torch.arange(cols) % 4
        groups.update({f"phase_{i}_{j}": phase == 4 * i + j for i in range(4) for j in range(4)})
        for i, obj in enumerate(self.components):
            for key, ids in obj.groups(obj.hits(base[i].numpy())).items():
                if key not in groups:
                    groups[key] = torch.zeros_like(base)
                if ids.any():
                    groups[key][i] = torch.from_numpy(ids[obj.labels] | obj.band(ids))
        return groups


class ObjectPairs:
    """Count object gains and losses on fixed GT components for two predictions."""

    def __init__(self):
        self.rows = {}

    def add(self, targets, base, candidate, starts=None):
        for i, obj in enumerate(targets.components):
            left, right = base[i].numpy(), candidate[i].numpy()
            a, b = obj.hits(left), obj.hits(right)
            groups = {"all": obj.exists, "small": obj.small, "lt12_without_P": targets.tiny[i]}
            if starts is not None:
                hits = [obj.hits(p[i].numpy()) > 0 for p in starts]
                groups.update(_origin_groups(*hits))
            for key, ids in groups.items():
                ids = ids & obj.exists
                found, lost = ids & (a == 0) & (b > 0), ids & (a > 0) & (b == 0)
                row = self.rows.setdefault(key, Counter())
                common = ids & (a > 0) & (b > 0)
                inside = targets.interior[i].numpy() & common[obj.labels]
                row.update(objects=int(ids.sum()), area_px=int(obj.area[ids].sum()),
                           recovered_objects=int(found.sum()), new_whole_misses=int(lost.sum()),
                           recovered_object_area_px=int(obj.area[found].sum()),
                           new_missed_area_px=int(obj.area[lost].sum()),
                           common_hit_objects=int(common.sum()), common_interior_px=int(inside.sum()))
                band = obj.band(ids) if ids.any() else None
                for role, hits, pred in (("reference", a, left), ("candidate", b, right)):
                    missed = ids & (hits == 0)
                    row[role + "_whole_misses"] += int(missed.sum())
                    row[role + "_missed_area_px"] += int(obj.area[missed].sum())
                    row[role + "_tp"] += int(hits[ids].sum())
                    row[role + "_common_interior_fn"] += int((inside & ~pred).sum())
                    row[role + "_band_fp"] += int((band & pred).sum()) if band is not None else 0

    def report(self):
        return {key: {
            **row, "net_objects_recovered": row["recovered_objects"] - row["new_whole_misses"],
            "candidate_recall": _ratio(row["candidate_tp"], row["area_px"]),
            "reference_recall": _ratio(row["reference_tp"], row["area_px"]),
        } for key, row in self.rows.items()}


def _add_flips(rows, targets, base, pred, groups):
    # The bits (GT, base, final) identify all eight outcomes in one pass per mask.
    codes = targets.gt.numpy().astype(np.uint8) << 2
    codes |= base.numpy().astype(np.uint8) << 1
    codes |= pred.numpy()
    valid = targets.valid.numpy()
    batch = {}
    for key, mask in {"global": targets.valid, **groups}.items():
        counts = np.bincount(codes[valid & mask.numpy()], minlength=8)
        tn, new_fp, fixed_fp, fp, fn, fixed_fn, new_fn, tp = counts.tolist()
        batch[key] = {
            "base_tp": tp + new_fn, "base_fp": fp + fixed_fp,
            "base_fn": fn + fixed_fn, "base_tn": tn + new_fp,
            "fn_to_tp": fixed_fn, "tp_to_fn": new_fn, "fp_to_tn": fixed_fp, "tn_to_fp": new_fp,
        }
    add_transitions(rows, batch)


class Comparison:
    def __init__(self):
        self.rows, self.objects = {}, ObjectPairs()

    def add(self, targets, base, pred, groups=None):
        _add_flips(self.rows, targets, base, pred, targets.errors(base) if groups is None else groups)
        self.objects.add(targets, base, pred)

    def report(self, reference):
        transitions = _net_transitions(self.rows)
        summary = transitions["global"]
        return {
            "available": True, "reference": reference, "normal_transitions": transitions,
            "objects": self.objects.report(), "net_fn_recovered": summary["net_fn_recovered"],
            "net_fp_removed": summary["net_fp_removed"],
        }


class PairedInterval:
    """Compare both arms through time and against each other on identical start pixels."""

    def __init__(self):
        self.endpoint, self.candidate, self.reference = {}, {}, {}
        self.objects = ObjectPairs()

    def add(self, targets, start, ref_start, end, ref_end):
        groups = _origin_groups(start == targets.gt, ref_start == targets.gt)
        _add_flips(self.endpoint, targets, ref_end, end, groups)
        _add_flips(self.candidate, targets, start, end, groups)
        _add_flips(self.reference, targets, ref_start, ref_end, groups)
        self.objects.add(targets, ref_end, end, starts=(start, ref_start))

    def report(self, start_ref, end_ref):
        return {
            "start_reference": start_ref, "end_reference": end_ref,
            "transitions": _net_transitions(self.endpoint),
            "candidate_transitions": _net_transitions(self.candidate),
            "reference_transitions": _net_transitions(self.reference),
            "objects": self.objects.report(),
        }


class Structure:
    """Enumerate each valid undirected edge once and count flips at unique endpoints."""

    def __init__(self):
        self.counts = {"within_block": Counter(), "cross_block": Counter()}
        self.max_block_mean = {"pure": 0., "mixed": 0.}

    def add(self, targets, b, r, margin, groups):
        mean = block_mean(r).abs()
        for name in self.max_block_mean:
            values = mean[groups[name][:, ::4, ::4]]
            if values.numel():
                self.max_block_mean[name] = max(self.max_block_mean[name], float(values.max()))
        for name in self.counts:
            groups[name] = torch.zeros_like(targets.gt)
        for axis in (1, 2):
            gt, valid, region, final = (x.transpose(axis, 2) for x in (targets.gt, targets.valid, b, margin))
            same = gt[..., :-1] == gt[..., 1:]
            edges = ~same & valid[..., :-1] & valid[..., 1:]
            seams = torch.arange(1, gt.shape[-1]) % 4 == 0
            for name, edge in (("within_block", edges & ~seams), ("cross_block", edges & seams)):
                pixels = groups[name].transpose(axis, 2)
                pixels[..., :-1] |= edge
                pixels[..., 1:] |= edge
                row = self.counts[name]
                row["edges"] += int(edge.sum())
                fg_left = gt[..., :-1][edge]
                correct = []
                for role, scores in (("region", region), ("final", final)):
                    left, right = scores[..., :-1][edge], scores[..., 1:][edge]
                    pos = torch.where(fg_left, left, right)
                    neg = torch.where(fg_left, right, left)
                    correct.append((pos > 0) & (neg <= 0))
                    row[role + "_both_correct"] += int(correct[-1].sum())
                    row[role + "_gap_ge_2"] += int((pos - neg >= 2).sum())
                row["repaired"] += int((~correct[0] & correct[1]).sum())
                row["damaged"] += int((correct[0] & ~correct[1]).sum())
        has_edge = (groups["within_block"] | groups["cross_block"]).any((1, 2))
        groups["protect_pos"], groups["protect_neg"] = protection_masks(
            b, interior_masks(targets.mask), has_edge)

    def report(self):
        return {**self.counts, "max_abs_block_mean_r": self.max_block_mean}


def _confusion(pred, gt, valid):
    return np.asarray([int(x.sum()) for x in (
        valid & gt & pred, valid & ~gt & pred, valid & gt & ~pred, valid & ~gt & ~pred)])


class Views:
    def __init__(self):
        self.counts = {k: np.zeros(4, dtype=np.int64) for k in VIEWS}
        self.both_wrong, self.flips = Counter(), Counter()

    def add(self, targets, predictions):
        clean = predictions["normal"]
        for name, pred in predictions.items():
            valid, gt = targets.valid, targets.gt
            if name == "same_source":
                gt = torch.zeros_like(gt)
            if name == "shift_1px":
                valid = valid.clone()
                valid[..., 0] = False
                valid[..., 1:] &= targets.valid[..., :-1]
            self.counts[name] += _confusion(pred, gt, valid)
            self.flips[name] += int((valid & (pred != clean)).sum())
            self.both_wrong[name] += int((valid & (pred != gt) & (clean != targets.gt)).sum())

    def report(self):
        return {name: {
            "metrics": metrics_from_counts(*cm), "pixels": int(cm.sum()),
            "flips": self.flips[name], "flip_rate": _ratio(self.flips[name], int(cm.sum())),
            "both_wrong": self.both_wrong[name],
            "both_wrong_rate": _ratio(self.both_wrong[name], int(cm.sum())),
        } for name, cm in self.counts.items()}


def _evaluate_views(model, pairs):
    predictions, regions = {}, {}
    for key, pair in pairs.items():
        output, b, r = model.forward_c10(*pair)
        m = (output[:, 1] - output[:, 0]).cpu()
        predictions[key] = m > 0
        if key != "shift_1px":
            regions[key] = b.cpu()
        if key == "normal":
            margin, residual = m, r.cpu()
    return predictions, regions, margin, residual


def _component_summary(rows, role, threshold):
    all_objects, small = rows["all"], rows["small"]
    values = {
        "components_total": all_objects["objects"], "total_area_px": all_objects["area_px"],
        "components_missed": all_objects[f"{role}_whole_misses"],
        "missed_area_px": all_objects[f"{role}_missed_area_px"],
        "components_small_total": small["objects"], "small_area_px_total": small["area_px"],
        "components_small_missed": small[f"{role}_whole_misses"],
        "small_missed_area_px": small[f"{role}_missed_area_px"],
    }
    return d6._finalize_components(values, threshold["threshold_px"], threshold)


@torch.no_grad()
def run_diagnostics(args):
    started = time.perf_counter()
    if args.split != "val":
        raise ToolError("Run10 diagnostics only allow --split val")
    if args.batch_size <= 0 or args.workers < 0 or args.num_images <= 0:
        raise ToolError("positive batch and sample sizes and nonnegative workers required")
    dataset = canonical_dataset(args.dataset)
    if dataset not in SMALL_AREA:
        raise ToolError("Run10 requires LEVIR, SYSU, WHU or CDD")
    device = device_from_arg(args.device)
    amp = device.type == "cuda" and not args.no_amp
    current, previous = _load_models(args, device, dataset)
    model, info = current["candidate"]
    threshold = {
        "source": "cli" if args.small_object_threshold_px else "train_component_areas",
        "dataset": dataset, "split": "train", "percentile": None if args.small_object_threshold_px else 25.,
        "threshold_px": args.small_object_threshold_px or SMALL_AREA[dataset],
        "definition": d6.SMALL_OBJECT_DEFINITION,
    }
    data = build_eval_dataset(args.data_root, dataset)
    indices, names, _, full = select_samples(data.records, args.num_images, args.seed)
    loader = DataLoader(Subset(data, indices), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=amp)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    views = {k: Views() for k in current}
    references = {k: Comparison() for k in current if k != "candidate"}
    paired = {k: PairedInterval() for k in references if k in previous}
    cross, detail = Comparison(), Comparison()
    evidence, structure, confidence = Evidence(), Structure(), Confidence()
    subtypes, errors = Counter(), Counter()
    empty = {k: d6._new_empty_acc() for k in ("candidate", "reference")}
    photos = {k: {} for k in empty}
    region_counts = np.zeros(4, dtype=np.int64)

    for t1, t2, mask, _ in loader:
        targets = Targets(mask, threshold["threshold_px"])
        t1, t2 = t1.to(device), t2.to(device)
        a, other, ap, _, stats = make_views(t1, t2, generator)
        shifted = torch.cat((t2[..., :1], t2[..., :-1]), dim=-1)
        pairs = {"normal": (t1, t2), "photometric": (ap, other),
                 "same_source": (a, ap), "shift_1px": (t1, shifted)}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            candidate, scores, margin, residual = _evaluate_views(model, pairs)
            end = {"candidate": candidate}
            for key in references:
                ref_model = current[key][0]
                end[key] = candidate if ref_model is model else _evaluate_views(ref_model, pairs)[0]
            start = {key: net.forward_c10(t1, t2)[0].argmax(1).bool().cpu()
                     for key, (net, _) in previous.items()}

        for key, predictions in end.items():
            views[key].add(targets, predictions)
        pred, b = candidate["normal"], scores["normal"]
        region_counts += _confusion(b > 0, targets.gt, targets.valid)
        confidence.add(margin.sigmoid(), mask)
        evidence.add(targets, b, scores["photometric"], scores["same_source"], stats)
        groups = targets.detail_groups(b > 0)
        structure.add(targets, b, residual, margin, groups)
        detail.add(targets, b > 0, pred, groups)
        subtypes.update(error_subtypes_from_margin(margin, mask))
        errors.update({k: int(v.sum()) for k, v in targets.errors(pred).items()})

        for role, key in (("candidate", "candidate"), ("reference", "B")):
            normal = end[key]["normal"]
            d6._accumulate_empty(empty[role], targets.gt, normal, targets.valid)
            _add_flips(photos[role], targets, normal, end[key]["photometric"], targets.errors(normal))
        for key, comparison in references.items():
            comparison.add(targets, end[key]["normal"], pred)
        if previous:
            cross.add(targets, start["candidate"], pred)
            for key, interval in paired.items():
                interval.add(targets, start["candidate"], start[key], pred, end[key]["normal"])

    measurements = views["candidate"].report()
    backbone = measurements["normal"]["metrics"]
    sweep, calibration = confidence.report(backbone)
    comparisons = {}
    for key, section in (("B", "reference"), ("I", "i_reference"), ("E", "e_reference")):
        row = {"available": False}
        if key in references:
            row = references[key].report(current[key][1])
            row["views"] = views[key].report()
        comparisons[section + "_comparison"] = row
    baseline = comparisons["reference_comparison"]
    if info["arm"] == "B":
        row = baseline["normal_transitions"]["global"]
        if any(row[k] for k in ("fn_to_tp", "tp_to_fn", "fp_to_tn", "tn_to_fp")):
            raise ToolError("nonzero normal transitions for B versus itself")
    temporal = cross.report(previous["candidate"][1]) if previous else {"available": False}
    temporal["paired"] = {key: interval.report(previous[key][1], current[key][1])
                          for key, interval in paired.items()}
    active = 5 <= info["epoch"] < 120
    return {
        "schema": SCHEMA, "tool_version": "diagnose_v10-2",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "run": info["run"], "dataset": dataset, "split": "val", "checkpoint": info,
        "config": {
            **{key: info[key] for key in ("architecture", "impl_version", "impl_version_num", "seed",
                                          "router_mode", "ictpd_mode", "ecsr_mode")},
            "batch_size": args.batch_size,
        },
        "diagnostic_protocol": {
            "amp": "bf16_autocast" if amp else "fp32", "matching_kind": True,
            "same_source": "A vs A' with all valid pixels labeled background",
            "photometric": "A' vs B with global gain, bias, RGB gains and optional local shadow",
            "Q": "non-P cells with foreground, scores averaged over GT foreground pixels only",
            "protection": "correct b away from class boundaries in images with a valid edge",
            "shift_1px": "T2 shifted right by one pixel, excluded first column and invalid overlap",
            "both_wrong": "normal and perturbed incorrect on their respective targets / valid pixels",
            "object_groups": "region hit status, GT pixels and 4 px exterior band per group",
            "paired_transitions": "reference end to candidate end on common start partitions",
            "confidence_bins": "[0,0.05], (0.05,0.10], ..., (0.95,1]",
        },
        "subset": {"size": len(indices), "seed": args.seed, "indices": indices, "names": names,
                   "is_full_val": full, "mode": "full" if full else "subset", "num_batches": len(loader)},
        "backbone": backbone, "region": metrics_from_counts(*region_counts),
        "detail_transitions": _net_transitions(detail.rows), "detail_objects": detail.objects.report(),
        "views": measurements, "threshold_sweep": sweep, "confidence": calibration,
        "error_groups": {**errors, "valid_pixels": int(region_counts.sum()),
                         "total_error_pixels": backbone["fn"] + backbone["fp"]},
        "error_subtypes": {**subtypes, "definitions": ERROR_SUBTYPE_DEFINITIONS},
        "ictpd_v10": {"mode": info["ictpd_mode"], "active_at_checkpoint": active and info["ictpd_mode"] != "off",
                      **evidence.report()},
        "ecsr_v10": {"mode": info["ecsr_mode"], "active_at_checkpoint": active and info["ecsr_mode"] != "off",
                     **structure.report()},
        **comparisons, "cross_epoch": temporal,
        "photometric_perturbation": {
            "available": True, **{role: _net_transitions(rows) for role, rows in photos.items()},
        },
        "special_error_analysis": {
            "empty_images": {role: d6._finalize_empty(row) for role, row in empty.items()},
            "small_objects": {
                "threshold_info": threshold,
                **{role: _component_summary(baseline["objects"], role, threshold) for role in empty},
            },
        },
        "errors": [], "warnings": [],
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    deterministic_setup()
    torch.use_deterministic_algorithms(True)
    try:
        report = run_diagnostics(args)
    except ToolError as exc:
        print(f"[diagnose_v10] ERROR: {exc}", file=sys.stderr)
        return 2
    write_json_atomic(args.output, report)
    print(f"[diagnose_v10] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
