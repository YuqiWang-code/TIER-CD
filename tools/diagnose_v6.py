#!/usr/bin/env python3
"""Run6 fixed-validation diagnostics (schema: run6-diagnostics-1).

Run6 diagnostics measure the two-by-two evidence-decoupling design:

* binary metrics recomputed from full TP/FP/FN/TN with the argmax rule;
* a separate probability-threshold sweep (0.05..0.95) kept next to argmax metrics;
* the Run6 four error groups (fn_struct, fn_rest, fp_near, fp_far) and the
  Run5-style error subtypes (whole-block miss, interior miss, boundary spill,
  far-background false positives);
* ECSRV6 selection coverage, regional loss scalars, and same-image pixel
  transitions for the fixed +20% / -20% local difference replays;
* ICTPDV6 evidence scalars (C/V/N per-scale means, q50/q90, image-grid
  histograms) and the fixed photometric view transitions;
* optional reference-checkpoint comparison (e.g. every arm against B) sharing
  the candidate's intervention windows so both models see the same view.

Only ``--split val`` is accepted.  The fixed subset follows the Run3/Run4/Run5
selection rule (sha256(seed:name) ranking, lexicographic ids, fingerprint
sha256 of joined ids).  The test split is never read.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import diagnose_v5 as d5  # noqa: E402
from diagnose_v5 import (  # noqa: E402
    ToolError,
    add_transitions,
    build_eval_dataset,
    canonical_dataset,
    checkpoint_kind,
    config_modes,
    device_from_arg,
    encode_forward,
    error_subtypes_from_margin,
    finalize_transitions,
    metrics_from_counts,
    photometric,
    select_samples,
    sha256_file,
    transitions_from_masks,
)
from models.innovations.common import freeze_bn_stats, no_bn_update_stats  # noqa: E402
from models.innovations.ecsr import real_structure  # noqa: E402
from models.innovations.ecsr_v5 import windows_to_feature  # noqa: E402
from models.innovations.ecsr_v6 import INTERVENTION_STRENGTH, PROTECT_RADIUS  # noqa: E402

SCHEMA = "run6-diagnostics-1"
TOOL_VERSION = "diagnose_v6-1.0"
DEFAULT_NUM_IMAGES = 256
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 8
DEFAULT_WORKERS = 4
THRESHOLDS = d5.THRESHOLDS
GROUP_NAMES = ("fn_struct", "fn_rest", "fp_near", "fp_far")


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    x = mask.float().unsqueeze(1)
    return F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)[:, 0] > 0.5


def v6_group_masks_from_margin(margin: torch.Tensor, mask: torch.Tensor):
    """Return (groups dict, gt, valid, pred) using ECSRV6 definitions."""
    valid = mask != 255
    gt = (mask == 1) & valid
    pred = (margin > 0) & valid
    fn = gt & ~pred
    fp = pred & ~gt
    # real_structure's add marks FN pixels that are structure candidates;
    # rem (fp structure) is intentionally not split out: Run6 defines FP groups
    # purely by distance to the GT foreground.
    prob = margin.unsqueeze(1).sigmoid()
    _p, _y, _v, _fn, _fp, add, _rem, _correct = real_structure(prob, mask)
    add = add[:, 0].bool()
    near_gt = _dilate(gt, PROTECT_RADIUS)
    groups = {
        "fn_struct": fn & add,
        "fn_rest": fn & ~add,
        "fp_near": fp & near_gt,
        "fp_far": fp & ~near_gt,
    }
    return groups, gt, valid, pred


def v6_state(model, main: torch.Tensor, mask: torch.Tensor, sel_gen):
    if not hasattr(model, "ecsr") or not hasattr(model.ecsr, "select"):
        raise ToolError("checkpoint has no ECSR v6 selection module")
    return model.ecsr.select(
        main.float(), mask, mode=getattr(model.ecsr, "mode", None), generator=sel_gen
    )


def replay_v6_logits(model, p1, p2, feats, mask, state, strength: float = 1.0):
    """Same +strength / -strength local difference replay as E6 (no BN updates)."""
    m2 = windows_to_feature(state["intervention_win"], tuple(feats[1].shape[-2:]), torch.float32)
    m3 = windows_to_feature(state["intervention_win"], tuple(feats[2].shape[-2:]), torch.float32)
    p1_2, p2_2 = p1[1].float(), p2[1].float()
    p1_3, p2_3 = p1[2].float(), p2[2].float()
    d2 = (p1_2 - p2_2).abs()
    mean2 = (p1_2 + p2_2) * 0.5
    d3 = (p1_3 - p2_3).abs()
    mean3 = (p1_3 + p2_3) * 0.5
    d4 = feats[3].float()
    f0 = feats[0].float()
    eps = INTERVENTION_STRENGTH * float(strength)
    out: Dict[str, torch.Tensor] = {}
    with no_bn_update_stats(model.tfm[1], model.tfm[2], model.dec3, model.dec2, model.dec1):
        for sign, label in ((1.0, "plus"), (-1.0, "minus")):
            f2 = model.tfm[1](None, None, dm=(d2 * (1.0 + sign * eps * m2), mean2))
            f3 = model.tfm[2](None, None, dm=(d3 * (1.0 + sign * eps * m3), mean3))
            e3 = model.dec3(d4, f3)
            e2 = model.dec2(e3, f2)
            e1 = model.dec1(e2, f0)
            logits_r = model.head(e1)
            out[label] = F.interpolate(logits_r, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    return out


def clean_and_view_features_v6(model, t1, t2, mode: str, view_gen):
    if not mode.startswith("v6_"):
        raise ToolError(f"not an ICTPD v6 mode: {mode!r}")
    with freeze_bn_stats(model.encoder, model.proj):
        with torch.no_grad():
            ev1, ev2 = model.project_until3(t1, t2)
        with torch.no_grad():
            g1, g2 = model.project_until3(photometric(t1, view_gen), photometric(t2, view_gen))
    return ev1, ev2, g1, g2


def _new_hist() -> Dict[str, Any]:
    return {"bins": [0.0] * 10, "count": 0}


def _hist_add(hist: Dict[str, Any], tensor: torch.Tensor, valid: torch.Tensor) -> None:
    vals = tensor.detach().float()[valid]
    if vals.numel() == 0:
        return
    h = torch.histc(vals.clamp(0.0, 1.0), bins=10, min=0.0, max=1.0).cpu().tolist()
    for i in range(10):
        hist["bins"][i] += float(h[i])
    hist["count"] += int(vals.numel())


def _finalize_hist(hist: Dict[str, Any]) -> Dict[str, Any]:
    total = float(hist["count"])
    return {
        "bins_0_to_1": list(hist["bins"]),
        "count": int(hist["count"]),
        "fractions": [((b / total) if total else None) for b in hist["bins"]],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run6 fixed-validation diagnostics -> run6-diagnostics-1 JSON. Only --split val is allowed."
    )
    p.add_argument("--checkpoint", required=True, help="checkpoint .pth path")
    p.add_argument("--dataset", required=True, help="dataset alias (LEVIR / SYSU)")
    p.add_argument("--run", default="", help="run name")
    p.add_argument("--split", default="val", help="evaluation split; only 'val' is allowed")
    p.add_argument("--output", required=True, help="output JSON path")
    p.add_argument("--device", default="cuda", help="torch device, e.g. cuda:0 or cpu")
    p.add_argument("--config", default="", help="explicit config.json path")
    p.add_argument("--data-root", default=d5.DEFAULT_DATA_ROOT, help="dataset root")
    p.add_argument("--output-root", default=d5.DEFAULT_OUTPUT_ROOT, help="output root")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--num-images", "--subset", dest="num_images", type=int, default=DEFAULT_NUM_IMAGES)
    p.add_argument("--seed", "--subset-seed", dest="seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--limit", type=int, default=0, help="debug only: truncate val records before subset selection")
    p.add_argument("--project-root", default="", help="repository root")
    p.add_argument("--reference-checkpoint", default="", help="reference checkpoint (e.g. B)")
    p.add_argument("--no-photometric", action="store_true", help="skip photometric view transitions")
    return p


def run_diagnostics(args) -> Dict[str, Any]:
    if args.split != "val":
        raise ToolError(f"Run6 diagnostics only allow --split val; got {args.split!r}")
    if int(args.batch_size) <= 0:
        raise ToolError("--batch-size must be positive")
    if int(args.workers) < 0:
        raise ToolError("--workers must be >= 0")
    if int(args.num_images) <= 0:
        raise ToolError("--num-images must be positive")

    ckpt_path = Path(args.checkpoint)
    output_path = Path(args.output)
    dev = device_from_arg(args.device)
    primary = d5._load_model(ckpt_path, output_path, args.config, dev)
    model = primary["model"]
    config = primary["config"]
    ckpt = primary["ckpt"]
    ckpt_args = primary["args"]
    modes = primary["modes"]
    impl_version = str(config.get("impl_version", ckpt_args.get("impl_version", "")))
    impl_num = config.get("impl_version_num", ckpt_args.get("impl_version_num"))
    router_mode = str(modes.get("router_mode", "off"))
    ictpd_mode = str(modes.get("ictpd_mode", "off"))
    ecsr_mode = str(modes.get("ecsr_mode", "off"))
    if router_mode != "off":
        raise ToolError(f"Run6 diagnostics expect router_mode=off, got {router_mode!r}")
    if ictpd_mode not in ("off", "v6_full") or ecsr_mode not in ("off", "v6_full"):
        raise ToolError(f"Run6 diagnostics expect v6_full/off modes, got ictpd={ictpd_mode!r} ecsr={ecsr_mode!r}")

    cfg_dataset = config.get("dataset")
    if cfg_dataset is not None and canonical_dataset(str(cfg_dataset)) != canonical_dataset(str(args.dataset)):
        raise ToolError(f"config dataset {cfg_dataset!r} != requested --dataset {args.dataset!r}")

    model_ref = None
    ref_info = None
    if args.reference_checkpoint:
        ref_ckpt_path = Path(args.reference_checkpoint)
        ref = d5._load_model(ref_ckpt_path, output_path, "", dev)
        ref_cfg_ds = ref["config"].get("dataset")
        if ref_cfg_ds is not None and canonical_dataset(str(ref_cfg_ds)) != canonical_dataset(str(args.dataset)):
            raise ToolError("reference checkpoint dataset differs from --dataset")
        rmodes = ref["modes"]
        if str(rmodes.get("router_mode", "off")) != "off":
            raise ToolError("reference checkpoint must have router_mode=off")
        if str(rmodes.get("ictpd_mode", "off")) not in ("off", "v6_full") or str(rmodes.get("ecsr_mode", "off")) not in ("off", "v6_full"):
            raise ToolError("reference checkpoint must be a Run6 v6 checkpoint")
        model_ref = ref["model"]
        ref_info = {
            "path": str(ref_ckpt_path),
            "sha256": sha256_file(ref_ckpt_path),
            "impl_version": str(ref["config"].get("impl_version", ref["args"].get("impl_version", ""))),
            "ictpd_mode": str(rmodes.get("ictpd_mode", "off")),
            "ecsr_mode": str(rmodes.get("ecsr_mode", "off")),
        }

    use_ecsr = ecsr_mode == "v6_full"
    use_ictpd = ictpd_mode == "v6_full"
    if use_ecsr and not hasattr(model, "ecsr"):
        raise ToolError(f"ecsr_mode={ecsr_mode!r} requires ECSRV6 module")
    if use_ictpd and not hasattr(model, "ictpd"):
        raise ToolError(f"ictpd_mode={ictpd_mode!r} requires ICTPDV6 module")

    crop_size = int(config.get("crop_size", 256) or 256)
    dataset = build_eval_dataset(args.data_root, args.dataset, "val", args.limit, crop_size)
    records = getattr(dataset, "records", None)
    if records is None:
        raise ToolError("dataset object does not expose records; cannot select fixed subset")
    indices, sample_ids, fingerprint, is_full = select_samples(records, int(args.num_images), int(args.seed))
    subset_size = len(indices)

    from torch.utils.data import DataLoader, Subset

    batch_size = min(int(args.batch_size), subset_size)
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size, shuffle=False,
        num_workers=int(args.workers), pin_memory=(dev.type == "cuda"), drop_last=False,
    )

    counts = [0, 0, 0, 0]
    thresh_counts = {float(t): [0, 0, 0, 0] for t in THRESHOLDS}
    group_counts = {name: 0 for name in GROUP_NAMES}
    valid_px = 0
    subtype_counts: Dict[str, int] = {k: 0 for k in d5.ERROR_SUBTYPE_NAMES}
    local_plus: Dict[str, Any] = {}
    local_minus: Dict[str, Any] = {}
    local_plus_groups: Dict[str, Any] = {}
    local_minus_groups: Dict[str, Any] = {}
    region_plus_groups: Dict[str, Any] = {}
    region_minus_groups: Dict[str, Any] = {}
    ecsr_acc: Dict[str, float] = {}
    ecsr_cnt: Dict[str, int] = {}
    ictpd_acc: Dict[str, float] = {}
    ictpd_cnt: Dict[str, int] = {}
    hist = {"C": _new_hist(), "V": _new_hist(), "N": _new_hist()}
    photo_acc: Dict[str, Any] = {}
    ref_trans: Dict[str, Any] = {}
    ref_groups_acc: Dict[str, Any] = {}
    both_pert: Dict[str, int] = {
        "ref_minus_new_fn": 0, "cand_minus_new_fn": 0,
        "ref_plus_new_fp": 0, "cand_plus_new_fp": 0,
        "ref_base_fn": 0, "cand_base_fn": 0,
        "ref_base_tp": 0, "cand_base_tp": 0,
        "ref_base_fp": 0, "cand_base_fp": 0,
        "ref_base_tn": 0, "cand_base_tn": 0,
    }
    n_batches = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            t1 = batch[0].to(dev).float()
            t2 = batch[1].to(dev).float()
            mask = batch[2].to(dev).long()
            if mask.ndim == 4:
                mask = mask[:, 0]
            valid = mask != 255
            gt = (mask == 1) & valid
            n_batches += 1

            p1, p2, feats, _d1, _d2, main = encode_forward(model, t1, t2)
            margin = main[:, 1].float() - main[:, 0].float()
            pred = (margin > 0) & valid

            tp, fp, fn, tn = (int(x) for x in d5._d4.binary_confusion_from_logits(main, mask))
            counts[0] += tp; counts[1] += fp; counts[2] += fn; counts[3] += tn
            prob = margin.sigmoid()
            for thr in THRESHOLDS:
                pr = prob > float(thr)
                slot = thresh_counts[float(thr)]
                slot[0] += int((valid & gt & pr).sum().item())
                slot[1] += int((valid & ~gt & pr).sum().item())
                slot[2] += int((valid & gt & ~pr).sum().item())
                slot[3] += int((valid & ~gt & ~pr).sum().item())

            groups, _gt, _valid, _pred = v6_group_masks_from_margin(margin, mask)
            for name in GROUP_NAMES:
                group_counts[name] += int(groups[name].sum().item())
            valid_px += int(valid.sum().item())
            for name, val in error_subtypes_from_margin(margin, mask).items():
                subtype_counts[name] += int(val)

            state = None
            if use_ecsr:
                sel_gen = torch.Generator(device=dev)
                sel_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 17) % (2 ** 63 - 1))
                state = v6_state(model, main, mask, sel_gen)
                try:
                    _loss, rstats = model.ecsr.region_loss(main.float(), mask, state)
                    d5._accumulate_stats(ecsr_acc, ecsr_cnt, model.ecsr.select_stats(state))
                    d5._accumulate_stats(ecsr_acc, ecsr_cnt, rstats)
                except Exception:
                    pass
                replays = replay_v6_logits(model, p1, p2, feats, mask, state)
                for label, acc, gacc, racc in (
                    ("plus", local_plus, local_plus_groups, region_plus_groups),
                    ("minus", local_minus, local_minus_groups, region_minus_groups),
                ):
                    p_pred = (replays[label][:, 1].float() - replays[label][:, 0].float()) > 0
                    tr = transitions_from_masks(pred, p_pred, valid, base_gt=gt, groups=groups)
                    add_transitions(acc, tr)
                    for gname in GROUP_NAMES:
                        add_transitions(gacc, {gname: tr[gname]})
                    st_region = {"selected_region": state["intervention_region"]}
                    trp = transitions_from_masks(pred, p_pred, valid, base_gt=gt, groups=st_region)
                    add_transitions(racc, {"selected_region": trp["selected_region"]})
                    add_transitions(acc, {"selected_region": trp["selected_region"]})

            if use_ictpd:
                view_gen = torch.Generator(device=dev)
                view_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 101) % (2 ** 63 - 1))
                ev1, ev2, g1, g2 = clean_and_view_features_v6(model, t1, t2, ictpd_mode, view_gen)
                try:
                    _anchor, _tloss, tstats, evidence = model.ictpd.teacher_evidence(
                        t1.float(), t2.float(), p1, p2, ev1, ev2, g1, g2, mask, mode=ictpd_mode
                    )
                    d5._accumulate_stats(ictpd_acc, ictpd_cnt, tstats)
                    C, V, N = model.ictpd.evidence_maps(mask, evidence)
                    vmask = valid.unsqueeze(1) if valid.ndim == 3 else valid.unsqueeze(1)
                    _hist_add(hist["C"], C, vmask)
                    _hist_add(hist["V"], V, vmask)
                    _hist_add(hist["N"], N, vmask)
                except Exception:
                    pass
                if not args.no_photometric:
                    ph_gen = torch.Generator(device=dev)
                    ph_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 211) % (2 ** 63 - 1))
                    pt1 = photometric(t1, ph_gen)
                    pt2 = photometric(t2, ph_gen)
                    _, _, _, _, _, main_ph = encode_forward(model, pt1, pt2)
                    ph_pred = (main_ph[:, 1].float() - main_ph[:, 0].float()) > 0
                    add_transitions(photo_acc, transitions_from_masks(pred, ph_pred, valid, base_gt=gt))

            if model_ref is not None:
                rp1, rp2, rfeats, _rd1, _rd2, rmain = encode_forward(model_ref, t1, t2)
                rmargin = rmain[:, 1].float() - rmain[:, 0].float()
                rpred = (rmargin > 0) & valid
                rgroups, _rgt, _rvalid, _rpred = v6_group_masks_from_margin(rmargin, mask)
                tr_ref = transitions_from_masks(rpred, pred, valid, base_gt=gt, groups=rgroups)
                add_transitions(ref_trans, tr_ref)
                for gname in GROUP_NAMES:
                    add_transitions(ref_groups_acc, {gname: tr_ref[gname]})

                ref_state = None
                if hasattr(model_ref, "ecsr") and hasattr(model_ref.ecsr, "select"):
                    rg = torch.Generator(device=dev)
                    rg.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 17) % (2 ** 63 - 1))
                    try:
                        ref_state = v6_state(model_ref, rmain, mask, rg)
                    except Exception:
                        ref_state = None
                shared_state = ref_state if ref_state is not None else state
                if shared_state is not None and use_ecsr:
                    ref_rep = replay_v6_logits(model_ref, rp1, rp2, rfeats, mask, shared_state)
                    cand_rep = replay_v6_logits(model, p1, p2, feats, mask, shared_state)
                    r_plus = (ref_rep["plus"][:, 1].float() - ref_rep["plus"][:, 0].float()) > 0
                    r_minus = (ref_rep["minus"][:, 1].float() - ref_rep["minus"][:, 0].float()) > 0
                    c_plus = (cand_rep["plus"][:, 1].float() - cand_rep["plus"][:, 0].float()) > 0
                    c_minus = (cand_rep["minus"][:, 1].float() - cand_rep["minus"][:, 0].float()) > 0
                    both_pert["ref_minus_new_fn"] += int((valid & gt & rpred & ~r_minus).sum().item())
                    both_pert["cand_minus_new_fn"] += int((valid & gt & pred & ~c_minus).sum().item())
                    both_pert["ref_plus_new_fp"] += int((valid & ~gt & ~rpred & r_plus).sum().item())
                    both_pert["cand_plus_new_fp"] += int((valid & ~gt & ~pred & c_plus).sum().item())
                    both_pert["ref_base_fn"] += int((valid & gt & ~rpred).sum().item())
                    both_pert["cand_base_fn"] += int((valid & gt & ~pred).sum().item())
                    both_pert["ref_base_tp"] += int((valid & gt & rpred).sum().item())
                    both_pert["cand_base_tp"] += int((valid & gt & pred).sum().item())
                    both_pert["ref_base_fp"] += int((valid & ~gt & rpred).sum().item())
                    both_pert["cand_base_fp"] += int((valid & ~gt & pred).sum().item())
                    both_pert["ref_base_tn"] += int((valid & ~gt & ~rpred).sum().item())
                    both_pert["cand_base_tn"] += int((valid & ~gt & ~pred).sum().item())

    backbone = metrics_from_counts(*counts)
    sweep: Dict[str, Any] = {"thresholds": [float(t) for t in THRESHOLDS], "points": []}
    for thr in THRESHOLDS:
        m = metrics_from_counts(*thresh_counts[float(thr)])
        sweep["points"].append({"threshold": float(thr), **m})
    sweep["default_argmax"] = {k: backbone[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "iou", "oa", "kappa")}

    total_err = int(sum(group_counts.values()))
    group_out: Dict[str, Any] = dict(group_counts)
    group_out["total_error_pixels"] = total_err
    group_out["valid_pixels"] = valid_px
    for k in GROUP_NAMES:
        group_out[f"{k}_fraction_of_errors"] = (group_counts[k] / total_err) if total_err else None

    total_fn_px = subtype_counts["total_fn_px"]
    total_fp_px = subtype_counts["total_fp_px"]
    subtype_out: Dict[str, Any] = dict(subtype_counts)
    subtype_out["fractions"] = {
        "whole_miss_of_fn": subtype_counts["whole_miss_px"] / total_fn_px if total_fn_px else None,
        "interior_miss_of_fn": subtype_counts["interior_miss_px"] / total_fn_px if total_fn_px else None,
        "other_fn_of_fn": subtype_counts["other_fn_px"] / total_fn_px if total_fn_px else None,
        "boundary_bleed_of_fp": subtype_counts["boundary_bleed_px"] / total_fp_px if total_fp_px else None,
        "far_bg_of_fp": subtype_counts["far_bg_fp_px"] / total_fp_px if total_fp_px else None,
        "other_fp_of_fp": subtype_counts["other_fp_px"] / total_fp_px if total_fp_px else None,
        "whole_miss_of_errors": subtype_counts["whole_miss_px"] / total_err if total_err else None,
        "interior_miss_of_errors": subtype_counts["interior_miss_px"] / total_err if total_err else None,
        "boundary_bleed_of_errors": subtype_counts["boundary_bleed_px"] / total_err if total_err else None,
        "far_bg_of_errors": subtype_counts["far_bg_fp_px"] / total_err if total_err else None,
    }
    subtype_out["definitions"] = dict(d5.ERROR_SUBTYPE_DEFINITIONS)
    subtype_out["reconciliation"] = {
        "fn_subtypes_sum": subtype_counts["whole_miss_px"] + subtype_counts["interior_miss_px"] + subtype_counts["other_fn_px"],
        "fn_total": total_fn_px,
        "fp_subtypes_sum": subtype_counts["boundary_bleed_px"] + subtype_counts["far_bg_fp_px"] + subtype_counts["other_fp_px"],
        "fp_total": total_fp_px,
        "error_total": subtype_counts["total_error_px"],
    }

    ecsr_scalars = d5._finalize_stats(ecsr_acc, ecsr_cnt)
    ictpd_scalars = d5._finalize_stats(ictpd_acc, ictpd_cnt)
    payload: Dict[str, Any] = {
        "schema": SCHEMA,
        "tool_version": TOOL_VERSION,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": args.run or config.get("run") or ckpt_path.parent.name,
        "dataset": canonical_dataset(str(args.dataset)),
        "split": "val",
        "checkpoint": {
            "path": str(ckpt_path),
            "sha256": sha256_file(ckpt_path),
            "kind": checkpoint_kind(ckpt_path),
            "epoch": int(ckpt["epoch"]) if isinstance(ckpt.get("epoch"), (int, float)) else ckpt.get("epoch"),
            "best_f1": ckpt.get("best_f1"),
        },
        "config": {
            "impl_version": impl_version,
            "impl_version_num": impl_num,
            "router_mode": router_mode,
            "ictpd_mode": ictpd_mode,
            "ecsr_mode": ecsr_mode,
            "seed": int(config.get("seed", ckpt_args.get("seed", args.seed))),
            "batch_size": int(args.batch_size),
        },
        "subset": {
            "size": subset_size,
            "seed": int(args.seed),
            "fingerprint": fingerprint,
            "is_full_val": bool(is_full),
            "mode": "full" if is_full else "subset",
            "num_batches": n_batches,
        },
        "backbone": backbone,
        "threshold_sweep": sweep,
        "error_groups": group_out,
        "error_subtypes": subtype_out,
        "ecsr_v6": {
            "available": bool(use_ecsr),
            "mode": ecsr_mode if use_ecsr else None,
            "strength": float(INTERVENTION_STRENGTH),
            "protect_radius": int(PROTECT_RADIUS),
            "scalars": ecsr_scalars,
            "local_perturbation": {
                "plus": finalize_transitions(local_plus) if use_ecsr else {},
                "minus": finalize_transitions(local_minus) if use_ecsr else {},
                "plus_by_group": finalize_transitions(local_plus_groups) if use_ecsr else {},
                "minus_by_group": finalize_transitions(local_minus_groups) if use_ecsr else {},
                "plus_by_selected_region": finalize_transitions(region_plus_groups) if use_ecsr else {},
                "minus_by_selected_region": finalize_transitions(region_minus_groups) if use_ecsr else {},
            },
            "definition": "Same-image pixel transitions from normal predictions to fixed +20%/-20% local difference replays; protected/selected region = intervention windows dilated by 4 px (valid pixels).",
        },
        "ictpd_v6": {
            "available": bool(use_ictpd),
            "mode": ictpd_mode if use_ictpd else None,
            "scalars": ictpd_scalars,
            "evidence_histograms": {k: _finalize_hist(v) for k, v in hist.items()} if use_ictpd else {},
            "definition": "C=c*(1-a)*(1-b) conservative stable background; V=c*a*b cross-time valid change; N=c*|a-b| photometric new evidence; a/b are q50..q90 normalized e0/e1 with gap clamp.",
        },
        "photometric_perturbation": {
            "available": bool(photo_acc),
            "transitions": finalize_transitions(photo_acc) if photo_acc else {},
            "definition": "Fixed photometric view per batch; normal predictions before/after perturbation.",
        },
        "reference_comparison": {
            "available": bool(model_ref is not None),
            "checkpoint": str(args.reference_checkpoint) if args.reference_checkpoint else None,
            "reference": ref_info if model_ref is not None else None,
            "normal_transitions": finalize_transitions(ref_trans) if model_ref is not None else {},
            "normal_transitions_by_group": finalize_transitions(ref_groups_acc) if model_ref is not None else {},
            "both_perturbed": both_pert if model_ref is not None else {},
            "definition": "normal_transitions: base=reference normal prediction, perturbation=candidate normal prediction (fix/harm rates); both_perturbed: same shared intervention windows (reference windows if available, else candidate windows) applied to both models; only counts when the candidate has ECSR v6.",
        },
        "errors": [],
        "warnings": [],
    }
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = run_diagnostics(args)
    except ToolError as exc:
        print(f"[diagnose_v6] ERROR: {exc}", file=sys.stderr)
        return 2
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(f"[diagnose_v6] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
