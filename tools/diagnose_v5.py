#!/usr/bin/env python3
"""Run5 fixed-validation diagnostics (schema: run5-diagnostics-1).

Run5 diagnostics extend the Run4 validation diagnostics with the measurements needed
to judge the region-supervision (E5/R) and evidence-weighting (I5) arms:

* backbone binary metrics recomputed from full TP/FP/FN/TN (argmax rule, ignore 255);
* a separate probability-threshold sweep (0.05..0.95 step 0.05, 19 operating points)
  stored next to (not instead of) the argmax metrics;
* error-group counts (fn_struct, fn_rest, fp_struct, fp_rest) using ``real_structure``;
* error-subtype counts (whole-block miss, interior miss, boundary spill, far-background
  false positives) with explicit operational definitions and reconciled totals;
* same-image pixel transitions for fixed +20% / -20% local feature interventions
  (the E5 replay) and, for ICTPD v5 arms, fixed photometric views;
* optional cross-checkpoint pixel transitions against a reference checkpoint using the
  reference model's normal predictions to define FN/FP groups (e.g. E5 vs R, I5 vs R);
* ICTPD v5 teacher evidence scalars and ECSR v5 selection/region loss scalars.

Only ``--split val`` is accepted and the fixed subset follows the Run3/Run4 rule
(sha256(seed:name) ranking, lexicographic ids, fingerprint sha256 of joined ids).
The test split is never read.  Device can be ``cpu`` for local checks or ``cuda:N``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import diagnose_v4 as _d4  # noqa: E402
from diagnose_v4 import (  # noqa: E402
    ToolError,
    build_eval_dataset,
    canonical_dataset,
    checkpoint_kind,
    config_modes,
    device_from_arg,
    load_json_file,
    resolve_checkpoint,
    resolve_config_path,
    select_samples,
    sha256_file,
    write_json_atomic,
)
from models.build import build_model  # noqa: E402
from models.data import canonical_dataset as _canon  # noqa: E402,F401
from models.innovations.common import no_bn_update_stats  # noqa: E402
from models.innovations.ecsr import real_structure  # noqa: E402
from models.innovations.ecsr_v5 import (  # noqa: E402
    INTERVENTION_STRENGTH,
    windows_to_feature,
)
from models.innovations.ictpd import photometric  # noqa: E402

SCHEMA = "run5-diagnostics-1"
TOOL_VERSION = "diagnose_v5-1.1"
EXPECTED_CROP_SIZE = 256
DEFAULT_NUM_IMAGES = 256
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 8
DEFAULT_WORKERS = 4
DEFAULT_DATA_ROOT = "/share_datasets/CD"
DEFAULT_OUTPUT_ROOT = "/home/yqwang/outputs/TIER-CD"
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 20))
GROUP_NAMES = ("fn_struct", "fn_rest", "fp_struct", "fp_rest")
ERROR_SUBTYPE_NAMES = (
    "whole_miss_px",
    "whole_miss_components",
    "interior_miss_px",
    "boundary_bleed_px",
    "far_bg_fp_px",
    "other_fn_px",
    "other_fp_px",
    "total_fn_px",
    "total_fp_px",
    "total_error_px",
)
ERROR_SUBTYPE_DEFINITIONS = {
    "whole_miss_px": "FN pixels whose 8-connected GT component contains no predicted foreground pixel (whole object missed).",
    "whole_miss_components": "number of 8-connected GT components containing no predicted foreground pixel.",
    "interior_miss_px": "FN pixels outside whole-missed components whose 3x3 neighbourhood (image border padded as background) is entirely GT.",
    "boundary_bleed_px": "FP pixels at Chebyshev distance <= 1 from any GT pixel (spill across the object boundary).",
    "far_bg_fp_px": "FP pixels at Chebyshev distance > 4 from every GT pixel (far-background false positives).",
    "other_fn_px": "remaining FN pixels (boundary pixels of partially detected GT components).",
    "other_fp_px": "remaining FP pixels (Chebyshev distance 2..4 from GT).",
}
TRANSITION_KEYS = (
    "fn_to_tp", "fp_to_tn", "tp_to_fn", "tn_to_fp",
    "base_tp", "base_fp", "base_fn", "base_tn",
)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int, eps: float = 1e-12) -> Dict[str, float]:
    tp, fp, fn, tn = int(tp), int(fp), int(fn), int(tn)
    total = tp + fp + fn + tn
    # Mirrors models.metrics.ConfusionMatrix.compute exactly (same eps terms) so the
    # diagnostics and the live validation metrics stay directly comparable.
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    oa = (tp + tn) / (total + eps)
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total + eps)
    kappa = (oa - expected) / (1.0 - expected + eps)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "iou": float(iou), "oa": float(oa), "kappa": float(kappa),
    }


def _new_transition() -> Dict[str, int]:
    return {k: 0 for k in TRANSITION_KEYS}


def transitions_from_masks(
    base_pred: torch.Tensor,
    pert_pred: torch.Tensor,
    valid: torch.Tensor,
    base_gt: Optional[torch.Tensor] = None,
    groups: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Unambiguous transition counts between baseline and perturbed predictions.

    Definitions (all ignore ``mask == 255``):
      * fn_to_tp: base predicts background, perturbed predicts change, gt change
      * tp_to_fn: base predicts change, perturbed predicts background, gt change
      * fp_to_tn: base predicts change, perturbed predicts background, gt background
      * tn_to_fp: base predicts background, perturbed predicts change, gt background
    If ``base_gt`` is None, transitions are counted as flips without gt attribution.
    """
    bp = base_pred.bool()
    pp = pert_pred.bool()
    v = valid.bool()
    out: Dict[str, Any] = {}
    items: List[Tuple[str, torch.Tensor]] = [("global", v)]
    if groups:
        items += [(name, v & groups[name].bool()) for name in groups]
    for key, m in items:
        acc = _new_transition()
        if base_gt is None:
            acc["base_tp"] = int((m & bp).sum().item())
            acc["base_fn"] = int((m & ~bp).sum().item())
            acc["fn_to_tp"] = int((m & ~bp & pp).sum().item())
            acc["fp_to_tn"] = int((m & bp & ~pp).sum().item())
            acc["tp_to_fn"] = 0
            acc["tn_to_fp"] = 0
        else:
            gt = base_gt.bool()
            acc["base_tp"] = int((m & bp & gt).sum().item())
            acc["base_fn"] = int((m & ~bp & gt).sum().item())
            acc["base_fp"] = int((m & bp & ~gt).sum().item())
            acc["base_tn"] = int((m & ~bp & ~gt).sum().item())
            acc["fn_to_tp"] = int((m & ~bp & pp & gt).sum().item())
            acc["tp_to_fn"] = int((m & bp & ~pp & gt).sum().item())
            acc["fp_to_tn"] = int((m & bp & ~pp & ~gt).sum().item())
            acc["tn_to_fp"] = int((m & ~bp & pp & ~gt).sum().item())
        out[key] = acc
    return out


def add_transitions(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for key, value in src.items():
        if key not in dst:
            dst[key] = _new_transition()
        for k in TRANSITION_KEYS:
            dst[key][k] += int(value.get(k, 0))


def finalize_transitions(acc: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, c in acc.items():
        item = dict(c)
        base_tp, base_fn = c.get("base_tp", 0), c.get("base_fn", 0)
        base_fp, base_tn = c.get("base_fp", 0), c.get("base_tn", 0)
        item["fn_to_tp_rate"] = (c.get("fn_to_tp", 0) / base_fn) if base_fn else None
        item["tp_to_fn_rate"] = (c.get("tp_to_fn", 0) / base_tp) if base_tp else None
        item["fp_to_tn_rate"] = (c.get("fp_to_tn", 0) / base_fp) if base_fp else None
        item["tn_to_fp_rate"] = (c.get("tn_to_fp", 0) / base_tn) if base_tn else None
        out[key] = item
    return out


# ---------------------------------------------------------------------------
# Model forward pieces (router is always off for Run5)
# ---------------------------------------------------------------------------


def encode_forward(model, t1: torch.Tensor, t2: torch.Tensor):
    """Return p1,p2,tfm features,d1,d2,main following the C1 graph (router off)."""
    f1, f2 = model.encode(t1, t2)
    p1 = [proj(f) for proj, f in zip(model.proj, f1)]
    p2 = [proj(f) for proj, f in zip(model.proj, f2)]
    feats = [tfm(a, b) for tfm, a, b in zip(model.tfm, p1, p2)]
    d4 = feats[3]
    d3 = model.dec3(d4, feats[2])
    d2 = model.dec2(d3, feats[1])
    d1 = model.dec1(d2, feats[0])
    logits = model.head(d1)
    main = F.interpolate(logits, size=t1.shape[-2:], mode="bilinear", align_corners=False)
    return p1, p2, feats, d1, d2, main


def v5_state(model, main: torch.Tensor, mask: torch.Tensor, sel_gen, rand_gen):
    if not hasattr(model, "ecsr") or not hasattr(model.ecsr, "select"):
        raise ToolError("checkpoint has no ECSR v5 selection module")
    return model.ecsr.select(
        main.float(), mask, mode=getattr(model.ecsr, "mode", None),
        generator=sel_gen, random_generator=rand_gen,
    )


def replay_logits(model, p1, p2, feats, mask, state, strength: float = 1.0):
    """Run +strength and -strength local feature intervention replays (no grad)."""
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
    out = {}
    with no_bn_update_stats(model.tfm[1], model.tfm[2], model.dec3, model.dec2, model.dec1):
        for sign, label in ((1.0, "plus"), (-1.0, "minus")):
            f2 = model.tfm[1](None, None, dm=(d2 * (1.0 + sign * eps * m2), mean2))
            f3 = model.tfm[2](None, None, dm=(d3 * (1.0 + sign * eps * m3), mean3))
            e3 = model.dec3(d4, f3)
            e2 = model.dec2(e3, f2)
            e1 = model.dec1(e2, f0)
            logits_r = model.head(e1)
            main_r = F.interpolate(logits_r, size=mask.shape[-2:], mode="bilinear", align_corners=False)
            out[label] = main_r
    return out


def clean_and_view_features(model, t1, t2, mode: str, view_gen):
    """Return ev1,ev2,g1,g2 projected features exactly like model.forward v5 branch."""
    if not mode.startswith("v5_"):
        raise ToolError(f"not an ICTPD v5 mode: {mode!r}")
    from models.innovations.common import freeze_bn_stats

    with freeze_bn_stats(model.encoder, model.proj):
        with torch.no_grad():
            ev1, ev2 = model.project_until3(t1, t2)
        if mode == "v5_no_interv":
            g1, g2 = ev1, ev2
        else:
            with torch.no_grad():
                g1, g2 = model.project_until3(
                    photometric(t1, view_gen), photometric(t2, view_gen)
                )
    return ev1, ev2, g1, g2


def group_masks_from_margin(margin: torch.Tensor, mask: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Return (group masks for real_structure groups, all error flags)."""
    from models.innovations.ecsr import real_structure

    prob = margin.unsqueeze(1).sigmoid()
    _p, y, valid, fn, fp, add, rem, _correct = real_structure(prob, mask)
    y, valid, fn, fp, add, rem = (x[:, 0].bool() for x in (y, valid, fn, fp, add, rem))
    groups = {
        "fn_struct": fn & add,
        "fn_rest": fn & ~add,
        "fp_struct": fp & rem,
        "fp_rest": fp & ~rem,
    }
    return groups, {"valid": valid, "gt": y, "fn": fn, "fp": fp, "add": add, "rem": rem}


def _gt_component_labels(gt_np):
    """8-connected component labels for a boolean HxW mask (scipy, else BFS)."""
    try:
        import numpy as np
        from scipy import ndimage

        labels, count = ndimage.label(gt_np, structure=np.ones((3, 3), dtype=np.uint8))
        return labels, int(count)
    except Exception:
        pass
    import numpy as np

    height, width = gt_np.shape
    labels = np.zeros((height, width), dtype=np.int32)
    count = 0
    for y in range(height):
        row = np.flatnonzero(gt_np[y])
        for x in row:
            x = int(x)
            if labels[y, x] != 0:
                continue
            count += 1
            labels[y, x] = count
            stack = [(y, x)]
            while stack:
                cy, cx = stack.pop()
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= height:
                        continue
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if nx < 0 or nx >= width:
                            continue
                        if gt_np[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = count
                            stack.append((ny, nx))
    return labels, count


def _whole_missed_mask(gt: torch.Tensor, pred: torch.Tensor):
    """Return (mask of GT pixels in fully missed components, number of such components)."""
    import numpy as np

    gt_np = gt.detach().cpu().numpy().astype(bool)
    pred_np = pred.detach().cpu().numpy().astype(bool)
    out = torch.zeros_like(gt, dtype=torch.bool)
    missed_components = 0
    for b in range(gt.shape[0]):
        labels, count = _gt_component_labels(gt_np[b])
        if count == 0:
            continue
        hit = np.unique(labels[pred_np[b] & (labels > 0)])
        missed = np.ones(count + 1, dtype=bool)
        missed[0] = False
        missed[hit] = False
        missed_components += int(missed.sum())
        out[b] = torch.from_numpy(missed[labels]).to(gt.device)
    return out, missed_components


def _dilate_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    x = mask.float().unsqueeze(1)
    y = F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return y[:, 0] > 0.5


def error_subtypes_from_margin(margin: torch.Tensor, mask: torch.Tensor) -> Dict[str, int]:
    """Exclusive error-subtype counts (see ``ERROR_SUBTYPE_DEFINITIONS``)."""
    valid = mask != 255
    gt = (mask == 1) & valid
    pred = (margin > 0) & valid
    fn = gt & ~pred
    fp = pred & ~gt
    # Interior: 3x3 neighbourhood entirely GT (image border padded as background).
    negative_gt = -gt.float().unsqueeze(1)
    padded = F.pad(negative_gt, (1, 1, 1, 1), value=0.0)
    interior = (F.max_pool2d(padded, kernel_size=3, stride=1, padding=0) < -0.5)[:, 0]
    whole_mask, whole_components = _whole_missed_mask(gt, pred)
    boundary = _dilate_mask(gt, 1)
    near_gt = _dilate_mask(gt, 4)
    boundary_bleed = fp & boundary
    far_bg = fp & ~near_gt
    interior_miss = fn & interior & ~whole_mask
    other_fn = fn & ~whole_mask & ~interior_miss
    other_fp = fp & ~boundary_bleed & ~far_bg
    return {
        "whole_miss_px": int(whole_mask.sum().item()),
        "whole_miss_components": int(whole_components),
        "interior_miss_px": int(interior_miss.sum().item()),
        "boundary_bleed_px": int(boundary_bleed.sum().item()),
        "far_bg_fp_px": int(far_bg.sum().item()),
        "other_fn_px": int(other_fn.sum().item()),
        "other_fp_px": int(other_fp.sum().item()),
        "total_fn_px": int(fn.sum().item()),
        "total_fp_px": int(fp.sum().item()),
        "total_error_px": int((fn | fp).sum().item()),
    }


def _accumulate_stats(acc: Dict[str, float], counts: Dict[str, int], stats: Dict[str, Any]) -> None:
    for k, v in stats.items():
        if torch.is_tensor(v):
            val = float(v.detach().float().cpu())
        else:
            val = float(v)
        if not math.isfinite(val):
            continue
        if k.endswith("_n"):
            acc[k] = acc.get(k, 0.0) + val
        else:
            acc[k] = acc.get(k, 0.0) + val
            counts[k] = counts.get(k, 0) + 1


def _finalize_stats(acc: Dict[str, float], counts: Dict[str, int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in acc.items():
        out[k] = float(v) if k.endswith("_n") else float(v / max(1, counts.get(k, 1)))
    return out


# ---------------------------------------------------------------------------
# Main diagnostics pass
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run5 fixed-validation diagnostics -> run5-diagnostics-1 JSON. Only --split val is allowed."
    )
    p.add_argument("--checkpoint", required=True, help="checkpoint .pth path (best.pth / last.pth)")
    p.add_argument("--dataset", required=True, help="dataset alias (SYSU / LEVIR / WHU / CDD)")
    p.add_argument("--run", default="", help="run name (default: config.run or output parent dir name)")
    p.add_argument("--split", default="val", help="evaluation split; only 'val' is allowed")
    p.add_argument("--output", required=True, help="output JSON path")
    p.add_argument("--device", default="cuda", help="torch device, e.g. cuda:0 or cpu")
    p.add_argument("--config", default="", help="explicit config.json path (default: auto-discover)")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="dataset root")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="run output root (compat)")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--num-images", "--subset", dest="num_images", type=int, default=DEFAULT_NUM_IMAGES)
    p.add_argument("--seed", "--subset-seed", dest="seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--limit", type=int, default=0, help="debug only: truncate val records before subset selection")
    p.add_argument("--project-root", default="", help="repository root")
    p.add_argument("--series-max-rows", type=int, default=4096, help="accepted for Run4 CLI compatibility")
    p.add_argument(
        "--reference-checkpoint", default="",
        help="optional reference checkpoint (e.g. R for E5): computes same-image pixel transitions "
             "using the reference checkpoint's normal predictions to define FN/FP groups",
    )
    p.add_argument("--no-photometric", action="store_true", help="skip fixed photometric perturbation checks")
    return p


def _load_model(ckpt_path: Path, output_path: Path, explicit_config: str, dev):
    config_path = resolve_config_path(explicit_config, ckpt_path, output_path)
    ckpt, config = resolve_checkpoint(config_path, ckpt_path)
    ckpt_args = ckpt["args"]
    modes = config_modes(config, ckpt_args)
    model = build_model(ckpt_args, encoder_weights=None, pretrained=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(dev)
    model.eval()
    return {
        "path": ckpt_path, "config_path": config_path, "ckpt": ckpt, "config": config,
        "args": ckpt_args, "modes": modes, "model": model,
    }


def _make_gens(seed: int, batch_idx: int, dev):
    g1 = torch.Generator(device=dev)
    g1.manual_seed((int(seed) * 1000003 + batch_idx * 7919 + 17) % (2 ** 63 - 1))
    g2 = torch.Generator(device=dev)
    g2.manual_seed((int(seed) * 1000003 + batch_idx * 7919 + 29) % (2 ** 63 - 1))
    return g1, g2


def run_diagnostics(args) -> Dict[str, Any]:
    if args.split != "val":
        raise ToolError(f"Run5 diagnostics only allow --split val; got {args.split!r}")
    if int(args.batch_size) <= 0:
        raise ToolError("--batch-size must be positive")
    if int(args.workers) < 0:
        raise ToolError("--workers must be >= 0")
    if int(args.num_images) <= 0:
        raise ToolError("--num-images must be positive")

    ckpt_path = Path(args.checkpoint)
    output_path = Path(args.output)
    dev = device_from_arg(args.device)
    primary = _load_model(ckpt_path, output_path, args.config, dev)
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
        raise ToolError(f"Run5 diagnostics expect router_mode=off, got {router_mode!r}")

    cfg_dataset = config.get("dataset")
    if cfg_dataset is not None and canonical_dataset(str(cfg_dataset)) != canonical_dataset(str(args.dataset)):
        raise ToolError(f"config dataset {cfg_dataset!r} != requested --dataset {args.dataset!r}")

    ref = None
    if args.reference_checkpoint:
        ref_ckpt_path = Path(args.reference_checkpoint)
        ref = _load_model(ref_ckpt_path, output_path, "", dev)
        ref_cfg_ds = ref["config"].get("dataset")
        if ref_cfg_ds is not None and canonical_dataset(str(ref_cfg_ds)) != canonical_dataset(str(args.dataset)):
            raise ToolError("reference checkpoint dataset differs from --dataset")
        ref_modes = ref["modes"]
        if str(ref_modes.get("router_mode", "off")) != "off":
            raise ToolError("reference checkpoint must have router_mode=off")
        model_ref = ref["model"]
    else:
        model_ref = None

    ecsr_v5 = ecsr_mode.startswith("v5_")
    ictpd_v5 = ictpd_mode.startswith("v5_")
    ecsr_v4 = ecsr_mode.startswith("v4_")
    if ecsr_v5 and not hasattr(model, "ecsr"):
        raise ToolError(f"ecsr_mode={ecsr_mode!r} requires ECSRV5 module")
    if ictpd_v5 and not hasattr(model, "ictpd"):
        raise ToolError(f"ictpd_mode={ictpd_mode!r} requires ICTPDV5 module")

    crop_size = int(config.get("crop_size", EXPECTED_CROP_SIZE) or EXPECTED_CROP_SIZE)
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

    # accumulators
    counts = [0, 0, 0, 0]  # tp fp fn tn
    thresh_counts = {float(t): [0, 0, 0, 0] for t in THRESHOLDS}
    err_group_counts = {name: 0 for name in GROUP_NAMES}
    err_group_total_px = 0
    subtype_counts = {name: 0 for name in ERROR_SUBTYPE_NAMES}
    local_plus: Dict[str, Any] = {}
    local_minus: Dict[str, Any] = {}
    local_plus_groups: Dict[str, Any] = {}
    local_minus_groups: Dict[str, Any] = {}
    photo_acc: Dict[str, Any] = {}
    ecsr_acc: Dict[str, float] = {}
    ecsr_cnt: Dict[str, int] = {}
    ictpd_acc: Dict[str, float] = {}
    ictpd_cnt: Dict[str, int] = {}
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
            gt = mask == 1
            n_batches += 1

            p1, p2, feats, d1, d2, main = encode_forward(model, t1, t2)
            margin = main[:, 1].float() - main[:, 0].float()
            pred = margin > 0

            tp, fp, fn, tn = (int(x) for x in _d4.binary_confusion_from_logits(main, mask))
            counts[0] += tp; counts[1] += fp; counts[2] += fn; counts[3] += tn
            prob = margin.sigmoid()
            for thr in THRESHOLDS:
                pr = prob > float(thr)
                tpc = int((valid & gt & pr).sum().item())
                fpc = int((valid & ~gt & pr).sum().item())
                fnc = int((valid & gt & ~pr).sum().item())
                tnc = int((valid & ~gt & ~pr).sum().item())
                slot = thresh_counts[float(thr)]
                slot[0] += tpc; slot[1] += fpc; slot[2] += fnc; slot[3] += tnc

            groups, flags = group_masks_from_margin(margin, mask)
            for name in GROUP_NAMES:
                err_group_counts[name] += int(groups[name].sum().item())
            err_group_total_px += int(valid.sum().item())
            for name, val in error_subtypes_from_margin(margin, mask).items():
                subtype_counts[name] += int(val)

            # ---- ECSR v5: selection, region stats, local +/-20% replays ----
            state = None
            if ecsr_v5:
                sel_gen, rand_gen = _make_gens(args.seed, batch_idx, dev)
                state = v5_state(model, main, mask, sel_gen, rand_gen)
                try:
                    _loss, rstats = model.ecsr.region_loss(main.float(), mask, state)
                    _accumulate_stats(ecsr_acc, ecsr_cnt, model.ecsr.select_stats(state))
                    _accumulate_stats(ecsr_acc, ecsr_cnt, rstats)
                except Exception:
                    pass
                replays = replay_logits(model, p1, p2, feats, mask, state)
                for label, acc, gacc in (
                    ("plus", local_plus, local_plus_groups),
                    ("minus", local_minus, local_minus_groups),
                ):
                    p_pred = (replays[label][:, 1].float() - replays[label][:, 0].float()) > 0
                    tr = transitions_from_masks(pred, p_pred, valid, base_gt=gt, groups=groups)
                    add_transitions(acc, tr)
                    for gname in GROUP_NAMES:
                        add_transitions(gacc, {gname: tr[gname]})
                # protection-region transitions (correct neighbour pixels)
                for label, acc in (("plus", local_plus), ("minus", local_minus)):
                    p_pred = (replays[label][:, 1].float() - replays[label][:, 0].float()) > 0
                    st_prot = {
                        "protect_bg": state["protect_bg"].bool(),
                        "protect_fg": state["protect_fg"].bool(),
                    }
                    trp = transitions_from_masks(pred, p_pred, valid, base_gt=gt, groups=st_prot)
                    for pname in ("protect_bg", "protect_fg"):
                        add_transitions(acc, {pname: trp[pname]})

            # ---- ICTPD v5 teacher evidence scalars ----
            if ictpd_v5:
                view_gen = torch.Generator(device=dev)
                view_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 101) % (2 ** 63 - 1))
                ev1, ev2, g1, g2 = clean_and_view_features(model, t1, t2, ictpd_mode, view_gen)
                try:
                    _, _, tstats, _ = model.ictpd.teacher_evidence(
                        t1.float(), t2.float(), p1, p2, ev1, ev2, g1, g2, mask, mode=ictpd_mode
                    )
                    _accumulate_stats(ictpd_acc, ictpd_cnt, tstats)
                except Exception:
                    pass
                # fixed photometric perturbation: normal model on photometric views
                if not args.no_photometric:
                    ph_gen = torch.Generator(device=dev)
                    ph_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 211) % (2 ** 63 - 1))
                    pt1 = photometric(t1, ph_gen)
                    pt2 = photometric(t2, ph_gen)
                    _, _, _, _, _, main_ph = encode_forward(model, pt1, pt2)
                    ph_pred = (main_ph[:, 1].float() - main_ph[:, 0].float()) > 0
                    tr_ph = transitions_from_masks(pred, ph_pred, valid, base_gt=gt)
                    add_transitions(photo_acc, tr_ph)

            # ---- optional reference checkpoint comparison ----
            if model_ref is not None:
                rp1, rp2, rfeats, rd1, rd2, rmain = encode_forward(model_ref, t1, t2)
                rmargin = rmain[:, 1].float() - rmain[:, 0].float()
                rpred = rmargin > 0
                rgroups, _rflags = group_masks_from_margin(rmargin, mask)
                tr_ref = transitions_from_masks(rpred, pred, valid, base_gt=gt, groups=rgroups)
                add_transitions(ref_trans, tr_ref)
                for gname in GROUP_NAMES:
                    add_transitions(ref_groups_acc, {gname: tr_ref[gname]})

                # same-window +/-20% perturbation for both models: use reference windows when
                # the reference has ECSR v5 selection, otherwise fall back to candidate state.
                ref_state = None
                if hasattr(model_ref, "ecsr") and hasattr(model_ref.ecsr, "select"):
                    rg1, rg2 = _make_gens(args.seed, batch_idx, dev)
                    try:
                        ref_state = v5_state(model_ref, rmain, mask, rg1, rg2)
                    except Exception:
                        ref_state = None
                shared_state = ref_state if ref_state is not None else state
                if shared_state is not None and ecsr_v5:
                    ref_rep = replay_logits(model_ref, rp1, rp2, rfeats, mask, shared_state)
                    cand_rep = replay_logits(model, p1, p2, feats, mask, shared_state)
                    r_pred_plus = (ref_rep["plus"][:, 1] - ref_rep["plus"][:, 0]) > 0
                    r_pred_minus = (ref_rep["minus"][:, 1] - ref_rep["minus"][:, 0]) > 0
                    c_pred_plus = (cand_rep["plus"][:, 1] - cand_rep["plus"][:, 0]) > 0
                    c_pred_minus = (cand_rep["minus"][:, 1] - cand_rep["minus"][:, 0]) > 0
                    both_pert["ref_minus_new_fn"] += int((valid & gt & rpred & ~r_pred_minus).sum().item())
                    both_pert["cand_minus_new_fn"] += int((valid & gt & pred & ~c_pred_minus).sum().item())
                    both_pert["ref_plus_new_fp"] += int((valid & ~gt & ~rpred & r_pred_plus).sum().item())
                    both_pert["cand_plus_new_fp"] += int((valid & ~gt & ~pred & c_pred_plus).sum().item())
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

    err_groups_out = dict(err_group_counts)
    total_err = sum(err_group_counts.values())
    err_groups_out["total_error_pixels"] = total_err
    err_groups_out["valid_pixels"] = err_group_total_px
    for k in GROUP_NAMES:
        err_groups_out[f"{k}_fraction_of_errors"] = (
            err_group_counts[k] / total_err if total_err else None
        )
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
    subtype_out["definitions"] = dict(ERROR_SUBTYPE_DEFINITIONS)
    subtype_out["reconciliation"] = {
        "fn_subtypes_sum": subtype_counts["whole_miss_px"] + subtype_counts["interior_miss_px"] + subtype_counts["other_fn_px"],
        "fn_total": total_fn_px,
        "fp_subtypes_sum": subtype_counts["boundary_bleed_px"] + subtype_counts["far_bg_fp_px"] + subtype_counts["other_fp_px"],
        "fp_total": total_fp_px,
        "error_total": subtype_counts["total_error_px"],
    }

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
        "error_groups": err_groups_out,
        "error_subtypes": subtype_out,
        "local_perturbation": {
            "available": bool(ecsr_v5),
            "strength": float(INTERVENTION_STRENGTH),
            "plus": finalize_transitions(local_plus) if ecsr_v5 else {},
            "minus": finalize_transitions(local_minus) if ecsr_v5 else {},
            "plus_by_group": finalize_transitions(local_plus_groups) if ecsr_v5 else {},
            "minus_by_group": finalize_transitions(local_minus_groups) if ecsr_v5 else {},
        },
        "ecsr_v5": {
            "available": bool(ecsr_v5),
            "mode": ecsr_mode if ecsr_v5 else None,
            "scalars": _finalize_stats(ecsr_acc, ecsr_cnt),
        },
        "ictpd_v5": {
            "available": bool(ictpd_v5),
            "mode": ictpd_mode if ictpd_v5 else None,
            "scalars": _finalize_stats(ictpd_acc, ictpd_cnt),
        },
        "photometric_perturbation": {
            "available": bool(photo_acc),
            "transitions": finalize_transitions(photo_acc) if photo_acc else {},
            "definition": "fixed photometric view per batch; normal model predictions compared "
                          "before/after the perturbation; bg_to_change and change_to_bg rates in transitions",
        },
        "reference_comparison": {
            "available": bool(model_ref is not None),
            "checkpoint": str(args.reference_checkpoint) if args.reference_checkpoint else None,
            "transitions": finalize_transitions(ref_trans) if model_ref is not None else {},
            "by_group": finalize_transitions(ref_groups_acc) if model_ref is not None else {},
            "both_perturbed": both_pert if model_ref is not None else {},
            "definition": "base prediction = reference checkpoint normal prediction; perturbation = "
                          "candidate checkpoint normal prediction (ref err -> cand fix transitions)",
        },
        "errors": [],
        "warnings": [],
    }
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_diagnostics(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_path, report)
    print(
        f"[diagnose_v5] wrote {out_path} schema={SCHEMA} split=val "
        f"subset={report['subset']['size']} f1={report['backbone']['f1']:.6f}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ToolError as exc:
        print(f"[diagnose_v5] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
