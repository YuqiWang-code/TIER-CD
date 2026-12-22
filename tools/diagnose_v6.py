#!/usr/bin/env python3
"""Run6 fixed-validation diagnostics (schema: run6-diagnostics-1).

Run6 diagnostics measure the two-by-two evidence-decoupling design.  Every
checkpoint is evaluated against the SAME baseline-B reference:

* the baseline B checkpoint is required and its normal prediction selects the
  single shared set of E6 intervention windows; every B/E/I/ALL checkpoint and
  the reference itself run their +20%/-20% local replays on those fixed windows;
* the clean and fixed-photometric validation views are generated once per batch
  with a fixed seed and evaluated for the reference and the candidate;
* binary metrics are recomputed from full TP/FP/FN/TN with the argmax rule, and
  a separate probability-threshold sweep (0.05..0.95) is saved next to it;
* ECSRV6 selection coverage / region loss / same-image pixel transitions, and
  ICTPDV6 evidence maps C/V/N stratified by true change, far background, H0/H1
  and the four error groups, including weighted-vs-equal I6 loss accounting;
* dataset-specific special errors: LEVIR empty-image false positives (per-image
  FP pixels and fraction of empty images with FP) and small-object whole-miss
  rate, where "small" is defined by the 25th percentile of 8-connected GT
  component areas computed on that dataset's training split (cached).

Only ``--split val`` is accepted.  The fixed subset follows the Run3/Run4/Run5
selection rule (sha256(seed:name) ranking, lexicographic ids, fingerprint
sha256 of joined ids).  The test split is never read.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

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
from models.build import build_model  # noqa: E402
from models.innovations.common import freeze_bn_stats  # noqa: E402
from models.innovations.ecsr import real_structure  # noqa: E402
from models.innovations.ecsr_v6 import (  # noqa: E402
    ECSRV6,
    GROUP_NAMES as V6_GROUP_NAMES,
    INTERVENTION_STRENGTH,
    PROTECT_RADIUS,
)

SCHEMA = "run6-diagnostics-1"
TOOL_VERSION = "diagnose_v6-1.2"
DEFAULT_NUM_IMAGES = 256
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 8
DEFAULT_WORKERS = 4
DEFAULT_SMALL_OBJECT_PERCENTILE = 25.0
THRESHOLDS = d5.THRESHOLDS
GROUP_NAMES = ("fn_struct", "fn_rest", "fp_near", "fp_far")
QUANTILE_CAP = 200_000
EVIDENCE_REGIONS = (
    "real_change",
    "far_background",
    "H0",
    "H1",
    "fn_struct",
    "fn_rest",
    "fp_near",
    "fp_far",
)
EVIDENCE_STRATA_DEFINITIONS = {
    "real_change": "valid pixels with GT change (mask==1)",
    "far_background": "valid GT-background pixels farther than 4 px from GT foreground",
    "H0": "valid e0-gt background, >4 px from GT foreground and normal margin m > -1 (I6 H0)",
    "H1": "valid GT-change pixels with normal margin m < 1 (I6 H1)",
    "fn_struct": "candidate normal FN pixels in ECSRV6 structural FN group",
    "fn_rest": "candidate normal FN pixels outside the structural FN group",
    "fp_near": "candidate normal FP pixels within 4 px of GT foreground",
    "fp_far": "candidate normal FP pixels beyond 4 px from GT foreground",
}
SMALL_OBJECT_DEFINITION = (
    "8-connected GT components with area <= the per-dataset training-set 25th percentile "
    "of component areas; whole-miss rate = components with no predicted foreground pixel."
)
EMPTY_IMAGE_DEFINITION = (
    "images with zero GT change pixels; empty_fp_px counts valid predicted foreground pixels "
    "and empty_images_with_fp_n counts empty images containing at least one such pixel."
)
NFLIP_DEFINITION = (
    "Far-background pixels (valid GT background >4 px from GT foreground) split by the I6 "
    "photometric-sensitivity evidence N (high: N>=0.5, low: N<0.5). flip_px counts pixels "
    "whose foreground prediction flips between the clean and fixed photometric view; "
    "new_fp_px counts background pixels predicted background on the clean view and foreground "
    "under the fixed photometric view. Rates use the respective background pixel count."
)


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    x = mask.float().unsqueeze(1)
    return F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)[:, 0] > 0.5


def _margin(main: torch.Tensor) -> torch.Tensor:
    return main[:, 1].float() - main[:, 0].float()


def v6_group_masks_from_margin(margin: torch.Tensor, mask: torch.Tensor):
    """Return (groups dict, gt, valid, pred) using ECSRV6 definitions."""
    valid = mask != 255
    gt = (mask == 1) & valid
    pred = (margin > 0) & valid
    fn = gt & ~pred
    fp = pred & ~gt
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


def v6_groups_from_state(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return {name: state["groups"][:, i].bool() for i, name in enumerate(GROUP_NAMES)}


def v6_state(main: torch.Tensor, mask: torch.Tensor, sel_gen, mode: str = "v6_full"):
    """Select shared/reference windows from one normal-view main logits tensor."""
    return ECSRV6(mode).select(main, mask, mode=mode, generator=sel_gen)


def replay_v6_logits(model, p1, p2, feats, mask, state, strength: float = 1.0):
    """Same +strength/-strength local replay as E6; caller owns autocast precision."""
    return model._v6_replay_logits(p1, p2, feats, mask, state, strength=strength)


def clean_and_view_features_v6(model, t1, t2, pt1, pt2):
    """Return ev1,ev2 (clean) and g1,g2 (shared photometric view) projected features."""
    with freeze_bn_stats(model.encoder, model.proj):
        with torch.no_grad():
            ev1, ev2 = model.project_until3(t1, t2)
            g1, g2 = model.project_until3(pt1, pt2)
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


# ---------------------------------------------------------------------------
# Evidence strata, weighted-vs-equal loss, empty-image and small-object stats
# ---------------------------------------------------------------------------


def _new_stratum() -> Dict[str, Any]:
    return {
        "count": 0,
        "sum_C": 0.0, "sum_V": 0.0, "sum_N": 0.0,
        "C_ge_half": 0, "V_ge_half": 0, "N_ge_half": 0,
        "stable_background": 0, "stable_change": 0, "stable_any": 0,
        "C_dominant": 0, "V_dominant": 0, "N_dominant": 0,
        "_samples_C": [], "_samples_V": [], "_samples_N": [], "_sample_count": 0,
    }


def _accumulate_stratum(acc: Dict[str, Any], C: torch.Tensor, V: torch.Tensor, N: torch.Tensor, region: torch.Tensor) -> None:
    """Accumulate one region's C/V/N values (CPU tensors, BxHxW)."""
    region = region.bool()
    n = int(region.sum().item())
    if n == 0:
        return
    c = C[region].float()
    v = V[region].float()
    nn = N[region].float()
    acc["count"] += n
    acc["sum_C"] += float(c.sum().item())
    acc["sum_V"] += float(v.sum().item())
    acc["sum_N"] += float(nn.sum().item())
    acc["C_ge_half"] += int((c >= 0.5).sum().item())
    acc["V_ge_half"] += int((v >= 0.5).sum().item())
    acc["N_ge_half"] += int((nn >= 0.5).sum().item())
    acc["stable_background"] += int(((c >= 0.5) & (nn < 0.25)).sum().item())
    acc["stable_change"] += int(((v >= 0.5) & (nn < 0.25)).sum().item())
    acc["stable_any"] += int(((torch.maximum(torch.maximum(c, v), nn) >= 0.5) & (nn < 0.25)).sum().item())
    acc["C_dominant"] += int(((c > v) & (c > nn)).sum().item())
    acc["V_dominant"] += int(((v > c) & (v > nn)).sum().item())
    acc["N_dominant"] += int(((nn > c) & (nn > v)).sum().item())
    remaining = QUANTILE_CAP - acc["_sample_count"]
    if remaining > 0:
        take = min(remaining, n)
        if take < n:
            idx = torch.linspace(0, n - 1, steps=take).long()
            c, v, nn = c[idx], v[idx], nn[idx]
        acc["_samples_C"].append(c.cpu())
        acc["_samples_V"].append(v.cpu())
        acc["_samples_N"].append(nn.cpu())
        acc["_sample_count"] += int(take)


def _quantiles_tensor(vals: torch.Tensor) -> Dict[str, Optional[float]]:
    if vals.numel() == 0:
        return {"q10": None, "q50": None, "q90": None}
    q = torch.quantile(vals.float(), torch.tensor([0.1, 0.5, 0.9]))
    return {"q10": float(q[0]), "q50": float(q[1]), "q90": float(q[2])}


def _finalize_stratum(acc: Dict[str, Any]) -> Dict[str, Any]:
    n = float(acc["count"])
    out: Dict[str, Any] = {
        "count": int(acc["count"]),
        "mean": {
            "C": (acc["sum_C"] / n) if n else None,
            "V": (acc["sum_V"] / n) if n else None,
            "N": (acc["sum_N"] / n) if n else None,
        },
        "quantiles": {},
        "fractions": {
            "C_ge_0.5": (acc["C_ge_half"] / n) if n else None,
            "V_ge_0.5": (acc["V_ge_half"] / n) if n else None,
            "N_ge_0.5": (acc["N_ge_half"] / n) if n else None,
            "stable_background": (acc["stable_background"] / n) if n else None,
            "stable_change": (acc["stable_change"] / n) if n else None,
            "stable_any": (acc["stable_any"] / n) if n else None,
            "C_dominant": (acc["C_dominant"] / n) if n else None,
            "V_dominant": (acc["V_dominant"] / n) if n else None,
            "N_dominant": (acc["N_dominant"] / n) if n else None,
        },
        "quantile_samples": int(acc["_sample_count"]),
        "quantile_capped": bool(acc["_sample_count"] < acc["count"]),
    }
    for key in ("C", "V", "N"):
        chunks = acc[f"_samples_{key}"]
        vals = torch.cat(chunks) if chunks else torch.zeros(0)
        out["quantiles"][key] = _quantiles_tensor(vals)
    return out


def _new_weight_acc() -> Dict[str, Any]:
    return {
        "_batches": 0, "equal_loss": 0.0, "weighted_loss": 0.0,
        "H0_equal": 0.0, "H0_weighted": 0.0, "H1_equal": 0.0, "H1_weighted": 0.0,
        "H0_shift_equal": 0.0,
        "H0_C_mean": 0.0, "H0_N_mean": 0.0, "H1_V_mean": 0.0,
        "H0_n": 0, "H1_n": 0,
        "actual_loss_sum": 0.0,
    }


def _accumulate_weight(
    acc: Dict[str, Any], m: torch.Tensor, C: torch.Tensor, V: torch.Tensor, N: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    valid = mask != 255
    y = mask == 1
    near_fg = _dilate(y, 4)
    h0 = valid & (~y) & (~near_fg) & (m.detach() > -1.0)
    h1 = valid & y & (m.detach() < 1.0)
    h0f, h1f = h0.float(), h1.float()
    den0 = h0f.sum().clamp_min(1.0)
    den1 = h1f.sum().clamp_min(1.0)
    sp_pos = F.softplus(m.detach())
    sp_shift = F.softplus(m.detach() + 1.0)
    sp_neg = F.softplus(-m.detach())
    eq0 = (h0f * sp_pos).sum() / den0
    eq1 = (h1f * sp_neg).sum() / den1
    w0 = (h0f * (C * sp_pos + N * sp_shift)).sum() / den0
    w1 = (h1f * (V * sp_neg)).sum() / den1
    acc["_batches"] += 1
    acc["equal_loss"] += float((0.5 * eq0 + 0.5 * eq1).item())
    acc["weighted_loss"] += float((0.5 * w0 + 0.5 * w1).item())
    acc["H0_equal"] += float(eq0.item())
    acc["H0_weighted"] += float(w0.item())
    acc["H1_equal"] += float(eq1.item())
    acc["H1_weighted"] += float(w1.item())
    acc["H0_shift_equal"] += float(((h0f * sp_shift).sum() / den0).item())
    acc["H0_C_mean"] += float(((h0f * C).sum() / den0).item())
    acc["H0_N_mean"] += float(((h0f * N).sum() / den0).item())
    acc["H1_V_mean"] += float(((h1f * V).sum() / den1).item())
    acc["H0_n"] += int(h0.sum().item())
    acc["H1_n"] += int(h1.sum().item())


def _finalize_weight(acc: Dict[str, Any]) -> Dict[str, Any]:
    n = max(1, int(acc["_batches"]))
    eq = acc["equal_loss"] / n
    wt = acc["weighted_loss"] / n
    ratio = (wt / eq) if eq > 0 else None
    delta = wt - eq
    return {
        "batches": int(acc["_batches"]),
        "equal_loss": eq,
        "weighted_loss": wt,
        "weighted_minus_equal": delta,
        "weighted_relative_to_equal": ratio,
        "relative_change_pct": ((delta / eq) * 100.0) if eq > 0 else None,
        "H0": {
            "equal": acc["H0_equal"] / n,
            "weighted": acc["H0_weighted"] / n,
            "shift_equal": acc["H0_shift_equal"] / n,
            "C_mean": acc["H0_C_mean"] / n,
            "N_mean": acc["H0_N_mean"] / n,
            "pixels": int(acc["H0_n"]),
        },
        "H1": {
            "equal": acc["H1_equal"] / n,
            "weighted": acc["H1_weighted"] / n,
            "V_mean": acc["H1_V_mean"] / n,
            "pixels": int(acc["H1_n"]),
        },
    }


def _new_nflip_acc() -> Dict[str, Any]:
    return {
        "high": {"bg_px": 0, "flip_px": 0, "new_fp_px": 0},
        "low": {"bg_px": 0, "flip_px": 0, "new_fp_px": 0},
    }


def _accumulate_nflip(
    acc: Dict[str, Any],
    n_map: torch.Tensor,
    pred: torch.Tensor,
    ph_pred: torch.Tensor,
    valid: torch.Tensor,
    gt: torch.Tensor,
) -> None:
    """Accumulate the background flip rate by I6 N evidence level (CPU tensors).

    All boolean masks are first moved to CPU: `valid`/`gt` come from the batch
    (CUDA during GPU diagnostics) while `n_map`/`pred`/`ph_pred` are already
    CPU snapshots, so mixing them before the conversion raises a device error.
    """
    valid_c = valid.detach().to(device="cpu", dtype=torch.bool)
    gt_c = gt.detach().to(device="cpu", dtype=torch.bool)
    far_bg = valid_c & (~gt_c) & (~_dilate(gt_c, 4))
    n_cpu = n_map.detach().float().cpu()
    pred_cpu = pred.detach().cpu().bool()
    ph_cpu = ph_pred.detach().cpu().bool()
    flipped = far_bg & (pred_cpu != ph_cpu)
    new_fp = far_bg & (~pred_cpu) & ph_cpu
    for key, sel in (("high", far_bg & (n_cpu >= 0.5)), ("low", far_bg & (n_cpu < 0.5))):
        acc[key]["bg_px"] += int(sel.sum().item())
        acc[key]["flip_px"] += int((sel & flipped).sum().item())
        acc[key]["new_fp_px"] += int((sel & new_fp).sum().item())


def _finalize_nflip(acc: Dict[str, Any], available: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {"available": bool(available), "definition": NFLIP_DEFINITION}
    for key in ("high", "low"):
        row = acc[key]
        n = int(row["bg_px"])
        out[key] = {
            "background_pixels": n,
            "flip_px": int(row["flip_px"]),
            "new_fp_px": int(row["new_fp_px"]),
            "flip_rate": (row["flip_px"] / n) if n else None,
            "new_fp_rate": (row["new_fp_px"] / n) if n else None,
        }
    return out


def _new_empty_acc() -> Dict[str, Any]:
    return {
        "empty_images_n": 0, "empty_images_with_fp_n": 0,
        "empty_fp_px": 0, "empty_fp_max_per_image": 0, "nonempty_images_n": 0,
    }


def _accumulate_empty(acc: Dict[str, Any], gt: torch.Tensor, pred: torch.Tensor, valid: torch.Tensor) -> None:
    gt_flat = gt.flatten(1)
    empty = gt_flat.sum(dim=1) == 0
    fp = (pred & valid).flatten(1).sum(dim=1)
    n_empty = int(empty.sum().item())
    acc["empty_images_n"] += n_empty
    acc["nonempty_images_n"] += int((~empty).sum().item())
    if n_empty:
        vals = fp[empty]
        acc["empty_images_with_fp_n"] += int((vals > 0).sum().item())
        acc["empty_fp_px"] += int(vals.sum().item())
        acc["empty_fp_max_per_image"] = max(acc["empty_fp_max_per_image"], int(vals.max().item()))


def _finalize_empty(acc: Dict[str, Any]) -> Dict[str, Any]:
    n = acc["empty_images_n"]
    return {
        **acc,
        "empty_fraction_with_fp": (acc["empty_images_with_fp_n"] / n) if n else None,
        "empty_fp_px_mean_per_empty_image": (acc["empty_fp_px"] / n) if n else None,
    }


def _new_component_acc() -> Dict[str, Any]:
    return {
        "components_total": 0, "components_missed": 0,
        "components_small_total": 0, "components_small_missed": 0,
        "total_area_px": 0, "missed_area_px": 0,
        "small_area_px_total": 0, "small_missed_area_px": 0,
    }


def _accumulate_components(acc: Dict[str, Any], gt: torch.Tensor, pred: torch.Tensor, threshold_px: float) -> None:
    gt_np = gt.detach().cpu().numpy().astype(bool)
    pred_np = pred.detach().cpu().numpy().astype(bool)
    for b in range(gt_np.shape[0]):
        labels, count = d5._gt_component_labels(gt_np[b])
        if count == 0:
            continue
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        hits = set(int(x) for x in np.unique(labels[pred_np[b] & (labels > 0)]))
        for lbl in range(1, count + 1):
            area = int(areas[lbl])
            missed = lbl not in hits
            acc["components_total"] += 1
            acc["total_area_px"] += area
            if missed:
                acc["components_missed"] += 1
                acc["missed_area_px"] += area
            if area <= threshold_px:
                acc["components_small_total"] += 1
                acc["small_area_px_total"] += area
                if missed:
                    acc["components_small_missed"] += 1
                    acc["small_missed_area_px"] += area


def _finalize_components(acc: Dict[str, Any], threshold_px: float, info: Dict[str, Any]) -> Dict[str, Any]:
    n_all = acc["components_total"]
    n_small = acc["components_small_total"]
    return {
        **acc,
        "threshold_px": threshold_px,
        "threshold_info": info,
        "whole_miss_component_rate": (acc["components_missed"] / n_all) if n_all else None,
        "small_whole_miss_component_rate": (acc["components_small_missed"] / n_small) if n_small else None,
        "small_missed_area_fraction": (
            acc["small_missed_area_px"] / acc["small_area_px_total"]
        ) if acc["small_area_px_total"] else None,
        "all_missed_area_fraction": (acc["missed_area_px"] / acc["total_area_px"]) if acc["total_area_px"] else None,
        "definition": SMALL_OBJECT_DEFINITION,
    }


def _train_mask_paths(data_root: str, dataset: str) -> Tuple[list, str, str]:
    ds_dir = Path(data_root) / canonical_dataset(str(dataset))
    list_file = ds_dir / "list" / "train.txt"
    if list_file.is_file():
        names = [line.strip() for line in list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        mask_paths = [ds_dir / "label" / n for n in names]
        sha = sha256_file(list_file)
    elif (ds_dir / "train" / "GT").is_dir():
        mask_paths = sorted((ds_dir / "train" / "GT").iterdir())
        mask_paths = [p for p in mask_paths if p.is_file()]
        names = [p.name for p in mask_paths]
        sha = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    else:
        raise ToolError(f"training split not found under {ds_dir} (need list/train.txt or train/GT)")
    if not mask_paths:
        raise ToolError(f"no training masks found for {dataset!r}")
    missing = [str(p) for p in mask_paths if not p.is_file()]
    if missing:
        raise ToolError(f"missing training masks (first 3): {missing[:3]}")
    return mask_paths, sha, ds_dir.name


def training_component_area_quantile(
    data_root: str, dataset: str, percentile: float = 25.0, output_root: str = "",
) -> Dict[str, Any]:
    """Per-dataset training-set Q25 of 8-connected GT component areas (cached)."""
    percentile = float(percentile)
    if not (0.0 <= percentile <= 100.0):
        raise ToolError(f"--small-object-percentile must be in [0, 100], got {percentile}")
    mask_paths, list_sha, ds_name = _train_mask_paths(data_root, dataset)
    cache_path = None
    if output_root:
        cache_path = (
            Path(output_root) / "v1_tier" / "Run6_diag_cache"
            / f"{ds_name}_train_cc_area_q{percentile:g}.json"
        )
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                cached = None
            if (
                isinstance(cached, dict)
                and cached.get("list_sha256") == list_sha
                and abs(float(cached.get("percentile", -1.0)) - percentile) < 1e-9
                and cached.get("threshold_px") is not None
            ):
                cached["cache_hit"] = True
                return cached
    areas_list = []
    n_images = 0
    n_components = 0
    for path in mask_paths:
        with Image.open(path) as im:
            arr = np.asarray(im)
        if arr.ndim == 3:
            arr = arr[..., 0]
        arr = arr.astype(np.uint8)
        bin_mask = (arr > 0) if arr.max(initial=0) <= 1 else (arr >= 128)
        labels, count = d5._gt_component_labels(bin_mask.astype(bool))
        n_images += 1
        if count == 0:
            continue
        n_components += int(count)
        areas_list.append(np.bincount(labels.ravel(), minlength=count + 1)[1:])
    if not areas_list:
        raise ToolError(f"no GT change components found in training split of {dataset!r}")
    all_areas = np.concatenate(areas_list)
    threshold = float(np.percentile(all_areas, percentile))
    info = {
        "source": "train_component_areas",
        "dataset": ds_name,
        "split": "train",
        "percentile": percentile,
        "threshold_px": threshold,
        "component_count": int(all_areas.size),
        "image_count": int(n_images),
        "list_sha256": list_sha,
        "cache_hit": False,
        "definition": SMALL_OBJECT_DEFINITION,
    }
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
            tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(cache_path)
        except OSError as exc:
            info["cache_write_error"] = str(exc)
    return info


def _resolve_small_object_threshold(args) -> Dict[str, Any]:
    cli = int(getattr(args, "small_object_threshold_px", 0) or 0)
    if cli > 0:
        return {
            "source": "cli", "dataset": canonical_dataset(str(args.dataset)),
            "split": "train", "percentile": None, "threshold_px": float(cli),
            "component_count": None, "image_count": None, "list_sha256": None,
            "cache_hit": False, "definition": SMALL_OBJECT_DEFINITION,
        }
    return training_component_area_quantile(
        args.data_root, args.dataset, float(args.small_object_percentile), str(args.output_root)
    )


# ---------------------------------------------------------------------------
# Config, checkpoint loading and CLI
# ---------------------------------------------------------------------------


def _resolve_config_path(
    explicit: str, ckpt_path: Path, output_root: str, fallback_output: Optional[Path] = None,
) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise ToolError(f"config file not found: {p}")
        return p
    cands = []
    parts = ckpt_path.parts
    if "v1_tier" in parts:
        idx = parts.index("v1_tier")
        if len(parts) > idx + 2:
            run, ds = parts[idx + 1], parts[idx + 2]
            cands.append(Path(output_root) / "v1_tier" / run / ds / "config.json")
    cands.append(ckpt_path.parent / "config.json")
    cands.append(ckpt_path.parent.parent / "config.json")
    if fallback_output is not None:
        cands.append(Path(fallback_output).parent / "config.json")
    for c in cands:
        if c.is_file():
            return c
    raise ToolError(
        f"cannot resolve config.json for checkpoint {ckpt_path}; tried {[str(c) for c in cands]}; "
        "pass --config/--reference-config explicitly"
    )


def _load_checkpoint(ckpt_path: Path, config_path: Path, dev):
    ckpt, config = d5.resolve_checkpoint(config_path, ckpt_path)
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


def _is_run6_version(config: Dict[str, Any], ckpt_args: Dict[str, Any]) -> bool:
    impl_version = str(config.get("impl_version", ckpt_args.get("impl_version", "")))
    impl_num = config.get("impl_version_num", ckpt_args.get("impl_version_num"))
    if impl_version == "run6-evidence-1":
        return True
    try:
        return int(impl_num) == 6
    except (TypeError, ValueError):
        return False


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
    p.add_argument("--reference-checkpoint", required=True, help="baseline-B checkpoint used for shared windows")
    p.add_argument("--reference-config", default="", help="explicit config.json path for the reference checkpoint")
    p.add_argument("--data-root", default=d5.DEFAULT_DATA_ROOT, help="dataset root")
    p.add_argument("--output-root", default=d5.DEFAULT_OUTPUT_ROOT, help="output root")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--num-images", "--subset", dest="num_images", type=int, default=DEFAULT_NUM_IMAGES)
    p.add_argument("--seed", "--subset-seed", dest="seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--limit", type=int, default=0, help="debug only: truncate val records before subset selection")
    p.add_argument("--project-root", default="", help="repository root")
    p.add_argument("--no-photometric", action="store_true", help="debug only: skip photometric view transitions")
    p.add_argument("--small-object-percentile", type=float, default=DEFAULT_SMALL_OBJECT_PERCENTILE)
    p.add_argument("--small-object-threshold-px", type=int, default=0,
                   help="debug only: override training-derived small-object area threshold")
    p.add_argument("--no-amp", action="store_true", help="debug only: force fp32 diagnostics instead of BF16 autocast")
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
    if not args.reference_checkpoint:
        raise ToolError("Run6 diagnostics require --reference-checkpoint (baseline B)")

    ckpt_path = Path(args.checkpoint)
    output_path = Path(args.output)
    dev = device_from_arg(args.device)
    amp = bool(dev.type == "cuda" and not args.no_amp)

    cfg_path = _resolve_config_path(args.config, ckpt_path, args.output_root, output_path)
    primary = _load_checkpoint(ckpt_path, cfg_path, dev)
    model = primary["model"]
    config = primary["config"]
    ckpt = primary["ckpt"]
    ckpt_args = primary["args"]
    modes = primary["modes"]
    impl_version = str(config.get("impl_version", ckpt_args.get("impl_version", "")))
    impl_num = config.get("impl_version_num", ckpt_args.get("impl_version_num"))
    if not _is_run6_version(config, ckpt_args):
        raise ToolError(f"Run6 diagnostics require impl_version=run6-evidence-1/6, got {impl_version!r}/{impl_num!r}")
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

    ref_ckpt_path = Path(args.reference_checkpoint)
    ref_cfg_path = _resolve_config_path(
        args.reference_config, ref_ckpt_path, args.output_root, None
    )
    ref = _load_checkpoint(ref_ckpt_path, ref_cfg_path, dev)
    model_ref = ref["model"]
    ref_cfg = ref["config"]
    ref_cfg_ds = ref_cfg.get("dataset")
    if ref_cfg_ds is not None and canonical_dataset(str(ref_cfg_ds)) != canonical_dataset(str(args.dataset)):
        raise ToolError("reference checkpoint dataset differs from --dataset")
    rmodes = ref["modes"]
    if str(rmodes.get("router_mode", "off")) != "off":
        raise ToolError("reference checkpoint must have router_mode=off")
    if str(rmodes.get("ictpd_mode", "off")) != "off" or str(rmodes.get("ecsr_mode", "off")) != "off":
        raise ToolError(
            "reference checkpoint must be the baseline B arm (ictpd_mode=off, ecsr_mode=off); got "
            f"ictpd={rmodes.get('ictpd_mode')!r} ecsr={rmodes.get('ecsr_mode')!r}"
        )
    if not _is_run6_version(ref_cfg, ref["args"]):
        raise ToolError("reference checkpoint must be a Run6 checkpoint (impl_version run6-evidence-1)")
    ref_run = str(ref_cfg.get("run") or ref["args"].get("run") or "")
    if ref_run and not ref_run.startswith("Run6_B_"):
        raise ToolError(f"reference checkpoint must be a Run6 B arm run, got run={ref_run!r}")
    ref_info = {
        "path": str(ref_ckpt_path),
        "config_path": str(ref_cfg_path),
        "sha256": sha256_file(ref_ckpt_path),
        "impl_version": str(ref_cfg.get("impl_version", ref["args"].get("impl_version", ""))),
        "run": ref_run,
        "ictpd_mode": str(rmodes.get("ictpd_mode", "off")),
        "ecsr_mode": str(rmodes.get("ecsr_mode", "off")),
    }

    use_ecsr = ecsr_mode == "v6_full"
    use_ictpd = ictpd_mode == "v6_full"
    if use_ecsr and not hasattr(model, "ecsr"):
        raise ToolError(f"ecsr_mode={ecsr_mode!r} requires ECSRV6 module")
    if use_ictpd and not hasattr(model, "ictpd"):
        raise ToolError(f"ictpd_mode={ictpd_mode!r} requires ICTPDV6 module")

    threshold_info = _resolve_small_object_threshold(args)
    small_threshold = float(threshold_info["threshold_px"])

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
    ref_local_plus: Dict[str, Any] = {}
    ref_local_minus: Dict[str, Any] = {}
    ref_local_plus_groups: Dict[str, Any] = {}
    ref_local_minus_groups: Dict[str, Any] = {}
    ref_region_plus: Dict[str, Any] = {}
    ref_region_minus: Dict[str, Any] = {}
    ecsr_acc: Dict[str, float] = {}
    ecsr_cnt: Dict[str, int] = {}
    shared_ecsr_acc: Dict[str, float] = {}
    shared_ecsr_cnt: Dict[str, int] = {}
    shared_loss_acc: Dict[str, float] = {}
    shared_loss_cnt: Dict[str, int] = {}
    ictpd_acc: Dict[str, float] = {}
    ictpd_cnt: Dict[str, int] = {}
    hist = {"C": _new_hist(), "V": _new_hist(), "N": _new_hist()}
    strata_acc = {name: _new_stratum() for name in EVIDENCE_REGIONS}
    weight_acc = _new_weight_acc()
    nflip_acc = _new_nflip_acc()
    photo_cand: Dict[str, Any] = {}
    photo_ref: Dict[str, Any] = {}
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
    empty_cand = _new_empty_acc()
    empty_ref = _new_empty_acc()
    comp_cand = _new_component_acc()
    comp_ref = _new_component_acc()
    n_batches = 0
    selector = ECSRV6("v6_full")

    amp_ctx = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp)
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

            with amp_ctx:
                p1, p2, feats, _d1, _d2, main = encode_forward(model, t1, t2)
                rp1, rp2, rfeats, _rd1, _rd2, rmain = encode_forward(model_ref, t1, t2)
                pt1 = pt2 = None
                if not args.no_photometric:
                    ph_gen = torch.Generator(device=dev)
                    ph_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 211) % (2 ** 63 - 1))
                    pt1 = photometric(t1, ph_gen)
                    pt2 = photometric(t2, ph_gen)
                    _, _, _, _, _, main_ph = encode_forward(model, pt1, pt2)
                    _, _, _, _, _, rmain_ph = encode_forward(model_ref, pt1, pt2)
                else:
                    main_ph = rmain_ph = None

                ref_gen = torch.Generator(device=dev)
                ref_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 17) % (2 ** 63 - 1))
                state = selector.select(rmain, mask, mode="v6_full", generator=ref_gen)
                cand_shared_rep = replay_v6_logits(model, p1, p2, feats, mask, state)
                ref_shared_rep = replay_v6_logits(model_ref, rp1, rp2, rfeats, mask, state)

                own_state = None
                own_rep = None
                if use_ecsr:
                    own_gen = torch.Generator(device=dev)
                    own_gen.manual_seed((int(args.seed) * 1000003 + batch_idx * 7919 + 31) % (2 ** 63 - 1))
                    own_state = model.ecsr.select(main, mask, mode=ecsr_mode, generator=own_gen)
                    own_rep = replay_v6_logits(model, p1, p2, feats, mask, own_state)

                evidence = None
                tstats = None
                if use_ictpd:
                    if pt1 is None:
                        use_pt1, use_pt2 = t1, t2
                    else:
                        use_pt1, use_pt2 = pt1, pt2
                    ev1, ev2, g1, g2 = clean_and_view_features_v6(model, t1, t2, use_pt1, use_pt2)
                    _anchor, _tloss, tstats, evidence = model.ictpd.teacher_evidence(
                        t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode=ictpd_mode
                    )
                shared_loss, shared_stats = selector.region_loss(
                    (main, cand_shared_rep["plus"], cand_shared_rep["minus"]), mask, state, mode="v6_full"
                )
                shared_sel_stats = selector.select_stats(state)
                if use_ecsr:
                    own_loss, own_stats = model.ecsr.region_loss(
                        (main, own_rep["plus"], own_rep["minus"]), mask, own_state, mode=ecsr_mode
                    )
                    own_sel_stats = model.ecsr.select_stats(own_state)
                else:
                    own_loss = own_stats = own_sel_stats = None

            margin = _margin(main)
            rmargin = _margin(rmain)
            pred = (margin > 0) & valid
            rpred = (rmargin > 0) & valid
            ref_groups = v6_groups_from_state(state)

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

            cand_groups, _cgt, _cvalid, _cpred = v6_group_masks_from_margin(margin, mask)
            for name in GROUP_NAMES:
                group_counts[name] += int(cand_groups[name].sum().item())
            valid_px += int(valid.sum().item())
            for name, val in error_subtypes_from_margin(margin, mask).items():
                subtype_counts[name] += int(val)

            # ---- ECSR statistics: shared reference windows (all arms) ----
            d5._accumulate_stats(shared_ecsr_acc, shared_ecsr_cnt, shared_sel_stats)
            d5._accumulate_stats(shared_loss_acc, shared_loss_cnt, shared_stats)
            if use_ecsr:
                d5._accumulate_stats(ecsr_acc, ecsr_cnt, own_sel_stats)
                d5._accumulate_stats(ecsr_acc, ecsr_cnt, own_stats)

            # ---- local +/-20% replays on shared reference windows ----
            for label, acc, gacc, racc in (
                ("plus", local_plus, local_plus_groups, region_plus_groups),
                ("minus", local_minus, local_minus_groups, region_minus_groups),
            ):
                p_pred = (cand_shared_rep[label][:, 1].float() - cand_shared_rep[label][:, 0].float()) > 0
                tr = transitions_from_masks(pred, p_pred, valid, base_gt=gt, groups=ref_groups)
                add_transitions(acc, tr)
                for gname in GROUP_NAMES:
                    add_transitions(gacc, {gname: tr[gname]})
                st_region = {"selected_region": state["intervention_region"]}
                trp = transitions_from_masks(pred, p_pred, valid, base_gt=gt, groups=st_region)
                add_transitions(racc, {"selected_region": trp["selected_region"]})
                add_transitions(acc, {"selected_region": trp["selected_region"]})

                r_pred = (ref_shared_rep[label][:, 1].float() - ref_shared_rep[label][:, 0].float()) > 0
                rtr = transitions_from_masks(rpred, r_pred, valid, base_gt=gt, groups=ref_groups)
                racc_ref = ref_local_plus if label == "plus" else ref_local_minus
                rgacc_ref = ref_local_plus_groups if label == "plus" else ref_local_minus_groups
                rreg_ref = ref_region_plus if label == "plus" else ref_region_minus
                add_transitions(racc_ref, rtr)
                for gname in GROUP_NAMES:
                    add_transitions(rgacc_ref, {gname: rtr[gname]})
                rtrp = transitions_from_masks(rpred, r_pred, valid, base_gt=gt, groups=st_region)
                add_transitions(rreg_ref, {"selected_region": rtrp["selected_region"]})
                add_transitions(racc_ref, {"selected_region": rtrp["selected_region"]})

            # ---- reference normal -> candidate normal transitions ----
            tr_ref = transitions_from_masks(rpred, pred, valid, base_gt=gt, groups=ref_groups)
            add_transitions(ref_trans, tr_ref)
            for gname in GROUP_NAMES:
                add_transitions(ref_groups_acc, {gname: tr_ref[gname]})

            # ---- both models perturbed on the same windows ----
            r_plus = (ref_shared_rep["plus"][:, 1].float() - ref_shared_rep["plus"][:, 0].float()) > 0
            r_minus = (ref_shared_rep["minus"][:, 1].float() - ref_shared_rep["minus"][:, 0].float()) > 0
            c_plus = (cand_shared_rep["plus"][:, 1].float() - cand_shared_rep["plus"][:, 0].float()) > 0
            c_minus = (cand_shared_rep["minus"][:, 1].float() - cand_shared_rep["minus"][:, 0].float()) > 0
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

            # ---- fixed photometric view transitions (reference and candidate) ----
            if not args.no_photometric:
                ph_pred = (main_ph[:, 1].float() - main_ph[:, 0].float()) > 0
                rph_pred = (rmain_ph[:, 1].float() - rmain_ph[:, 0].float()) > 0
                add_transitions(photo_cand, transitions_from_masks(pred, ph_pred, valid, base_gt=gt, groups=ref_groups))
                add_transitions(photo_ref, transitions_from_masks(rpred, rph_pred, valid, base_gt=gt, groups=ref_groups))

            # ---- ICTPD v6 evidence (shared clean/photometric views where available) ----
            if use_ictpd:
                d5._accumulate_stats(ictpd_acc, ictpd_cnt, tstats)
                C_map, V_map, N_map = model.ictpd.evidence_maps(mask, evidence)
                vmask = valid.unsqueeze(1)
                _hist_add(hist["C"], C_map, vmask)
                _hist_add(hist["V"], V_map, vmask)
                _hist_add(hist["N"], N_map, vmask)
                ncc = C_map[:, 0].detach().float().cpu()
                nvv = V_map[:, 0].detach().float().cpu()
                nnn = N_map[:, 0].detach().float().cpu()
                m_cpu = margin.detach().float().cpu()
                valid_c = valid.detach().cpu()
                gt_c = gt.detach().cpu()
                near_fg_c = _dilate(gt_c, 4)
                far_bg_c = valid_c & (~gt_c) & (~near_fg_c)
                h0_c = far_bg_c & (m_cpu > -1.0)
                h1_c = gt_c & (m_cpu < 1.0)
                cand_groups_cpu = {k: v.detach().cpu().bool() for k, v in cand_groups.items()}
                regions_cpu = {
                    "real_change": gt_c & valid_c,
                    "far_background": far_bg_c,
                    "H0": h0_c,
                    "H1": h1_c,
                    **cand_groups_cpu,
                }
                for name in EVIDENCE_REGIONS:
                    _accumulate_stratum(strata_acc[name], ncc, nvv, nnn, regions_cpu[name])
                _accumulate_weight(weight_acc, margin, C_map[:, 0].float(), V_map[:, 0].float(), N_map[:, 0].float(), mask)
                if main_ph is not None:
                    _accumulate_nflip(
                        nflip_acc, N_map[:, 0], pred, ph_pred=((main_ph[:, 1].float() - main_ph[:, 0].float()) > 0),
                        valid=valid, gt=gt,
                    )
                _s_loss, s_stats = model.ictpd.student_loss(main, mask, evidence, mode=ictpd_mode)
                d5._accumulate_stats(ictpd_acc, ictpd_cnt, s_stats)

            # ---- LEVIR empty-image and small-object statistics ----
            _accumulate_empty(empty_cand, gt, pred, valid)
            _accumulate_empty(empty_ref, gt, rpred, valid)
            _accumulate_components(comp_cand, gt, pred, small_threshold)
            _accumulate_components(comp_ref, gt, rpred, small_threshold)

    backbone = metrics_from_counts(*counts)
    sweep: Dict[str, Any] = {"thresholds": [float(t) for t in THRESHOLDS], "points": []}
    for thr in THRESHOLDS:
        m = metrics_from_counts(*thresh_counts[float(thr)])
        sweep["points"].append({"threshold": float(thr), **m})
    sweep["default_argmax"] = {
        k: backbone[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "iou", "oa", "kappa")
    }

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
    shared_ecsr_scalars = d5._finalize_stats(shared_ecsr_acc, shared_ecsr_cnt)
    shared_loss_scalars = d5._finalize_stats(shared_loss_acc, shared_loss_cnt)
    ictpd_scalars = d5._finalize_stats(ictpd_acc, ictpd_cnt)
    weight_out = _finalize_weight(weight_acc)
    strata_out = {
        "available": bool(use_ictpd),
        "definitions": dict(EVIDENCE_STRATA_DEFINITIONS),
        "fraction_definitions": {
            "stable_background": "fraction with C >= 0.5 and N < 0.25",
            "stable_change": "fraction with V >= 0.5 and N < 0.25",
            "stable_any": "fraction with max(C,V,N) >= 0.5 and N < 0.25",
            "C_dominant": "fraction with C > V and C > N",
            "V_dominant": "fraction with V > C and V > N",
            "N_dominant": "fraction with N > C and N > V",
        },
        "regions": {name: _finalize_stratum(strata_acc[name]) for name in EVIDENCE_REGIONS} if use_ictpd else {},
        "student_weighting": weight_out if use_ictpd else {},
        "n_background_flip": _finalize_nflip(
            nflip_acc, available=bool(use_ictpd and not args.no_photometric)
        ),
        "quantile_cap_per_region_map": QUANTILE_CAP,
    }
    ref_both = dict(both_pert)
    ref_both["ref_minus_new_fn_rate"] = (
        both_pert["ref_minus_new_fn"] / both_pert["ref_base_tp"]
    ) if both_pert["ref_base_tp"] else None
    ref_both["cand_minus_new_fn_rate"] = (
        both_pert["cand_minus_new_fn"] / both_pert["cand_base_tp"]
    ) if both_pert["cand_base_tp"] else None
    ref_both["ref_plus_new_fp_rate"] = (
        both_pert["ref_plus_new_fp"] / both_pert["ref_base_tn"]
    ) if both_pert["ref_base_tn"] else None
    ref_both["cand_plus_new_fp_rate"] = (
        both_pert["cand_plus_new_fp"] / both_pert["cand_base_tn"]
    ) if both_pert["cand_base_tn"] else None

    payload: Dict[str, Any] = {
        "schema": SCHEMA,
        "tool_version": TOOL_VERSION,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": args.run or config.get("run") or ckpt_path.parent.name,
        "dataset": canonical_dataset(str(args.dataset)),
        "split": "val",
        "diagnostic_protocol": {
            "reference_checkpoint_required": True,
            "window_source": "reference_B",
            "shared_windows_for_all_models": True,
            "shared_photometric_view": not bool(args.no_photometric),
            "amp": "bf16_autocast" if amp else "fp32",
            "window_selection": "ECSRV6.select on reference baseline-B normal main logits",
            "local_replay": "+/-20% D at stages 2/3 on shared reference windows; BN batch stats without running-stat updates",
        },
        "checkpoint": {
            "path": str(ckpt_path),
            "config_path": str(cfg_path),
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
            "window_source": "reference_B",
            "strength": float(INTERVENTION_STRENGTH),
            "protect_radius": int(PROTECT_RADIUS),
            "scalars": ecsr_scalars if use_ecsr else {},
            "shared_window_selection_scalars": shared_ecsr_scalars,
            "shared_window_region_loss_scalars": shared_loss_scalars,
            "local_perturbation": {
                "plus": finalize_transitions(local_plus),
                "minus": finalize_transitions(local_minus),
                "plus_by_group": finalize_transitions(local_plus_groups),
                "minus_by_group": finalize_transitions(local_minus_groups),
                "plus_by_selected_region": finalize_transitions(region_plus_groups),
                "minus_by_selected_region": finalize_transitions(region_minus_groups),
            },
            "definition": (
                "Shared reference-B intervention windows (ECSRV6.select on reference normal logits) and "
                "reference-B error groups are reused for every arm; selected_region = shared windows dilated by 4 px. "
                "candidate scalars use the candidate's own selection/region loss; shared_window_* use the B windows."
            ),
        },
        "ictpd_v6": {
            "available": bool(use_ictpd),
            "mode": ictpd_mode if use_ictpd else None,
            "scalars": ictpd_scalars,
            "reference_state": model.ictpd.reference_state() if use_ictpd else None,
            "evidence_histograms": {k: _finalize_hist(v) for k, v in hist.items()} if use_ictpd else {},
            "evidence_strata": strata_out,
            "definition": (
                "C=c*(1-a)*(1-b) conservative stable background; V=c*a*b cross-time valid change; "
                "N=c*|a-b| photometric new evidence; a/b are used_q50..used_q90 normalized e0/e1 "
                "with l=max(0,Q50), u=Q90 and gap clamp; raw quantiles are reported in scalars/reference_state."
            ),
        },
        "photometric_perturbation": {
            "available": not bool(args.no_photometric),
            "candidate": finalize_transitions(photo_cand) if not args.no_photometric else {},
            "reference": finalize_transitions(photo_ref) if not args.no_photometric else {},
            "definition": (
                "One fixed photometric view per batch (same random stream for reference and candidate); "
                "normal predictions before/after perturbation, grouped by reference-B error groups."
            ),
        },
        "reference_comparison": {
            "available": True,
            "checkpoint": str(ref_ckpt_path),
            "reference": ref_info,
            "normal_transitions": finalize_transitions(ref_trans),
            "normal_transitions_by_group": finalize_transitions(ref_groups_acc),
            "local_perturbation": {
                "plus": finalize_transitions(ref_local_plus),
                "minus": finalize_transitions(ref_local_minus),
                "plus_by_group": finalize_transitions(ref_local_plus_groups),
                "minus_by_group": finalize_transitions(ref_local_minus_groups),
                "plus_by_selected_region": finalize_transitions(ref_region_plus),
                "minus_by_selected_region": finalize_transitions(ref_region_minus),
            },
            "both_perturbed": ref_both,
            "definition": (
                "normal_transitions: base=reference-B normal prediction, perturbation=candidate normal prediction; "
                "both_perturbed: the same shared reference-B intervention windows applied to reference and candidate; "
                "rates use base_tp/base_tn denominators."
            ),
        },
        "special_error_analysis": {
            "empty_images": {
                "definitions": EMPTY_IMAGE_DEFINITION,
                "candidate": _finalize_empty(empty_cand),
                "reference": _finalize_empty(empty_ref),
            },
            "small_objects": {
                "threshold_info": threshold_info,
                "candidate": _finalize_components(comp_cand, small_threshold, threshold_info),
                "reference": _finalize_components(comp_ref, small_threshold, threshold_info),
            },
        },
        "errors": [],
        "warnings": (
            ["--no-photometric: photometric transitions and shared photometric teacher views disabled (debug only)"]
            if args.no_photometric else []
        ),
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
