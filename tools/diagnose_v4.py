#!/usr/bin/env python3
"""Run4 fixed-validation diagnostics for ICTPD v4 and ECSR v4 (schema: run4-diagnostics-1).

The tool evaluates a Run4 checkpoint on the fixed validation subset of one
dataset and emits a single JSON file consumed by ``tools/summarize_v4_val.py``:

* backbone binary metrics on the subset (ignore mask == 255),
* ICTPD-v4 router counterfactual: same weights, same batch, prediction with the
  actual router gates vs the same graph with gates forced to 0.  Sign
  convention: ``delta_fp = fp(actual_gates) - fp(gates_zeroed)`` and
  ``delta_fn = fn(actual_gates) - fn(gates_zeroed)``; negative means the router
  reduces errors relative to the ungated graph,
* ICTPD v4 per-stage scalars/series from ``ICTPDV4.diagnose_batch`` (only when
  ``ictpd_mode`` starts with ``v4_`` and is not ``off``),
* ECSR v4 scalars/series from ``ECSRV4.diagnose_batch`` (only when
  ``ecsr_mode`` starts with ``v4_``) plus subset-level aggregates and the
  pair ranking AUROC used by the Run4 E4 gate.

Fixed subset
------------
The subset is drawn from the dataset split list exactly like
``tools/diagnose_v3.py``: among the val sample ids, rank by
``sha256(f"{seed}:{name}")`` ascending and keep the first ``min(num_images,
len(val))`` ids, then sort the chosen ids lexicographically.  The fingerprint
is ``sha256("\\n".join(chosen_ids))``.  If ``num_images`` covers the whole val
split the fingerprint is the ordered full val list.  Only ``--split val`` is
accepted; ``--split test`` / ``train`` are rejected (exit code 2).

Series storage
--------------
``diagnose_batch`` returns per-pixel/per-cell series.  For a 256-image val
subset those are millions of values (ECSR flattens every valid pixel), so the
JSON keeps only the first ``--series-max-rows`` (default 4096) rows of each
series key and records totals in ``series_meta``.  All scalars are computed
from the complete stream over every batch, never from the truncated series.

Device: ``--device cpu`` or ``--device cuda:N``.  Inference runs under
``torch.no_grad()`` with the model in eval mode.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.build import build_model, model_config  # noqa: E402
from models.data import ChangeDetectionDataset, canonical_dataset  # noqa: E402
from models.metrics import ConfusionMatrix  # noqa: E402

SCHEMA = "run4-diagnostics-1"
TOOL_VERSION = "diagnose_v4-1.0"
EXPECTED_CROP_SIZE = 256
DEFAULT_NUM_IMAGES = 256
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 8
DEFAULT_WORKERS = 4
DEFAULT_DATA_ROOT = "/share_datasets/CD"
DEFAULT_OUTPUT_ROOT = "/home/yqwang/outputs/TIER-CD"
DEFAULT_SERIES_MAX_ROWS = 4096
ICTPD_V4_STATS_VERSION = "ictpd-v4-stats-1"
ROUTER_STAGES = (1, 2)
ICTPD_STAGES = ("stage2", "stage3")
MODE_KEYS = (
    "tfm_mode",
    "deep_supervision",
    "joint_encode",
    "ictpd_mode",
    "ecsr_mode",
    "router_mode",
)


class ToolError(RuntimeError):
    """User-facing diagnostics error (reported without a traceback)."""


# ---------------------------------------------------------------------------
# Hashing / JSON helpers
# ---------------------------------------------------------------------------


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_number(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def json_safe(value):
    """Recursively convert tensors/numpy scalars for strict JSON output.

    Non-finite floats (NaN/Inf) become ``None`` so ``json.dump(allow_nan=False)``
    can never emit ``NaN``/``Infinity`` tokens.
    """
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu()
        if t.numel() == 1:
            if t.dtype == torch.bool:
                return bool(t.item())
            if not t.is_floating_point():
                return int(t.item())
            return json_safe(float(t.item()))
        return [json_safe(v) for v in t.tolist()]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, str):
        return value
    try:
        return json_safe(float(value))
    except (TypeError, ValueError):
        return str(value)


def write_json_atomic(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(json_safe(data), fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def load_json_file(path) -> Any:
    path = Path(path)
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    except OSError as exc:
        raise ToolError(f"cannot read JSON file {path}: {exc}") from exc
    except ValueError as exc:
        raise ToolError(f"malformed JSON file {path}: {exc}") from exc


def _tensor_to_float(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().float().cpu().item()
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _tensor_to_int(value) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return int(round(v))


# ---------------------------------------------------------------------------
# Fixed val subset (same rule as tools/diagnose_v3.py)
# ---------------------------------------------------------------------------


def select_subset_names(names: Sequence[str], size: int, seed: int = DEFAULT_SEED) -> Tuple[List[str], str]:
    """Return ``(sample_ids, fingerprint)`` for a deterministic val subset.

    Selection is by ascending ``sha256(f"{seed}:{name}")`` over the val sample
    ids; the chosen ids are returned sorted lexicographically and the
    fingerprint is ``sha256("\\n".join(chosen_ids))``.
    """
    names = [str(n) for n in names]
    if len(set(names)) != len(names):
        raise ToolError("duplicate sample ids in val list; refusing to build subset")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ToolError(f"subset size must be a positive integer, got {size!r}")
    if size > len(names):
        raise ToolError(
            f"requested subset size {size} exceeds val size {len(names)}; "
            "refusing to fabricate a subset"
        )
    ranked = sorted(
        names,
        key=lambda n: (hashlib.sha256(f"{seed}:{n}".encode("utf-8")).hexdigest(), n),
    )
    chosen = sorted(ranked[:size])
    fingerprint = hashlib.sha256("\n".join(chosen).encode("utf-8")).hexdigest()
    return chosen, fingerprint


def select_samples(
    records: Sequence[Sequence[Any]], num_images: int, seed: int = DEFAULT_SEED
) -> Tuple[List[int], List[str], str, bool]:
    """Return ``(indices, sample_ids, fingerprint, is_full)`` for the fixed val pass.

    If the requested size covers the whole val split, every val record is used
    in lexicographic name order (same convention as diagnose_v3).
    """
    if not isinstance(num_images, int) or isinstance(num_images, bool) or num_images <= 0:
        raise ToolError(f"--num-images must be a positive integer, got {num_images!r}")
    names = [str(r[3]) for r in records]
    if not names:
        raise ToolError("val split is empty; cannot run diagnostics")
    if len(set(names)) != len(names):
        raise ToolError("duplicate val sample names detected")
    if num_images >= len(names):
        ordered = sorted(range(len(names)), key=lambda i: names[i])
        ids = [names[i] for i in ordered]
        fp = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        return ordered, ids, fp, True
    chosen_ids, fp = select_subset_names(names, int(num_images), int(seed))
    name_to_index = {n: i for i, n in enumerate(names)}
    indices = [name_to_index[n] for n in chosen_ids]
    return indices, chosen_ids, fp, False


# ---------------------------------------------------------------------------
# Counterfactual and confusion helpers
# ---------------------------------------------------------------------------


def binary_confusion_from_logits(main: torch.Tensor, mask: torch.Tensor) -> Tuple[int, int, int, int]:
    """Return ``(tp, fp, fn, tn)`` for ``main`` (B,2,H,W) vs ``mask`` (B,H,W).

    Change is predicted when ``main[:, 1] - main[:, 0] > 0`` (equivalent to
    ``sigmoid(margin) > 0.5``); ``mask == 255`` pixels are ignored.
    """
    mask_l = mask.long()
    if mask_l.ndim == 4:
        mask_l = mask_l[:, 0]
    valid = mask_l != 255
    # Project convention (see models/data/dataset.py mask_to_binary, models/innovations/ecsr_v4.py):
    # mask == 1 is change, mask == 0 is unchanged background, mask == 255 is ignored.
    gt_change = mask_l == 1
    margin = main[:, 1].float() - main[:, 0].float()
    pred_change = margin > 0
    tp = int((valid & gt_change & pred_change).sum().item())
    fp = int((valid & ~gt_change & pred_change).sum().item())
    fn = int((valid & gt_change & ~pred_change).sum().item())
    tn = int((valid & ~gt_change & ~pred_change).sum().item())
    return tp, fp, fn, tn


def counterfactual_deltas(
    fp_actual: int, fn_actual: int, fp_no_gate: int, fn_no_gate: int
) -> Dict[str, int]:
    """Sign convention: delta = actual_gates - gates_zeroed (negative = router helps)."""
    return {
        "delta_fp": int(fp_actual) - int(fp_no_gate),
        "delta_fn": int(fn_actual) - int(fn_no_gate),
    }


# ---------------------------------------------------------------------------
# AUROC helper (pair ranking separation)
# ---------------------------------------------------------------------------


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> Optional[float]:
    """Mann-Whitney AUROC ``P(score_pos > score_neg) + 0.5 P(tie)``; None if a class is empty."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    n_pos, n_neg = int(pos.size), int(neg.size)
    if n_pos == 0 or n_neg == 0:
        return None
    neg_sorted = np.sort(neg)
    left = np.searchsorted(neg_sorted, pos, side="left")
    right = np.searchsorted(neg_sorted, pos, side="right")
    wins = float(left.sum()) + 0.5 * float((right - left).sum())
    return wins / (float(n_pos) * float(n_neg))


PAIR_AUROC_DEFINITION = (
    "AUROC of pair_sep = s*(m_i - m_j) from ECSR v4 series over neighbour-error pixels, "
    "distinguishing detached counterfactual U <= 0 (positive) from U > 0 (negative); "
    "null if either class is empty."
)


# ---------------------------------------------------------------------------
# ICTPD v4 scalar aggregation and series collection
# ---------------------------------------------------------------------------

ICTPD_COUNT_KEYS = (
    "valid_cells_n",
    "gt_stable_n",
    "gt_changed_n",
    "pos_group_n",
    "neg_group_n",
    "stable_fp_n",
)
ICTPD_SUM_KEYS = ("pos_weight_sum", "neg_weight_sum", "pos_mass", "neg_mass")
ICTPD_WEIGHTED_KEYS = {
    "g_mean": "valid_cells_n",
    "g_abs_mean": "valid_cells_n",
    "g_positive_fraction": "valid_cells_n",
    "g_mean_stable": "gt_stable_n",
    "g_mean_changed": "gt_changed_n",
    "excess_clean_mean_stable": "gt_stable_n",
    "excess_clean_mean_changed": "gt_changed_n",
    "coverage_pos": "pos_group_n",
    "coverage_neg": "neg_group_n",
    "stable_fp_coverage_neg": "stable_fp_n",
}


class IctpdAccumulator:
    """Aggregate ICTPDV4.diagnose_batch outputs over the fixed val subset."""

    def __init__(self, max_series_rows: int = DEFAULT_SERIES_MAX_ROWS):
        self.max_series_rows = int(max_series_rows)
        self.counts = {s: {k: 0 for k in ICTPD_COUNT_KEYS} for s in ICTPD_STAGES}
        self.sums = {s: {k: 0.0 for k in ICTPD_SUM_KEYS} for s in ICTPD_STAGES}
        self.weighted_num = {
            s: {k: 0.0 for k in ICTPD_WEIGHTED_KEYS} for s in ICTPD_STAGES
        }
        self.weighted_den = {
            s: {k: 0.0 for k in ICTPD_WEIGHTED_KEYS} for s in ICTPD_STAGES
        }
        self.series_chunks: Dict[str, Dict[str, List[torch.Tensor]]] = {
            s: {} for s in ICTPD_STAGES
        }
        self.series_rows: Dict[str, Dict[str, int]] = {s: {} for s in ICTPD_STAGES}
        self.batches = 0

    def add(self, output: Dict[str, Any]) -> None:
        scalars = output.get("scalars") or {}
        series = output.get("series") or {}
        self.batches += 1
        for s in ICTPD_STAGES:
            sc = scalars.get(s) or {}
            for k in ICTPD_COUNT_KEYS:
                v = _tensor_to_int(sc.get(k))
                if v is not None:
                    self.counts[s][k] += v
            for k in ICTPD_SUM_KEYS:
                v = _tensor_to_float(sc.get(k))
                if v is not None:
                    self.sums[s][k] += v
            for k, den_key in ICTPD_WEIGHTED_KEYS.items():
                v = _tensor_to_float(sc.get(k))
                den = _tensor_to_float(sc.get(den_key))
                if v is not None and den is not None and den > 0:
                    self.weighted_num[s][k] += v * den
                    self.weighted_den[s][k] += den
            ser = series.get(s) or {}
            for key, val in ser.items():
                if not torch.is_tensor(val):
                    continue
                flat = val.detach().reshape(-1).cpu()
                self.series_rows[s][key] = (
                    self.series_rows[s].get(key, 0) + int(flat.numel())
                )
                already = sum(int(t.numel()) for t in self.series_chunks[s].get(key, []))
                remaining = self.max_series_rows - already
                if remaining > 0 and flat.numel() > 0:
                    take = flat[:remaining].clone()
                    self.series_chunks[s].setdefault(key, []).append(take)

    def stage_scalars(self, s: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        out.update(self.counts[s])
        for k, v in self.sums[s].items():
            out[k] = float(v)
        for k in ICTPD_WEIGHTED_KEYS:
            den = self.weighted_den[s][k]
            out[k] = (self.weighted_num[s][k] / den) if den > 0 else None
        gmc = out.get("g_mean_changed")
        gms = out.get("g_mean_stable")
        out["g_gap"] = (gmc - gms) if (gmc is not None and gms is not None) else None
        return out

    def finalize(self, mode: str) -> Dict[str, Any]:
        series_out: Dict[str, Dict[str, List[Any]]] = {}
        series_meta: Dict[str, Any] = {}
        for s in ICTPD_STAGES:
            keys = sorted(self.series_chunks[s])
            stage_series: Dict[str, Any] = {}
            for key in keys:
                chunks = self.series_chunks[s][key]
                joined = torch.cat(chunks, dim=0) if chunks else torch.empty(0)
                stage_series[key] = json_safe(joined)
            stored = max(
                (
                    sum(int(c.numel()) for c in self.series_chunks[s][k])
                    for k in keys
                ),
                default=0,
            )
            row_totals = [int(self.series_rows[s].get(k, 0)) for k in keys] or [0]
            total = max(row_totals)
            if self.counts[s]["valid_cells_n"] > 0:
                total = int(self.counts[s]["valid_cells_n"])
            series_out[s] = stage_series
            series_meta[s] = {
                "total_rows": int(total),
                "stored_rows": int(stored),
                "keys": list(keys),
                "truncated": bool(stored < total),
            }
        return {
            "available": True,
            "mode": mode,
            "scalars": {s: self.stage_scalars(s) for s in ICTPD_STAGES},
            "series": series_out,
            "series_meta": {
                "max_rows_per_key": self.max_series_rows,
                "stages": series_meta,
            },
            "batches": self.batches,
        }


# ---------------------------------------------------------------------------
# ECSR v4 aggregation, AUROC and series collection
# ---------------------------------------------------------------------------


class EcsrAccumulator:
    """Aggregate ECSRV4.diagnose_batch outputs over the fixed val subset."""

    def __init__(self, max_series_rows: int = DEFAULT_SERIES_MAX_ROWS):
        self.max_series_rows = int(max_series_rows)
        self.batches = 0
        self.valid_pixels_n = 0
        self.neighbor_error_n = 0
        self.u_le0_n = 0
        self.u_gt0_n = 0
        self.sep_pos_n = 0
        self.add_n = 0
        self.remove_n = 0
        self.pair_add_n = 0
        self.pair_remove_n = 0
        self.nb_add_n = 0
        self.nb_remove_n = 0
        self.fn_total = 0
        self.fp_total = 0
        self.sep_le0_sum = 0.0
        self.sep_gt0_sum = 0.0
        self.u_sum = 0.0
        self.m_add_sum = 0.0
        self.m_remove_sum = 0.0
        self.selected_add_sum = 0.0
        self.selected_remove_sum = 0.0
        self.sep_le0_chunks: List[torch.Tensor] = []
        self.sep_gt0_chunks: List[torch.Tensor] = []
        self.series_chunks: Dict[str, List[torch.Tensor]] = {}
        self.series_total_rows = 0

    def add(self, output: Dict[str, Any]) -> None:
        series = output.get("series") or {}
        self.batches += 1
        if not series:
            return
        for key, val in series.items():
            if not torch.is_tensor(val):
                continue
            flat = val.detach().reshape(-1).cpu()
            if key == "img_idx":
                self.series_total_rows += int(flat.numel())
            already = sum(int(t.numel()) for t in self.series_chunks.get(key, []))
            remaining = self.max_series_rows - already
            if remaining > 0 and flat.numel() > 0:
                self.series_chunks.setdefault(key, []).append(flat[:remaining].clone())

        def arr(key, dtype):
            val = series.get(key)
            if not torch.is_tensor(val):
                return None
            return val.detach().reshape(-1).cpu().to(dtype)

        y = arr("y", torch.float32)
        margin = arr("margin", torch.float32)
        add = arr("add", torch.bool)
        remove = arr("remove", torch.bool)
        nv = arr("neighbor_valid", torch.bool)
        u = arr("u", torch.float32)
        sep = arr("pair_sep", torch.float32)
        use_pair = arr("use_pair", torch.bool)
        selected_loss = arr("selected_loss", torch.float32)
        if margin is None or y is None or add is None or remove is None or nv is None:
            return
        pred_change = margin > 0
        gt_change = y > 0.5
        self.valid_pixels_n += int(y.numel())
        self.neighbor_error_n += int(nv.sum().item())
        self.add_n += int(add.sum().item())
        self.remove_n += int(remove.sum().item())
        self.nb_add_n += int((nv & add).sum().item())
        self.nb_remove_n += int((nv & remove).sum().item())
        if use_pair is not None:
            self.pair_add_n += int((use_pair & add).sum().item())
            self.pair_remove_n += int((use_pair & remove).sum().item())
        self.fn_total += int((gt_change & ~pred_change).sum().item())
        self.fp_total += int((~gt_change & pred_change).sum().item())
        self.m_add_sum += float(margin[add].sum().item()) if add.any() else 0.0
        self.m_remove_sum += float(margin[remove].sum().item()) if remove.any() else 0.0
        if selected_loss is not None:
            self.selected_add_sum += (
                float(selected_loss[add].sum().item()) if add.any() else 0.0
            )
            self.selected_remove_sum += (
                float(selected_loss[remove].sum().item()) if remove.any() else 0.0
            )
        if u is not None and sep is not None:
            le0 = nv & (u <= 0)
            gt0 = nv & (u > 0)
            self.u_le0_n += int(le0.sum().item())
            self.u_gt0_n += int(gt0.sum().item())
            if nv.any():
                sep_nv = sep[nv]
                u_nv = u[nv]
                self.sep_pos_n += int((sep_nv > 0).sum().item())
                self.u_sum += float(u_nv.sum().item())
            if le0.any():
                vals = sep[le0]
                self.sep_le0_sum += float(vals.sum().item())
                self.sep_le0_chunks.append(vals.clone())
            if gt0.any():
                vals = sep[gt0]
                self.sep_gt0_sum += float(vals.sum().item())
                self.sep_gt0_chunks.append(vals.clone())

    def finalize(self, mode: str) -> Dict[str, Any]:
        den = lambda n: float(n) if n > 0 else 1.0
        pair_selected_frac = self.u_le0_n / den(self.neighbor_error_n)
        sep_mean_le0 = self.sep_le0_sum / den(self.u_le0_n)
        sep_mean_gt0 = self.sep_gt0_sum / den(self.u_gt0_n)
        sep_pos_frac = self.sep_pos_n / den(self.neighbor_error_n)
        u_mean = self.u_sum / den(self.neighbor_error_n)
        m_add_mean = self.m_add_sum / den(self.add_n)
        m_remove_mean = self.m_remove_sum / den(self.remove_n)
        l_add = self.selected_add_sum / den(self.add_n)
        l_remove = self.selected_remove_sum / den(self.remove_n)
        present = int(self.add_n > 0) + int(self.remove_n > 0)
        student = (l_add + l_remove) / float(present) if present > 0 else 0.0
        add_cov = self.add_n / den(self.fn_total)
        remove_cov = self.remove_n / den(self.fp_total)
        nb_cov_add = self.nb_add_n / den(self.add_n)
        nb_cov_remove = self.nb_remove_n / den(self.remove_n)
        sep_le0 = (
            torch.cat(self.sep_le0_chunks).numpy()
            if self.sep_le0_chunks
            else np.zeros(0, dtype=np.float32)
        )
        sep_gt0 = (
            torch.cat(self.sep_gt0_chunks).numpy()
            if self.sep_gt0_chunks
            else np.zeros(0, dtype=np.float32)
        )
        pair_auroc = compute_auroc(sep_le0, sep_gt0)
        scalars = {
            "pair_auroc": pair_auroc,
            "pair_auroc_definition": PAIR_AUROC_DEFINITION,
            "pair_selected_frac": float(pair_selected_frac),
            "pair_add_n": int(self.pair_add_n),
            "pair_remove_n": int(self.pair_remove_n),
            "add_n": int(self.add_n),
            "remove_n": int(self.remove_n),
            "pair_sep_mean_u_le0": float(sep_mean_le0),
            "pair_sep_mean_u_gt0": float(sep_mean_gt0),
            "pair_sep_positive_frac": float(sep_pos_frac),
            "valid_pixels_n": int(self.valid_pixels_n),
            "neighbor_error_n": int(self.neighbor_error_n),
            "e4_student": float(student),
            "e4_l_add": float(l_add),
            "e4_l_remove": float(l_remove),
            "e4_add_n": int(self.add_n),
            "e4_remove_n": int(self.remove_n),
            "e4_pair_add_n": int(self.pair_add_n),
            "e4_pair_remove_n": int(self.pair_remove_n),
            "e4_point_add_n": int(self.add_n - self.pair_add_n),
            "e4_point_remove_n": int(self.remove_n - self.pair_remove_n),
            "e4_no_neighbor_add_n": int(self.add_n - self.nb_add_n),
            "e4_no_neighbor_remove_n": int(self.remove_n - self.nb_remove_n),
            "e4_u_gt0_n": int(self.u_gt0_n),
            "e4_u_le0_n": int(self.u_le0_n),
            "e4_pair_selected_frac": float(pair_selected_frac),
            "e4_fn_total": int(self.fn_total),
            "e4_fp_total": int(self.fp_total),
            "e4_add_cov": float(add_cov),
            "e4_remove_cov": float(remove_cov),
            "e4_neighbor_cov_add": float(nb_cov_add),
            "e4_neighbor_cov_remove": float(nb_cov_remove),
            "e4_pair_sep_mean_u_le0": float(sep_mean_le0),
            "e4_pair_sep_mean_u_gt0": float(sep_mean_gt0),
            "e4_pair_sep_positive_frac": float(sep_pos_frac),
            "e4_u_mean": float(u_mean),
            "e4_m_add_mean": float(m_add_mean),
            "e4_m_remove_mean": float(m_remove_mean),
        }
        series_out: Dict[str, Any] = {}
        stored = 0
        keys = sorted(self.series_chunks)
        for key in keys:
            chunks = self.series_chunks[key]
            joined = torch.cat(chunks, dim=0) if chunks else torch.empty(0)
            series_out[key] = json_safe(joined)
        if keys:
            stored = max(
                sum(int(c.numel()) for c in self.series_chunks[k]) for k in keys
            )
        total = int(self.valid_pixels_n) if self.valid_pixels_n > 0 else int(self.series_total_rows)
        return {
            "available": True,
            "mode": mode,
            "scalars": json_safe(scalars),
            "series": series_out,
            "series_meta": {
                "max_rows_per_key": self.max_series_rows,
                "total_rows": int(total),
                "stored_rows": int(stored),
                "truncated": bool(stored < total),
            },
            "batches": self.batches,
        }


# ---------------------------------------------------------------------------
# Config / checkpoint / asset resolution
# ---------------------------------------------------------------------------


def resolve_config_path(explicit: str, checkpoint_path, output_path) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ToolError(f"--config not found: {path}")
        return path
    ckpt = Path(checkpoint_path)
    out = Path(output_path)
    candidates = [
        ckpt.parent / "config.json",
        ckpt.parent.parent / "config.json",
        out.parent / "config.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise ToolError(
        f"config.json not found; searched {searched}; pass --config explicitly"
    )


def config_modes(config: Dict[str, Any], ckpt_args: Dict[str, Any]) -> Dict[str, Any]:
    """Effective architecture modes from checkpoint args, cross-checked with config."""
    eff = model_config(ckpt_args if isinstance(ckpt_args, dict) else {})
    cfg = config if isinstance(config, dict) else {}
    for key in MODE_KEYS:
        if key in cfg:
            ckpt_val = eff.get(key)
            cfg_val = cfg.get(key)
            if key == "deep_supervision" or key == "joint_encode":
                same = bool(cfg_val) == bool(ckpt_val)
            else:
                same = str(cfg_val) == str(ckpt_val)
            if not same:
                raise ToolError(
                    f"config/checkpoint mode mismatch for {key}: config={cfg_val!r} checkpoint={ckpt_val!r}"
                )
    return eff


def resolve_checkpoint(config_path: Path, checkpoint_path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise ToolError(f"checkpoint not found: {ckpt_path}")
    config = load_json_file(config_path)
    if not isinstance(config, dict):
        raise ToolError(f"config must be a JSON object: {config_path}")
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - report load errors clearly
        raise ToolError(f"cannot load checkpoint {ckpt_path}: {exc}") from exc
    if not isinstance(ckpt, dict):
        raise ToolError(f"checkpoint {ckpt_path} is not a dict")
    if "model" not in ckpt or not isinstance(ckpt["model"], dict):
        raise ToolError(f"checkpoint {ckpt_path} has no state_dict under 'model'")
    if "args" not in ckpt or not isinstance(ckpt["args"], dict):
        raise ToolError(f"checkpoint {ckpt_path} has no 'args' dict")
    return ckpt, config


def _asset_path(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict):
        for key in ("path", "file", "stats_path", "bank_path"):
            if value.get(key):
                return str(value[key])
        return None
    if isinstance(value, (str, Path)):
        return str(value)
    return None


def _asset_sha(value) -> Optional[str]:
    if isinstance(value, dict):
        for key in ("sha256", "sha"):
            if value.get(key):
                return str(value[key])
    return None


def resolve_existing_path(candidates: Iterable[Optional[str]], extra_roots: Iterable[Path] = ()) -> Optional[Path]:
    roots = [Path(".")] + list(extra_roots)
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if p.is_absolute():
            if p.is_file():
                return p
            continue
        for root in roots:
            cand = (root / p) if str(root) not in ("", ".") else p
            if cand.is_file():
                return cand
    return None


def resolve_ictpd_v4_stats(
    explicit_stats: str,
    config: Dict[str, Any],
    ckpt_args: Dict[str, Any],
    dataset: str,
    config_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Locate/verify/validate ICTPD v4 centre stats JSON; returns info or None if not needed."""
    mode = model_config(ckpt_args if isinstance(ckpt_args, dict) else {}).get("ictpd_mode", "off")
    if not str(mode).startswith("v4_") or mode == "v4_sign":
        return None
    if explicit_stats:
        explicit_path = Path(explicit_stats)
        if not explicit_path.is_file():
            raise ToolError(f"--stats not found: {explicit_stats}")
    ds_dir = canonical_dataset(str(dataset))
    raw_candidates = [
        explicit_stats,
        _asset_path(config.get("ictpd_v4_center_stats")),
        _asset_path(config.get("ictpd_v4_stats")),
        _asset_path(ckpt_args.get("ictpd_v4_center_stats")),
        _asset_path(ckpt_args.get("ictpd_v4_stats")),
    ]
    roots = [p for p in (config_dir, project_root) if p is not None]
    path = resolve_existing_path(raw_candidates, roots)
    if path is None:
        # Deterministic fallbacks (sha256 verification below makes substitution safe).
        fallbacks = [
            REPO_ROOT / "docs" / "experiments" / "v1_tier" / "Run4_ictpd_v4_center_stats.json",
        ]
        if project_root is not None:
            fallbacks.append(
                project_root / "docs" / "experiments" / "v1_tier" / "Run4_ictpd_v4_center_stats.json"
            )
        if config_dir is not None:
            fallbacks.extend(
                [
                    config_dir / "ictpd_v4_center_stats.json",
                    config_dir / "assets" / ds_dir / "ictpd_v4_center_stats.json",
                ]
            )
        for cand in fallbacks:
            if cand.is_file():
                path = cand
                break
    if path is None:
        raise ToolError(
            "ICTPD v4 mode "
            f"{mode!r} requires centre statistics (ictpd_v4_center_stats.json); "
            "pass --stats or ensure config.json records ictpd_v4_center_stats.path"
        )
    actual_sha = sha256_file(path)
    expected_sha = (
        _asset_sha(config.get("ictpd_v4_center_stats"))
        or _asset_sha(config.get("ictpd_v4_stats"))
        or (config.get("ictpd_v4_stats_sha") or None)
        or _asset_sha(ckpt_args.get("ictpd_v4_center_stats"))
        or _asset_sha(ckpt_args.get("ictpd_v4_stats"))
        or (ckpt_args.get("ictpd_v4_stats_sha") or None)
    )
    if expected_sha and str(expected_sha).strip() and str(expected_sha).strip() != actual_sha:
        raise ToolError(
            f"ICTPD v4 stats sha256 mismatch: actual {actual_sha} != recorded {expected_sha}"
        )
    payload = load_json_file(path)
    if not isinstance(payload, dict):
        raise ToolError(f"ICTPD v4 stats must be a JSON object: {path}")
    if payload.get("algorithm_version") != ICTPD_V4_STATS_VERSION:
        raise ToolError(
            f"ICTPD v4 stats algorithm_version {payload.get('algorithm_version')!r} "
            f"!= {ICTPD_V4_STATS_VERSION!r}"
        )
    if not payload.get("dataset"):
        raise ToolError(f"ICTPD v4 stats has no dataset: {path}")
    if canonical_dataset(str(payload.get("dataset"))) != ds_dir:
        raise ToolError(
            f"ICTPD v4 stats dataset {payload.get('dataset')!r} != requested {dataset!r}"
        )
    if payload.get("split") != "val_fixed_256":
        raise ToolError(
            f"ICTPD v4 stats split {payload.get('split')!r} != 'val_fixed_256'"
        )
    return {
        "path": str(path),
        "sha256": actual_sha,
        "algorithm_version": payload.get("algorithm_version"),
        "dataset": payload.get("dataset"),
        "split": payload.get("split"),
    }


def checkpoint_kind(path) -> str:
    stem = Path(path).stem.lower()
    if "best" in stem:
        return "best"
    if "last" in stem:
        return "last"
    if stem == "model":
        return "checkpoint"
    return stem or "checkpoint"


def device_from_arg(arg: str) -> torch.device:
    try:
        dev = torch.device(str(arg))
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ToolError(f"invalid --device {arg!r}: {exc}") from exc
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ToolError(
            f"--device {arg!r} requested but CUDA is not available on this machine; "
            "use --device cpu for local runs"
        )
    return dev


# ---------------------------------------------------------------------------
# Model forward decomposition (mirrors TIERBaseline.forward v4 branch)
# ---------------------------------------------------------------------------


def encode_v4(model, t1: torch.Tensor, t2: torch.Tensor):
    f1, f2 = model.encode(t1, t2)
    p1 = [proj(f) for proj, f in zip(model.proj, f1)]
    p2 = [proj(f) for proj, f in zip(model.proj, f2)]
    return p1, p2


def compute_router_gates(model, p1, p2):
    router_g = []
    for stage in ROUTER_STAGES:
        d = (p1[stage] - p2[stage]).abs()
        m = (p1[stage] + p2[stage]) * 0.5
        router_g.append(model.routers[stage - 1](d, m))
    return router_g


def decode_v4(
    model,
    p1,
    p2,
    router_g=None,
    zero_gates: bool = False,
    out_size: Optional[Tuple[int, int]] = None,
):
    """Decode projected features; ``router_g=None`` is the ungated (router off) graph."""
    feats = []
    for idx, (tfm, a, b) in enumerate(zip(model.tfm, p1, p2)):
        if idx in ROUTER_STAGES and router_g is not None:
            g = router_g[idx - 1]
            if zero_gates:
                g = torch.zeros_like(g)
            d = (a - b).abs() * (1.0 + 0.25 * g)
            m = (a + b) * 0.5
            feats.append(tfm(None, None, dm=(d, m)))
        else:
            feats.append(tfm(a, b))
    d4 = feats[3]
    d3 = model.dec3(d4, feats[2])
    d2 = model.dec2(d3, feats[1])
    d1 = model.dec1(d2, feats[0])
    logits = model.head(d1)
    if out_size is None:
        out_size = p1[0].shape[-2:]
    main = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
    return d1, d2, main


def forward_v4_parts(model, t1: torch.Tensor, t2: torch.Tensor, zero_gates: bool = False):
    """Run the v4 deployment graph; returns dict with p1,p2,router_g,d1,d2,main."""
    p1, p2 = encode_v4(model, t1, t2)
    router_g = None
    if getattr(model, "router_mode", "off") == "v3":
        router_g = compute_router_gates(model, p1, p2)
    d1, d2, main = decode_v4(
        model, p1, p2, router_g=router_g, zero_gates=zero_gates, out_size=t1.shape[-2:]
    )
    return {
        "p1": p1,
        "p2": p2,
        "router_g": router_g,
        "d1": d1,
        "d2": d2,
        "main": main,
    }


# ---------------------------------------------------------------------------
# Fixed-val pass driver
# ---------------------------------------------------------------------------


def build_eval_dataset(data_root, dataset, split="val", limit=None, crop_size=EXPECTED_CROP_SIZE):
    if split != "val":
        raise ToolError(f"Run4 diagnostics only allow split='val', got {split!r}")
    lim = int(limit) if limit and int(limit) > 0 else None
    try:
        return ChangeDetectionDataset(
            str(data_root),
            dataset,
            split="val",
            crop_size=int(crop_size),
            train=False,
            limit=lim,
        )
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from exc


def _make_view_generator(seed: int):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) % (2 ** 63 - 1))
    return gen


def _ictpd_evidence(model, t1, t2, mode, view_gen):
    """Clean (ev) and teacher-view (g) projected features as in model.forward v4."""
    if mode == "v4_sign":
        return None, None, None, None
    from models.innovations.ictpd import photometric
    from models.innovations.common import freeze_bn_stats

    with freeze_bn_stats(model.encoder, model.proj):
        with torch.no_grad():
            ev1, ev2 = model.project_until3(t1, t2)
            if mode == "v4_no_interv":
                g1, g2 = ev1, ev2
            else:
                g1, g2 = model.project_until3(
                    photometric(t1, view_gen), photometric(t2, view_gen)
                )
    return ev1, ev2, g1, g2


def run_diagnostics(args) -> Dict[str, Any]:
    split = str(args.split)
    if split != "val":
        raise ToolError(
            f"Run4 diagnostics only allow --split val; got {split!r} "
            "(test/train splits are never read)"
        )
    if int(args.batch_size) <= 0:
        raise ToolError(f"--batch-size must be positive, got {args.batch_size}")
    if int(args.workers) < 0:
        raise ToolError(f"--workers must be >= 0, got {args.workers}")
    if int(args.series_max_rows) < 0:
        raise ToolError(f"--series-max-rows must be >= 0, got {args.series_max_rows}")

    ckpt_path = Path(args.checkpoint)
    output_path = Path(args.output)
    project_root = Path(args.project_root).resolve() if args.project_root else REPO_ROOT

    dev = device_from_arg(args.device)
    config_path = resolve_config_path(args.config, ckpt_path, output_path)
    ckpt, config = resolve_checkpoint(config_path, ckpt_path)
    ckpt_args = ckpt["args"]
    modes = config_modes(config, ckpt_args)
    impl_version = config.get("impl_version", ckpt_args.get("impl_version"))
    router_mode = str(modes["router_mode"])
    ictpd_mode = str(modes["ictpd_mode"])
    ecsr_mode = str(modes["ecsr_mode"])

    cfg_dataset = config.get("dataset")
    if cfg_dataset is not None and canonical_dataset(str(cfg_dataset)) != canonical_dataset(str(args.dataset)):
        raise ToolError(
            f"config dataset {cfg_dataset!r} != requested --dataset {args.dataset!r}"
        )

    ckpt_sha = sha256_file(ckpt_path)
    ckpt_epoch = ckpt.get("epoch")
    if isinstance(ckpt_epoch, torch.Tensor):
        ckpt_epoch = int(ckpt_epoch.item())
    elif ckpt_epoch is not None:
        try:
            ckpt_epoch = int(ckpt_epoch)
        except (TypeError, ValueError):
            ckpt_epoch = None
    best_f1 = ckpt.get("best_f1")
    if best_f1 is None:
        best_f1 = ckpt.get("best_val_f1")
    if best_f1 is not None:
        best_f1 = _tensor_to_float(best_f1)

    # Build the exact architecture recorded by the checkpoint and strict-load.
    try:
        model = build_model(ckpt_args, encoder_weights=None, pretrained=False)
        model.load_state_dict(ckpt["model"], strict=True)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"cannot rebuild checkpoint model from {ckpt_path}: {exc}") from exc
    model.to(dev)
    model.eval()

    # ICTPD v4 centre statistics (needed by v4_full / v4_no_interv only).
    stats_info = None
    if ictpd_mode.startswith("v4_") and ictpd_mode != "off":
        if not hasattr(model, "ictpd") or not hasattr(model.ictpd, "diagnose_batch"):
            raise ToolError(
                f"checkpoint built without an ICTPD v4 module but ictpd_mode={ictpd_mode!r}"
            )
        stats_info = resolve_ictpd_v4_stats(
            args.stats,
            config,
            ckpt_args,
            args.dataset,
            config_dir=config_path.parent,
            project_root=project_root,
        )
        if ictpd_mode != "v4_sign":
            if stats_info is None or not hasattr(model.ictpd, "set_center_stats"):
                raise ToolError(
                    f"ICTPD v4 mode {ictpd_mode!r} requires centre statistics"
                )
            payload = load_json_file(stats_info["path"])
            try:
                model.ictpd.set_center_stats(payload)
            except Exception as exc:  # noqa: BLE001
                raise ToolError(f"invalid ICTPD v4 centre stats: {exc}") from exc
            if not (
                hasattr(model.ictpd, "reference")
                and hasattr(model.ictpd, "bank2")
                and hasattr(model.ictpd, "bank3")
            ):
                raise ToolError(
                    "checkpoint ICTPD v4 module has no reference encoder/prototype bank buffers; "
                    "cannot run teacher modes"
                )

    # Fixed val subset.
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
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(args.workers),
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    cm = ConfusionMatrix(num_classes=2, device=dev)
    router_on = router_mode == "v3"
    ictpd_on = ictpd_mode.startswith("v4_") and ictpd_mode != "off"
    ecsr_on = ecsr_mode.startswith("v4_") and ecsr_mode != "off"
    if router_on and not hasattr(model, "routers"):
        raise ToolError("router_mode='v3' requires a model with routers")
    if ictpd_on and not router_on:
        raise ToolError(
            f"ictpd_mode={ictpd_mode!r} requires router_mode='v3'; "
            "ICTPD v4 diagnostics need router gates"
        )
    if ictpd_on and not (
        hasattr(model, "ictpd") and hasattr(model.ictpd, "diagnose_batch")
    ):
        raise ToolError(
            f"checkpoint built without an ICTPD v4 module but ictpd_mode={ictpd_mode!r}"
        )
    if ecsr_on and not (
        hasattr(model, "ecsr") and hasattr(model.ecsr, "diagnose_batch")
    ):
        raise ToolError(
            f"ecsr_mode={ecsr_mode!r} requires a model with an ECSR v4 module"
        )

    ictpd_acc = IctpdAccumulator(int(args.series_max_rows)) if ictpd_on else None
    ecsr_acc = EcsrAccumulator(int(args.series_max_rows)) if ecsr_on else None
    view_gen = _make_view_generator(int(args.seed)) if ictpd_on and ictpd_mode != "v4_sign" else None
    cf_actual = {"fp": 0, "fn": 0}
    cf_zero = {"fp": 0, "fn": 0}
    autocast_device = dev.type

    with torch.no_grad():
        for batch in loader:
            t1 = batch[0].to(dev, non_blocking=False).float()
            t2 = batch[1].to(dev, non_blocking=False).float()
            mask = batch[2].to(dev, non_blocking=False).long()
            if mask.ndim == 4:
                mask = mask[:, 0]

            parts = forward_v4_parts(model, t1, t2, zero_gates=False)
            main_actual = parts["main"]

            # Backbone confusion (ignore mask 255).
            margin = main_actual[:, 1].float() - main_actual[:, 0].float()
            pred = (margin > 0).long()
            cm.update(pred, mask)

            if router_on:
                _tp, fp_a, fn_a, _tn = binary_confusion_from_logits(main_actual, mask)
                with torch.autocast(device_type=autocast_device, enabled=False):
                    _d1z, _d2z, main_zero = decode_v4(
                        model,
                        parts["p1"],
                        parts["p2"],
                        router_g=parts["router_g"],
                        zero_gates=True,
                        out_size=t1.shape[-2:],
                    )
                _tpz, fp_z, fn_z, _tnz = binary_confusion_from_logits(main_zero, mask)
                cf_actual["fp"] += fp_a
                cf_actual["fn"] += fn_a
                cf_zero["fp"] += fp_z
                cf_zero["fn"] += fn_z

            if ictpd_on:
                ev1, ev2, g1, g2 = _ictpd_evidence(model, t1, t2, ictpd_mode, view_gen)
                with torch.autocast(device_type=autocast_device, enabled=False):
                    out = model.ictpd.diagnose_batch(
                        t1,
                        t2,
                        parts["p1"],
                        parts["p2"],
                        ev1,
                        ev2,
                        g1,
                        g2,
                        parts["router_g"],
                        mask,
                        main_actual,
                        mode=ictpd_mode,
                        generator=None,
                    )
                ictpd_acc.add(out)

            if ecsr_on:
                with torch.autocast(device_type=autocast_device, enabled=False):
                    out = model.ecsr.diagnose_batch(
                        parts["d1"].float(),
                        parts["d2"].float(),
                        main_actual.float(),
                        mask,
                        generator=None,
                        mode=ecsr_mode,
                    )
                ecsr_acc.add(out)

    metrics = cm.compute()
    backbone = {
        "tp": int(metrics["tp"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        "tn": int(metrics["tn"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "iou": float(metrics["iou"]),
        "oa": float(metrics["oa"]),
        "kappa": float(metrics["kappa"]),
    }

    if router_on:
        deltas = counterfactual_deltas(
            cf_actual["fp"], cf_actual["fn"], cf_zero["fp"], cf_zero["fn"]
        )
        counterfactual = {
            "available": True,
            "router_mode": router_mode,
            "delta_fp": deltas["delta_fp"],
            "delta_fn": deltas["delta_fn"],
            "fp_actual": cf_actual["fp"],
            "fn_actual": cf_actual["fn"],
            "fp_no_gate": cf_zero["fp"],
            "fn_no_gate": cf_zero["fn"],
            "threshold": 0.5,
            "prediction_rule": "pred_change = (main[:,1] - main[:,0]) > 0 == sigmoid(margin) > 0.5; mask==255 ignored",
            "convention": (
                "delta_fp = fp(actual_router_gates) - fp(router_gates_zeroed); "
                "delta_fn = fn(actual_router_gates) - fn(router_gates_zeroed). "
                "Negative delta means the router reduces that error relative to the "
                "same weights with all router gates forced to 0 (ungated graph)."
            ),
        }
    else:
        counterfactual = {
            "available": False,
            "router_mode": router_mode,
            "delta_fp": None,
            "delta_fn": None,
            "fp_actual": None,
            "fn_actual": None,
            "fp_no_gate": None,
            "fn_no_gate": None,
            "convention": (
                "delta_fp = fp(actual_router_gates) - fp(router_gates_zeroed); "
                "delta_fn = fn(actual_router_gates) - fn(router_gates_zeroed). "
                "Unavailable when router_mode != 'v3'."
            ),
        }

    if ictpd_on:
        ictpd_section = ictpd_acc.finalize(ictpd_mode)
    else:
        ictpd_section = {
            "available": False,
            "mode": ictpd_mode,
            "scalars": {},
            "series": {},
            "series_meta": {},
        }
    if ecsr_on:
        ecsr_section = ecsr_acc.finalize(ecsr_mode)
    else:
        ecsr_section = {
            "available": False,
            "mode": ecsr_mode,
            "scalars": {},
            "series": {},
            "series_meta": {},
        }

    cfg_seed = config.get("seed")
    if cfg_seed is None:
        cfg_seed = ckpt_args.get("seed", args.seed)
    report = {
        "schema": SCHEMA,
        "tool_version": TOOL_VERSION,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "run": str(args.run or config.get("run") or output_path.parent.name),
        "dataset": canonical_dataset(str(args.dataset)),
        "split": "val",
        "checkpoint": {
            "path": str(ckpt_path.resolve()),
            "sha256": ckpt_sha,
            "epoch": ckpt_epoch,
            "best_f1": best_f1,
            "file": ckpt_path.name,
            "kind": checkpoint_kind(ckpt_path),
        },
        "config": {
            "impl_version": impl_version,
            "router_mode": router_mode,
            "ictpd_mode": ictpd_mode,
            "ecsr_mode": ecsr_mode,
            "seed": cfg_seed,
            "protocol": config.get("protocol", ckpt_args.get("protocol", "strict")),
            "ictpd_bank": config.get("ictpd_bank", ckpt_args.get("ictpd_bank")),
            "ictpd_v4_center_stats": config.get(
                "ictpd_v4_center_stats", ckpt_args.get("ictpd_v4_center_stats")
            ),
        },
        "config_path": str(config_path.resolve()),
        "subset": {
            "size": int(subset_size),
            "seed": int(args.seed),
            "fingerprint": fingerprint,
            "num_images": int(args.num_images),
            "mode": "full" if is_full else "subset",
        },
        "backbone": backbone,
        "counterfactual": counterfactual,
        "ictpd": ictpd_section,
        "ecsr": ecsr_section,
        "assets": {
            "ictpd_v4_stats": stats_info,
            "ckpt_resolved": str(ckpt_path.resolve()),
        },
        "errors": [],
        "warnings": [],
    }
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="diagnose_v4.py",
        description=(
            "Run4 fixed-validation diagnostics (ICTPD v4 / ECSR v4) -> run4-diagnostics-1 JSON. "
            "Only --split val is allowed."
        ),
    )
    p.add_argument("--checkpoint", required=True, help="checkpoint .pth path (best.pth / last.pth)")
    p.add_argument("--dataset", required=True, help="dataset alias (SYSU / LEVIR / WHU / CDD)")
    p.add_argument("--run", default="", help="run name (default: config.run or output parent dir name)")
    p.add_argument("--split", default="val", help="evaluation split; only 'val' is allowed")
    p.add_argument("--output", required=True, help="output JSON path")
    p.add_argument("--device", default="cuda", help="torch device, e.g. cuda:0 or cpu (default cuda)")
    p.add_argument("--config", default="", help="explicit config.json path (default: auto-discover)")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help=f"dataset root (default {DEFAULT_DATA_ROOT})")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="run output root (accepted for Run4 script compatibility)")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument(
        "--num-images",
        "--subset",
        dest="num_images",
        type=int,
        default=DEFAULT_NUM_IMAGES,
        help=f"fixed val subset size (default {DEFAULT_NUM_IMAGES}; full val if >= val size)",
    )
    p.add_argument(
        "--seed",
        "--subset-seed",
        dest="seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"subset / diagnostics seed (default {DEFAULT_SEED})",
    )
    p.add_argument("--limit", type=int, default=0, help="debug only: truncate val records before subset selection")
    p.add_argument("--stats", default="", help="explicit ICTPD v4 centre stats JSON (default: from config)")
    p.add_argument(
        "--project-root",
        default="",
        help="project root used to resolve relative asset paths (default: repository root)",
    )
    p.add_argument(
        "--series-max-rows",
        type=int,
        default=DEFAULT_SERIES_MAX_ROWS,
        help=f"max rows stored per series key in JSON (default {DEFAULT_SERIES_MAX_ROWS}; 0 disables series values)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if str(args.split) != "val":
        print(
            f"diagnose_v4: error: --split must be 'val' (got {args.split!r}); "
            "Run4 diagnostics never read test/train splits",
            file=sys.stderr,
        )
        raise SystemExit(2)
    try:
        report = run_diagnostics(args)
        write_json_atomic(args.output, report)
    except ToolError as exc:
        print(f"diagnose_v4: error: {exc}", file=sys.stderr)
        return 2
    bb = report["backbone"]
    print(
        f"[diagnose_v4] wrote {args.output} subset={report['subset']['size']} "
        f"f1={bb['f1']:.4f} tp={bb['tp']} fp={bb['fp']} fn={bb['fn']} tn={bb['tn']} "
        f"ictpd={report['ictpd']['available']} ecsr={report['ecsr']['available']} "
        f"cf={report['counterfactual']['available']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
