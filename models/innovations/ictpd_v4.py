"""ICTPD v4 (Run4 I4): main-network route supervision of the evidence router.

The v4 module keeps the Run3 evidence router and the two-layer deployment
graph unchanged and changes only the *training* target of the per-scale router
gates ``g``.  The frozen reference encoder, prototype banks, prototype
predictor and teacher reliability machinery are inherited from ICTPD v3.

Modes
-----
``MODES = ("v4_full", "v4_no_interv", "v4_sign")``

==========================  =====================================================
mode                        behaviour
==========================  =====================================================
``v4_full``                 frozen reference + prototype bank + prototype
                            predictor; clean and photometric-augmented
                            teacher evidence; signed route target centred on
                            the registered stable/changed statistics
                            ``t = tanh((excess_clean - b) / tau)``; reliability
                            ``w = consistency * self-reliability``.
``v4_no_interv``            same as ``v4_full`` but the augmented view equals
                            the clean view (``g1/g2`` are ignored, as in
                            ``v3_no_interv``).
``v4_sign``                 no reference encoder, no bank buffers, no prototype
                            predictor and no teacher loss (``teacher_loss`` is
                            ``None``); target is the main-network direction
                            ``t = sign(n - f)``; reliability ``w = v``; no
                            evidence/augmented views are needed.
==========================  =====================================================

``needs_bank(mode)`` is True for ``("v4_full", "v4_no_interv")`` and False for
``("v4_sign",)``; unknown modes raise ``ValueError``.

Centre statistics
-----------------
``set_center_stats(stats)`` takes the JSON produced by
``tools/build_ictpd_v4_stats.py`` (schema ``ictpd-v4-stats-1``)::

    {"algorithm_version": "ictpd-v4-stats-1", "dataset": ...,
     "scales": {"stage2": {"mu0": .., "mu1": .., "b": .., "tau": ..,
                            "active": true},
                "stage3": {...}}}

``algorithm_version``, a non-empty ``dataset``, both stage entries with finite
``mu0/mu1/b/tau`` (``tau > 0``) and a boolean ``active`` consistent with
``mu1 > mu0`` are required; anything else raises ``ValueError``.  An inactive
scale contributes no student route loss and no teacher loss (auxiliary
supervision paused).  ``v4_full``/``v4_no_interv`` raise ``RuntimeError`` in
``forward``/``diagnose_batch`` if centre statistics were never set.
``v4_sign`` ignores statistics completely (``None`` or any value accepted).

Feature indexing
----------------
As in v3, ``p1/p2`` are 4-level projected feature lists and ``ev1/ev2``,
``g1/g2`` are 3-level feature lists.  For scale ``s`` in ``(0, 1)``
(``stage2``, ``stage3``) the module uses index ``s + 1``::

    stage2: p1[1], p2[1], ev1[1], ev2[1], g1[1], g2[1], router_g[0]
    stage3: p1[2], p2[2], ev1[2], ev2[2], g1[2], g2[2], router_g[1]

``router_g`` is a list/tuple ``[g_stage2, g_stage3]`` of ``(B, 1, H, W)``
tensors.  Both entries are required and must not be ``None``; missing gates
raise ``ValueError``.  ``mask`` is ``(B, H, W)`` (or ``(B, 1, H, W)``) long
with ``255`` as ignore; ``main`` is ``(B, 2, H, W)`` main logits aligned with
``mask``.

Per-cell quantities
-------------------
Main predictions are stop-gradient.  On the pixel grid::

    m_pix          = main[:, 1] - main[:, 0]
    valid_pix      = (mask != 255)
    gt_change_pix  = (mask == 1)
    pred_change_pix = sigmoid(m_pix) >= 0.5
    fp_pix         = pred_change_pix & ~gt_change_pix & valid_pix
    fn_pix         = ~pred_change_pix & gt_change_pix & valid_pix

All maps are adaptive-average-pooled onto the cell grid ``(h, w)`` of that
scale::

    v  = pool(valid_pix)                                  # valid fraction
    y  = clamp(pool(gt_change_pix) / clamp(v, 1e-6), 0, 1) # GT changed fraction
    f  = pool(fp_pix) / clamp(v, 1e-6)                     # FP / valid pixel
    n  = pool(fn_pix) / clamp(v, 1e-6)                     # FN / valid pixel

``mask == 255`` pixels contribute to neither ``f`` nor ``n`` and ``v == 0``
cells have ``f = n = 0``.  Everything above is detached float32.

Route target and reliability weight
-----------------------------------
Teacher modes reuse the v3 evidence computation on the prototype predictor
(``pair_errors`` on the clean ``ev`` features and, for ``v4_full``, on the
augmented ``g`` features; ``se`` self error, ``ce`` cross error,
``excess_clean = ce_clean - se_clean``).  The signed route target is::

    t = tanh((excess_clean - b) / tau)                    # v4_full / v4_no_interv
    t = sign(n - f)                                       # v4_sign

and the detached reliability weight is the v3 reliability ``w = r * w_self``
(``r = exp(-|excess_aug - excess_clean| / 0.5)``,
``w_self = exp(-0.5 * (se_clean + se_aug))``); for ``v4_sign`` ``w = v``.

Directional route loss
----------------------
With ``d = n - f`` (detached)::

    a = w * |d| * 1[(d * t) > 0]

Enhance group: ``t > 0`` and ``a > 0``.  Suppress group: ``t < 0`` and
``a > 0``.  Direction candidate error mass over the whole valid grid
(``v > 0``)::

    M_enhance  = sum(|d| * 1[d > 0])      # valid cells with n > f
    M_suppress = sum(|d| * 1[d < 0])      # valid cells with f > n

For each non-empty group (sum of group weights ``a > 0``)::

    group_loss = sum(a * SmoothL1(g, t, beta=1.0)) /
                 max(sum(a), 0.10 * M_dir)

using ``torch.nn.functional.smooth_l1_loss(g, t, reduction="none", beta=1.0)``.
Empty groups (``sum a == 0``) are skipped.  The scale loss is the plain mean
of its non-empty group losses.  ``student_loss`` is the plain mean of the
per-scale losses that produced at least one non-empty group; if none did, a
graph-connected zero ``(sum_s g_s.sum()) * 0`` is returned.  Inactive scales
and their gates contribute no term.  Only ``router_g`` receives gradients
from ``student_loss``; ``main``, ``p1/p2``, evidence and targets are detached.

Teacher loss
------------
Exactly as v3 teacher modes, restricted to active scales::

    teacher_loss_s = 0.5 * (self_kl + cross_kl)
    self_kl  = wmean(se_clean, v)                          # v4_no_interv
               or wmean(se, v) averaged over clean + aug   # v4_full
    cross_kl = wmean(ce_clean, v * (1 - y))                # v4_no_interv
               or wmean(ce, v * (1 - y)) averaged clean+aug # v4_full

``teacher_loss`` is the mean over active scales (a graph-connected zero
anchored to the predictor parameters if every scale is inactive).  Only the
prototype predictor parameters receive gradients.  ``v4_sign`` returns
``teacher_loss = None``.

Forward stats
-------------
``forward`` returns ``(student_loss, teacher_loss, stats)`` where ``stats`` has
exactly these 15 keys (detached scalar tensors, int64 for ``*_n`` counts):

``i4_route, i4_pos_loss, i4_neg_loss, i4_pos_weight, i4_neg_weight,
i4_pos_mass, i4_neg_mass, i4_pos_cells_n, i4_neg_cells_n, i4_g_pos_mean,
i4_g_neg_mean, i4_g_mean, i4_g_abs_mean, i4_g_positive_fraction, i4_teacher``

Only active scales are aggregated.  ``i4_route`` is detached
``student_loss`` and ``i4_teacher`` is detached ``teacher_loss`` (0.0 for
``v4_sign``).  ``i4_pos_loss``/``i4_neg_loss`` are the means over active
scales that had a non-empty enhance/suppress group (0.0 if none).
``i4_pos_weight``/``i4_neg_weight`` are sums of the group weights ``a``;
``i4_pos_mass``/``i4_neg_mass`` are sums of ``M_dir``; ``i4_pos_cells_n``/
``i4_neg_cells_n`` are group cell counts.  ``i4_g_pos_mean`` /
``i4_g_neg_mean`` are **plain means of g over the eligible group cells**
across active scales (missing group -> 0.0).  ``i4_g_mean``, ``i4_g_abs_mean``
and ``i4_g_positive_fraction`` are plain means over valid cells ``v > 0`` of
active scales (0.0 when there are none).

``diagnose_batch``
------------------
Runs under ``torch.no_grad()`` with autocast disabled and restores all module
``training`` flags; it never consumes RNG.  It returns nested dicts::

    {"scalars": {"stage2": {...}, "stage3": {...}},
     "series":  {"stage2": {...}, "stage3": {...}}}

``scalars`` values are CPU 0-dim tensors (float32; ``*_n`` counts are int64).
``series`` values are 1-D contiguous CPU tensors over the flattened valid
cells (``v > 0``, row-major over ``(b, h, w)``) with the 12 keys ``g, t, y,
v, f, n, w, a, group`` (``group`` int8: 1 enhance, -1 suppress, 0 other),
``gt_stable`` (bool: ``y <= 0.05``), ``gt_changed`` (bool: ``y >= 0.5``),
``excess_clean`` (float32; zeros for ``v4_sign``).  Scalars are computed on
the full stage grid (including inactive scales for diagnostics; only forward
pauses supervision): ``valid_cells_n, gt_stable_n, gt_changed_n,
pos_group_n, neg_group_n, pos_weight_sum, neg_weight_sum, pos_mass, neg_mass,
g_mean, g_abs_mean, g_positive_fraction, g_mean_stable, g_mean_changed,
g_gap, excess_clean_mean_stable, excess_clean_mean_changed, coverage_pos,
coverage_neg, stable_fp_n, stable_fp_coverage_neg``.  ``g_gap`` is
``g_mean_changed - g_mean_stable``; ``coverage_pos`` is the fraction of
enhance-group cells with ``g > 0``; ``coverage_neg`` is the fraction of
suppress-group cells with ``g < 0``; ``stable_fp_n`` counts valid GT-stable
cells with ``f > n``; ``stable_fp_coverage_neg`` is the fraction of those
cells with ``g < 0``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import wmean
from .ictpd import ICTPD, _autocast_off, _match_size
from .ictpd_v2 import pair_errors
from .ictpd_v3 import PredictScaleV3, _as_mask, _proj_feature, reliability

MODES = ("v4_full", "v4_no_interv", "v4_sign")
STAGES = ("stage2", "stage3")

_BANK_MODES = ("v4_full", "v4_no_interv")
_SIGN_MODE = "v4_sign"

ALGORITHM_VERSION = "ictpd-v4-stats-1"
DIRECTION_FRAC = 0.10
SMOOTH_L1_BETA = 1.0
STABLE_HARD_Y = 0.05
CHANGED_HARD_Y = 0.5

STAT_KEYS = (
    "i4_route",
    "i4_pos_loss",
    "i4_neg_loss",
    "i4_pos_weight",
    "i4_neg_weight",
    "i4_pos_mass",
    "i4_neg_mass",
    "i4_pos_cells_n",
    "i4_neg_cells_n",
    "i4_g_pos_mean",
    "i4_g_neg_mean",
    "i4_g_mean",
    "i4_g_abs_mean",
    "i4_g_positive_fraction",
    "i4_teacher",
)

DIAG_SCALAR_KEYS = (
    "valid_cells_n",
    "gt_stable_n",
    "gt_changed_n",
    "pos_group_n",
    "neg_group_n",
    "pos_weight_sum",
    "neg_weight_sum",
    "pos_mass",
    "neg_mass",
    "g_mean",
    "g_abs_mean",
    "g_positive_fraction",
    "g_mean_stable",
    "g_mean_changed",
    "g_gap",
    "excess_clean_mean_stable",
    "excess_clean_mean_changed",
    "coverage_pos",
    "coverage_neg",
    "stable_fp_n",
    "stable_fp_coverage_neg",
)

DIAG_SERIES_KEYS = (
    "g",
    "t",
    "y",
    "v",
    "f",
    "n",
    "w",
    "a",
    "group",
    "gt_stable",
    "gt_changed",
    "excess_clean",
)


def needs_bank(mode: str) -> bool:
    """Whether ``mode`` needs the reference encoder / prototype bank buffers."""
    if mode in _BANK_MODES:
        return True
    if mode == _SIGN_MODE:
        return False
    raise ValueError(f"unknown ICTPD v4 mode: {mode}")


# --------------------------------------------------------------------------- validation


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"centre stats {name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"centre stats {name} must be finite, got {value!r}")
    return out


def validate_center_stats(stats: Any) -> Dict[str, Dict[str, Any]]:
    """Validate a ``ictpd-v4-stats-1`` payload and return a normalized copy."""
    if not isinstance(stats, dict):
        raise ValueError("centre stats must be a dict produced by tools/build_ictpd_v4_stats.py")
    version = stats.get("algorithm_version")
    if version != ALGORITHM_VERSION:
        raise ValueError(
            f"centre stats algorithm_version must be {ALGORITHM_VERSION!r}, got {version!r}"
        )
    dataset = stats.get("dataset")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("centre stats must contain a non-empty string 'dataset'")
    scales = stats.get("scales")
    if not isinstance(scales, dict):
        raise ValueError("centre stats must contain a 'scales' dict with stage2/stage3")
    out: Dict[str, Dict[str, Any]] = {}
    for stage in STAGES:
        entry = scales.get(stage)
        if not isinstance(entry, dict):
            raise ValueError(f"centre stats missing scale entry {stage!r}")
        vals: Dict[str, Any] = {}
        for key in ("mu0", "mu1", "b", "tau"):
            if key not in entry:
                raise ValueError(f"centre stats {stage} missing {key!r}")
            vals[key] = _finite_number(entry[key], f"{stage}.{key}")
        if not vals["tau"] > 0.0:
            raise ValueError(f"centre stats {stage}.tau must be positive, got {vals['tau']}")
        active = entry.get("active")
        if not isinstance(active, bool):
            raise ValueError(f"centre stats {stage}.active must be a bool, got {active!r}")
        consistent = bool(vals["mu1"] > vals["mu0"])
        if active != consistent:
            raise ValueError(
                f"centre stats {stage}.active={active} inconsistent with "
                f"mu1>mu0={consistent} (mu0={vals['mu0']}, mu1={vals['mu1']})"
            )
        vals["active"] = active
        out[stage] = vals
    return out


def _check_router_gate(
    router_g: Any, stage_index: int, batch: int, size: Tuple[int, int]
) -> torch.Tensor:
    """Validate one router gate; missing/None gates raise a clear ValueError."""
    stage = STAGES[stage_index]
    if router_g is None or not isinstance(router_g, (list, tuple)) or len(router_g) < 2:
        raise ValueError(
            "ICTPDV4 route supervision requires router_g=[g_stage2, g_stage3] "
            "with both router gates present"
        )
    gate = router_g[stage_index]
    if gate is None:
        raise ValueError(
            f"router_g[{stage_index}] ({stage}) is None; v4 route supervision requires router gates"
        )
    if not torch.is_tensor(gate):
        raise ValueError(
            f"router_g[{stage_index}] ({stage}) must be a tensor, got {type(gate).__name__}"
        )
    expected = (int(batch), 1, int(size[0]), int(size[1]))
    if tuple(gate.shape) != expected:
        raise ValueError(
            f"router_g[{stage_index}] ({stage}) has shape {tuple(gate.shape)}, expected {expected}"
        )
    return gate


def _check_feature_tensor(
    tensor: torch.Tensor,
    stage: str,
    name: str,
    channels: int,
    batch: int,
    size: Tuple[int, int],
) -> None:
    if tensor.ndim != 4:
        raise ValueError(f"{stage} {name} must be 4D (B, C, H, W), got {tuple(tensor.shape)}")
    if (
        int(tensor.shape[0]) != int(batch)
        or int(tensor.shape[1]) != int(channels)
        or (int(tensor.shape[-2]), int(tensor.shape[-1])) != (int(size[0]), int(size[1]))
    ):
        raise ValueError(
            f"{stage} {name} shape {tuple(tensor.shape)} incompatible with "
            f"{(int(batch), int(channels), int(size[0]), int(size[1]))}"
        )


# --------------------------------------------------------------------------- cell maps


def _cell_maps(
    mask_t: torch.Tensor, main_t: torch.Tensor, size: Tuple[int, int]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Detached per-cell ``(y, v, f, n)`` maps ``(B, 1, h, w)`` float32."""
    size = (int(size[0]), int(size[1]))
    valid_pix = (mask_t != 255).float()
    gt_change_pix = (mask_t == 1).float()
    m_pix = main_t[:, 1] - main_t[:, 0]
    pred_change_pix = (torch.sigmoid(m_pix) >= 0.5).float()
    fp_pix = pred_change_pix * (1.0 - gt_change_pix) * valid_pix
    fn_pix = (1.0 - pred_change_pix) * gt_change_pix * valid_pix

    def pool(x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x.unsqueeze(1), size)

    v = pool(valid_pix)
    gt_frac = pool(gt_change_pix)
    fp_frac = pool(fp_pix)
    fn_frac = pool(fn_pix)
    v_safe = v.clamp_min(1e-6)
    y = (gt_frac / v_safe).clamp(0.0, 1.0)
    f = fp_frac / v_safe
    n = fn_frac / v_safe
    return (
        y.detach().float(),
        v.detach().float(),
        f.detach().float(),
        n.detach().float(),
    )


def _safe_ratio(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """``num / den`` (0 when ``den <= 0``) for detached scalar accumulators."""
    num = num.float()
    den = den.float()
    return (num / den.clamp_min(1.0)) * (den > 0).float()


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    return _safe_ratio((x.float() * m).sum(), m.sum())


class ICTPDV4(ICTPD):
    """Run4 ICTPD v4 module (see module docstring for the full contract)."""

    def __init__(
        self,
        scales: Sequence[int] = (96, 160),
        k: int = 16,
        mode: str = "v4_full",
        stats: Optional[dict] = None,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v4 mode: {mode}")
        if len(scales) != 2:
            raise ValueError(f"ICTPDV4 expects 2 scales, got {len(scales)}")
        if mode == _SIGN_MODE:
            nn.Module.__init__(self)
            self.mode = mode
            self.k = int(k)
            self.bank_meta: Dict[str, Any] = {}
            self.scales = nn.ModuleList(
                [PredictScaleV3(c, k=k, mode="v3_no_pred") for c in scales]
            )
            self.center_stats: Optional[Dict[str, Dict[str, Any]]] = None
            self._center_stats = None
            self._stats_ready = False
            return
        super().__init__(scales=scales, k=k)
        self.mode = mode
        self.scales = nn.ModuleList(
            [PredictScaleV3(c, k=k, mode="v3_full") for c in scales]
        )
        self.center_stats: Optional[Dict[str, Dict[str, Any]]] = None
        self._center_stats = None
        self._stats_ready = False
        if stats is not None:
            self.set_center_stats(stats)

    # ------------------------------------------------------------------ centre stats

    def set_center_stats(self, stats: dict) -> None:
        """Validate and install the ``ictpd-v4-stats-1`` centre statistics."""
        if self.mode == _SIGN_MODE:
            # v4_sign has no teacher target and ignores stats entirely.
            return None
        normalized = validate_center_stats(stats)
        self.center_stats = normalized
        self._center_stats = normalized
        self._stats_ready = True
        return None

    # ------------------------------------------------------------------ init / bank

    def init_from_student(self, encoder_state_dict, bank_payload=None):
        """Copy the frozen reference encoder from the student; load banks if given."""
        if self.mode == _SIGN_MODE:
            return {"source": "none", "bank_meta": {}}
        return super().init_from_student(encoder_state_dict, bank_payload)

    def load_bank(self, payload):
        """Load the prototype bank payload ``{'bank2','bank3','meta'}`` (no-op for v4_sign)."""
        if self.mode == _SIGN_MODE:
            return None
        return super().load_bank(payload)

    # ------------------------------------------------------------------ validation

    def _validate_teacher_support(self, mode: str) -> None:
        if (
            not hasattr(self, "reference")
            or not hasattr(self, "bank2")
            or not hasattr(self, "bank3")
        ):
            raise RuntimeError(
                f"ICTPDV4 built for v4_sign has no reference encoder/bank buffers; "
                f"cannot run mode {mode}"
            )
        for s in range(2):
            if not hasattr(self.scales[s], "predict"):
                raise RuntimeError(
                    f"ICTPDV4 scale {s} has no prototype predictor; cannot run mode {mode}"
                )
        if not self._stats_ready or self._center_stats is None:
            raise RuntimeError(
                f"ICTPDV4 centre stats were never set; call set_center_stats(stats) "
                f"before running mode {mode}"
            )

    def _validate_common(self, p1, p2, mask):
        if len(self.scales) != 2:
            raise ValueError(f"ICTPDV4 expects 2 scales, got {len(self.scales)}")
        p1f = [_proj_feature(p1, s + 1, "p1") for s in range(2)]
        p2f = [_proj_feature(p2, s + 1, "p2") for s in range(2)]
        batch = None
        for s in range(2):
            p1s, p2s = p1f[s], p2f[s]
            if not torch.is_tensor(p1s) or not torch.is_tensor(p2s):
                raise TypeError(f"{STAGES[s]} p1/p2 stages must be tensors")
            if p1s.ndim != 4 or p2s.ndim != 4:
                raise ValueError(f"{STAGES[s]} p1/p2 must be 4D (B, C, H, W)")
            if tuple(p1s.shape) != tuple(p2s.shape):
                raise ValueError(
                    f"{STAGES[s]} p1/p2 shapes differ: {tuple(p1s.shape)} vs {tuple(p2s.shape)}"
                )
            head = self.scales[s]
            if int(p1s.shape[1]) != head.channels:
                raise ValueError(
                    f"{STAGES[s]} expected {head.channels} channels, got {p1s.shape[1]}"
                )
            if batch is None:
                batch = int(p1s.shape[0])
            elif int(p1s.shape[0]) != batch:
                raise ValueError(
                    f"{STAGES[s]} batch {p1s.shape[0]} != {STAGES[0]} batch {batch}"
                )
        mask_t = _as_mask(mask)
        if int(mask_t.shape[0]) != batch:
            raise ValueError(f"mask batch {mask_t.shape[0]} != feature batch {batch}")
        return p1f, p2f, mask_t, int(batch)

    @staticmethod
    def _validate_main(main, mask_t: torch.Tensor) -> torch.Tensor:
        if main is None:
            raise ValueError("ICTPDV4 route supervision requires main logits")
        if not torch.is_tensor(main):
            raise TypeError("main must be a tensor of shape (B, 2, H, W)")
        if main.ndim != 4 or int(main.shape[1]) != 2:
            raise ValueError(f"main must have shape (B, 2, H, W), got {tuple(main.shape)}")
        if int(main.shape[0]) != int(mask_t.shape[0]) or tuple(main.shape[-2:]) != tuple(
            mask_t.shape[-2:]
        ):
            raise ValueError(
                f"main shape {tuple(main.shape)} must align with mask shape "
                f"(B, H, W)={tuple(mask_t.shape)}"
            )
        return main.detach().float()

    def _validate_router_gates(self, router_g, batch: int, sizes: List[Tuple[int, int]]):
        gates = []
        for s in range(2):
            gates.append(_check_router_gate(router_g, s, batch, sizes[s]))
        return gates

    # ------------------------------------------------------------------ teacher evidence

    def _teacher_pair(
        self,
        mode: str,
        s: int,
        stage: str,
        head: PredictScaleV3,
        target_q,
        size: Tuple[int, int],
        batch: int,
        ev1,
        ev2,
        g1,
        g2,
        v: torch.Tensor,
        soft_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(teacher_loss_s, excess_clean, w_rel)`` for one scale."""
        ev1s = _proj_feature(ev1, s + 1, "ev1").detach().float()
        ev2s = _proj_feature(ev2, s + 1, "ev2").detach().float()
        _check_feature_tensor(ev1s, stage, "ev1", head.channels, batch, size)
        _check_feature_tensor(ev2s, stage, "ev2", head.channels, batch, size)

        q1, q2 = target_q
        q1 = _match_size(q1.detach().float(), size).detach()
        q2 = _match_size(q2.detach().float(), size).detach()
        if (
            q1.ndim != 4
            or q2.ndim != 4
            or int(q1.shape[0]) != batch
            or int(q2.shape[0]) != batch
        ):
            raise ValueError(f"{stage} prototype targets have incompatible shape")
        if int(q1.shape[1]) != self.k or int(q2.shape[1]) != self.k:
            raise ValueError(f"{stage} prototype targets must have k={self.k} prototypes")

        e1 = ev1s.chunk(2, 1)[0]
        e2 = ev2s.chunk(2, 1)[0]
        predict = head.predict
        se_c, ce_c, ex_c = pair_errors(predict, e1, e2, q1, q2)
        if mode == "v4_no_interv":
            se_a, ce_a, ex_a = se_c, ce_c, ex_c
            teacher_self_s = wmean(se_c, v)
            teacher_cross_s = wmean(ce_c, soft_s)
        else:
            if g1 is None or g2 is None:
                raise ValueError(f"{mode} requires g1 and g2")
            a1s = _proj_feature(g1, s + 1, "g1").detach().float()
            a2s = _proj_feature(g2, s + 1, "g2").detach().float()
            _check_feature_tensor(a1s, stage, "g1", head.channels, batch, size)
            _check_feature_tensor(a2s, stage, "g2", head.channels, batch, size)
            a1 = a1s.chunk(2, 1)[0]
            a2 = a2s.chunk(2, 1)[0]
            se_a, ce_a, ex_a = pair_errors(predict, a1, a2, q1, q2)
            teacher_self_s = 0.5 * (wmean(se_c, v) + wmean(se_a, v))
            teacher_cross_s = 0.5 * (wmean(ce_c, soft_s) + wmean(ce_a, soft_s))
        teacher_loss_s = 0.5 * (teacher_self_s + teacher_cross_s)
        w_rel, _r_rel, _w_self = reliability(ex_c, ex_a, se_c, se_a)
        return teacher_loss_s, ex_c.detach().float(), w_rel.detach().float()

    def _prototype_targets(self, t1, t2):
        if t1 is None or t2 is None:
            raise ValueError("teacher modes require t1 and t2 for prototype targets")
        if not torch.is_tensor(t1) or not torch.is_tensor(t2):
            raise TypeError("t1 and t2 must be tensors for teacher modes")
        return super()._prototype_targets(t1.float(), t2.float())

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        t1,
        t2,
        p1,
        p2,
        ev1,
        ev2,
        g1,
        g2,
        router_g,
        mask,
        main,
        mode=None,
        generator=None,
    ):
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v4 mode: {mode}")
        sign_mode = mode == _SIGN_MODE
        if not sign_mode:
            self._validate_teacher_support(mode)
        p1f, p2f, mask_t, batch = self._validate_common(p1, p2, mask)
        main_t = self._validate_main(main, mask_t)
        sizes = [
            (int(p1f[s].shape[-2]), int(p1f[s].shape[-1])) for s in range(2)
        ]
        gates = self._validate_router_gates(router_g, batch, sizes)
        device = p1f[0].device

        if not sign_mode:
            if t1 is None or t2 is None:
                raise ValueError("teacher modes require t1 and t2 for prototype targets")
            if not torch.is_tensor(t1) or not torch.is_tensor(t2):
                raise TypeError("t1 and t2 must be tensors for teacher modes")

        with _autocast_off(device):
            if sign_mode:
                targets = None
                cfg = None
            else:
                with torch.no_grad():
                    targets = self._prototype_targets(t1, t2)
                if len(targets) < 2:
                    raise ValueError("prototype targets must cover 2 scales")
                cfg = self._center_stats

            zero = torch.zeros((), device=device, dtype=torch.float32)
            pos_loss_terms: List[torch.Tensor] = []
            neg_loss_terms: List[torch.Tensor] = []
            scale_loss_terms: List[torch.Tensor] = []
            empty_active_gates: List[torch.Tensor] = []
            teacher_terms: List[torch.Tensor] = []
            pos_weight_total = zero.clone()
            neg_weight_total = zero.clone()
            pos_mass_total = zero.clone()
            neg_mass_total = zero.clone()
            pos_cells_total = torch.zeros((), device=device, dtype=torch.long)
            neg_cells_total = torch.zeros((), device=device, dtype=torch.long)
            g_pos_sum = zero.clone()
            g_pos_cnt = zero.clone()
            g_neg_sum = zero.clone()
            g_neg_cnt = zero.clone()
            g_sum_total = zero.clone()
            g_abs_total = zero.clone()
            g_pos_count_total = zero.clone()
            valid_cnt_total = zero.clone()

            for s, stage in enumerate(STAGES):
                head = self.scales[s]
                size = sizes[s]
                gate = gates[s]
                active = True if sign_mode else bool(cfg[stage]["active"])
                if not active:
                    # Auxiliary supervision paused on this scale.
                    continue
                g = gate.float()
                y, v, f, n = _cell_maps(mask_t, main_t, size)
                soft_s = v * (1.0 - y)

                if sign_mode:
                    w = v
                    t = torch.sign((n - f).detach().float()).detach().float()
                else:
                    teacher_loss_s, excess_clean, w = self._teacher_pair(
                        mode,
                        s,
                        stage,
                        head,
                        targets[s],
                        size,
                        batch,
                        ev1,
                        ev2,
                        g1,
                        g2,
                        v,
                        soft_s,
                    )
                    teacher_terms.append(teacher_loss_s)
                    b = float(cfg[stage]["b"])
                    tau = float(cfg[stage]["tau"])
                    t = torch.tanh((excess_clean - b) / tau).detach().float()

                d = (n - f).detach().float()
                w = w.detach().float()
                t = t.detach().float()
                a = (w * d.abs() * ((d * t) > 0).float()).detach().float()

                pos_mask = (t > 0) & (a > 0)
                neg_mask = (t < 0) & (a > 0)
                valid_mask = v > 0
                d_pos = ((d > 0) & valid_mask).float()
                d_neg = ((d < 0) & valid_mask).float()
                m_pos = (d.abs() * d_pos).sum()
                m_neg = (d.abs() * d_neg).sum()
                pos_weight = (a * pos_mask.float()).sum()
                neg_weight = (a * neg_mask.float()).sum()

                smooth = F.smooth_l1_loss(g, t, reduction="none", beta=SMOOTH_L1_BETA)

                pos_loss_s = None
                neg_loss_s = None
                if float(pos_weight.detach()) > 0.0:
                    denom_pos = torch.maximum(
                        pos_weight.detach(), DIRECTION_FRAC * m_pos.detach()
                    )
                    pos_loss_s = (a * pos_mask.float() * smooth).sum() / denom_pos
                    pos_loss_terms.append(pos_loss_s)
                if float(neg_weight.detach()) > 0.0:
                    denom_neg = torch.maximum(
                        neg_weight.detach(), DIRECTION_FRAC * m_neg.detach()
                    )
                    neg_loss_s = (a * neg_mask.float() * smooth).sum() / denom_neg
                    neg_loss_terms.append(neg_loss_s)
                scale_terms = [x for x in (pos_loss_s, neg_loss_s) if x is not None]
                if scale_terms:
                    scale_loss = scale_terms[0]
                    for term in scale_terms[1:]:
                        scale_loss = scale_loss + term
                    scale_loss_terms.append(scale_loss / float(len(scale_terms)))
                else:
                    # An active scale with no direction candidate keeps a
                    # graph-connected zero (g.sum() * 0), but is excluded from
                    # the student_loss scale mean.
                    empty_active_gates.append(gate)

                # ---- detached stats
                pos_weight_total = pos_weight_total + pos_weight.detach()
                neg_weight_total = neg_weight_total + neg_weight.detach()
                pos_mass_total = pos_mass_total + m_pos.detach()
                neg_mass_total = neg_mass_total + m_neg.detach()
                pos_cells_total = pos_cells_total + pos_mask.sum().detach().long()
                neg_cells_total = neg_cells_total + neg_mask.sum().detach().long()

                gd = g.detach().float()
                valid_f = valid_mask.float()
                pos_f = pos_mask.float()
                neg_f = neg_mask.float()
                g_sum_total = g_sum_total + (gd * valid_f).sum()
                g_abs_total = g_abs_total + (gd.abs() * valid_f).sum()
                g_pos_count_total = g_pos_count_total + ((gd > 0) & valid_mask).float().sum()
                valid_cnt_total = valid_cnt_total + valid_f.sum()
                g_pos_sum = g_pos_sum + (gd * pos_f).sum()
                g_pos_cnt = g_pos_cnt + pos_f.sum()
                g_neg_sum = g_neg_sum + (gd * neg_f).sum()
                g_neg_cnt = g_neg_cnt + neg_f.sum()

            if scale_loss_terms:
                student_loss = scale_loss_terms[0]
                for term in scale_loss_terms[1:]:
                    student_loss = student_loss + term
                student_loss = student_loss / float(len(scale_loss_terms))
                for gate in empty_active_gates:
                    student_loss = student_loss + gate.float().sum() * 0.0
            else:
                anchors = [gate.float().sum() for gate in gates]
                student_loss = (anchors[0] + anchors[1]) * 0.0

            if sign_mode:
                teacher_loss = None
                teacher_stat = zero.detach()
            else:
                if teacher_terms:
                    teacher_loss = teacher_terms[0]
                    for term in teacher_terms[1:]:
                        teacher_loss = teacher_loss + term
                    teacher_loss = teacher_loss / float(len(teacher_terms))
                else:
                    params = [
                        p for head in self.scales for p in head.predict.parameters()
                    ]
                    if params:
                        teacher_loss = sum(p.sum() for p in params) * 0.0
                    else:
                        teacher_loss = zero.clone()
                teacher_stat = teacher_loss.detach().float()

            def _loss_mean(terms: List[torch.Tensor]) -> torch.Tensor:
                if not terms:
                    return zero.detach().float()
                total = terms[0].detach().float()
                for term in terms[1:]:
                    total = total + term.detach().float()
                return (total / float(len(terms))).detach().float()

            stats = {
                "i4_route": student_loss.detach().float(),
                "i4_pos_loss": _loss_mean(pos_loss_terms),
                "i4_neg_loss": _loss_mean(neg_loss_terms),
                "i4_pos_weight": pos_weight_total.detach().float(),
                "i4_neg_weight": neg_weight_total.detach().float(),
                "i4_pos_mass": pos_mass_total.detach().float(),
                "i4_neg_mass": neg_mass_total.detach().float(),
                "i4_pos_cells_n": pos_cells_total.detach().long(),
                "i4_neg_cells_n": neg_cells_total.detach().long(),
                "i4_g_pos_mean": _safe_ratio(g_pos_sum, g_pos_cnt).detach().float(),
                "i4_g_neg_mean": _safe_ratio(g_neg_sum, g_neg_cnt).detach().float(),
                "i4_g_mean": _safe_ratio(g_sum_total, valid_cnt_total).detach().float(),
                "i4_g_abs_mean": _safe_ratio(g_abs_total, valid_cnt_total).detach().float(),
                "i4_g_positive_fraction": _safe_ratio(
                    g_pos_count_total, valid_cnt_total
                )
                .detach()
                .float(),
                "i4_teacher": teacher_stat,
            }

        return student_loss, teacher_loss, stats

    # ------------------------------------------------------------------ diagnostics

    def diagnose_batch(
        self,
        t1,
        t2,
        p1,
        p2,
        ev1,
        ev2,
        g1,
        g2,
        router_g,
        mask,
        main,
        mode=None,
        generator=None,
    ) -> Dict[str, Dict[str, Dict[str, torch.Tensor]]]:
        """Detached per-cell diagnostics under ``torch.no_grad()``."""
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v4 mode: {mode}")
        sign_mode = mode == _SIGN_MODE
        if not sign_mode:
            self._validate_teacher_support(mode)
        p1f, p2f, mask_t, batch = self._validate_common(p1, p2, mask)
        main_t = self._validate_main(main, mask_t)
        sizes = [
            (int(p1f[s].shape[-2]), int(p1f[s].shape[-1])) for s in range(2)
        ]
        gates = self._validate_router_gates(router_g, batch, sizes)
        if not sign_mode:
            if t1 is None or t2 is None:
                raise ValueError("teacher modes require t1 and t2 for prototype targets")
            if not torch.is_tensor(t1) or not torch.is_tensor(t2):
                raise TypeError("t1 and t2 must be tensors for teacher modes")

        device = p1f[0].device
        module_train_flags = [(m, m.training) for m in self.modules()]
        try:
            with torch.no_grad(), _autocast_off(device):
                if sign_mode:
                    targets = None
                    cfg = None
                else:
                    targets = self._prototype_targets(t1, t2)
                    if len(targets) < 2:
                        raise ValueError("prototype targets must cover 2 scales")
                    cfg = self._center_stats

                scalars_out: Dict[str, Dict[str, torch.Tensor]] = {}
                series_out: Dict[str, Dict[str, torch.Tensor]] = {}

                for s, stage in enumerate(STAGES):
                    head = self.scales[s]
                    size = sizes[s]
                    gate = gates[s].detach().float()
                    y, v, f, n = _cell_maps(mask_t, main_t, size)
                    soft_s = v * (1.0 - y)

                    if sign_mode:
                        w = v
                        t = torch.sign((n - f).detach().float()).detach().float()
                        excess = torch.zeros_like(y).detach().float()
                    else:
                        _, excess_clean, w_rel = self._teacher_pair(
                            mode,
                            s,
                            stage,
                            head,
                            targets[s],
                            size,
                            batch,
                            ev1,
                            ev2,
                            g1,
                            g2,
                            v,
                            soft_s,
                        )
                        excess = excess_clean.detach().float()
                        w = w_rel.detach().float()
                        b = float(cfg[stage]["b"])
                        tau = float(cfg[stage]["tau"])
                        t = torch.tanh((excess - b) / tau).detach().float()

                    d = (n - f).detach().float()
                    w = w.detach().float()
                    t = t.detach().float()
                    a = (w * d.abs() * ((d * t) > 0).float()).detach().float()
                    pos_group = (t > 0) & (a > 0)
                    neg_group = (t < 0) & (a > 0)
                    valid = v > 0
                    stable = valid & (y <= STABLE_HARD_Y)
                    changed = valid & (y >= CHANGED_HARD_Y)
                    stable_fp = stable & (f > n)

                    pos_weight_sum = (a * pos_group.float()).sum()
                    neg_weight_sum = (a * neg_group.float()).sum()
                    pos_mass = (d.abs() * ((d > 0) & valid).float()).sum()
                    neg_mass = (d.abs() * ((d < 0) & valid).float()).sum()
                    g_mean = _masked_mean(gate, valid)
                    g_abs_mean = _masked_mean(gate.abs(), valid)
                    g_positive_fraction = _masked_mean((gate > 0).float(), valid)
                    g_mean_stable = _masked_mean(gate, stable)
                    g_mean_changed = _masked_mean(gate, changed)
                    g_gap = g_mean_changed - g_mean_stable
                    exc_stable = _masked_mean(excess, stable)
                    exc_changed = _masked_mean(excess, changed)
                    coverage_pos = _masked_mean((gate > 0).float(), pos_group)
                    coverage_neg = _masked_mean((gate < 0).float(), neg_group)
                    stable_fp_coverage_neg = _masked_mean(
                        (gate < 0).float(), stable_fp
                    )

                    def _f(x: torch.Tensor) -> torch.Tensor:
                        return x.detach().float().to("cpu").reshape(())

                    def _i(x: torch.Tensor) -> torch.Tensor:
                        return x.detach().long().to("cpu").reshape(())

                    scalars_out[stage] = {
                        "valid_cells_n": _i(valid.sum()),
                        "gt_stable_n": _i(stable.sum()),
                        "gt_changed_n": _i(changed.sum()),
                        "pos_group_n": _i(pos_group.sum()),
                        "neg_group_n": _i(neg_group.sum()),
                        "pos_weight_sum": _f(pos_weight_sum),
                        "neg_weight_sum": _f(neg_weight_sum),
                        "pos_mass": _f(pos_mass),
                        "neg_mass": _f(neg_mass),
                        "g_mean": _f(g_mean),
                        "g_abs_mean": _f(g_abs_mean),
                        "g_positive_fraction": _f(g_positive_fraction),
                        "g_mean_stable": _f(g_mean_stable),
                        "g_mean_changed": _f(g_mean_changed),
                        "g_gap": _f(g_gap),
                        "excess_clean_mean_stable": _f(exc_stable),
                        "excess_clean_mean_changed": _f(exc_changed),
                        "coverage_pos": _f(coverage_pos),
                        "coverage_neg": _f(coverage_neg),
                        "stable_fp_n": _i(stable_fp.sum()),
                        "stable_fp_coverage_neg": _f(stable_fp_coverage_neg),
                    }

                    group = torch.zeros_like(t, dtype=torch.int8)
                    group[pos_group] = 1
                    group[neg_group] = -1

                    valid_flat = valid.reshape(-1)

                    def _sel(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
                        flat = x.detach().reshape(-1)[valid_flat]
                        return flat.to(dtype=dtype, device="cpu").contiguous()

                    series_out[stage] = {
                        "g": _sel(gate, torch.float32),
                        "t": _sel(t, torch.float32),
                        "y": _sel(y, torch.float32),
                        "v": _sel(v, torch.float32),
                        "f": _sel(f, torch.float32),
                        "n": _sel(n, torch.float32),
                        "w": _sel(w, torch.float32),
                        "a": _sel(a, torch.float32),
                        "group": _sel(group, torch.int8),
                        "gt_stable": _sel(stable.to(torch.bool), torch.bool),
                        "gt_changed": _sel(changed.to(torch.bool), torch.bool),
                        "excess_clean": _sel(excess, torch.float32),
                    }

                return {"scalars": scalars_out, "series": series_out}
        finally:
            for module, flag in module_train_flags:
                module.training = flag


__all__ = [
    "ALGORITHM_VERSION",
    "DIAG_SCALAR_KEYS",
    "DIAG_SERIES_KEYS",
    "ICTPDV4",
    "MODES",
    "STAGES",
    "STAT_KEYS",
    "needs_bank",
    "validate_center_stats",
]
