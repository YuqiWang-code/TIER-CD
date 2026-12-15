"""ICTPD v3 (Run3 I3): calibrated predictability evidence routed into the main graph.

Modes
-----
``MODES = ("v3_full", "v3_no_pred", "v3_no_interv", "v3_match")``

===========================  ===========================================================
mode                         behaviour
===========================  ===========================================================
``v3_full``                  frozen reference + prototype bank + per-scale trainable
                             predictor; clean and augmented (photometric) evidence;
                             reliability ``w = r * w_self``.
``v3_no_pred``               no reference encoder, no bank buffers, no predictor and no
                             predictor parameters at all; target is the soft GT
                             ``e_target = 2*y - 1``; reliability weight ``w = 1``.
``v3_no_interv``             like ``v3_full`` but the augmented view is the clean view
                             (``g1/g2`` are ignored), so ``r = 1`` and
                             ``w = exp(-se_clean)``.
``v3_match``                 like ``v3_full`` but ``e_target`` is shuffled within each
                             image x coverage group (stable / mixed / changed) over
                             valid cells, preserving target and weight distributions.
===========================  ===========================================================

``needs_bank(mode)`` is True for ``("v3_full", "v3_no_interv", "v3_match")`` and False
for ``("off", "v3_no_pred")``; unknown modes raise ``ValueError``.

Feature indexing
----------------
Student projected features ``p1/p2`` are 4-level lists (64/96/160/256 channels).  The
detached expected-view features ``ev1/ev2`` and augmented/photometric-view features
``g1/g2`` are 3-level lists (64/96/160 channels), exactly as produced by
``project_until3``.  For ``scale_index`` ``s`` (0 -> stage2, 1 -> stage3) the module
uses the same index ``feature_index = s + 1`` in every list::

    stage2 (s=0): p1[1], ev1[1], g1[1], router_g[0]   (96ch, H/8 x W/8)
    stage3 (s=1): p1[2], ev2[2], g2[2], router_g[1]   (160ch, H/16 x W/16)

``router_g`` is a list/tuple of two tensors ``[g_stage2, g_stage3]`` with shapes
``(B, 1, H/8, W/8)`` and ``(B, 1, H/16, W/16)`` (the tanh output of the evidence
router).  It is always positional and never ``None`` for v3 modes.  In
``v3_no_pred`` the module never touches ``t1/t2/ev1/ev2/g1/g2`` (they may be ``None``).
In ``v3_no_interv`` ``g1/g2`` are ignored.  ``mask`` is ``(B, H, W)`` long with 255
as ignore; ``main`` is ``(B, 2, H, W)`` main logits (unused by ``forward``; used by
``diagnose_batch`` for the main margin series).

Per-cell quantities (spec §4.1)
-------------------------------
For each grid cell from :func:`models.innovations.common.cell_targets`
(ignoring 255):
``y`` = changed fraction among valid pixels, ``v`` = valid fraction.  Soft class
weights are ``soft_stable = v * (1 - y)`` and ``soft_changed = v * y``; there is no
``y >= 0.5`` exclusion in training supervision, so mixed cells contribute with both
soft weights.

Teacher modes use the frozen reference + bank targets ``q1, q2`` (detached) and the
detached clean view ``ev1/ev2`` (common half ``chunk(2, 1)[0]``) / augmented view
``g1/g2`` (detached; equal to clean in ``v3_no_interv``), evaluated by the per-scale
trainable predictor ``PredictScaleV3.predict`` (3x3 depthwise c->c, 1x1 c->32 GELU,
1x1 32->k, c = channels/2)::

    se = 0.5 * (KL(q1 || pred(c1)) + KL(q2 || pred(c2)))     # self error
    ce = 0.5 * (KL(q2 || pred(c1)) + KL(q1 || pred(c2)))     # cross error
    excess = ce - se                                          # signed, untruncated

(``se_clean, excess_clean`` from the clean view; ``se_aug, excess_aug`` from the
augmented view).  Reliability weights (detached)::

    r      = exp(-|excess_aug - excess_clean| / 0.5)
    w_self = exp(-0.5 * (se_clean + se_aug))
    w      = r * w_self

``v3_no_pred``: no teacher; ``e_target = 2*y - 1``; ``w = 1``.
Teacher modes: ``e_target = tanh(excess_clean / 0.5)`` in [-1, 1] (signed, negative
values are not clipped; ``e_target`` depends only on the detached features/targets,
never on the GT mask).  ``v3_match`` then permutes ``e_target`` within each image and
coverage group (stable ``y <= 0.05``, mixed ``0.05 < y < 0.5``, changed ``y >= 0.5``)
over valid cells (``v > 0``); invalid cells are left untouched.

Teacher loss (teacher modes only; ``None`` for ``v3_no_pred``)
--------------------------------------------------------------
Computed exclusively from detached features and fixed detached prototypes, so
``teacher_loss.backward()`` puts zero/None gradient on encoder/proj/router inputs and
only updates the predictor parameters::

    teacher_self  = mean over clean (+ aug unless no_interv) of wmean(se, v)
    teacher_cross = mean over clean (+ aug unless no_interv) of wmean(ce, soft_stable)
    teacher_loss  = 0.5 * teacher_self + 0.5 * teacher_cross     # per scale, mean over scales

where ``wmean`` is :func:`models.innovations.common.wmean` (denominator floored at
1e-6; empty grids give a finite graph-connected zero for teacher modes).

Student loss
------------
``student_loss = L_route + 0.1 * L_partition`` (scan over scales as the mean of the
two stage losses; the first-round registered weights are 1.0 and 0.1).  All weights
and targets are detached, so ``student_loss.backward()`` reaches only the student
features ``p1/p2`` and ``router_g``; predictor/reference/bank parameters get
None/zero gradients.

* ``L_route``: per class, weighted SmoothL1 (beta=1) between ``g = router_g`` and
  ``e_target`` with weights ``soft_stable * w`` (stable class) and ``soft_changed * w``
  (changed class).  Class mean = sum(weight * loss) / sum(weight) (raw weight sum);
  classes with weight mass below 1e-6 are absent.  The present class means are
  averaged; if neither class is present, a graph-connected zero ``g.sum() * 0`` is
  returned.
* ``L_partition``: independent of the teacher, on the student features' common halve
  ``c = p.chunk(2, 1)[0]`` and change residual ``z = p.chunk(2, 1)[1]``::

      dc = cosdist(c1, c2), dz = cosdist(z1, z2)
      stable term  = 0.5 * (dc + dz)
      changed term = relu(0.2 + dc - dz)     # v2-consistent margin 0.2

  Per-class weighted means with weights ``soft_stable * w`` / ``soft_changed * w``
  (``w = 1`` for ``v3_no_pred``), normalized by the raw weight sum, averaged over
  present classes; absent classes are ignored and an all-empty grid returns a finite
  graph-connected zero.  No full-region strong-invariance term.

Forward stats
-------------
``forward`` returns ``(student_loss, teacher_loss, stats)``.  ``stats`` has the same
63 keys in every mode; values are detached scalar tensors (int64 for the four counts,
float32 otherwise) and always finite:

* global keys ``i3_<name>`` and per-stage keys ``i3_stage2_<name>`` /
  ``i3_stage3_<name>`` for ``name`` in

  ``route, partition, student, teacher, teacher_self, teacher_cross, w_mean, w_sum,
  route_ws, route_wc, neff_stable, neff_changed, sat_frac, g_mean, g_abs_mean,
  e_abs_mean, q_entropy, valid_n, stable_n, changed_n, mixed_n``.

* Per-stage values:
  ``route/partition/student`` stage losses; ``teacher/teacher_self/teacher_cross``
  0 for ``v3_no_pred``; ``w_sum = sum(w * v)``; ``w_mean = w_sum / sum(v)``;
  ``route_ws = sum(soft_stable * w)``; ``route_wc = sum(soft_changed * w)``;
  ``neff_stable = route_ws^2 / sum((soft_stable * w)^2)`` (Kish effective count, same
  for changed); ``sat_frac = sum(v * [|g| > 0.95]) / sum(v)``; ``g_mean`` and
  ``g_abs_mean`` valid-weighted router stats; ``e_abs_mean = sum(v * |e_target|) /
  sum(v)``; ``q_entropy`` valid-weighted mean entropy of q1/q2 (0 for no_pred);
  ``valid_n`` cells with ``v > 0``; ``stable_n`` valid cells with ``y <= 0.05``;
  ``changed_n`` valid cells with ``y >= 0.5``; ``mixed_n`` valid cells with
  ``0 < y < 0.5`` (note cells with ``0 < y <= 0.05`` are also counted in
  ``stable_n``).
* Global aggregation: mean over the two stages for
  ``route, partition, student, teacher, teacher_self, teacher_cross, w_mean, sat_frac,
  g_mean, g_abs_mean, e_abs_mean, q_entropy``; sum over stages for
  ``w_sum, route_ws, route_wc, neff_stable, neff_changed`` and the four count keys.
  ``i3_student`` equals ``i3_route + 0.1 * i3_partition`` and matches detached
  ``student_loss``.  ``i3_teacher`` is 0 for ``v3_no_pred`` (``teacher_loss`` is None).

``diagnose_batch``
------------------
Signature::

    diagnose_batch(self, t1, t2, p1, p2, ev1, ev2, g1, g2, router_g, mask, main,
                   mode=None, generator=None) -> {"scalars": {...}, "series": {...}}

It runs under ``torch.no_grad`` with autocast disabled, never edits parameters,
buffers, BN running statistics, or module ``training`` flags (all submodule flags are
restored in ``finally``).  It never consumes the global RNG: for ``v3_match`` it uses
a private copy of the passed ``generator`` state (the caller's generator is not
advanced), or a local generator seeded with 0 when ``generator is None``; other modes
do not shuffle.  It is safe to call in ``train()`` or ``eval()``.  The caller passes
``g1/g2`` precomputed (photometric transform is the caller's job).  ``mode`` defaults
to ``self.mode`` and the same mode/feature-shape validation as ``forward`` applies
(for ``v3_no_pred``, ``t1/t2/ev1/ev2/g1/g2`` may be ``None``).

``series`` keys are per-stage, prefix ``stage2/`` and ``stage3/``; every tensor is a
1D contiguous CPU float32 tensor over the flattened valid cells (``v > 0``, row-major
over ``(b, h*w)``; the same ordering for all series; length equals that stage's
``valid_n``; empty tensor when there are no valid cells):

``excess_clean, excess_aug, y_soft, valid, w, e_target, self_err_clean,
self_err_aug, router_g, margin, gt_changed, gate_stable, gate_changed, gate_accept,
mixed`` plus aliases ``y`` (= y_soft), ``stable`` (= gate_stable), ``changed``
(= gate_changed), ``raw_excess`` (= excess_clean), ``raw_evidence`` (= self_err_clean),
``raw_evidence_aug`` (= self_err_aug), ``raw_gate`` (label-free responsive gate:
``good & |excess_clean| >= 0.1 & |excess_aug| >= 0.1``; zeros in ``v3_no_pred``).
Diagnostics use hard GT diagnostics: ``gt_changed = gate_changed = (v > 0) & (y >= 0.5)``,
``gate_stable = (v > 0) & (y <= 0.05)``, ``mixed = (v > 0) & (0 < y < 0.5)``,
``gate_accept = v2-style gs | gc`` using ``good = (r >= 0.7) & (se_clean <= 1) &
(se_aug <= 1)``; ``gate_accept`` and ``raw_gate`` are zeros for ``v3_no_pred``;
``valid`` holds the valid fraction ``v``; ``margin`` is the main margin
``main[:, 1] - main[:, 0]`` adaptive-average-pooled to the grid (zeros if ``main`` is
``None``).  For ``v3_no_interv`` the aug series equal the clean series and ``r = 1``.
For ``v3_no_pred``: ``excess_*``/``self_err_*`` are zeros, ``w`` is ones,
``e_target = 2*y - 1``.  For ``v3_match`` the ``e_target`` series holds the matched
targets; excess/self series remain the raw teacher evidence.

Backward-compatible underscore aliases (same tensors) are emitted per stage:
``stage2_valid, stage2_excess_clean, stage2_excess_aug, stage2_se_clean,
stage2_se_aug, stage2_e_target, stage2_router_g, stage2_w, stage2_margin,
stage2_gt_changed, stage2_gt_stable`` (and likewise ``stage3_*``).

``scalars`` maps names to Python floats (global unprefixed plus ``stage2/<name>`` and
``stage3/<name>`` for every key below; all finite):

* loss terms: ``route, partition, student, teacher, teacher_self, teacher_cross``
  (global = mean over stages, stage = stage value);
* means/sums (valid-weighted means over the flattened valid cells; global = pooled
  across stages, stage = stage value): ``w_mean, w_sum, valid_sum, route_ws,
  route_wc, neff_stable, neff_changed, y_mean, excess_clean_mean, excess_aug_mean,
  self_err_clean_mean, self_err_aug_mean, e_target_mean, e_target_abs_mean,
  router_g_mean, router_g_abs_mean, router_g_sat_frac, margin_mean,
  interv_response_mad (= mean |excess_aug - excess_clean|),
  interv_se_mad (= mean |self_err_aug - self_err_clean|)``;
* counts (global = sum over stages, stage = stage count): ``valid_n, stable_n,
  changed_n, mixed_n, gt_changed_n, gate_candidate_stable_n, gate_candidate_changed_n,
  gate_good_n, gate_gs_n, gate_gc_n, gate_accept_n, gate_stable_rej_r_n,
  gate_stable_rej_se_clean_n, gate_stable_rej_se_aug_n, gate_stable_rej_exc_clean_n,
  gate_stable_rej_exc_aug_n, gate_changed_rej_r_n, gate_changed_rej_se_clean_n,
  gate_changed_rej_se_aug_n, gate_changed_rej_exc_clean_n,
  gate_changed_rej_exc_aug_n``; rejection counts are per-condition among hard stable
  (``y <= 0.05``) / hard changed (``y >= 0.5``) valid candidates;
* fractions: ``gate_coverage_stable = gate_gs_n / max(stable_n, 1)``,
  ``gate_coverage_changed = gate_gc_n / max(changed_n, 1)``,
  ``gate_accept_frac_valid = gate_accept_n / max(valid_n, 1)``;
* prototype stats (targets q1/q2; 0 for ``v3_no_pred``): ``proto_entropy``
  (valid-weighted mean entropy of q1/q2), ``proto_used_n`` (number of prototypes that
  are argmax of at least one valid cell across q1/q2), ``proto_usage_entropy``
  (entropy of the argmax usage distribution), ``proto_max_usage`` (max usage
  fraction).

The following underscore aliases are also emitted per stage for diagnostics tools:
``stage2_proto_entropy`` (= proto_entropy), ``stage2_valid_n`` (= valid_n),
``stage2_g_mean`` (= router_g_mean), ``stage2_g_abs_mean`` (= router_g_abs_mean),
``stage2_route_sat`` (= router_g_sat_frac), ``stage2_w_mean`` (= w_mean),
``stage2_interv_shift`` (= interv_response_mad) (and ``stage3_*``).

All empty/degenerate cases (no valid cells, no stable or no changed cells, all-zero
router, predictor/bank edge cases) return finite graph-connected zeros, never NaN.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import cell_targets, wmean
from .ictpd import ICTPD, _autocast_off, _match_size, cosdist
from .ictpd_v2 import pair_errors

MODES = ("v3_full", "v3_no_pred", "v3_no_interv", "v3_match")
STAGES = ("stage2", "stage3")

_BANK_MODES = ("v3_full", "v3_no_interv", "v3_match")
_NO_BANK_MODES = ("off", "v3_no_pred")

# Registered first-round constants (Run3 §4.1 - §4.3).
EVIDENCE_TEMP = 0.5
RELIABILITY_TEMP = 0.5
SELF_TEMP = 0.5
PARTITION_MARGIN = 0.2
PARTITION_WEIGHT = 0.1
SAT_THRESHOLD = 0.95
MIN_CLASS_MASS = 1e-6
STABLE_HARD_Y = 0.05
CHANGED_HARD_Y = 0.5

# Gate thresholds (v2-consistent hard diagnostics).
GATE_R = 0.7
GATE_SE = 1.0
GATE_EXC_STABLE = 0.1
GATE_EXC_CHANGED = 0.2

_GROUP_INVALID = -1
_GROUP_STABLE = 0
_GROUP_MIXED = 1
_GROUP_CHANGED = 2

STAT_NAMES = (
    "route",
    "partition",
    "student",
    "teacher",
    "teacher_self",
    "teacher_cross",
    "w_mean",
    "w_sum",
    "route_ws",
    "route_wc",
    "neff_stable",
    "neff_changed",
    "sat_frac",
    "g_mean",
    "g_abs_mean",
    "e_abs_mean",
    "q_entropy",
    "valid_n",
    "stable_n",
    "changed_n",
    "mixed_n",
)
_MEAN_STATS = (
    "route",
    "partition",
    "student",
    "teacher",
    "teacher_self",
    "teacher_cross",
    "w_mean",
    "sat_frac",
    "g_mean",
    "g_abs_mean",
    "e_abs_mean",
    "q_entropy",
)
_SUM_STATS = ("w_sum", "route_ws", "route_wc", "neff_stable", "neff_changed")
_COUNT_STATS = ("valid_n", "stable_n", "changed_n", "mixed_n")

_CONTRACT_SERIES = (
    "excess_clean",
    "excess_aug",
    "y_soft",
    "valid",
    "w",
    "e_target",
    "self_err_clean",
    "self_err_aug",
    "router_g",
    "margin",
    "gt_changed",
    "gate_stable",
    "gate_changed",
    "gate_accept",
    "mixed",
)
_SERIES_ALIASES = (
    "y",
    "stable",
    "changed",
    "raw_excess",
    "raw_evidence",
    "raw_evidence_aug",
    "raw_gate",
)
_DIAG_SERIES_NAMES = _CONTRACT_SERIES + _SERIES_ALIASES
_DIAG_UNDERSCORE_ALIASES = {
    "valid": "valid",
    "excess_clean": "excess_clean",
    "excess_aug": "excess_aug",
    "se_clean": "self_err_clean",
    "se_aug": "self_err_aug",
    "e_target": "e_target",
    "router_g": "router_g",
    "w": "w",
    "margin": "margin",
    "gt_changed": "gt_changed",
    "gt_stable": "gate_stable",
}

_GATE_REJECT_KEYS = (
    "gate_stable_rej_r_n",
    "gate_stable_rej_se_clean_n",
    "gate_stable_rej_se_aug_n",
    "gate_stable_rej_exc_clean_n",
    "gate_stable_rej_exc_aug_n",
    "gate_changed_rej_r_n",
    "gate_changed_rej_se_clean_n",
    "gate_changed_rej_se_aug_n",
    "gate_changed_rej_exc_clean_n",
    "gate_changed_rej_exc_aug_n",
)

SCALAR_KEYS = (
    "route",
    "partition",
    "student",
    "teacher",
    "teacher_self",
    "teacher_cross",
    "w_mean",
    "w_sum",
    "valid_sum",
    "route_ws",
    "route_wc",
    "neff_stable",
    "neff_changed",
    "y_mean",
    "excess_clean_mean",
    "excess_aug_mean",
    "self_err_clean_mean",
    "self_err_aug_mean",
    "e_target_mean",
    "e_target_abs_mean",
    "router_g_mean",
    "router_g_abs_mean",
    "router_g_sat_frac",
    "margin_mean",
    "interv_response_mad",
    "interv_se_mad",
    "valid_n",
    "stable_n",
    "changed_n",
    "mixed_n",
    "gt_changed_n",
    "gate_candidate_stable_n",
    "gate_candidate_changed_n",
    "gate_good_n",
    "gate_gs_n",
    "gate_gc_n",
    "gate_accept_n",
) + _GATE_REJECT_KEYS + (
    "gate_coverage_stable",
    "gate_coverage_changed",
    "gate_accept_frac_valid",
    "proto_entropy",
    "proto_used_n",
    "proto_usage_entropy",
    "proto_max_usage",
)


# --------------------------------------------------------------------------- helpers


def needs_bank(mode: str) -> bool:
    """Whether ``mode`` needs the reference encoder / prototype bank buffers.

    True for ``v3_full / v3_no_interv / v3_match``; False for ``off`` and
    ``v3_no_pred``; unknown modes raise ``ValueError``.
    """
    if mode in _BANK_MODES:
        return True
    if mode in _NO_BANK_MODES:
        return False
    raise ValueError(f"unknown ICTPD mode: {mode}")


def _randperm(n: int, generator: Optional[torch.Generator], device: torch.device) -> torch.Tensor:
    """Permutation of ``range(n)`` on ``device`` from ``generator`` or global RNG."""
    dev = torch.device(device)
    if generator is None:
        return torch.randperm(n, device=dev)
    draw = generator.device
    perm = torch.randperm(n, generator=generator, device=draw)
    if perm.device != dev:
        perm = perm.to(device=dev)
    return perm


def _local_generator(generator: Optional[torch.Generator], device: torch.device) -> torch.Generator:
    """Private generator for diagnostics: a copy of ``generator`` (never consumed)."""
    if generator is None:
        gen = torch.Generator(device=device)
        gen.manual_seed(0)
        return gen
    gen = torch.Generator(device=generator.device)
    gen.set_state(generator.get_state())
    return gen


def class_weighted_mean(loss: torch.Tensor, weight: torch.Tensor, threshold: float = MIN_CLASS_MASS):
    """Weighted mean ``sum(loss * weight) / sum(weight)`` or ``None`` if absent.

    The weight is detached (no gradient into calibration weights).  A class whose
    total weight mass is below ``threshold`` is treated as absent so a numerically
    negligible denominator cannot amplify noise.  The denominator is the raw weight
    sum (no clamp_min), which keeps the result a true weighted average.
    """
    w = weight.detach().float()
    mass = w.sum()
    if float(mass) < float(threshold):
        return None
    num = (loss.float() * w).sum()
    return num / mass


def _mean_over_present_classes(
    loss_map: torch.Tensor,
    stable_w: torch.Tensor,
    changed_w: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    terms = []
    t_s = class_weighted_mean(loss_map, stable_w)
    if t_s is not None:
        terms.append(t_s)
    t_c = class_weighted_mean(loss_map, changed_w)
    if t_c is not None:
        terms.append(t_c)
    if not terms:
        return anchor
    total = terms[0]
    for t in terms[1:]:
        total = total + t
    return total / float(len(terms))


def _two_map_class_mean(
    stable_loss: torch.Tensor,
    changed_loss: torch.Tensor,
    stable_w: torch.Tensor,
    changed_w: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    terms = []
    t_s = class_weighted_mean(stable_loss, stable_w)
    if t_s is not None:
        terms.append(t_s)
    t_c = class_weighted_mean(changed_loss, changed_w)
    if t_c is not None:
        terms.append(t_c)
    if not terms:
        return anchor
    total = terms[0]
    for t in terms[1:]:
        total = total + t
    return total / float(len(terms))


def reliability(
    excess_clean: torch.Tensor,
    excess_aug: torch.Tensor,
    se_clean: torch.Tensor,
    se_aug: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Detached ``(w, r, w_self)`` reliability weights for teacher modes.

    ``r = exp(-|excess_aug - excess_clean| / 0.5)`` and
    ``w_self = exp(-0.5 * (se_clean + se_aug))``; ``w = r * w_self``.  When the
    caller sets the aug view equal to the clean view (``v3_no_interv``), ``r = 1``
    and ``w = exp(-se_clean)``.
    """
    with torch.no_grad():
        ex_c = excess_clean.detach().float()
        ex_a = excess_aug.detach().float()
        se_c = se_clean.detach().float()
        se_a = se_aug.detach().float()
        r = torch.exp(-(ex_a - ex_c).abs() / RELIABILITY_TEMP)
        w_self = torch.exp(-0.5 * (se_c + se_a))
        return r * w_self, r, w_self


def evidence_target(excess_clean: torch.Tensor) -> torch.Tensor:
    """Detached signed evidence target ``tanh(excess_clean / 0.5)`` in [-1, 1]."""
    with torch.no_grad():
        return torch.tanh(excess_clean.detach().float() / EVIDENCE_TEMP)


def coverage_group(y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Per-cell coverage group for ``v3_match`` (invalid=-1, stable=0, mixed=1, changed=2).

    Groups are over valid cells only (``v > 0``): stable ``y <= 0.05``, mixed
    ``0.05 < y < 0.5``, changed ``y >= 0.5``.  Cells with ``v == 0`` stay -1 and are
    never shuffled.
    """
    y = y.detach().float()
    v = v.detach().float()
    grp = torch.full(y.shape, _GROUP_INVALID, dtype=torch.long, device=y.device)
    valid = v > 0
    grp[valid & (y <= STABLE_HARD_Y)] = _GROUP_STABLE
    grp[valid & (y > STABLE_HARD_Y) & (y < CHANGED_HARD_Y)] = _GROUP_MIXED
    grp[valid & (y >= CHANGED_HARD_Y)] = _GROUP_CHANGED
    return grp


def match_targets(
    e_target: torch.Tensor,
    y: torch.Tensor,
    v: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Shuffle ``e_target`` within each image x coverage group over valid cells.

    Preserves the target multiset per (image, group) and leaves weights/valid masks
    unchanged; invalid cells (``v == 0``) are not touched.  Uses ``generator`` when
    supplied, otherwise the global RNG.  Returns a detached float32 tensor.
    """
    target = e_target.detach().float().clone()
    batch = int(target.shape[0])
    flat = target.reshape(batch, -1)
    groups = coverage_group(y, v).reshape(batch, -1)
    for b in range(batch):
        for gid in (_GROUP_STABLE, _GROUP_MIXED, _GROUP_CHANGED):
            idx = (groups[b] == gid).nonzero(as_tuple=False).flatten()
            n = int(idx.numel())
            if n <= 1:
                continue
            perm = _randperm(n, generator, target.device)
            flat[b, idx] = flat[b, idx[perm]]
    return target


def _as_mask(mask: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(mask):
        raise TypeError("mask must be a tensor")
    if mask.ndim == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    if mask.ndim != 3:
        raise ValueError(f"mask must have shape (B, H, W), got {tuple(mask.shape)}")
    return mask


def _proj_feature(feats: Sequence[torch.Tensor], feature_index: int, name: str) -> torch.Tensor:
    if not isinstance(feats, (list, tuple)) or len(feats) <= feature_index:
        raise ValueError(
            f"{name} must be a feature list/tuple with at least {feature_index + 1} levels"
        )
    t = feats[feature_index]
    if not torch.is_tensor(t):
        raise TypeError(f"{name}[{feature_index}] must be a tensor")
    return t


def _check_router(
    router_g: Sequence[torch.Tensor], stage_index: int, batch: int, size: Tuple[int, int]
) -> torch.Tensor:
    if not isinstance(router_g, (list, tuple)) or len(router_g) < 2:
        raise ValueError("router_g must be a list/tuple of two tensors [stage2, stage3]")
    if stage_index >= len(router_g):
        raise ValueError(f"router_g has only {len(router_g)} entries")
    g = router_g[stage_index]
    if not torch.is_tensor(g):
        raise TypeError(f"router_g[{stage_index}] must be a tensor")
    expected = (int(batch), 1, int(size[0]), int(size[1]))
    if tuple(g.shape) != expected:
        raise ValueError(
            f"router_g[{stage_index}] has shape {tuple(g.shape)}, expected {expected}"
        )
    return g


def _prototype_entropy(q: torch.Tensor) -> torch.Tensor:
    q = q.float().clamp_min(1e-12)
    return -(q * q.log()).sum(1, keepdim=True)


def _proto_usage_counts(
    q1: torch.Tensor, q2: torch.Tensor, valid_mask: torch.Tensor, k: int
) -> torch.Tensor:
    q1f = q1.permute(0, 2, 3, 1).reshape(-1, q1.shape[1])
    q2f = q2.permute(0, 2, 3, 1).reshape(-1, q2.shape[1])
    vm = valid_mask.reshape(-1)
    counts = torch.zeros(int(k), dtype=torch.float32, device=q1.device)
    if bool(vm.any()):
        c1 = torch.bincount(q1f[vm].argmax(dim=1), minlength=int(k)).float()
        c2 = torch.bincount(q2f[vm].argmax(dim=1), minlength=int(k)).float()
        counts = c1 + c2
    return counts


def _usage_scalars(counts: Optional[torch.Tensor]) -> Tuple[float, float, float]:
    if counts is None or float(counts.sum()) <= 0.0:
        return 0.0, 0.0, 0.0
    p = counts.float() / counts.float().sum()
    used = float((counts > 0).sum())
    nz = p[p > 0]
    ent = float(-(nz * nz.log()).sum())
    return used, ent, float(p.max())


def _combine_proto(aux_list: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    counts_total = None
    ent_num = 0.0
    ent_den = 0.0
    for aux in aux_list:
        c = aux.get("counts")
        if c is not None:
            counts_total = c if counts_total is None else counts_total + c
        ent_num += float(aux.get("ent_num", 0.0))
        ent_den += float(aux.get("ent_den", 0.0))
    if counts_total is None:
        return {
            "proto_entropy": 0.0,
            "proto_used_n": 0.0,
            "proto_usage_entropy": 0.0,
            "proto_max_usage": 0.0,
        }
    used, usage_ent, max_usage = _usage_scalars(counts_total)
    return {
        "proto_entropy": ent_num / ent_den if ent_den > 0.0 else 0.0,
        "proto_used_n": used,
        "proto_usage_entropy": usage_ent,
        "proto_max_usage": max_usage,
    }


def _scalars_from_series(
    series: Dict[str, torch.Tensor],
    mode: str,
    losses: Dict[str, float],
    proto: Dict[str, float],
) -> Dict[str, float]:
    """Compute all diagnose scalar keys from flattened valid-cell series."""
    v = series["valid"].float()
    y = series["y_soft"].float()
    w = series["w"].float()
    exc_c = series["excess_clean"].float()
    exc_a = series["excess_aug"].float()
    se_c = series["self_err_clean"].float()
    se_a = series["self_err_aug"].float()
    target = series["e_target"].float()
    g = series["router_g"].float()
    margin = series["margin"].float()

    n = int(v.numel())
    sum_v = v.sum().clamp_min(1e-9)

    def wm(x: torch.Tensor) -> float:
        return float((x * v).sum() / sum_v)

    def csum(x: torch.Tensor) -> float:
        return float(x.sum())

    stable_mask = series["gate_stable"] > 0.5
    changed_mask = series["gate_changed"] > 0.5

    ws = v * (1.0 - y) * w
    wc = v * y * w
    ws_sum = csum(ws)
    wc_sum = csum(wc)
    ws_sq = csum(ws * ws)
    wc_sq = csum(wc * wc)
    w_sum = csum(w * v)
    valid_sum = csum(v)

    valid_n = float(n)
    stable_n = csum(stable_mask.float())
    changed_n = csum(changed_mask.float())
    mixed_n = csum(series["mixed"])
    gt_changed_n = csum(series["gt_changed"])

    if mode == "v3_no_pred":
        good = torch.zeros(n, dtype=torch.bool)
        gs = good
        gc = good
        gate_good_n = 0.0
        gate_gs_n = 0.0
        gate_gc_n = 0.0
        gate_accept_n = 0.0
        rej = {key: 0.0 for key in _GATE_REJECT_KEYS}
        gate_coverage_stable = 0.0
        gate_coverage_changed = 0.0
        gate_accept_frac_valid = 0.0
    else:
        r_map = torch.exp(-(exc_a - exc_c).abs() / RELIABILITY_TEMP)
        good = (r_map >= GATE_R) & (se_c <= GATE_SE) & (se_a <= GATE_SE)
        gs = stable_mask & good & (exc_c.abs() <= GATE_EXC_STABLE) & (exc_a.abs() <= GATE_EXC_STABLE)
        gc = changed_mask & good & (exc_c >= GATE_EXC_CHANGED) & (exc_a >= GATE_EXC_CHANGED)
        gate_good_n = float(good.sum())
        gate_gs_n = float(gs.sum())
        gate_gc_n = float(gc.sum())
        gate_accept_n = float((gs | gc).sum())
        rej = {
            "gate_stable_rej_r_n": float((stable_mask & (r_map < GATE_R)).sum()),
            "gate_stable_rej_se_clean_n": float((stable_mask & (se_c > GATE_SE)).sum()),
            "gate_stable_rej_se_aug_n": float((stable_mask & (se_a > GATE_SE)).sum()),
            "gate_stable_rej_exc_clean_n": float(
                (stable_mask & (exc_c.abs() > GATE_EXC_STABLE)).sum()
            ),
            "gate_stable_rej_exc_aug_n": float(
                (stable_mask & (exc_a.abs() > GATE_EXC_STABLE)).sum()
            ),
            "gate_changed_rej_r_n": float((changed_mask & (r_map < GATE_R)).sum()),
            "gate_changed_rej_se_clean_n": float((changed_mask & (se_c > GATE_SE)).sum()),
            "gate_changed_rej_se_aug_n": float((changed_mask & (se_a > GATE_SE)).sum()),
            "gate_changed_rej_exc_clean_n": float(
                (changed_mask & (exc_c < GATE_EXC_CHANGED)).sum()
            ),
            "gate_changed_rej_exc_aug_n": float(
                (changed_mask & (exc_a < GATE_EXC_CHANGED)).sum()
            ),
        }
        gate_coverage_stable = gate_gs_n / max(stable_n, 1.0)
        gate_coverage_changed = gate_gc_n / max(changed_n, 1.0)
        gate_accept_frac_valid = gate_accept_n / max(valid_n, 1.0)

    out: Dict[str, float] = {
        "route": float(losses["route"]),
        "partition": float(losses["partition"]),
        "student": float(losses["student"]),
        "teacher": float(losses["teacher"]),
        "teacher_self": float(losses["teacher_self"]),
        "teacher_cross": float(losses["teacher_cross"]),
        "w_mean": w_sum / float(sum_v),
        "w_sum": w_sum,
        "valid_sum": valid_sum,
        "route_ws": ws_sum,
        "route_wc": wc_sum,
        "neff_stable": (ws_sum * ws_sum) / max(ws_sq, 1e-12),
        "neff_changed": (wc_sum * wc_sum) / max(wc_sq, 1e-12),
        "y_mean": wm(y),
        "excess_clean_mean": wm(exc_c),
        "excess_aug_mean": wm(exc_a),
        "self_err_clean_mean": wm(se_c),
        "self_err_aug_mean": wm(se_a),
        "e_target_mean": wm(target),
        "e_target_abs_mean": wm(target.abs()),
        "router_g_mean": wm(g),
        "router_g_abs_mean": wm(g.abs()),
        "router_g_sat_frac": wm((g.abs() > SAT_THRESHOLD).float()),
        "margin_mean": wm(margin),
        "interv_response_mad": wm((exc_a - exc_c).abs()),
        "interv_se_mad": wm((se_a - se_c).abs()),
        "valid_n": valid_n,
        "stable_n": stable_n,
        "changed_n": changed_n,
        "mixed_n": mixed_n,
        "gt_changed_n": gt_changed_n,
        "gate_candidate_stable_n": stable_n,
        "gate_candidate_changed_n": changed_n,
        "gate_good_n": gate_good_n,
        "gate_gs_n": gate_gs_n,
        "gate_gc_n": gate_gc_n,
        "gate_accept_n": gate_accept_n,
        "gate_coverage_stable": gate_coverage_stable,
        "gate_coverage_changed": gate_coverage_changed,
        "gate_accept_frac_valid": gate_accept_frac_valid,
        "proto_entropy": float(proto["proto_entropy"]),
        "proto_used_n": float(proto["proto_used_n"]),
        "proto_usage_entropy": float(proto["proto_usage_entropy"]),
        "proto_max_usage": float(proto["proto_max_usage"]),
    }
    for key, val in rej.items():
        out[key] = float(val)
    # Keep the exact declared key ordering (and ensure every key exists).
    return {key: float(out[key]) for key in SCALAR_KEYS}


# --------------------------------------------------------------------------- modules


class PredictScaleV3(nn.Module):
    """Per-scale predictor head; ``v3_no_pred`` builds no predictor at all."""

    def __init__(self, channels: int, k: int = 16, mode: str = "v3_full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v3 mode: {mode}")
        if int(channels) % 2 != 0:
            raise ValueError(f"channels must be even (common/change halves), got {channels}")
        self.channels = int(channels)
        self.c = self.channels // 2
        self.k = int(k)
        self.mode = mode
        if mode != "v3_no_pred":
            self.predict = nn.Sequential(
                nn.Conv2d(self.c, self.c, 3, padding=1, groups=self.c),
                nn.Conv2d(self.c, 32, 1),
                nn.GELU(),
                nn.Conv2d(32, self.k, 1),
            )


class ICTPDV3(ICTPD):
    """Run3 ICTPD v3 module (see module docstring for the full contract)."""

    def __init__(self, scales: Sequence[int] = (96, 160), k: int = 16, mode: str = "v3_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v3 mode: {mode}")
        if len(scales) != 2:
            raise ValueError(f"ICTPDV3 expects 2 scales, got {len(scales)}")
        if mode == "v3_no_pred":
            nn.Module.__init__(self)
            self.mode = mode
            self.k = int(k)
            self.bank_meta: Dict[str, Any] = {}
            self.scales = nn.ModuleList([PredictScaleV3(c, k, mode) for c in scales])
        else:
            super().__init__(scales=scales, k=k)
            self.mode = mode
            self.scales = nn.ModuleList([PredictScaleV3(c, k, mode) for c in scales])

    # ------------------------------------------------------------------ init / bank

    def init_from_student(self, encoder_state_dict, bank_payload=None):
        """Copy the frozen reference encoder from the student; load bank if given."""
        if self.mode == "v3_no_pred":
            return {"source": "none", "bank_meta": {}}
        return super().init_from_student(encoder_state_dict, bank_payload)

    def load_bank(self, payload):
        """Load the prototype bank payload ``{'bank2','bank3','meta'}`` (no_pred: no-op)."""
        if self.mode == "v3_no_pred":
            return None
        return super().load_bank(payload)

    # ------------------------------------------------------------------ validation

    def _validate_common(self, mode, p1, p2, router_g, mask, teacher):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v3 mode: {mode}")
        if len(self.scales) != 2:
            raise ValueError(f"ICTPDV3 expects 2 scales, got {len(self.scales)}")
        if teacher:
            if not hasattr(self, "reference"):
                raise RuntimeError(
                    f"ICTPDV3 built for v3_no_pred has no reference/bank/predictor; "
                    f"cannot run mode {mode}"
                )
            for s in range(2):
                if not hasattr(self.scales[s], "predict"):
                    raise RuntimeError(f"ICTPDV3 scale {s} has no predictor (built for v3_no_pred)")
        p1f = [_proj_feature(p1, s + 1, "p1") for s in range(2)]
        p2f = [_proj_feature(p2, s + 1, "p2") for s in range(2)]
        for s in range(2):
            if not torch.is_tensor(p1f[s]) or not torch.is_tensor(p2f[s]):
                raise TypeError("p1/p2 stages must be tensors")
        batch = int(p1f[0].shape[0])
        if int(p2f[0].shape[0]) != batch:
            raise ValueError("p1 and p2 batch sizes differ")
        mask_t = _as_mask(mask)
        if int(mask_t.shape[0]) != batch:
            raise ValueError(f"mask batch {mask_t.shape[0]} != feature batch {batch}")
        return p1f, p2f, mask_t, batch

    def _teacher_stage_inputs(
        self,
        s: int,
        stage: str,
        head: PredictScaleV3,
        batch: int,
        size: Tuple[int, int],
        ev1,
        ev2,
        g1,
        g2,
        mode: str,
    ):
        ev1s = _proj_feature(ev1, s + 1, "ev1").detach().float()
        ev2s = _proj_feature(ev2, s + 1, "ev2").detach().float()
        for nm, t in (("ev1", ev1s), ("ev2", ev2s)):
            if t.shape[0] != batch or t.shape[1] != head.channels or t.shape[-2:] != size:
                raise ValueError(
                    f"{stage} {nm} shape {tuple(t.shape)} incompatible with "
                    f"{(batch, head.channels, int(size[0]), int(size[1]))}"
                )
        a1s = a2s = None
        if mode != "v3_no_interv":
            if g1 is None or g2 is None:
                raise ValueError(f"{mode} requires g1 and g2")
            a1s = _proj_feature(g1, s + 1, "g1").detach().float()
            a2s = _proj_feature(g2, s + 1, "g2").detach().float()
            for nm, t in (("g1", a1s), ("g2", a2s)):
                if t.shape[0] != batch or t.shape[1] != head.channels or t.shape[-2:] != size:
                    raise ValueError(
                        f"{stage} {nm} shape {tuple(t.shape)} incompatible with "
                        f"{(batch, head.channels, int(size[0]), int(size[1]))}"
                    )
        return ev1s, ev2s, a1s, a2s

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
        """Return ``(student_loss, teacher_loss, stats)`` (see module docstring)."""
        mode = self.mode if mode is None else mode
        teacher = mode != "v3_no_pred"
        p1f, p2f, mask_t, batch = self._validate_common(mode, p1, p2, router_g, mask, teacher)
        if teacher and (t1 is None or t2 is None):
            raise ValueError("teacher modes require t1 and t2 for prototype targets")
        device = p1f[0].device

        with _autocast_off(device):
            targets = None
            if teacher:
                with torch.no_grad():
                    targets = self._prototype_targets(t1.float(), t2.float())
                if len(targets) < 2:
                    raise ValueError("prototype targets must cover 2 scales")

            route_terms: List[torch.Tensor] = []
            partition_terms: List[torch.Tensor] = []
            teacher_terms: List[torch.Tensor] = []
            per_stage: List[Dict[str, torch.Tensor]] = []

            for s, stage in enumerate(STAGES):
                head = self.scales[s]
                p1s = p1f[s].float()
                p2s = p2f[s].float()
                if p1s.ndim != 4 or p2s.ndim != 4:
                    raise ValueError(f"{stage} projected features must be 4D (B, C, H, W)")
                if tuple(p1s.shape) != tuple(p2s.shape):
                    raise ValueError(
                        f"{stage} p1/p2 shapes differ: {tuple(p1s.shape)} vs {tuple(p2s.shape)}"
                    )
                if int(p1s.shape[0]) != batch:
                    raise ValueError(f"{stage} p1 batch {p1s.shape[0]} != {batch}")
                if int(p1s.shape[1]) != head.channels:
                    raise ValueError(
                        f"{stage} expected {head.channels} channels, got {p1s.shape[1]}"
                    )
                size = (int(p1s.shape[-2]), int(p1s.shape[-1]))
                g = _check_router(router_g, s, batch, size).float()
                c1, z1 = p1s.chunk(2, 1)
                c2, z2 = p2s.chunk(2, 1)

                y, v = cell_targets(mask_t, size)
                y = y.detach().float()
                v = v.detach().float()
                soft_s = v * (1.0 - y)
                soft_c = v * y

                if teacher:
                    q1, q2 = targets[s]
                    q1 = _match_size(q1.detach().float(), size).detach()
                    q2 = _match_size(q2.detach().float(), size).detach()
                    if q1.ndim != 4 or q2.ndim != 4 or int(q1.shape[0]) != batch or int(q2.shape[0]) != batch:
                        raise ValueError(f"{stage} prototype targets have incompatible shape")
                    if int(q1.shape[1]) != self.k or int(q2.shape[1]) != self.k:
                        raise ValueError(
                            f"{stage} prototype targets must have k={self.k} prototypes"
                        )
                    ev1s, ev2s, a1s, a2s = self._teacher_stage_inputs(
                        s, stage, head, batch, size, ev1, ev2, g1, g2, mode
                    )
                    e1 = ev1s.chunk(2, 1)[0]
                    e2 = ev2s.chunk(2, 1)[0]
                    predict = head.predict
                    se_c, ce_c, ex_c = pair_errors(predict, e1, e2, q1, q2)
                    if mode == "v3_no_interv":
                        se_a, ce_a, ex_a = se_c, ce_c, ex_c
                        teacher_self_s = wmean(se_c, v)
                        teacher_cross_s = wmean(ce_c, soft_s)
                    else:
                        a1 = a1s.chunk(2, 1)[0]
                        a2 = a2s.chunk(2, 1)[0]
                        se_a, ce_a, ex_a = pair_errors(predict, a1, a2, q1, q2)
                        teacher_self_s = 0.5 * (wmean(se_c, v) + wmean(se_a, v))
                        teacher_cross_s = 0.5 * (wmean(ce_c, soft_s) + wmean(ce_a, soft_s))
                    teacher_loss_s = 0.5 * (teacher_self_s + teacher_cross_s)
                    w_rel, r_rel, w_self = reliability(ex_c, ex_a, se_c, se_a)
                    e_t = evidence_target(ex_c)
                    if mode == "v3_match":
                        e_t = match_targets(e_t, y, v, generator)
                    q_entropy_s = None
                else:
                    zero_map = torch.zeros_like(y)
                    se_c = ce_c = ex_c = se_a = ce_a = ex_a = zero_map
                    w_rel = torch.ones_like(y)
                    r_rel = torch.ones_like(y)
                    e_t = (2.0 * y - 1.0).detach()
                    teacher_self_s = torch.zeros((), device=device, dtype=torch.float32)
                    teacher_cross_s = torch.zeros((), device=device, dtype=torch.float32)
                    teacher_loss_s = torch.zeros((), device=device, dtype=torch.float32)
                    q1 = q2 = None
                    q_entropy_s = None

                ws = soft_s * w_rel
                wc = soft_c * w_rel

                # L_route: per-class reliability/coverage weighted SmoothL1(g, e_target).
                loss_map = F.smooth_l1_loss(g, e_t, reduction="none")
                route_s = _mean_over_present_classes(
                    loss_map, ws, wc, anchor=g.sum() * 0.0
                )

                # L_partition: independent common/change separation on student features.
                dc = cosdist(c1.float(), c2.float())
                dz = cosdist(z1.float(), z2.float())
                stable_term = 0.5 * (dc + dz)
                changed_term = F.relu(PARTITION_MARGIN + dc - dz)
                partition_s = _two_map_class_mean(
                    stable_term, changed_term, ws, wc, anchor=(dc.sum() + dz.sum()) * 0.0
                )
                student_s = route_s + PARTITION_WEIGHT * partition_s

                route_terms.append(route_s)
                partition_terms.append(partition_s)
                if teacher:
                    teacher_terms.append(teacher_loss_s)

                # ---- detached stats
                gd = g.detach()
                vd = v
                wd = w_rel.detach()
                v_sum = vd.sum()
                denom_v = v_sum.clamp_min(1e-9)
                w_sum_s = (wd * vd).sum()
                w_mean_s = w_sum_s / denom_v
                ws_sum_s = (soft_s * wd).sum()
                wc_sum_s = (soft_c * wd).sum()
                ws_sq = ((soft_s * wd) ** 2).sum().clamp_min(1e-12)
                wc_sq = ((soft_c * wd) ** 2).sum().clamp_min(1e-12)
                neff_stable_s = (ws_sum_s * ws_sum_s) / ws_sq
                neff_changed_s = (wc_sum_s * wc_sum_s) / wc_sq
                sat_frac_s = ((gd.abs() > SAT_THRESHOLD).float() * vd).sum() / denom_v
                g_mean_s = (gd * vd).sum() / denom_v
                g_abs_mean_s = (gd.abs() * vd).sum() / denom_v
                e_abs_mean_s = (e_t.detach().abs() * vd).sum() / denom_v
                if teacher and q1 is not None and q2 is not None:
                    h_q = 0.5 * (_prototype_entropy(q1) + _prototype_entropy(q2))
                    q_entropy_s = (h_q * vd).sum() / denom_v
                else:
                    q_entropy_s = torch.zeros((), device=device, dtype=torch.float32)
                vmask = vd > 0
                valid_n_s = vmask.sum()
                stable_n_s = (vmask & (y <= STABLE_HARD_Y)).sum()
                changed_n_s = (vmask & (y >= CHANGED_HARD_Y)).sum()
                mixed_n_s = (vmask & (y > 0.0) & (y < CHANGED_HARD_Y)).sum()

                per_stage.append(
                    {
                        "route": route_s.detach(),
                        "partition": partition_s.detach(),
                        "student": student_s.detach(),
                        "teacher": teacher_loss_s.detach(),
                        "teacher_self": teacher_self_s.detach(),
                        "teacher_cross": teacher_cross_s.detach(),
                        "w_mean": w_mean_s.detach(),
                        "w_sum": w_sum_s.detach(),
                        "route_ws": ws_sum_s.detach(),
                        "route_wc": wc_sum_s.detach(),
                        "neff_stable": neff_stable_s.detach(),
                        "neff_changed": neff_changed_s.detach(),
                        "sat_frac": sat_frac_s.detach(),
                        "g_mean": g_mean_s.detach(),
                        "g_abs_mean": g_abs_mean_s.detach(),
                        "e_abs_mean": e_abs_mean_s.detach(),
                        "q_entropy": q_entropy_s.detach(),
                        "valid_n": valid_n_s.detach(),
                        "stable_n": stable_n_s.detach(),
                        "changed_n": changed_n_s.detach(),
                        "mixed_n": mixed_n_s.detach(),
                    }
                )

            route_global = (route_terms[0] + route_terms[1]) * 0.5
            partition_global = (partition_terms[0] + partition_terms[1]) * 0.5
            student_loss = route_global + PARTITION_WEIGHT * partition_global
            teacher_loss = (
                0.5 * (teacher_terms[0] + teacher_terms[1]) if teacher else None
            )
            stats: Dict[str, torch.Tensor] = {}
            for key in _MEAN_STATS:
                stats[f"i3_{key}"] = ((per_stage[0][key] + per_stage[1][key]) * 0.5).detach()
            for key in _SUM_STATS:
                stats[f"i3_{key}"] = (per_stage[0][key] + per_stage[1][key]).detach()
            for key in _COUNT_STATS:
                stats[f"i3_{key}"] = (per_stage[0][key] + per_stage[1][key]).detach()
            for stage, vals in zip(STAGES, per_stage):
                for key in STAT_NAMES:
                    stats[f"i3_{stage}_{key}"] = vals[key].detach()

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
    ) -> Dict[str, Dict[str, Any]]:
        """Detached per-cell diagnostics; see module docstring for all keys."""
        mode = self.mode if mode is None else mode
        teacher = mode != "v3_no_pred"
        p1f, p2f, mask_t, batch = self._validate_common(mode, p1, p2, router_g, mask, teacher)
        if teacher and (t1 is None or t2 is None):
            raise ValueError("teacher modes require t1 and t2 for prototype targets")
        main_t = None
        if main is not None:
            if not torch.is_tensor(main):
                raise TypeError("main must be a tensor or None")
            main_t = main.detach().float()
            if main_t.ndim != 4 or int(main_t.shape[0]) != batch or int(main_t.shape[1]) != 2:
                raise ValueError(
                    f"main must have shape ({batch}, 2, H, W), got {tuple(main_t.shape)}"
                )
        device = p1f[0].device
        module_train_flags = [(m, m.training) for m in self.modules()]
        try:
            with torch.no_grad(), _autocast_off(device):
                targets = None
                if teacher:
                    targets = self._prototype_targets(t1.float(), t2.float())
                    if len(targets) < 2:
                        raise ValueError("prototype targets must cover 2 scales")
                local_gen = _local_generator(generator, device)
                stage_results: Dict[str, Dict[str, Any]] = {}
                for s, stage in enumerate(STAGES):
                    head = self.scales[s]
                    p1s = p1f[s].detach().float()
                    p2s = p2f[s].detach().float()
                    if p1s.ndim != 4 or p2s.ndim != 4 or tuple(p1s.shape) != tuple(p2s.shape):
                        raise ValueError(f"{stage} p1/p2 must be matching 4D tensors")
                    if int(p1s.shape[0]) != batch or int(p1s.shape[1]) != head.channels:
                        raise ValueError(
                            f"{stage} p1 shape {tuple(p1s.shape)} incompatible with "
                            f"batch {batch}, channels {head.channels}"
                        )
                    size = (int(p1s.shape[-2]), int(p1s.shape[-1]))
                    router_s = _check_router(router_g, s, batch, size)
                    q_pair = None
                    ev1s = ev2s = g1s = g2s = None
                    if teacher:
                        q_pair = targets[s]
                        ev1s, ev2s, g1s, g2s = self._teacher_stage_inputs(
                            s, stage, head, batch, size, ev1, ev2, g1, g2, mode
                        )
                    stage_results[stage] = _diagnose_scale(
                        head=head,
                        mode=mode,
                        p1s=p1s,
                        p2s=p2s,
                        ev1s=ev1s,
                        ev2s=ev2s,
                        g1s=g1s,
                        g2s=g2s,
                        q_pair=q_pair,
                        router_tensor=router_s,
                        mask_t=mask_t,
                        main_t=main_t,
                        local_gen=local_gen,
                        k=self.k,
                    )

                stage_scalars: Dict[str, Dict[str, float]] = {}
                for stage in STAGES:
                    res = stage_results[stage]
                    stage_scalars[stage] = _scalars_from_series(
                        res["series"], mode, res["losses"], res["proto"]
                    )

                global_series = {
                    name: torch.cat(
                        [stage_results[st]["series"][name] for st in STAGES], dim=0
                    )
                    for name in _DIAG_SERIES_NAMES
                }
                loss_keys = ("route", "partition", "student", "teacher", "teacher_self", "teacher_cross")
                global_losses = {
                    key: sum(stage_results[st]["losses"][key] for st in STAGES) / 2.0
                    for key in loss_keys
                }
                global_proto = _combine_proto(
                    [stage_results[st]["proto_aux"] for st in STAGES]
                )
                global_scalars = _scalars_from_series(
                    global_series, mode, global_losses, global_proto
                )

                out_scalars: Dict[str, float] = {
                    key: float(val) for key, val in global_scalars.items()
                }
                for stage in STAGES:
                    sc = stage_scalars[stage]
                    for key, val in sc.items():
                        out_scalars[f"{stage}/{key}"] = float(val)
                    # Backward-compatible underscore aliases for diagnostics tools.
                    out_scalars[f"{stage}_proto_entropy"] = float(sc["proto_entropy"])
                    out_scalars[f"{stage}_valid_n"] = float(sc["valid_n"])
                    out_scalars[f"{stage}_g_mean"] = float(sc["router_g_mean"])
                    out_scalars[f"{stage}_g_abs_mean"] = float(sc["router_g_abs_mean"])
                    out_scalars[f"{stage}_route_sat"] = float(sc["router_g_sat_frac"])
                    out_scalars[f"{stage}_w_mean"] = float(sc["w_mean"])
                    out_scalars[f"{stage}_interv_shift"] = float(sc["interv_response_mad"])

                out_series: Dict[str, torch.Tensor] = {}
                for stage in STAGES:
                    base = stage_results[stage]["series"]
                    for name in _DIAG_SERIES_NAMES:
                        t = base[name]
                        if t.dtype != torch.float32:
                            t = t.float()
                        t = t.detach().cpu().contiguous()
                        out_series[f"{stage}/{name}"] = t
                    for alias_name, base_name in _DIAG_UNDERSCORE_ALIASES.items():
                        out_series[f"{stage}_{alias_name}"] = base[base_name]
                return {"scalars": out_scalars, "series": out_series}
        finally:
            for module, flag in module_train_flags:
                module.training = flag

    # Silence "unused" hints for helper import in some linters.
    _ = staticmethod(pair_errors)


def _diagnose_scale(
    *,
    head: PredictScaleV3,
    mode: str,
    p1s: torch.Tensor,
    p2s: torch.Tensor,
    ev1s,
    ev2s,
    g1s,
    g2s,
    q_pair,
    router_tensor: torch.Tensor,
    mask_t: torch.Tensor,
    main_t,
    local_gen: torch.Generator,
    k: int,
) -> Dict[str, Any]:
    """Single-scale detached diagnostics (no state changes, no RNG outside local_gen)."""
    size = (int(p1s.shape[-2]), int(p1s.shape[-1]))
    y, v = cell_targets(mask_t, size)
    y = y.detach().float()
    v = v.detach().float()
    soft_s = v * (1.0 - y)
    soft_c = v * y
    teacher = mode != "v3_no_pred"
    g = router_tensor.detach().float()

    if teacher:
        q1, q2 = q_pair
        q1 = _match_size(q1.detach().float(), size).detach()
        q2 = _match_size(q2.detach().float(), size).detach()
        if int(q1.shape[1]) != int(k) or int(q2.shape[1]) != int(k):
            raise ValueError(f"prototype targets must have k={k} prototypes")
        e1 = ev1s.detach().float().chunk(2, 1)[0]
        e2 = ev2s.detach().float().chunk(2, 1)[0]
        predict = head.predict
        se_c, ce_c, ex_c = pair_errors(predict, e1, e2, q1, q2)
        if mode == "v3_no_interv":
            se_a, ce_a, ex_a = se_c, ce_c, ex_c
        else:
            a1 = g1s.detach().float().chunk(2, 1)[0]
            a2 = g2s.detach().float().chunk(2, 1)[0]
            se_a, ce_a, ex_a = pair_errors(predict, a1, a2, q1, q2)
        w_rel, r_rel, w_self = reliability(ex_c, ex_a, se_c, se_a)
        e_t = evidence_target(ex_c)
        if mode == "v3_match":
            e_t = match_targets(e_t, y, v, local_gen)
        if mode == "v3_no_interv":
            teacher_self = wmean(se_c, v)
            teacher_cross = wmean(ce_c, soft_s)
        else:
            teacher_self = 0.5 * (wmean(se_c, v) + wmean(se_a, v))
            teacher_cross = 0.5 * (wmean(ce_c, soft_s) + wmean(ce_a, soft_s))
        teacher_loss = 0.5 * (teacher_self + teacher_cross)
    else:
        zero_map = torch.zeros_like(y)
        se_c = se_a = ce_c = ce_a = ex_c = ex_a = zero_map
        r_rel = torch.ones_like(y)
        w_rel = torch.ones_like(y)
        e_t = 2.0 * y - 1.0
        q1 = q2 = None
        teacher_self = torch.zeros((), device=y.device, dtype=torch.float32)
        teacher_cross = torch.zeros((), device=y.device, dtype=torch.float32)
        teacher_loss = torch.zeros((), device=y.device, dtype=torch.float32)

    ws = soft_s * w_rel
    wc = soft_c * w_rel
    loss_map = F.smooth_l1_loss(g, e_t, reduction="none")
    route = _mean_over_present_classes(loss_map, ws, wc, anchor=g.sum() * 0.0)
    c1, z1 = p1s.chunk(2, 1)
    c2, z2 = p2s.chunk(2, 1)
    dc = cosdist(c1.float(), c2.float())
    dz = cosdist(z1.float(), z2.float())
    partition = _two_map_class_mean(
        0.5 * (dc + dz),
        F.relu(PARTITION_MARGIN + dc - dz),
        ws,
        wc,
        anchor=(dc.sum() + dz.sum()) * 0.0,
    )
    student = route + PARTITION_WEIGHT * partition
    losses = {
        "route": float(route.detach()),
        "partition": float(partition.detach()),
        "student": float(student.detach()),
        "teacher": float(teacher_loss.detach()),
        "teacher_self": float(teacher_self.detach()),
        "teacher_cross": float(teacher_cross.detach()),
    }

    if main_t is None:
        margin_map = torch.zeros_like(v)
    else:
        margin = main_t[:, 1:2] - main_t[:, 0:1]
        margin_map = F.adaptive_avg_pool2d(margin, size)

    valid_bool = v > 0
    hard_stable = valid_bool & (y <= STABLE_HARD_Y)
    hard_changed = valid_bool & (y >= CHANGED_HARD_Y)
    mixed = valid_bool & (y > 0.0) & (y < CHANGED_HARD_Y)
    if teacher:
        good = (r_rel >= GATE_R) & (se_c <= GATE_SE) & (se_a <= GATE_SE)
        gs = hard_stable & good & (ex_c.abs() <= GATE_EXC_STABLE) & (ex_a.abs() <= GATE_EXC_STABLE)
        gc = hard_changed & good & (ex_c >= GATE_EXC_CHANGED) & (ex_a >= GATE_EXC_CHANGED)
        accept = gs | gc
        raw_gate = good & (ex_c.abs() >= GATE_EXC_STABLE) & (ex_a.abs() >= GATE_EXC_STABLE)
    else:
        zero_bool = torch.zeros_like(valid_bool)
        accept = zero_bool
        raw_gate = zero_bool

    if teacher and q1 is not None and q2 is not None:
        h_q = 0.5 * (_prototype_entropy(q1) + _prototype_entropy(q2))
        ent_num = float((h_q * v).sum())
        ent_den = float(v.sum())
        proto_entropy = ent_num / ent_den if ent_den > 0.0 else 0.0
        counts = _proto_usage_counts(q1, q2, valid_bool, k)
        used, usage_ent, max_usage = _usage_scalars(counts)
        proto = {
            "proto_entropy": proto_entropy,
            "proto_used_n": used,
            "proto_usage_entropy": usage_ent,
            "proto_max_usage": max_usage,
        }
        proto_aux = {"counts": counts.detach().cpu(), "ent_num": ent_num, "ent_den": ent_den}
    else:
        proto = {
            "proto_entropy": 0.0,
            "proto_used_n": 0.0,
            "proto_usage_entropy": 0.0,
            "proto_max_usage": 0.0,
        }
        proto_aux = {"counts": None, "ent_num": 0.0, "ent_den": 0.0}

    valid_flat = valid_bool.reshape(-1)

    def sel(x: torch.Tensor) -> torch.Tensor:
        t = x.detach().float().reshape(-1)[valid_flat]
        return t.cpu().to(torch.float32).contiguous()

    base: Dict[str, torch.Tensor] = {
        "excess_clean": sel(ex_c),
        "excess_aug": sel(ex_a),
        "y_soft": sel(y),
        "valid": sel(v),
        "w": sel(w_rel),
        "e_target": sel(e_t),
        "self_err_clean": sel(se_c),
        "self_err_aug": sel(se_a),
        "router_g": sel(g),
        "margin": sel(margin_map),
        "gt_changed": sel(hard_changed.float()),
        "gate_stable": sel(hard_stable.float()),
        "gate_changed": sel(hard_changed.float()),
        "gate_accept": sel(accept.float()),
        "mixed": sel(mixed.float()),
        "raw_gate": sel(raw_gate.float()),
    }
    base["y"] = base["y_soft"]
    base["stable"] = base["gate_stable"]
    base["changed"] = base["gate_changed"]
    base["raw_excess"] = base["excess_clean"]
    base["raw_evidence"] = base["self_err_clean"]
    base["raw_evidence_aug"] = base["self_err_aug"]
    return {"series": base, "losses": losses, "proto": proto, "proto_aux": proto_aux}
