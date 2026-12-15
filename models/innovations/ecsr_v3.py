"""ECSR v3 (Run3, E3): continuous reliability-gated repair distillation (training-only).

Same repair teacher parameters/inference impact as :class:`~models.innovations.ecsr.ECSR`
(``low`` + ``teacher``; deployment strips ``ecsr.`` and stays C1).  v3 keeps the
Run2 coherent counterfactual branch and ``teacher_cost`` but replaces the hard
``q>=0.9`` acceptance gate and the all-candidate denominator with a continuous,
label-independent reliability gate, GT-verified structural selection and a
coverage-floor student denominator.

Modes (``MODES``)
-----------------
``v3_full``
    Cost-sensitive teacher with real + coherent-CF branches (same teacher loss
    as v2_full: ``0.5*(teacher_cost(real) + teacher_cost(cf)) + 0.5*keep_edit``),
    continuous raw gate and detached reliability weights on GT-verified
    structural candidates.
``v3_nocf``
    Same as ``v3_full`` without coherent CF / keep-edit terms: teacher loss is
    ``teacher_cost(logits, add, rem, correct, P)`` only; no ``coherent_cf`` call
    and one repair() call.
``v3_weight``
    No teacher (``repair`` is never called); every GT structural Add/Remove
    candidate gets ``w=1``.  Pure structural-error-weighting control with the
    same class normalization / coverage floor as the teacher modes.
``v3_match``
    Same teacher/teacher loss/raw gate as ``v3_full``; within each image and
    class (Add / Remove) the GT-verified selected count is kept and the selected
    teacher weights are randomly permuted onto that many uniformly drawn
    structural candidates of the same class (``match_generator`` controls the
    draw/permutation).  Weight multiset, selection counts and (up to FP summation
    order) denominators are preserved.

Exact definitions (all maps have shape ``(B, 1, H, W)``; ``q`` is ``(B, 3, H, W)``)
-------------------------------------------------------------------------------
``margin = main[:, 1:2].float() - main[:, 0:1].float()``
``p = margin.detach().sigmoid()``; ``P, Y, V, fn, fp, add, rem, correct`` come
from :func:`models.innovations.ecsr.real_structure(p, mask)`.  ``add`` is the
structural FN/Add candidate set and ``rem`` the structural FP/Remove set; both
are already restricted to valid, ignore-safe pixels with local evidence and are
mutually exclusive.

Teacher branch (``v3_full`` / ``v3_match`` / ``v3_nocf``):
    ``logits = self.repair(d1.detach(), d2.detach(), p, P)`` (teacher never sees
    GT, FN/FP, structural selector, or main gradients).  ``q = softmax(logits)``
    with channels ``[Keep, Add, Remove]``.
    ``s_add = q_add - q_keep``, ``s_remove = q_rem - q_keep``.
    Label-independent raw gate (strict superiority; ties are rejected, no
    priority rule):
        ``gate_raw_add = (~P) & (s_add > 0) & (s_add > s_remove)``
            (equivalently ``~P & q_add > q_keep & q_add > q_rem``)
        ``gate_raw_remove = P & (s_remove > 0) & (s_remove > s_add)``
            (equivalently ``P & q_rem > q_keep & q_rem > q_add``)
    The raw gate depends only on ``q`` and ``P`` (hence on main/d1/d2), never on
    the GT mask.
    GT verification of the final action sets (a structural action may only be
    distilled when applying it gives the GT label):
        ``teacher_sel_add = add & gate_raw_add & Y``      (Add sets label 1; GT must be 1)
        ``teacher_sel_remove = rem & gate_raw_remove & ~Y`` (Remove sets label 0; GT must be 0)
    Since ``add`` already implies ``~P & Y`` and ``rem`` implies ``P & ~Y`` this
    equals ``add & gate_raw_add`` / ``rem & gate_raw_remove``, but the GT check
    is written explicitly.  Continuous detached weights in ``[0, 1]``:
        ``teacher_w_add = detach(relu(s_add))`` on ``teacher_sel_add`` else 0
        ``teacher_w_remove = detach(relu(s_remove))`` on ``teacher_sel_remove`` else 0
    Raw-accepted statistics (below) are computed on **all valid pixels**
    ``V = mask != 255`` before intersecting with GT or structural masks.

Student loss (all modes; only Add/Remove structural candidates):
    ``A``/``R`` are the effective selected masks, ``w_add``/``w_remove`` the
    effective detached weights (zero outside selection):
        ``N_add = add.sum()``, ``N_remove = rem.sum()``
        ``L_add = sum(w_add * softplus(-margin) * A) / max(sum(w_add*A), 0.1*N_add, 1)``
        ``L_remove = sum(w_remove * softplus(margin) * R) / max(sum(w_remove*R), 0.1*N_remove, 1)``
        ``present_classes = (N_add > 0) + (N_remove > 0)``
        ``L_student = (L_add + L_remove) / max(present_classes, 1)``
    Only classes having structural candidates are averaged.  An empty selection
    gives a graph-connected zero (no NaN); with no candidates at all the result
    is a graph-connected zero.  ``v3_weight`` uses ``A=add``, ``R=rem``,
    ``w_add=1`` on add, ``w_remove=1`` on rem.  ``v3_match`` replaces
    ``A/R/w`` with the matched selection/weights described above.  Only
    ``margin`` is differentiable in the student loss; weights are detached.

Teacher loss:
    ``teacher_cost`` is reused unchanged from ``ecsr_v2``.  ``v3_full`` and
    ``v3_match`` call ``coherent_cf(p, P, Y, add, rem, generator)`` and the same
    ``repair`` on ``(p_cf, P_cf)``, then
    ``teacher_loss = 0.5*(teacher_cost(real) + teacher_cost(cf, add&~edited, rem&~edited, correct|edited, P_cf)) + 0.5*keep_edit``
    where ``keep_edit = wmean(-log_softmax(logits_cf)[:, 0:1], edited.float())``.
    ``v3_nocf`` uses only ``teacher_cost(real)`` (no CF/keep_edit).
    ``v3_weight`` returns ``teacher_loss=None``.  Teacher inputs are detached,
    so ``teacher_loss.backward()`` creates gradients only on ``low``/``teacher``
    parameters and never on the main/d1/d2 graph; ``student_loss.backward()``
    creates gradients only on the main margin path (never on the repair head).

Spec-reading decisions (no hidden choices)
------------------------------------------
* Raw gate ties are rejected (strict ``>``): the action must beat Keep and the
  other action.  ``s_add``/``s_remove`` are computed everywhere; the P condition
  restricts Add to predicted background (``~P``) and Remove to predicted
  foreground (``P``).
* Raw accepted action statistics use all valid pixels (``V``), before GT
  intersection: ``raw_acc_add = gate_raw_add & V``; GT-correct if ``Y`` for Add
  and ``~Y`` for Remove; otherwise the accepted action damages a currently
  correct pixel (``raw_acc_add & ~P & ~Y`` = correct-BG damage,
  ``raw_acc_remove & P & Y`` = correct-FG damage).
* ``v3_weight`` has no teacher: ``q``, ``s_*``, ``logits_softmax``,
  ``gate_raw_*``, ``raw_acc_*``, ``teacher_w_*``, ``teacher_sel_*`` and all
  teacher/raw-gate-derived scalars are exactly 0 (no raw gate exists), while
  ``sel_* = add/rem`` and ``w_* = 1`` on all structural candidates.
* ``e3_l_add`` / ``e3_l_remove`` are the per-class losses before the division
  by ``present_classes``; ``e3_student = (e3_l_add + e3_l_remove) / max(present_classes, 1)``.
* ``e3_cov_effective = (sum(w_add) + sum(w_remove)) / max(N_add + N_remove, 1)``
  (weighted structural coverage); per-class ``e3_cov_add/remove`` and count
  coverage ``e3_sel_cov_add/remove`` / ``e3_struct_coverage`` are also reported.
* ``e3_margin_add_pos`` / ``e3_margin_rem_neg`` are the mean main logit margin
  on structural Add (GT-positive class) and Remove (GT-negative class)
  candidates respectively (0 if the set is empty).
* ``e3_net_gain = raw_fixed_n - raw_damage_n`` (raw accepted actions, across all
  valid pixels, before GT filtering).  ``e3_fg_damage``/``e3_bg_damage`` are
  rates over currently-correct FG/BG pixels (0 when no such pixel exists).
* ``v3_match`` denominators equal full-mode denominators up to FP summation
  order because the weight multiset is preserved; matched positions are drawn
  from all structural candidates of that image/class.

All ``stats`` keys (every value is a finite scalar tensor; ``*_n`` keys are
int64 counts, all others float):
-------------------------------------------------------------------------------
``e3_teacher`` (teacher loss; 0 in weight), ``e3_cf`` (CF teacher_cost term; 0
if no CF), ``e3_keep_edit`` (CF edited-pixel Keep CE; 0 if no CF),
``e3_student`` (student loss), ``e3_l_add``/``e3_l_remove`` (per-class losses),
``e3_add_n``/``e3_remove_n`` (GT structural candidate counts),
``e3_present_classes`` (0..2 structural classes present),
``e3_raw_acc_add_n``/``e3_raw_acc_remove_n`` (raw-gate accepted on all valid
pixels), ``e3_raw_acc_add_correct_n``/``e3_raw_acc_remove_correct_n`` (raw
accepted and GT-correct), ``e3_raw_acc_add_damage_n``/
``e3_raw_acc_remove_damage_n`` (raw accepted and GT-wrong),
``e3_raw_acc_n``, ``e3_raw_fixed_n``, ``e3_raw_precision_add``,
``e3_raw_precision_remove``, ``e3_raw_precision`` (0 when accepted count is 0),
``e3_teacher_add_n``/``e3_teacher_remove_n`` (GT-verified structural candidates
accepted by teacher raw gate, before matching), ``e3_sel_add_n``/
``e3_sel_remove_n`` (effective selected with ``w>0``), ``e3_w_add_sum``/
``e3_w_remove_sum`` (sum of effective weights), ``e3_denom_add``/
``e3_denom_remove`` (actual student denominators), ``e3_cov_effective``,
``e3_cov_add``, ``e3_cov_remove``, ``e3_sel_cov_add``, ``e3_sel_cov_remove``,
``e3_struct_coverage``, ``e3_struct_fixed_n`` (= sel_add_n + sel_remove_n),
``e3_damage_n`` (raw accepted damage), ``e3_fg_damage_n``/``e3_bg_damage_n``,
``e3_fg_damage``/``e3_bg_damage`` (damage rates), ``e3_net_gain``,
``e3_correct_n``, ``e3_correct_fg_n``/``e3_correct_bg_n``,
``e3_keep_mean``/``e3_add_mean``/``e3_remove_mean`` (mean teacher action
probability over V; 0 in weight), ``e3_cf_edit_n``/``e3_cf_edit_rate``,
``e3_old_gate_add_n``/``e3_old_gate_remove_n`` (v2 ``accepted_actions`` q>=0.9
reference counts on V; 0 in weight), ``e3_margin_add_pos``/
``e3_margin_rem_neg``.

``diagnose_batch(d1, d2, main, mask, generator=None, mode=None, match_generator=None)``
returns ``{"scalars": {...python floats...}, "series": {name: 1D float32 CPU tensor}}``.
It runs the exact same forward math under ``torch.no_grad()``, does not update
any parameter/buffer/training mode, and saves/restores the global torch RNG
state when ``generator``/``match_generator`` is None (so it never advances the
training RNG; ``coherent_cf`` uses the passed ``generator``; matching uses
``match_generator``).  ``scalars`` are all ``e3_*`` stats as floats plus
``e3_valid_n``, ``e3_batch_size``, ``e3_height``, ``e3_width``,
``e3_series_len``.

Series (all flattened over valid pixels ``V = mask != 255`` in row-major
``(b, h, w)`` order, length ``N``; booleans are 0/1 float32):
    ``p``, ``margin``, ``P``, ``Y``, ``V``, ``fn``, ``fp``, ``add``, ``rem``,
    ``correct``, ``q_keep``, ``q_add``, ``q_rem``, ``s_add``, ``s_remove``,
    ``w_add``, ``w_remove`` (effective student weights), ``teacher_w_add``,
    ``teacher_w_remove`` (teacher weights before matching; 0 weight mode),
    ``gate_raw_add``, ``gate_raw_remove``, ``teacher_sel_add``,
    ``teacher_sel_remove``, ``sel_add``, ``sel_remove`` (effective selected
    masks; matched positions in v3_match), ``cf_edited``, ``p_cf``, ``P_cf``,
    ``raw_acc_add``, ``raw_acc_remove``, ``raw_acc_add_correct``,
    ``raw_acc_add_damage``, ``raw_acc_remove_correct``, ``raw_acc_remove_damage``,
    ``legacy_gate_add``, ``legacy_gate_remove`` (old v2 q>=0.90 accepted_actions
    reference), ``valid_flat_index`` (float32 flat index in the ``(B,H,W)``
    grid), ``image_index`` (float32 batch index), and ``logits_softmax`` — the
    ONLY series whose length is ``3*N``: row-major per valid pixel
    ``[keep, add, remove]`` so ``logits_softmax.view(N, 3)`` recovers the teacher
    probabilities (zeros in v3_weight).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ecsr import ECSR, cf_edit, real_structure
from .ecsr_v2 import (
    accepted_actions,
    coherent_cf,
    group_mean,
    hard_keep,
    teacher_cost,
)
from .common import wmean

MODES = ("v3_full", "v3_weight", "v3_match", "v3_nocf")
ECSR_V3_MODES = MODES

__all__ = [
    "ECSRV3",
    "MODES",
    "ECSR_V3_MODES",
    "raw_action_gate",
    "verified_teacher_selection",
    "reliability_weights",
    "match_weights",
    "student_terms",
    "accepted_actions",
    "cf_edit",
    "coherent_cf",
    "group_mean",
    "hard_keep",
    "real_structure",
    "teacher_cost",
]


def raw_action_gate(q, P):
    """Label-independent continuous raw gate.

    ``q`` is ``(B, 3, H, W)`` softmax teacher action probabilities
    ``[Keep, Add, Remove]`` and ``P`` is the detached ``p > 0.5`` bool map.
    Returns ``(s_add, s_remove, gate_add, gate_remove)`` where
    ``s_add = q_add - q_keep``, ``s_remove = q_rem - q_keep`` and the gates
    require the action to strictly beat Keep (``s > 0``) and strictly beat the
    other action (ties rejected).  No GT label is read.
    """
    keep, add, rem = q.split(1, dim=1)
    s_add = add - keep
    s_remove = rem - keep
    gate_add = (~P) & (s_add > 0) & (s_add > s_remove)
    gate_remove = P & (s_remove > 0) & (s_remove > s_add)
    return s_add, s_remove, gate_add, gate_remove


def verified_teacher_selection(add, rem, gate_add, gate_remove, Y):
    """GT-verify selected structural actions (Add -> GT 1, Remove -> GT 0)."""
    sel_add = add & gate_add & Y
    sel_remove = rem & gate_remove & (~Y)
    return sel_add, sel_remove


def reliability_weights(s_add, s_remove, sel_add, sel_remove):
    """Detached ``relu(s)`` weights on GT-verified selected pixels, 0 elsewhere."""
    zero_add = torch.zeros_like(s_add)
    zero_rem = torch.zeros_like(s_remove)
    w_add = torch.where(sel_add, s_add.detach().clamp_min(0.0), zero_add)
    w_remove = torch.where(sel_remove, s_remove.detach().clamp_min(0.0), zero_rem)
    return w_add, w_remove


def match_weights(add, rem, sel_add, sel_remove, w_add, w_remove, generator=None):
    """Matched control: keep per-image/class count and weight multiset.

    For each image and class, select ``k = sel.sum()`` positions uniformly
    (without replacement) among all structural candidates ``add``/``rem`` of
    that image and place a random permutation of the selected weights there.
    Returns ``(sel_add_m, sel_remove_m, w_add_m, w_remove_m)``.
    """
    batch = add.shape[0]
    add2, rem2 = add[:, 0], rem[:, 0]
    sel_add2, sel_rem2 = sel_add[:, 0], sel_remove[:, 0]
    wa2, wr2 = w_add[:, 0], w_remove[:, 0]
    score_add = torch.rand(add2.shape, device=add.device, generator=generator)
    score_rem = torch.rand(rem2.shape, device=rem.device, generator=generator)
    sel_add_m = torch.zeros_like(add2)
    sel_rem_m = torch.zeros_like(rem2)
    wa_m = torch.zeros_like(wa2)
    wr_m = torch.zeros_like(wr2)
    for i in range(batch):
        ma = add2[i]
        if ma.any():
            picked = sel_add2[i] & ma
            k = int(picked.sum())
            if k > 0:
                flat = score_add[i].masked_fill(~ma, -1.0).flatten()
                idx = torch.topk(flat, k).indices
                sel_add_m[i].view(-1)[idx] = True
                vals = wa2[i][picked]
                perm = torch.randperm(vals.numel(), device=wa2.device, generator=generator)
                wa_m[i].view(-1)[idx] = vals[perm]
        mr = rem2[i]
        if mr.any():
            picked = sel_rem2[i] & mr
            k = int(picked.sum())
            if k > 0:
                flat = score_rem[i].masked_fill(~mr, -1.0).flatten()
                idx = torch.topk(flat, k).indices
                sel_rem_m[i].view(-1)[idx] = True
                vals = wr2[i][picked]
                perm = torch.randperm(vals.numel(), device=wr2.device, generator=generator)
                wr_m[i].view(-1)[idx] = vals[perm]
    return sel_add_m[:, None], sel_rem_m[:, None], wa_m[:, None], wr_m[:, None]


def student_terms(margin, add, rem, sel_add, sel_remove, w_add, w_remove):
    """Per-class student losses with coverage-floor denominators.

    ``L_add = sum(w_add*softplus(-margin)*sel_add) / max(sum(w_add*sel_add), 0.1*N_add, 1)``
    and analogously for Remove; class average only over classes with structural
    candidates.  Weights are detached; empty sets remain graph-connected zeros.
    """
    add_b = add
    rem_b = rem
    sel_add_b = sel_add
    sel_remove_b = sel_remove
    w_add = w_add.detach()
    w_remove = w_remove.detach()
    n_add = add_b.sum().float()
    n_rem = rem_b.sum().float()
    a = sel_add_b.float()
    r = sel_remove_b.float()
    w_sum_add = (w_add * a).sum()
    w_sum_remove = (w_remove * r).sum()
    denom_add = torch.maximum(torch.maximum(w_sum_add, 0.1 * n_add), torch.ones_like(n_add))
    denom_remove = torch.maximum(
        torch.maximum(w_sum_remove, 0.1 * n_rem), torch.ones_like(n_rem)
    )
    num_add = (w_add * F.softplus(-margin) * a).sum()
    num_remove = (w_remove * F.softplus(margin) * r).sum()
    l_add = num_add / denom_add
    l_remove = num_remove / denom_remove
    present = (n_add > 0).float() + (n_rem > 0).float()
    student = (l_add + l_remove) / present.clamp_min(1.0)
    return {
        "l_add": l_add,
        "l_remove": l_remove,
        "student": student,
        "denom_add": denom_add,
        "denom_remove": denom_remove,
        "present_classes": present,
        "w_sum_add": w_sum_add,
        "w_sum_remove": w_sum_remove,
        "n_add": n_add,
        "n_rem": n_rem,
    }


class ECSRV3(ECSR):
    """Run3 continuous-reliability repair teacher (training-only, E3 family)."""

    def __init__(self, mode="v3_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v3 mode: {mode}")
        if mode == "v3_weight":
            # E3_WEIGHT is the teacher-free control: do not build the repair
            # teacher at all (only the GT structural weighting student loss).
            nn.Module.__init__(self)
            self.mode = mode
            return
        super().__init__()
        self.mode = mode

    def _forward_impl(self, d1, d2, main, mask, generator, mode, match_generator):
        margin = main[:, 1:2].float() - main[:, 0:1].float()
        p = margin.detach().sigmoid()
        P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
        batch, _, height, width = P.shape
        zeros_f = torch.zeros_like(p)
        zeros_b = torch.zeros_like(P)
        zeros_scalar = p.new_zeros(())
        teacher_real = zeros_scalar
        cf_cost = zeros_scalar
        keep_edit = zeros_scalar
        teacher_loss = None

        if mode == "v3_weight":
            # No teacher: all GT structural candidates are supervised with w=1.
            q = p.new_zeros((batch, 3, height, width))
            s_add = zeros_f
            s_remove = zeros_f
            gate_raw_add = zeros_b
            gate_raw_remove = zeros_b
            teacher_sel_add = zeros_b
            teacher_sel_remove = zeros_b
            teacher_w_add = zeros_f
            teacher_w_remove = zeros_f
            sel_add, sel_remove = add, rem
            w_add, w_remove = add.float(), rem.float()
            edited = zeros_b
            p_cf, P_cf = p, P
            old_ga, old_gr = zeros_b, zeros_b
        else:
            # Teacher gradient isolation: repair() sees only detached inputs/prediction.
            logits = self.repair(d1.detach(), d2.detach(), p, P)
            teacher_real = teacher_cost(logits, add, rem, correct, P)
            p_cf, P_cf = p, P
            edited = zeros_b
            if mode in ("v3_full", "v3_match"):
                p_cf, P_cf, edited = coherent_cf(p, P, Y, add, rem, generator)
                logits_cf = self.repair(d1.detach(), d2.detach(), p_cf, P_cf)
                cf_cost = teacher_cost(
                    logits_cf, add & ~edited, rem & ~edited, correct | edited, P_cf
                )
                keep_edit = wmean(
                    -F.log_softmax(logits_cf.float(), 1)[:, 0:1], edited.float()
                )
                teacher_loss = 0.5 * (teacher_real + cf_cost) + 0.5 * keep_edit
            else:  # v3_nocf: no coherent CF / keep_edit terms
                teacher_loss = teacher_real
            q = logits.detach().float().softmax(1)
            s_add, s_remove, gate_raw_add, gate_raw_remove = raw_action_gate(q, P)
            teacher_sel_add, teacher_sel_remove = verified_teacher_selection(
                add, rem, gate_raw_add, gate_raw_remove, Y
            )
            teacher_w_add, teacher_w_remove = reliability_weights(
                s_add, s_remove, teacher_sel_add, teacher_sel_remove
            )
            old_ga, old_gr = accepted_actions(q, P)
            if mode == "v3_match":
                sel_add, sel_remove, w_add, w_remove = match_weights(
                    add,
                    rem,
                    teacher_sel_add,
                    teacher_sel_remove,
                    teacher_w_add,
                    teacher_w_remove,
                    generator=match_generator,
                )
            else:
                sel_add, sel_remove = teacher_sel_add, teacher_sel_remove
                w_add, w_remove = teacher_w_add, teacher_w_remove

        terms = student_terms(margin, add, rem, sel_add, sel_remove, w_add, w_remove)
        return {
            "margin": margin,
            "p": p,
            "P": P,
            "Y": Y,
            "V": V,
            "fn": fn,
            "fp": fp,
            "add": add,
            "rem": rem,
            "correct": correct,
            "teacher_loss": teacher_loss,
            "teacher_real": teacher_real,
            "cf_cost": cf_cost,
            "keep_edit": keep_edit,
            "q": q,
            "s_add": s_add,
            "s_remove": s_remove,
            "gate_raw_add": gate_raw_add,
            "gate_raw_remove": gate_raw_remove,
            "teacher_sel_add": teacher_sel_add,
            "teacher_sel_remove": teacher_sel_remove,
            "teacher_w_add": teacher_w_add,
            "teacher_w_remove": teacher_w_remove,
            "sel_add": sel_add,
            "sel_remove": sel_remove,
            "w_add": w_add,
            "w_remove": w_remove,
            "edited": edited,
            "p_cf": p_cf,
            "P_cf": P_cf,
            "old_ga": old_ga,
            "old_gr": old_gr,
            "terms": terms,
        }

    @torch.no_grad()
    def _stats_from_state(self, state):
        V = state["V"]
        Y = state["Y"]
        P = state["P"]
        add, rem = state["add"], state["rem"]
        correct = state["correct"]
        margin = state["margin"].detach().float()
        q = state["q"]
        w_add, w_remove = state["w_add"], state["w_remove"]
        sel_add, sel_remove = state["sel_add"], state["sel_remove"]
        edited = state["edited"]

        n_add = add.sum()
        n_rem = rem.sum()
        struct_n = n_add + n_rem

        # Raw gate accepted actions on all valid pixels, before GT filtering.
        raw_acc_add = state["gate_raw_add"] & V
        raw_acc_remove = state["gate_raw_remove"] & V
        raw_acc_add_n = raw_acc_add.sum()
        raw_acc_remove_n = raw_acc_remove.sum()
        raw_acc_n = raw_acc_add_n + raw_acc_remove_n
        raw_add_correct = raw_acc_add & Y
        raw_add_damage = raw_acc_add & (~Y)
        raw_rem_correct = raw_acc_remove & (~Y)
        raw_rem_damage = raw_acc_remove & Y
        raw_acc_add_correct_n = raw_add_correct.sum()
        raw_acc_add_damage_n = raw_add_damage.sum()
        raw_acc_remove_correct_n = raw_rem_correct.sum()
        raw_acc_remove_damage_n = raw_rem_damage.sum()
        raw_fixed_n = raw_acc_add_correct_n + raw_acc_remove_correct_n
        raw_damage_n = raw_acc_add_damage_n + raw_acc_remove_damage_n

        correct_fg_n = (correct & P).sum()
        correct_bg_n = (correct & (~P)).sum()
        fg_damage_n = raw_rem_damage.sum()
        bg_damage_n = raw_add_damage.sum()

        def rate(num, den):
            return num.float() / den.float().clamp_min(1.0)

        raw_precision_add = rate(raw_acc_add_correct_n, raw_acc_add_n)
        raw_precision_remove = rate(raw_acc_remove_correct_n, raw_acc_remove_n)
        raw_precision = rate(raw_fixed_n, raw_acc_n)
        fg_damage = rate(fg_damage_n, correct_fg_n)
        bg_damage = rate(bg_damage_n, correct_bg_n)
        net_gain = (raw_fixed_n - raw_damage_n).float()

        # Effective (w>0) selected GT-verified structural candidates.
        eff_sel_add = sel_add & add & (w_add > 0)
        eff_sel_remove = sel_remove & rem & (w_remove > 0)
        sel_add_n = eff_sel_add.sum()
        sel_remove_n = eff_sel_remove.sum()
        struct_fixed_n = sel_add_n + sel_remove_n
        teacher_sel_add_n = state["teacher_sel_add"].sum()
        teacher_sel_remove_n = state["teacher_sel_remove"].sum()

        terms = state["terms"]
        w_sum_add = terms["w_sum_add"].detach().float()
        w_sum_remove = terms["w_sum_remove"].detach().float()
        denom_add = terms["denom_add"].detach().float()
        denom_remove = terms["denom_remove"].detach().float()
        present_classes = terms["present_classes"].detach().float()
        struct_n_f = struct_n.float().clamp_min(1.0)
        n_add_f = n_add.float().clamp_min(1.0)
        n_rem_f = n_rem.float().clamp_min(1.0)
        cov_effective = (w_sum_add + w_sum_remove) / struct_n_f
        cov_add = w_sum_add / n_add_f
        cov_remove = w_sum_remove / n_rem_f
        sel_cov_add = sel_add_n.float() / n_add_f
        sel_cov_remove = sel_remove_n.float() / n_rem_f
        struct_coverage = struct_fixed_n.float() / struct_n_f

        v_f = V.float()
        v_den = v_f.sum().clamp_min(1.0)
        keep_mean = (q[:, 0:1] * v_f).sum() / v_den
        add_mean = (q[:, 1:2] * v_f).sum() / v_den
        remove_mean = (q[:, 2:3] * v_f).sum() / v_den

        margin_add_pos = (margin * add.float()).sum() / n_add_f
        margin_rem_neg = (margin * rem.float()).sum() / n_rem_f

        teacher_stat = (
            p_new_zeros(state)
            if state["teacher_loss"] is None
            else state["teacher_loss"].detach().float()
        )
        cf_edit_n = edited.sum()
        cf_edit_rate = cf_edit_n.float() / struct_n_f
        old_gate_add_n = (state["old_ga"] & V).sum()
        old_gate_remove_n = (state["old_gr"] & V).sum()

        stats = {
            "e3_teacher": teacher_stat,
            "e3_cf": state["cf_cost"].detach().float(),
            "e3_keep_edit": state["keep_edit"].detach().float(),
            "e3_student": terms["student"].detach().float(),
            "e3_l_add": terms["l_add"].detach().float(),
            "e3_l_remove": terms["l_remove"].detach().float(),
            "e3_add_n": n_add,
            "e3_remove_n": n_rem,
            "e3_present_classes": present_classes,
            "e3_raw_acc_add_n": raw_acc_add_n,
            "e3_raw_acc_remove_n": raw_acc_remove_n,
            "e3_raw_acc_add_correct_n": raw_acc_add_correct_n,
            "e3_raw_acc_remove_correct_n": raw_acc_remove_correct_n,
            "e3_raw_acc_add_damage_n": raw_acc_add_damage_n,
            "e3_raw_acc_remove_damage_n": raw_acc_remove_damage_n,
            "e3_raw_acc_n": raw_acc_n,
            "e3_raw_fixed_n": raw_fixed_n,
            "e3_raw_precision_add": raw_precision_add,
            "e3_raw_precision_remove": raw_precision_remove,
            "e3_raw_precision": raw_precision,
            "e3_teacher_add_n": teacher_sel_add_n,
            "e3_teacher_remove_n": teacher_sel_remove_n,
            "e3_sel_add_n": sel_add_n,
            "e3_sel_remove_n": sel_remove_n,
            "e3_w_add_sum": w_sum_add,
            "e3_w_remove_sum": w_sum_remove,
            "e3_denom_add": denom_add,
            "e3_denom_remove": denom_remove,
            "e3_cov_effective": cov_effective,
            "e3_cov_add": cov_add,
            "e3_cov_remove": cov_remove,
            "e3_sel_cov_add": sel_cov_add,
            "e3_sel_cov_remove": sel_cov_remove,
            "e3_struct_coverage": struct_coverage,
            "e3_struct_fixed_n": struct_fixed_n,
            "e3_damage_n": raw_damage_n,
            "e3_fg_damage_n": fg_damage_n,
            "e3_bg_damage_n": bg_damage_n,
            "e3_fg_damage": fg_damage,
            "e3_bg_damage": bg_damage,
            "e3_net_gain": net_gain,
            "e3_correct_n": correct.sum(),
            "e3_correct_fg_n": correct_fg_n,
            "e3_correct_bg_n": correct_bg_n,
            "e3_keep_mean": keep_mean.detach().float(),
            "e3_add_mean": add_mean.detach().float(),
            "e3_remove_mean": remove_mean.detach().float(),
            "e3_cf_edit_n": cf_edit_n,
            "e3_cf_edit_rate": cf_edit_rate,
            "e3_old_gate_add_n": old_gate_add_n,
            "e3_old_gate_remove_n": old_gate_remove_n,
            "e3_margin_add_pos": margin_add_pos,
            "e3_margin_rem_neg": margin_rem_neg,
        }
        return stats

    def forward(self, d1, d2, main, mask, generator=None, mode=None, match_generator=None):
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v3 mode: {mode}")
        state = self._forward_impl(d1, d2, main, mask, generator, mode, match_generator)
        stats = self._stats_from_state(state)
        return state["terms"]["student"], state["teacher_loss"], stats

    def diagnose_batch(
        self, d1, d2, main, mask, generator=None, mode=None, match_generator=None
    ):
        """Return ``{"scalars": {...floats...}, "series": {...1D float32 CPU...}}``.

        Runs under ``torch.no_grad()`` with no parameter/buffer/training-mode
        change and restores the global torch RNG state if random generators are
        omitted.  Series are flattened over valid pixels (``V``); see module
        docstring for every key.
        """
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v3 mode: {mode}")
        rng_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            with torch.no_grad():
                state = self._forward_impl(
                    d1, d2, main, mask, generator, mode, match_generator
                )
                stats = self._stats_from_state(state)
                V = state["V"]
                valid = V[:, 0]
                batch, _, height, width = V.shape
                n_valid = int(valid.sum().item())
                B = batch
                H = height
                W = width
                N = n_valid

                def flat(x):
                    if x.dim() == 4 and x.shape[1] == 1:
                        x = x[:, 0]
                    return x[valid].detach().float().cpu().reshape(-1)

                q = state["q"]
                q_valid = torch.stack(
                    [q[:, c][valid] for c in range(3)], dim=1
                ).detach().float().cpu().reshape(-1)
                flat_index = (
                    torch.arange(B * H * W, device=V.device)
                    .view(B, H, W)[valid]
                    .detach()
                    .float()
                    .cpu()
                    .reshape(-1)
                )
                image_index = (
                    torch.arange(B, device=V.device)
                    .view(B, 1, 1)
                    .expand(B, H, W)[valid]
                    .detach()
                    .float()
                    .cpu()
                    .reshape(-1)
                )
                gate_add = state["gate_raw_add"]
                gate_remove = state["gate_raw_remove"]
                raw_acc_add = gate_add & V
                raw_acc_remove = gate_remove & V
                series = {
                    "p": flat(state["p"]),
                    "margin": flat(state["margin"]),
                    "P": flat(state["P"]),
                    "Y": flat(state["Y"]),
                    "V": flat(V),
                    "fn": flat(state["fn"]),
                    "fp": flat(state["fp"]),
                    "add": flat(state["add"]),
                    "rem": flat(state["rem"]),
                    "correct": flat(state["correct"]),
                    "q_keep": flat(q[:, 0:1]),
                    "q_add": flat(q[:, 1:2]),
                    "q_rem": flat(q[:, 2:3]),
                    "s_add": flat(state["s_add"]),
                    "s_remove": flat(state["s_remove"]),
                    "w_add": flat(state["w_add"]),
                    "w_remove": flat(state["w_remove"]),
                    "teacher_w_add": flat(state["teacher_w_add"]),
                    "teacher_w_remove": flat(state["teacher_w_remove"]),
                    "gate_raw_add": flat(gate_add),
                    "gate_raw_remove": flat(gate_remove),
                    "teacher_sel_add": flat(state["teacher_sel_add"]),
                    "teacher_sel_remove": flat(state["teacher_sel_remove"]),
                    "sel_add": flat(state["sel_add"]),
                    "sel_remove": flat(state["sel_remove"]),
                    "cf_edited": flat(state["edited"]),
                    "p_cf": flat(state["p_cf"]),
                    "P_cf": flat(state["P_cf"]),
                    "raw_acc_add": flat(raw_acc_add),
                    "raw_acc_remove": flat(raw_acc_remove),
                    "raw_acc_add_correct": flat(raw_acc_add & state["Y"]),
                    "raw_acc_add_damage": flat(raw_acc_add & (~state["Y"])),
                    "raw_acc_remove_correct": flat(raw_acc_remove & (~state["Y"])),
                    "raw_acc_remove_damage": flat(raw_acc_remove & state["Y"]),
                    "legacy_gate_add": flat(state["old_ga"]),
                    "legacy_gate_remove": flat(state["old_gr"]),
                    "valid_flat_index": flat_index,
                    "image_index": image_index,
                    "logits_softmax": q_valid,
                }
                scalars = {
                    key: float(value.detach().float().item())
                    for key, value in stats.items()
                }
                scalars.update(
                    {
                        "e3_valid_n": float(N),
                        "e3_batch_size": float(B),
                        "e3_height": float(H),
                        "e3_width": float(W),
                        "e3_series_len": float(N),
                    }
                )
        finally:
            torch.random.set_rng_state(rng_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
        return {"scalars": scalars, "series": series}


def p_new_zeros(state):
    """Helper returning a float scalar zero on the state device/dtype."""
    return state["margin"].new_zeros(())
