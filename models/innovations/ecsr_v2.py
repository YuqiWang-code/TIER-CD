"""ECSR v2 (Run2): cost-sensitive, refusable, counterfactually-consistent error selector.

Training-only, same parameter names as :class:`~models.innovations.ecsr.ECSR` so the
Run1 checkpoints stay loadable and deployment stays exactly C1 (``ecsr.`` stripped).

Modes (all deployment graphs identical, teacher is never run at inference):
    v2_full     cost-sensitive teacher + coherent counterfactual branch + accepted-gate
                sparse student loss
    v2_no_cf    same teacher/gate/student without the counterfactual branch
    v2_weight   no teacher: all structural candidates supervised with full weight
                (pure error-weighting upper-bound control)
    v2_match    same teacher (incl. CF) as full, but the student keeps a matched number
                of per-image/per-class GT-verified accepted pixels sampled uniformly
                from all structural errors of that class (independent generator);
                isolates the *selection* effect from the teacher-training cost.
"""

import torch
import torch.nn.functional as F

from .common import wmean
from .ecsr import ECSR, cf_edit, real_structure

ECSR_V2_MODES = ("v2_full", "v2_no_cf", "v2_weight", "v2_match")


def group_mean(x, masks):
    total = x.sum() * 0.0
    n = 0
    for m in masks:
        if m.any():
            total = total + wmean(x, m.float())
            n += 1
    return total / max(n, 1)


def hard_keep(x, masks):
    total = x.sum() * 0.0
    n = 0
    for i in range(x.shape[0]):
        for m in masks:
            vals = x[i][m[i]]
            if vals.numel():
                k = max(1, int(0.2 * vals.numel()))
                total = total + vals.topk(k).values.mean()
                n += 1
    return total / max(n, 1)


def teacher_cost(logits, add, rem, correct, P):
    """Cost-sensitive teacher objective: 2*keep_mean + keep_hard + .5*(add+rem).

    Keep mean is computed separately for correct-FG and correct-BG; hard keep takes
    the top-20% loss keep pixels per image and per true-correct class.
    """
    lp = -F.log_softmax(logits.float(), 1)
    keep = [correct & P, correct & ~P]
    k = group_mean(lp[:, 0:1], keep)
    h = hard_keep(lp[:, 0:1], keep)
    a = wmean(lp[:, 1:2], add.float())
    r = wmean(lp[:, 2:3], rem.float())
    return 2 * k + h + 0.5 * (a + r)


def coherent_cf(p, P, Y, add, rem, generator):
    """Partially oracle-repaired prediction with physically consistent p_cf/P_cf."""
    p_cf_hard, edited = cf_edit(P, Y, add, rem, generator)
    p_cf = torch.where(edited, 1 - p, p)
    p_cf = torch.where(edited & Y, p_cf.clamp_min(0.5001), p_cf)
    p_cf = torch.where(edited & ~Y, p_cf.clamp_max(0.5), p_cf)
    assert torch.equal(p_cf > 0.5, p_cf_hard)
    return p_cf, p_cf_hard, edited


def accepted_actions(q, P):
    """Acceptance gate reading no labels: P=0 can only Add, P=1 can only Remove."""
    keep, add, rem = q.split(1, dim=1)
    ga = (~P) & (add >= 0.90) & (add - keep >= 0.30) & (add > rem)
    gr = P & (rem >= 0.90) & (rem - keep >= 0.30) & (rem > add)
    return ga, gr


def sparse_student_loss(margin, add, rem, ga, gr, q_add, q_rem):
    """Sparse accepted-gate BCE; denominators are all structural candidates."""
    pa = ga & add
    pr = gr & rem
    a = (F.softplus(-margin) * pa.float() * q_add).sum() / add.sum().clamp_min(1)
    r = (F.softplus(margin) * pr.float() * q_rem).sum() / rem.sum().clamp_min(1)
    present = (add.any().float() + rem.any().float()).clamp_min(1)
    return (a + r) / present


def match_gates(add, rem, ga, gr, q, generator=None):
    """Matched-control gate: per image & class sample k accepted-count pixels uniformly.

    ``k`` is the number of GT-verified accepted operations of that image/class under the
    full gate. Selected pixels get a random permutation of the accepted q-weights so
    the confidence weight distribution is preserved while the locations are random.
    """
    b = add.shape[0]
    add2, rem2 = add[:, 0], rem[:, 0]
    ga2, gr2 = ga[:, 0], gr[:, 0]
    qa, qr = q[:, 1], q[:, 2]
    score_a = torch.rand(add2.shape, device=add.device, generator=generator)
    score_r = torch.rand(rem2.shape, device=rem.device, generator=generator)
    ga_m = torch.zeros_like(add2)
    gr_m = torch.zeros_like(rem2)
    qa_m = torch.zeros_like(qa)
    qr_m = torch.zeros_like(qr)
    for i in range(b):
        ma = add2[i]
        if ma.any():
            acc = ga2[i] & ma
            ka = int(acc.sum())
            if ka > 0:
                flat = score_a[i].masked_fill(~ma, -1.0).flatten()
                sel = torch.topk(flat, ka).indices
                ga_m[i].view(-1)[sel] = True
                vals = qa[i][acc]
                perm = torch.randperm(vals.numel(), device=qa.device, generator=generator)
                qa_m[i].view(-1)[sel] = vals[perm]
        mr = rem2[i]
        if mr.any():
            acc = gr2[i] & mr
            kr = int(acc.sum())
            if kr > 0:
                flat = score_r[i].masked_fill(~mr, -1.0).flatten()
                sel = torch.topk(flat, kr).indices
                gr_m[i].view(-1)[sel] = True
                vals = qr[i][acc]
                perm = torch.randperm(vals.numel(), device=qr.device, generator=generator)
                qr_m[i].view(-1)[sel] = vals[perm]
    return ga_m[:, None], gr_m[:, None], qa_m[:, None], qr_m[:, None]


class ECSRV2(ECSR):
    """Run2 repair teacher with separated gradients and selective error supervision."""

    def __init__(self, mode="v2_full"):
        super().__init__()
        if mode not in ECSR_V2_MODES:
            raise ValueError(f"unknown ECSR v2 mode: {mode}")
        self.mode = mode

    def forward(self, d1, d2, main, mask, generator=None, mode=None, match_generator=None):
        mode = self.mode if mode is None else mode
        if mode not in ECSR_V2_MODES:
            raise ValueError(f"unknown ECSR v2 mode: {mode}")
        margin = main[:, 1:2].float() - main[:, 0:1].float()
        p = margin.detach().sigmoid()
        P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)

        if mode == "v2_weight":
            # Full-candidate gate: every structural candidate is accepted.
            ga, gr = add, rem
            ones = torch.ones_like(margin)
            student = sparse_student_loss(margin, add, rem, ga, gr, ones, ones)
            teacher = margin.new_zeros(()).detach()
            cf = teacher
            q = torch.ones(add.shape[0], 3, *add.shape[-2:], device=add.device, dtype=margin.dtype)
        else:
            # Teacher gradient separation: repair() sees only detached inputs/prediction.
            logits = self.repair(d1.detach(), d2.detach(), p, P)
            teacher = teacher_cost(logits, add, rem, correct, P)
            cf = teacher.new_zeros(())
            if mode in ("v2_full", "v2_match"):
                p_cf, P_cf, edited = coherent_cf(p, P, Y, add, rem, generator)
                logits_cf = self.repair(d1.detach(), d2.detach(), p_cf, P_cf)
                cf = teacher_cost(logits_cf, add & ~edited, rem & ~edited, correct | edited, P_cf)
                keep_edit = wmean(
                    -F.log_softmax(logits_cf.float(), 1)[:, 0:1], edited.float()
                )
                teacher = 0.5 * (teacher + cf) + 0.5 * keep_edit
            q = logits.detach().float().softmax(1)
            ga, gr = accepted_actions(q, P)
            if mode == "v2_match":
                ga, gr, qa_m, qr_m = match_gates(
                    add, rem, ga, gr, q, generator=match_generator
                )
                student = sparse_student_loss(margin, add, rem, ga, gr, qa_m, qr_m)
            else:
                student = sparse_student_loss(margin, add, rem, ga, gr, q[:, 1:2], q[:, 2:3])

        with torch.no_grad():
            accepted = (ga | gr) & V
            fixed = accepted & ((ga & Y) | (gr & ~Y))
            damaged = accepted & correct
            struct_fixed = (ga & add) | (gr & rem)
            stats = {
                "e2_teacher": teacher.detach().float(),
                "e2_cf": cf.detach().float(),
                "e2_student": student.detach().float(),
                "e2_add_n": add.sum(),
                "e2_remove_n": rem.sum(),
                "e2_acc_add_n": (ga & V).sum(),
                "e2_acc_remove_n": (gr & V).sum(),
                "e2_struct_fixed_n": struct_fixed.sum(),
                "e2_fixed_n": fixed.sum(),
                "e2_damage_n": damaged.sum(),
                "e2_correct_n": correct.sum(),
                "e2_correct_fg_n": (correct & P).sum(),
                "e2_correct_bg_n": (correct & ~P).sum(),
                "e2_damage_fg_n": (damaged & P).sum(),
                "e2_damage_bg_n": (damaged & ~P).sum(),
            }
        return student, teacher, stats
