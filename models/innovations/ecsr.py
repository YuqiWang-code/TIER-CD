"""ECSR: real-error-driven counterfactual structural repair (training-only).

Structural errors are read off the main head's own detached prediction: missed
small/thin objects and holes/gaps (FN), boundary spill and small islands (FP).
A small repair teacher maps ``d1``/``d2`` plus the detached prediction fields to
three actions (0 Keep / 1 Add / 2 Remove), a partially oracle-repaired
prediction is pushed through the *same* teacher parameters, and only reliable
teacher repairs are distilled into the live main logits.  ``model.py`` builds
ECSR only for training arms that enable it and ``deploy_state_dict`` drops the
``ecsr.`` prefix, so the deployment graph stays exactly C1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import wmean


def dilate(x, r):
    """Binary dilation with ``max_pool2d``; outside the image counts as background."""
    return F.max_pool2d(F.pad(x.float(), (r, r, r, r), value=0.0), 2 * r + 1, 1) > 0.5


def erode(x, r):
    """Binary erosion; a foreground pixel whose window leaves the image is removed."""
    inside = (
        F.avg_pool2d(
            F.pad(torch.ones_like(x, dtype=torch.float32), (r, r, r, r), value=0.0), 2 * r + 1, 1
        )
        >= 1 - 1e-6
    )
    return ~dilate(~x, r) & inside


def opening(x, r):
    """Morphological opening: remove foreground thinner/smaller than ``r``."""
    return dilate(erode(x, r), r)


def closing(x, r):
    """Morphological closing: fill gaps/holes thinner/smaller than ``r``."""
    return erode(dilate(x, r), r)


@torch.no_grad()
def real_structure(p, mask):
    """Extract structural errors of the real prediction.

    ``p`` is the class-1 probability (B, 1, H, W), ``mask`` the GT (B, H, W) with
    {0, 1, 255}.  Returns ``(P, Y, V, fn, fp, add, rem, correct)`` as bool maps.
    ``add``/``rem`` are strict, mutually exclusive subsets of the raw ``fn``/``fp``
    that carry local structural evidence and are at least 8 px away from any
    ignore pixel (``safe``); all other errors stay with the main loss.
    """
    if p.dim() == 3:
        p = p.unsqueeze(1)
    if mask.dim() == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    P = p > 0.5
    Y = (mask == 1).unsqueeze(1)
    V = (mask != 255).unsqueeze(1)
    # Do not select structural errors close to unknown labels; dependency radius <= 8.
    safe = V & ~dilate(~V, 8)
    fn = (~P) & Y & V
    fp = P & (~Y) & V
    add = fn & safe & (dilate(P, 4) | (closing(P, 4) & ~P) | (Y & ~opening(Y, 2)))
    rem = fp & safe & (dilate(Y, 4) | (P & ~opening(P, 2)))
    correct = (P == Y) & V
    return P, Y, V, fn, fp, add, rem, correct


@torch.no_grad()
def action_targets(add, rem, correct):
    """Teacher action labels: 0 Keep, 1 Add, 2 Remove, 255 ignore (Remove wins ties)."""
    target = torch.full_like(add[:, 0], 255, dtype=torch.long)
    target[correct[:, 0]] = 0
    target[add[:, 0]] = 1
    target[rem[:, 0]] = 2
    return target


def balanced_action(logits, targets):
    """Class-balanced CE over Keep/Add/Remove, averaged over present classes only.

    The per-class means stop the huge Keep background from swamping Add/Remove;
    a missing class contributes 0 and stays connected to the graph, so a batch
    without labels still propagates a (zero) gradient to the teacher.
    """
    logp = F.log_softmax(logits.float(), 1)
    losses, present = [], []
    for c in range(3):
        w = (targets == c).float()
        losses.append(wmean(-logp[:, c], w))
        present.append((w.sum() > 0).float())
    return torch.stack(losses).sum() / torch.stack(present).sum().clamp_min(1)


def soft_repair(q, P):
    """Repaired foreground probability: Add only fills background, Remove only clears FG."""
    return (~P).float() * q[:, 1:2] + P.float() * (1 - q[:, 2:3])


def balanced_error_bce(margin, target, add, rem):
    """Balanced BCE on Add (target -> 1) and Remove (target -> 0); 0 with no pixels."""
    x = F.binary_cross_entropy_with_logits(margin.float(), target.float(), reduction="none")
    a, b = add.float(), rem.float()
    count = (a.sum() > 0).float() + (b.sum() > 0).float()
    return (wmean(x, a) + wmean(x, b)) / count.clamp_min(1)


def cf_edit(P, Y, add, rem, generator=None, block=16):
    """Partially oracle-repair the real S at 16x16 block granularity.

    A Bernoulli(0.5) draw per block keeps or repairs the structural errors inside
    it; repaired pixels take the GT value (``add`` turns foreground, ``rem``
    background).  Returns ``(P_cf, edited)`` with ``edited`` a strict subset of
    ``add | rem``; everything else is left bit-identical to ``P``.
    """
    h, w = P.shape[-2:]
    gh, gw = (h + block - 1) // block, (w + block - 1) // block
    draw = torch.rand(P.shape[0], 1, gh, gw, device=P.device, generator=generator) < 0.5
    draw = draw.repeat_interleave(block, 2).repeat_interleave(block, 3)[:, :, :h, :w]
    edited = draw & (add | rem)
    return torch.where(edited, Y, P), edited


class ECSR(nn.Module):
    """Repair teacher plus counterfactual and reliable-distillation losses."""

    def __init__(self):
        super().__init__()
        self.low = nn.Conv2d(96, 24, 1)
        self.teacher = nn.Sequential(
            nn.Conv2d(90, 32, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 3, 1),
        )

    def repair(self, d1, d2, p, P):
        """Action logits (B, 3, H, W) for the prediction fields ``p`` / ``P``.

        The teacher only sees ``d1``/``d2`` (live, gradients flow) and the
        detached probability map: never GT, FN/FP or the structural selector.
        """
        dtype = self.low.weight.dtype
        d1 = d1.to(dtype)
        d2 = d2.to(dtype)
        h = d1.shape[-2:]
        low = F.interpolate(self.low(d2), size=h, mode="bilinear", align_corners=False).to(dtype)
        pp = F.adaptive_avg_pool2d(p.detach().float(), h).to(dtype)
        pm = F.adaptive_avg_pool2d(P.detach().float(), h).to(dtype)
        x = torch.cat([d1, low, pp, pm], dim=1)
        logits = self.teacher(x)
        return F.interpolate(logits, size=P.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, d1, d2, main, mask, generator=None, mode="full"):
        """Return ``(loss, stats)``; ``mode='no_cf'`` drops the counterfactual branch."""
        if mode not in ("full", "no_cf"):
            raise ValueError(f"unknown ECSR mode: {mode}")
        margin = main[:, 1:2].float() - main[:, 0:1].float()
        p = margin.detach().sigmoid()
        P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
        target = action_targets(add, rem, correct)
        logits = self.repair(d1, d2, p, P)
        q = logits.float().softmax(1)
        sr = soft_repair(q, P)
        action = balanced_action(logits, target)
        cf = action.new_zeros(())
        if mode == "full":
            P_cf, edited = cf_edit(P, Y, add, rem, generator)
            # Repaired pixels become Keep territory; the remaining S keeps its action.
            target_cf = action_targets(add & ~edited, rem & ~edited, correct | edited)
            logits_cf = self.repair(d1, d2, p, P_cf)
            sr_cf = soft_repair(logits_cf.float().softmax(1), P_cf)
            action = 0.5 * (action + balanced_action(logits_cf, target_cf))
            cf = wmean((sr_cf - sr.detach()).abs(), (add | rem | correct).float())
        reliable_add = add & (sr.detach() >= 0.7)
        reliable_rem = rem & (sr.detach() <= 0.3)
        kd = balanced_error_bce(margin, sr.detach(), reliable_add, reliable_rem)
        total = 0.5 * action + 0.2 * cf + 1.0 * kd
        # Counts, not per-batch ratios: the engine sums them over the epoch/ranks.
        with torch.no_grad():
            op = q.argmax(1, keepdim=True)
            hard = (P & ~(op == 2)) | ((~P) & (op == 1))
            fixed = ((hard == Y) & (add | rem)).sum()
            damaged = ((hard != Y) & correct).sum()
            add_n, rem_n, correct_n = add.sum(), rem.sum(), correct.sum()
            stats = {
                "ecsr_action": action.detach().float(),
                "ecsr_cf": cf.detach().float(),
                "ecsr_kd": kd.detach().float(),
                "ecsr_fixed_rate": fixed.float() / (add_n + rem_n).clamp_min(1).float(),
                "ecsr_damage_rate": damaged.float() / correct_n.clamp_min(1).float(),
                "ecsr_fn_n": fn.sum(),
                "ecsr_fp_n": fp.sum(),
                "ecsr_add_n": add_n,
                "ecsr_remove_n": rem_n,
                "ecsr_reliable_add_n": reliable_add.sum(),
                "ecsr_reliable_remove_n": reliable_rem.sum(),
                "ecsr_correct_n": correct_n,
                "ecsr_fixed_n": fixed,
                "ecsr_damaged_n": damaged,
            }
        return total, stats


def error_weight_control(main, mask):
    """``E_weight`` arm: balanced BCE on the same structural set, no teacher/CF."""
    margin = main[:, 1:2].float() - main[:, 0:1].float()
    _, Y, _, _, _, add, rem, _ = real_structure(margin.detach().sigmoid(), mask)
    return balanced_error_bce(margin, Y, add, rem)
