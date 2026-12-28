"""Run9 ECSR point supervision beyond the original replay windows."""

import torch
from torch.nn import functional as F

from .ecsr import dilate
from .ecsr_v5 import _grid_to_pixels, _groups_grid_to_pixels, _margin, _window_sum
from .ecsr_v6 import PROTECT_WEIGHT
from .ecsr_v8 import (
    DIRECTIONS, E8_FIELDS, E8_MODULE_FIELDS, MIX, ECSRV8, _interior_targets, _repair_fractions,
)

MODES = ("v9_full",)
TRANSFER_CAP = 0.25
E9_MODULE_FIELDS = tuple(k.replace("e8_", "e9_") for k in E8_MODULE_FIELDS) + tuple(
    f"e9_{g}_{key}" for g in DIRECTIONS for key in (
        "candidate_n", "eligible_n", "added_n", "donor_n", "transferred_images_n",
        "transfer_sum", "donor_grad_sum", "receiver_grad_sum", "point_grad_sum",
        "transfer_fraction", "added_outside_n", "added_owned_overlap_n",
    )
) + (
    "e9_fn_unrestricted_transfer_sum", "e9_fn_unrestricted_added_n",
    "e9_fn_excluded_n", "e9_fn_excluded_images_n", "e9_fn_reserved_errors_n",
    "e9_fp_1px_added_n", "e9_fp_2_4px_added_n", "e9_fp_weak_tp_neighbours_n",
)
E9_FIELDS = E9_MODULE_FIELDS + tuple(
    k.replace("e8_", "e9_") for k in E8_FIELDS if k not in E8_MODULE_FIELDS
)


def summarize_e9_stats(stats):
    return _repair_fractions(stats.as_dict(), "e9")


@torch.no_grad()
def _references(m, state):
    """Share a single propagation between the original repair and new receivers."""
    y, pred = state["y"], state["pred"]
    target, mix, _, _ = _interior_targets(m, y, pred, state["groups"][:, 0])
    selected_mix = mix * state["selected"][:, 0]
    local = (selected_mix == MIX).sum()
    outer = ((selected_mix > 0) & (selected_mix < MIX)).sum()
    interior = target * (mix / MIX)

    tp = y & pred
    strength = m.clamp(0, 1)
    p, weak = tp * strength, tp * (1 - strength)
    h0 = torch.maximum(F.max_pool2d(p, 3, 1, 1), 0.5 * F.max_pool2d(p, 9, 1, 4))
    boundary = h0 * (1 - F.max_pool2d(weak, 3, 1, 1))
    return (target, selected_mix, local, outer), torch.stack((interior, boundary), 1)


def _receivers(state, candidate, reference, normalizer, slope):
    gh, gw = state["gh"], state["gw"]
    # _window_sum drops the direction axis for the FN-only comparison.
    n = _window_sum(candidate.float(), gh, gw).view(*candidate.shape[:2], gh, gw)
    scale = _groups_grid_to_pixels(n.clamp_min(1).rsqrt(), candidate.shape[-2:])
    coeff = (candidate * reference * scale) / normalizer
    capacity = (coeff * slope).sum((2, 3), keepdim=True)
    return coeff, capacity


@torch.no_grad()
def _transfer(m, state, reference, fix_coef, fix_mass, reward, i_owned, stats, details):
    # Only FN interiors and near FP can donate or receive point gradients.
    selected = state["selected"][:, (0, 2)]
    reserved = _grid_to_pixels(state["reserved"], m.shape[-2:])
    eligible = selected & (reward == 0)
    eligible[:, 0] &= (reference[:, 0] > 0) & ~reserved
    eligible[:, 1] &= m >= 1
    free = state["groups"][:, (0, 2)] & ~selected & (reference > 0) & (m.abs() < 2)[:, None]
    candidate = free if i_owned is None else free & ~i_owned

    # On errors, |m| is exactly the signed argument of the original softplus.
    slope = m.abs().sigmoid()[:, None]
    normalizer = 2 * fix_mass.clamp_min(1)[None, :, None, None]
    give = eligible * fix_coef[:, None]
    budget = (give * slope).sum((2, 3), keepdim=True)
    take, capacity = _receivers(state, candidate, reference, normalizer, slope)
    q = torch.minimum(TRANSFER_CAP * budget, capacity)
    diff = take * (q / capacity.clamp_min(1e-30)) - give * (q / budget.clamp_min(1e-30))
    added = candidate & (q > 0)
    donor = eligible & (q > 0)

    # Compare allocations with and without I ownership on these very same windows.
    if i_owned is None:
        unrestricted = q[:, :1]
    else:
        _, free_capacity = _receivers(state, free[:, :1], reference[:, :1], normalizer[:, :1], slope)
        unrestricted = torch.minimum(TRANSFER_CAP * budget[:, :1], free_capacity)
    original = free[:, 0] & (unrestricted[:, 0] > 0)
    excluded = original & ~added[:, 0]
    stats["e9_fn_unrestricted_transfer_sum"] = unrestricted.sum()
    stats["e9_fn_unrestricted_added_n"] = original.sum()
    stats["e9_fn_excluded_n"] = excluded.sum()
    stats["e9_fn_excluded_images_n"] = excluded.flatten(1).any(1).sum()
    stats["e9_fn_reserved_errors_n"] = (state["selected"][:, :2].any(1) & reserved).sum()
    edge = dilate(state["y"][:, None], 1)[:, 0]
    stats["e9_fp_1px_added_n"] = (added[:, 1] & edge).sum()
    stats["e9_fp_2_4px_added_n"] = (added[:, 1] & ~edge).sum()
    weak_tp = state["y"] & state["pred"] & (m < 1)
    stats["e9_fp_weak_tp_neighbours_n"] = (dilate(added[:, 1:2], 1)[:, 0] & weak_tp).sum()

    point_grad = fix_coef * slope[:, 0]
    for i, g in enumerate(DIRECTIONS):
        p = f"e9_{g}_"
        total = (point_grad * state["selected"][:, 2 * i:2 * i + 2].any(1)).sum()
        amount = q[:, i].sum()
        stats.update({
            p + "candidate_n": candidate[:, i].sum(),
            p + "eligible_n": eligible[:, i].sum(),
            p + "added_n": added[:, i].sum(),
            p + "donor_n": donor[:, i].sum(),
            p + "transferred_images_n": (q[:, i] > 0).sum(),
            p + "transfer_sum": amount,
            p + "donor_grad_sum": budget[:, i].sum(),
            p + "receiver_grad_sum": capacity[:, i].sum(),
            p + "point_grad_sum": total,
            p + "transfer_fraction": amount / total.clamp_min(1e-30),
            p + "added_outside_n": (added[:, i] & ~state["intervention_region"]).sum(),
            p + "added_owned_overlap_n": 0 if i_owned is None else (added[:, i] & i_owned[:, i]).sum(),
        })
    if details is not None:
        details.update(added=added, donor=donor, candidate=candidate, eligible=eligible,
                       q=q[:, :, 0, 0], excluded=excluded)
    return diff.sum(1)


class ECSRV9(ECSRV8):
    """Keep replay and structural losses fixed while reallocating point supervision."""

    def __init__(self, mode="v9_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v9 mode: {mode}")
        super().__init__()
        self.mode = mode

    @staticmethod
    def select_stats(state):
        return {k.replace("e8_", "e9_"): v for k, v in ECSRV8.select_stats(state).items()}

    def region_loss(self, views, mask, state, mode=None, *, i_owned=None, details=None):
        """Return loss, scalar diagnostics and the unweighted loss change from E8."""
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ECSR v9 mode: {mode}")
        m = _margin(views[0].detach())[:, 0]
        interior, reference = _references(m, state)
        original, stats, base, fix_coef, fix_mass, reward = self._region_terms(views, state, interior)
        stats = {k.replace("e8_", "e9_"): v for k, v in stats.items()}
        diff = _transfer(m, state, reference, fix_coef, fix_mass, reward, i_owned, stats, details)
        delta = (base * diff).sum()
        loss = original + delta
        stats["e9_fix"] = stats["e9_fix"] + delta.detach()
        stats["e9_loss"] = loss.detach()
        stats["e9_protect_share"] = (PROTECT_WEIGHT * stats["e9_keep"]) / loss.detach().clamp_min(1e-12)
        return loss, stats, delta

    def summary(self):
        return dict(super().summary(), module="ECSRV9", transfer_scope="image_direction",
                    transfer_cap=TRANSFER_CAP, receiver_margin_max=2., fp_donor_margin_min=1.,
                    weak_tp_radius=1)
