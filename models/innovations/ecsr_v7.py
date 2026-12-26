"""Run7 local repair with adaptive sampling and detached counterfactual views."""

import torch
from torch import nn
from torch.nn import functional as F

from .ecsr import dilate
from .ecsr_v5 import (
    WINDOW_SIZE, _as_mask, _grid_to_pixels, _groups_grid_to_pixels, _margin,
    _rand, _window_sum,
)
from .ecsr_v6 import INTERVENTION_STRENGTH, PROTECT_RADIUS, PROTECT_WEIGHT

MODES = ("v7_full",)
GROUP_NAMES = ("fn_interior", "fn_edge", "fp_near", "fp_far")
SLOTS = 8
REPAIR_GAIN = 0.5
E7_FIELDS = (
    "e7_fix", "e7_keep", "e7_loss", "e7_protect_share",
    "e7_interv_win_n", "e7_reserved_n", "e7_images_n",
    "e7_fn_win_n", "e7_fp_win_n", "e7_fn_empty", "e7_fp_empty",
    "joint_fn_n", "joint_fp_n", "joint_fn_boost_n", "joint_fp_boost_n",
) + tuple(
    f"e7_{name}_{key}" for name in GROUP_NAMES for key in ("px_n", "sel_n")
) + tuple(
    f"e7_{name}_{key}" for name in ("fn", "fp", "tp", "tn")
    for key in ("mass", "n", "flip_plus_n", "flip_minus_n", "flip_any_n")
)


def interior_mask(y):
    """3×3 GT erosion, with the exterior of the image treated as background."""
    bg = F.pad((~y).float().unsqueeze(1), (1, 1, 1, 1), value=1)
    return F.max_pool2d(bg, 3, stride=1)[:, 0] == 0


@torch.no_grad()
def error_groups(main, mask):
    mask = _as_mask(mask)
    y = mask == 1
    pred = _margin(main)[:, 0] > 0
    fn, fp = y & ~pred, (mask == 0) & pred
    interior = interior_mask(y)
    near = dilate(y.unsqueeze(1), PROTECT_RADIUS)[:, 0]
    return torch.stack((fn & interior, fn & ~interior, fp & near, fp & ~near), 1)


def _top_positive(scores, k, tie):
    """Randomize only exact ties, including the nonintegral isolated-FN score."""
    order = tie.argsort(dim=-1)
    ranked = scores.gather(-1, order).argsort(dim=-1, descending=True, stable=True)
    ranks = order.gather(-1, ranked).argsort(dim=-1)
    return (scores > 0) & (ranks < k)


def _direction_windows(counts, reserved, generator):
    """Allocate the remaining slots between two subgroups, merge and refill."""
    counts = counts.masked_fill(reserved[:, None], 0)
    k = SLOTS - reserved.sum(1)
    n1, n2 = counts.sum(-1).unbind(1)
    both = ((n1 > 0) & (n2 > 0) & (k >= 2)).long()
    k1 = torch.floor(k * n1 / (n1 + n2).clamp_min(1) + 0.5).long()
    k1 = k1.clamp(min=both, max=k - both)
    quota = torch.stack((k1, k - k1), 1)
    quota = quota.masked_fill((n1 + n2)[:, None] == 0, 0)
    tie = _rand(counts.shape, generator, counts.device)
    picked = _top_positive(counts, quota.unsqueeze(2), tie).any(1)
    missing = (k - picked.sum(1))[:, None]
    refill = counts.sum(1).masked_fill(picked, 0)
    extra = _top_positive(refill, missing, _rand(refill.shape, generator, counts.device))
    return reserved | picked | extra, quota


class ECSRV7(nn.Module):
    """Eight FN and eight FP windows per image. Only normal logits get gradients."""

    def __init__(self, mode="v7_full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v7 mode: {mode}")
        self.mode = mode

    @torch.no_grad()
    def select(self, main, mask, mode=None, generator=None):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ECSR v7 mode: {mode}")
        mask = _as_mask(mask)
        y, valid = mask == 1, mask != 255
        pred = _margin(main)[:, 0] > 0
        groups = error_groups(main, mask)
        b, h, w = y.shape
        gh, gw = ((n + WINDOW_SIZE - 1) // WINDOW_SIZE for n in (h, w))
        counts = _window_sum(groups.float(), gh, gw)
        gt_windows = _window_sum(y[:, None].float(), gh, gw)
        gt_nine = F.avg_pool2d(gt_windows[:, None], 3, 1, 1, divisor_override=1)[:, 0]
        near_tp = dilate((pred & y)[:, None], PROTECT_RADIUS)
        has_tp = _window_sum(near_tp.float(), gh, gw) > 0
        scores = (counts[:, :2].sum(1) / (1 + gt_nine)).masked_fill(has_tp, 0).flatten(1)
        reserve = _top_positive(scores, 1, _rand(scores.shape, generator, main.device))
        fn_win, q_fn = _direction_windows(counts[:, :2].flatten(2), reserve, generator)
        fp_win, q_fp = _direction_windows(counts[:, 2:].flatten(2), torch.zeros_like(reserve), generator)
        windows = torch.stack((fn_win, fp_win), 1).view(b, 2, gh, gw)
        # An FN window includes all its FN, irrespective of which subgroup won it.
        win_sel = windows.repeat_interleave(2, 1)
        selected = groups & _groups_grid_to_pixels(win_sel, (h, w))
        intervention_win = windows.any(1)
        pixels = _grid_to_pixels(intervention_win, (h, w))
        region = dilate(pixels[:, None], PROTECT_RADIUS)[:, 0] & valid
        return {
            "pred": pred, "y": y, "valid": valid, "correct": (pred == y) & valid,
            "groups": groups, "counts": counts, "quota": torch.cat((q_fn, q_fp), 1),
            "reserved": reserve.view(b, gh, gw), "win_sel": win_sel,
            "selected": selected, "intervention_win": intervention_win,
            "intervention_region": region, "gh": gh, "gw": gw,
        }

    @staticmethod
    @torch.no_grad()
    def select_stats(state):
        out = {
            "e7_interv_win_n": state["intervention_win"].sum(),
            "e7_reserved_n": state["reserved"].sum(),
            "e7_images_n": state["y"].new_tensor(len(state["y"]), dtype=torch.long),
            "e7_fn_win_n": state["win_sel"][:, 0].sum(),
            "e7_fp_win_n": state["win_sel"][:, 2].sum(),
        }
        for i, name in enumerate(GROUP_NAMES):
            out[f"e7_{name}_px_n"] = state["groups"][:, i].sum()
            out[f"e7_{name}_sel_n"] = state["selected"][:, i].sum()
        return out

    def region_loss(self, views, mask, state, mode=None):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ECSR v7 mode: {mode}")
        normal, plus, minus = views
        m = _margin(normal)[:, 0]
        y = state["y"]
        with torch.no_grad():
            # On shared diagnostic windows, correctness belongs to the candidate.
            pred = m > 0
            wrong = (pred != y) & state["valid"]
            selected = state["selected"].any(1)
            correct = ~wrong & state["intervention_region"]
            regions = torch.stack((
                selected & wrong & y, selected & wrong & ~y, correct & y, correct & ~y,
            ), 1)
            flip_plus = regions & ((_margin(plus)[:, 0] > 0) != pred)[:, None]
            flip_minus = regions & ((_margin(minus)[:, 0] > 0) != pred)[:, None]
            flip = flip_plus | flip_minus
            # S contains every selected error. G contains only damaged TP/TN.
            support = torch.cat((regions[:, :2], flip[:, 2:]), 1)
            n = _window_sum(support.float(), state["gh"], state["gw"])
            scale = _groups_grid_to_pixels(n.clamp_min(1).rsqrt(), m.shape[-2:])
            u = support.float() * scale
            u[:, :2] *= 1 + REPAIR_GAIN * flip[:, :2].float()
            mass = u.sum((0, 2, 3))
            stats = {}
            for i, name in enumerate(("fn", "fp", "tp", "tn")):
                stats[f"e7_{name}_mass"] = mass[i]
                stats[f"e7_{name}_n"] = regions[:, i].sum()
                stats[f"e7_{name}_flip_plus_n"] = flip_plus[:, i].sum()
                stats[f"e7_{name}_flip_minus_n"] = flip_minus[:, i].sum()
                stats[f"e7_{name}_flip_any_n"] = flip[:, i].sum()
        sp = F.softplus(torch.where(y, -m, m))
        total = (u * sp[:, None]).sum((0, 2, 3))
        fix = (total[:2] / mass[:2].clamp_min(1)).mean()
        keep = (total[2:] / torch.maximum(mass[:2], mass[2:]).clamp_min(1)).mean()
        loss = fix + PROTECT_WEIGHT * keep
        stats.update({
            "e7_fix": fix.detach(), "e7_keep": keep.detach(), "e7_loss": loss.detach(),
            "e7_protect_share": PROTECT_WEIGHT * keep.detach() / loss.detach().clamp_min(1e-12),
            "e7_fn_empty": (mass[0] == 0).float(), "e7_fp_empty": (mass[1] == 0).float(),
        })
        return loss, stats

    def summary(self):
        return {
            "module": "ECSRV7", "mode": self.mode, "window_size": WINDOW_SIZE,
            "direction_slots": SLOTS, "strength": INTERVENTION_STRENGTH,
            "protect_radius": PROTECT_RADIUS, "protect_weight": PROTECT_WEIGHT,
            "repair_gain": REPAIR_GAIN, "replay_grad": False,
        }
