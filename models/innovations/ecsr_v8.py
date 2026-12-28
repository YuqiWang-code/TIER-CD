"""Run8 structure repair on normal logits with bidirectional no-grad replay."""

import torch
from torch import nn
from torch.nn import functional as F

from .ecsr import dilate
from .ecsr_v5 import (
    WINDOW_SIZE, _as_mask, _grid_to_pixels, _groups_grid_to_pixels, _margin, _rand, _window_sum,
)
from .ecsr_v6 import INTERVENTION_STRENGTH, PROTECT_RADIUS, PROTECT_WEIGHT
from .ecsr_v7 import GROUP_NAMES, REPAIR_GAIN, SLOTS, _top_positive, error_groups, interior_mask

MODES = ("v8_full",)
MIX = 0.25
BOUNDARY_RADIUS = 4
INTERIOR_STEPS = (4, 8)
INTERIOR_OUTER_SCALE = 0.5
DIRECTIONS = ("fn", "fp")
FLIP_KEYS = ("flip_any", "flip_positive_u", "flip_safe", "rewarded")
E8_MODULE_FIELDS = (
    "e8_fix", "e8_keep", "e8_loss", "e8_protect_share",
    "e8_fix_grad_sum", "e8_keep_grad_sum",
    "e8_images_n", "e8_interv_win_n", "e8_reserved_n", "e8_fn_win_n", "e8_fp_win_n",
    "e8_boundary_pairs_n", "e8_boundary_neighbours_n", "e8_interior_supported_n",
    "e8_boundary_pairs_1px_n", "e8_boundary_pairs_2_4px_n",
    "e8_fp_2_4px_sel_n", "e8_fp_2_4px_paired_n",
    "e8_interior_1_4_supported_n", "e8_interior_5_8_supported_n",
) + tuple(
    f"e8_{name}_{key}" for name in GROUP_NAMES for key in (
        "px_n", "sel_n", "candidate_win_n", "sqrt_mass_sum", "quota_n", "weight_share",
    )
) + tuple(
    f"e8_{name}_{key}" for name in DIRECTIONS + ("tp", "tn") for key in ("n", "mass")
) + tuple(
    f"e8_{g}_{key}" for g in DIRECTIONS for key in (
        "empty", "reward_sum", "rewarded_share_before", "rewarded_share_after",
        *(k + "_n" for k in FLIP_KEYS),
    )
) + tuple(
    f"e8_{g}_{view}_{key}" for g in DIRECTIONS for view in ("plus", "minus")
    for key in ("flip_n", "flip_positive_u_n", "flip_safe_n", "rewarded_n",
                "harm_n", "vetoed_n", "reward_sum")
)
E8_FIELDS = E8_MODULE_FIELDS + (
    "e8_interior_supported_fraction", "e8_protect_grad_share", "e8_fp_2_4px_paired_fraction",
) + tuple(
    f"e8_{name}_coverage" for name in GROUP_NAMES
) + tuple(
    f"e8_{g}_{key}_fraction" for g in DIRECTIONS for key in FLIP_KEYS
)


def summarize_e8_stats(stats):
    """Use pooled counts, leaving rates undefined when there is no support."""
    return _repair_fractions(stats.as_dict(), "e8")


def _repair_fractions(out, version):
    for name in GROUP_NAMES:
        p = f"{version}_{name}_"
        if p + "px_n" in out:
            n = out[p + "px_n"]
            out[p + "coverage"] = out[p + "sel_n"] / n if n else None
    if f"{version}_keep_grad_sum" in out:
        keep = out[f"{version}_keep_grad_sum"]
        total = keep + out[f"{version}_fix_grad_sum"]
        out[f"{version}_protect_grad_share"] = keep / total if total else None
        n = out[f"{version}_fp_2_4px_sel_n"]
        out[f"{version}_fp_2_4px_paired_fraction"] = out[f"{version}_fp_2_4px_paired_n"] / n if n else None
        n = out.get(f"{version}_fn_interior_sel_n")
        out[f"{version}_interior_supported_fraction"] = out[f"{version}_interior_supported_n"] / n if n else None
        for g in DIRECTIONS:
            p = f"{version}_{g}_"
            n = out[p + "n"]
            for key in FLIP_KEYS:
                out[p + key + "_fraction"] = out[p + key + "_n"] / n if n else None
    return out


def _direction_windows(counts, reserved, generator):
    """Split free slots by sub-group sqrt mass, then refill by total error count."""
    counts = counts.masked_fill(reserved[:, None], 0)
    k = SLOTS - reserved.sum(1)
    weights = counts.sqrt().sum(-1)
    w1, w2 = weights.unbind(1)
    both = ((w1 > 0) & (w2 > 0) & (k >= 2)).long()
    k1 = torch.floor(k * w1 / (w1 + w2).clamp_min(1) + 0.5).long()
    k1 = k1.clamp(min=both, max=k - both)
    quota = torch.stack((k1, k - k1), 1).masked_fill((w1 + w2)[:, None] == 0, 0)
    tie = _rand(counts.shape, generator, counts.device)
    picked = _top_positive(counts, quota.unsqueeze(2), tie).any(1)
    refill = counts.sum(1).masked_fill(picked, 0)
    extra = _top_positive(refill, (k - picked.sum(1))[:, None],
                          _rand(refill.shape, generator, counts.device))
    return reserved | picked | extra, quota, weights


def _damage_sum(damage, gh, gw):
    """24x24 sums centred on each selected 16x16 window, including its halo."""
    h, w = damage.shape[-2:]
    if h != gh * WINDOW_SIZE or w != gw * WINDOW_SIZE:
        damage = F.pad(damage, (0, gw * WINDOW_SIZE - w, 0, gh * WINDOW_SIZE - h))
    return F.avg_pool2d(damage, WINDOW_SIZE + 2 * PROTECT_RADIUS, stride=WINDOW_SIZE,
                        padding=PROTECT_RADIUS, divisor_override=1)


@torch.no_grad()
def _replay_scores(state, plus, minus):
    """Score the two views by local net repair. Count protected pixels once."""
    y, pred = state["y"], state["pred"]
    selected = state["selected"]
    errors = torch.stack((selected[:, :2].any(1), selected[:, 2:].any(1)), 1)
    correct = state["correct"] & state["intervention_region"]
    good = torch.stack((correct & y, correct & ~y), 1)
    tp = (pred & y).sum().float()
    f1 = 2 * tp / (y.sum() + (pred & state["valid"]).sum()).clamp_min(1)
    gh, gw = state["gh"], state["gw"]
    windows = state["intervention_win"]
    reward = torch.zeros_like(errors, dtype=torch.float)
    protected = torch.zeros_like(good)
    any_flip, positive, safe = (torch.zeros_like(errors) for _ in range(3))
    stats = {}
    for view, logits in (("plus", plus), ("minus", minus)):
        flip = ((_margin(logits)[:, 0] > 0) != pred)[:, None]
        repaired, damaged = flip & errors, flip & good
        protected |= damaged
        fixed = _window_sum(repaired.float(), gh, gw)
        harm = _damage_sum(damaged.float(), gh, gw)
        net = fixed - harm
        gain = (2 - f1) * net[:, 0] + f1 * net[:, 1]
        both = (net >= 0).all(dim=1)
        q = net.relu() / (fixed + harm).clamp_min(1) * both[:, None]
        r = _groups_grid_to_pixels(q, y.shape[-2:]) * repaired
        reward = torch.maximum(reward, r)
        u_flip = repaired & _grid_to_pixels(gain > 0, y.shape[-2:])[:, None]
        safe_flip = repaired & _grid_to_pixels(both, y.shape[-2:])[:, None]
        any_flip |= repaired
        positive |= u_flip
        safe |= safe_flip
        for i, g in enumerate(DIRECTIONS):
            p = f"e8_{g}_{view}_"
            # Each central window owns its fixes. Overlapping halos each incur
            # local damage, but the protection objective uses their union.
            vetoed = (net[:, i] > 0) & (net[:, 1 - i] < 0)
            stats[p + "flip_n"] = (fixed[:, i] * windows).sum()
            stats[p + "harm_n"] = (harm[:, i] * windows).sum()
            stats[p + "vetoed_n"] = (fixed[:, i] * vetoed * windows).sum()
            stats[p + "reward_sum"] = r[:, i].sum()
            stats[p + "flip_positive_u_n"] = u_flip[:, i].sum()
            stats[p + "flip_safe_n"] = safe_flip[:, i].sum()
            stats[p + "rewarded_n"] = (r[:, i] > 0).sum()
    for i, g in enumerate(DIRECTIONS):
        for key, region in zip(FLIP_KEYS, (any_flip, positive, safe, reward > 0)):
            stats[f"e8_{g}_{key}_n"] = region[:, i].sum()
        stats[f"e8_{g}_reward_sum"] = reward[:, i].sum()
    return errors, protected, reward, stats


def _sum_near(x, radius):
    return F.avg_pool2d(x.float(), 2 * radius + 1, stride=1, padding=radius, divisor_override=1)


@torch.no_grad()
def _interior_targets(m, y, pred, interior):
    """Propagate clipped interior TP margins on 8-connected foreground only."""
    reached = interior_mask(y) & pred
    target = reached * m.clamp(0, 1)
    for step in range(1, INTERIOR_STEPS[1] + 1):
        total, count = _sum_near(torch.stack((target, reached), dim=1), 1).unbind(1)
        # Freeze on first arrival so a more distant TP cannot dilute local support.
        new = y & ~reached & (count > 0)
        target = torch.where(new, total / count.clamp_min(1), target)
        reached |= new
        if step == INTERIOR_STEPS[0]:
            local = interior & reached
    outer = interior & reached & ~local
    mix = MIX * (local + INTERIOR_OUTER_SCALE * outer)
    return target, mix, local.sum(), outer.sum()


@torch.no_grad()
def _boundary_pairs(m, y, anchor, weak):
    """Keep all unit-distance pairs and one reliable reference on the nearest outer ring."""
    r = BOUNDARY_RADIUS
    size = 2 * r + 1
    b, row, col = anchor.nonzero(as_tuple=True)
    # Tensor.unfold creates a strided view. Only selected anchors materialize a patch.
    padded = F.pad(m.masked_fill(~weak, -1), (r, r, r, r), value=-1)
    patches = padded.unfold(1, size, 1).unfold(2, size, 1)[b, row, col].flatten(1)
    opposite = (patches > -1) & ((patches > 0) != y[b, row, col, None])
    idx = torch.arange(size * size, device=m.device)
    dy, dx = idx // size - r, idx % size - r
    distance = torch.maximum(dy.abs(), dx.abs())
    outer = opposite & (distance >= 2)
    nearest = distance.expand_as(outer).masked_fill(~outer, r + 1).amin(1, keepdim=True)
    # argmax breaks equal-margin ties in row-major order within this ring.
    eligible = outer & (distance == nearest)
    best = patches.abs().masked_fill(~eligible, -1).argmax(1, keepdim=True)
    chosen = (opposite & (distance == 1)) | (eligible & (idx == best))
    a, k = chosen.nonzero(as_tuple=True)
    h, w = y.shape[-2:]
    i = ((b * h + row) * w + col)[a]
    j = i + dy[k] * w + dx[k]
    degree_i = chosen.sum(1)[a]
    degree_j = torch.zeros(m.numel(), device=m.device, dtype=torch.long)
    degree_j.scatter_add_(0, j, torch.ones_like(j))
    alpha = torch.maximum(degree_i, degree_j[j]).float().reciprocal()
    rings = distance[k]
    counts = {
        "e8_boundary_pairs_1px_n": (rings == 1).sum(),
        "e8_boundary_pairs_2_4px_n": (rings >= 2).sum(),
        "e8_boundary_neighbours_n": (degree_j > 0).sum(),
    }
    counts["e8_boundary_pairs_n"] = counts["e8_boundary_pairs_1px_n"] + counts["e8_boundary_pairs_2_4px_n"]
    return i, j, alpha, counts


def _structure(m, state, protected, interior_targets=None):
    """Replace part of each point loss and account for both pair endpoints."""
    y = state["y"]
    interior, edge, near, _ = state["selected"].unbind(1)
    if interior_targets is None:
        interior_targets = _interior_targets(m, y, state["pred"], interior)
    target, mix, local, outer = interior_targets
    weak = state["correct"] & ~protected.any(1) & (m.detach().abs() < 1)
    i, j, alpha, counts = _boundary_pairs(m, y, edge | near, weak)
    sign = y.float() * 2 - 1
    base = F.softplus(-sign * m)
    fix = base + mix * (F.softplus(target - m) - base)
    delta = 1 - sign.flatten()[i] * (m.flatten()[i] - m.flatten()[j])
    adjustment = MIX * alpha * (F.softplus(delta) - base.flatten()[i])
    fix = fix.flatten().index_add(0, i, adjustment).view_as(m)
    with torch.no_grad():
        base_grad = torch.sigmoid(-sign * m)
        fix_grad = base_grad + mix * (torch.sigmoid(target - m) - base_grad)
        pair_grad = MIX * alpha * (2 * delta.sigmoid() - base_grad.flatten()[i])
        fix_grad = fix_grad.flatten().index_add(0, i, pair_grad).view_as(m)
    # Distance to GT differs from pair length. A 2–4 px FP cannot have
    # a unit-distance TP, so each matching anchor occurs exactly once in i.
    band = near & ~dilate(y[:, None], 1)[:, 0]
    stats = {
        **counts,
        "e8_fp_2_4px_sel_n": band.sum(),
        "e8_fp_2_4px_paired_n": band.flatten()[i].sum(),
        "e8_interior_supported_n": local + outer,
        "e8_interior_1_4_supported_n": local,
        "e8_interior_5_8_supported_n": outer,
    }
    return fix, base, fix_grad, base_grad, stats


class ECSRV8(nn.Module):
    """Spend eight slots in each direction and repair the normal margin only."""

    def __init__(self, mode="v8_full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v8 mode: {mode}")
        self.mode = mode

    @torch.no_grad()
    def select(self, main, mask, mode=None, generator=None):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ECSR v8 mode: {mode}")
        mask = _as_mask(mask)
        y, valid = mask == 1, mask != 255
        pred = _margin(main)[:, 0] > 0
        groups = error_groups(main, mask)
        b, h, w = y.shape
        gh, gw = ((n + WINDOW_SIZE - 1) // WINDOW_SIZE for n in (h, w))
        counts = _window_sum(groups.float(), gh, gw)
        gt_nine = _sum_near(_window_sum(y[:, None].float(), gh, gw), 1)
        near_tp = dilate((pred & y)[:, None], PROTECT_RADIUS)
        has_tp = _window_sum(near_tp.float(), gh, gw) > 0
        scores = (counts[:, :2].sum(1) / (1 + gt_nine)).masked_fill(has_tp, 0).flatten(1)
        reserve = _top_positive(scores, 1, _rand(scores.shape, generator, main.device))
        fn, fn_q, fn_w = _direction_windows(counts[:, :2].flatten(2), reserve, generator)
        fp, fp_q, fp_w = _direction_windows(counts[:, 2:].flatten(2), torch.zeros_like(reserve), generator)
        windows = torch.stack((fn, fp), 1).view(b, 2, gh, gw)
        win_sel = windows.repeat_interleave(2, 1)
        intervention_win = windows.any(1)
        pixels = _grid_to_pixels(intervention_win, (h, w))
        region = dilate(pixels[:, None], PROTECT_RADIUS)[:, 0] & valid
        return {
            "pred": pred, "y": y, "valid": valid, "correct": (pred == y) & valid,
            "groups": groups, "counts": counts, "quota": torch.cat((fn_q, fp_q), 1),
            "sqrt_mass": torch.cat((fn_w, fp_w), 1),
            "reserved": reserve.view(b, gh, gw), "win_sel": win_sel,
            "selected": groups & _groups_grid_to_pixels(win_sel, (h, w)),
            "intervention_win": intervention_win, "intervention_region": region, "gh": gh, "gw": gw,
        }

    @staticmethod
    @torch.no_grad()
    def on_windows(main, mask, reference_state):
        """Keep reference direction windows but score the candidate's own errors."""
        mask = _as_mask(mask)
        pred = _margin(main)[:, 0] > 0
        valid, y = mask != 255, mask == 1
        groups = error_groups(main, mask)
        counts = _window_sum(groups.float(), reference_state["gh"], reference_state["gw"])
        selected = groups & _groups_grid_to_pixels(reference_state["win_sel"], y.shape[-2:])
        # The reservation and quota are fixed by B. Candidate counts and mass
        # describe the errors that remain under that reservation.
        free = counts.clone()
        free[:, :2].masked_fill_(reference_state["reserved"][:, None], 0)
        return dict(reference_state, pred=pred, valid=valid, y=y, correct=(pred == y) & valid,
                    groups=groups, selected=selected, counts=counts, sqrt_mass=free.sqrt().sum((2, 3)))

    @staticmethod
    @torch.no_grad()
    def select_stats(state):
        stats = {
            "e8_interv_win_n": state["intervention_win"].sum(),
            "e8_reserved_n": state["reserved"].sum(),
            "e8_images_n": len(state["y"]),
            "e8_fn_win_n": state["win_sel"][:, 0].sum(),
            "e8_fp_win_n": state["win_sel"][:, 2].sum(),
        }
        for i, name in enumerate(GROUP_NAMES):
            p = f"e8_{name}_"
            stats[p + "px_n"] = state["groups"][:, i].sum()
            stats[p + "sel_n"] = state["selected"][:, i].sum()
            stats[p + "candidate_win_n"] = (state["counts"][:, i] > 0).sum()
            stats[p + "sqrt_mass_sum"] = state["sqrt_mass"][:, i].sum()
            stats[p + "quota_n"] = state["quota"][:, i].sum()
        return stats

    def region_loss(self, views, mask, state, mode=None):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ECSR v8 mode: {mode}")
        loss, stats, *_ = self._region_terms(views, state)
        return loss, stats

    def _region_terms(self, views, state, interior_targets=None):
        """Compute replay, structure and protection once for the original windows."""
        normal, plus, minus = views
        m = _margin(normal)[:, 0]
        errors, protected, reward, stats = _replay_scores(state, plus, minus)
        fix_map, base, fix_grad, base_grad, structure_stats = _structure(m, state, protected, interior_targets)
        stats.update(structure_stats)
        dims = (0, 2, 3)
        with torch.no_grad():
            support = torch.cat((errors, protected), 1)
            n = _window_sum(support.float(), state["gh"], state["gw"])
            u = support * _groups_grid_to_pixels(n.clamp_min(1).rsqrt(), m.shape[-2:])
            before = u[:, :2]
            repaired = before * (1 + REPAIR_GAIN * reward)
            fix_mass = repaired.sum(dims)
            keep_mass = u[:, 2:].sum(dims)
            fix_coef = repaired / fix_mass.clamp_min(1)[None, :, None, None]
            keep_coef = u[:, 2:] / torch.maximum(fix_mass, keep_mass).clamp_min(1)[None, :, None, None]
            mass = torch.cat((fix_mass, keep_mass))
            for i, name in enumerate(DIRECTIONS + ("tp", "tn")):
                stats[f"e8_{name}_mass"] = mass[i]
                stats[f"e8_{name}_n"] = support[:, i].sum()
            for i, name in enumerate(GROUP_NAMES):
                stats[f"e8_{name}_weight_share"] = (state["selected"][:, i] * fix_coef[:, i // 2]).sum()
            for i, g in enumerate(DIRECTIONS):
                awarded = reward[:, i] > 0
                stats[f"e8_{g}_empty"] = (fix_mass[i] == 0).float()
                stats[f"e8_{g}_rewarded_share_before"] = (
                    (awarded * before[:, i]).sum() / before[:, i].sum().clamp_min(1)
                )
                stats[f"e8_{g}_rewarded_share_after"] = (awarded * fix_coef[:, i]).sum()
            fix_coef = 0.5 * fix_coef.sum(1)
            keep_coef = 0.5 * PROTECT_WEIGHT * keep_coef.sum(1)
            stats["e8_fix_grad_sum"] = (fix_coef * fix_grad).sum()
            stats["e8_keep_grad_sum"] = (keep_coef * base_grad).sum()
        fix = (fix_coef * fix_map).sum()
        keep = (keep_coef * base).sum()
        loss = fix + keep
        stats.update({
            "e8_fix": fix.detach(), "e8_keep": keep.detach() / PROTECT_WEIGHT, "e8_loss": loss.detach(),
            "e8_protect_share": keep.detach() / loss.detach().clamp_min(1e-12),
        })
        return loss, stats, base, fix_coef, fix_mass, reward

    def summary(self):
        return {
            "module": "ECSRV8", "mode": self.mode, "window_size": WINDOW_SIZE,
            "direction_slots": SLOTS, "strength": INTERVENTION_STRENGTH,
            "protect_radius": PROTECT_RADIUS, "protect_weight": PROTECT_WEIGHT,
            "repair_gain": REPAIR_GAIN, "structure_mix": MIX, "replay_grad": False,
            "boundary_radii": list(range(1, BOUNDARY_RADIUS + 1)), "boundary_outer_max_pairs": 1,
            "interior_steps": list(INTERIOR_STEPS), "interior_outer_scale": INTERIOR_OUTER_SCALE,
            "interior_connectivity": 8,
        }
