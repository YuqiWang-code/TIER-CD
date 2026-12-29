"""Run10 supervision of zero-mean detail on GT boundaries and flat regions."""

import torch
import torch.nn.functional as F

from .common import wmean


E10_FIELDS = (
    "e10_edges_n", "e10_cross_edges_n", "e10_images_n", "e10_active_edges_n",
    "e10_flat_pos_n", "e10_flat_neg_n", "e10_loss_pair", "e10_loss_side", "e10_loss_flat",
    "e10_cross_fraction",
    "e10_protect_pos_n", "e10_protect_neg_n", "e10_protect_active_n", "e10_loss_protect",
)


def summarize_e10_stats(stats):
    out = stats.as_dict()
    total = out.get("e10_edges_n", 0)
    out["e10_cross_fraction"] = out["e10_cross_edges_n"] / total if total else None
    return out


@torch.no_grad()
def interior_masks(mask):
    """No valid opposite-class point in the 3x3 neighborhood."""
    classes = torch.stack([mask == 1, mask == 0], dim=1)
    near = F.max_pool2d(classes.float(), 3, 1, 1) > 0
    return classes[:, 0] & ~near[:, 1], classes[:, 1] & ~near[:, 0]


@torch.no_grad()
def flat_masks(mask, interior=None):
    """Pure cells away from valid class boundaries."""
    batch, height, width = mask.shape
    classes = torch.stack([mask == 1, mask == 0], dim=1)
    cells = classes.reshape(batch, 2, height // 4, 4, width // 4, 4)
    pure = cells.all(dim=(3, 5), keepdim=True).expand_as(cells).reshape_as(classes)
    pos, neg = interior if interior is not None else interior_masks(mask)
    return pure[:, 0] & pos, pure[:, 1] & neg


@torch.no_grad()
def protection_masks(b, interior, has_edge):
    """Only images with an edge loss need protection against displaced corrections."""
    eligible = has_edge[:, None, None]
    return eligible & interior[0] & (b > 0), eligible & interior[1] & (b <= 0)


def protection_loss(b, r, pos, neg):
    """Keep correct signed margins up to one, including background ties."""
    b = b.detach().float()
    final = b + r.float()
    erosion = F.relu(b.clamp_max(1) - final)
    spill = F.relu(final - b.clamp_min(-1))
    loss = 0.5 * (wmean(erosion, pos) + wmean(spill, neg))
    return loss, {
        "e10_protect_pos_n": pos.sum(), "e10_protect_neg_n": neg.sum(),
        "e10_protect_active_n": ((pos & (erosion > 0)) | (neg & (spill > 0))).sum(),
        "e10_loss_protect": loss.detach(),
    }


def _edge_sums(a, mask):
    """One orientation, with each valid edge ordered foreground first."""
    y1, y2 = mask[:, :, :-1], mask[:, :, 1:]
    edge = ((y1 == 1) & (y2 == 0)) | ((y1 == 0) & (y2 == 1))
    x1, x2 = a[:, :, :-1], a[:, :, 1:]
    fg = torch.where(y1 == 1, x1, x2)
    bg = torch.where(y1 == 1, x2, x1)
    pair = F.relu(2 - fg + bg)
    side = 0.5 * (F.relu(1 - fg) + F.relu(1 + bg))
    return (
        edge.sum((1, 2)), (pair * edge).sum((1, 2)), (side * edge).sum((1, 2)),
        edge[:, :, 3::4].sum(), (edge & (side > 0)).sum(),
    )


def ecsr_loss(b, r, mask):
    """Only r receives gradients. Give each image with an edge the same weight."""
    r = r.float()
    a = b.detach().float() + r
    horizontal = _edge_sums(a, mask)
    vertical = _edge_sums(a.transpose(1, 2), mask.transpose(1, 2))
    count, pair, side, cross, active = (x + y for x, y in zip(horizontal, vertical))
    has_edge = count > 0
    denom = count.clamp_min(1)
    loss_pair = wmean(pair / denom, has_edge)
    loss_side = wmean(side / denom, has_edge)
    interior = interior_masks(mask)
    pos, neg = flat_masks(mask, interior)
    protect, protect_stats = protection_loss(b, r, *protection_masks(b, interior, has_edge))
    magnitude = r.abs()
    loss_flat = 0.5 * (wmean(magnitude, pos) + wmean(magnitude, neg))
    stats = {
        "e10_edges_n": count.sum(), "e10_cross_edges_n": cross, "e10_images_n": has_edge.sum(),
        "e10_active_edges_n": active, "e10_flat_pos_n": pos.sum(), "e10_flat_neg_n": neg.sum(),
        "e10_loss_pair": loss_pair.detach(), "e10_loss_side": loss_side.detach(),
        "e10_loss_flat": loss_flat.detach(), **protect_stats,
    }
    return 0.5 * (loss_pair + loss_side) + 0.1 * loss_flat + 0.25 * protect, stats
