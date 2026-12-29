"""Run10 regional supervision from real, perturbed and same-source pairs."""

import torch
import torch.nn.functional as F

from ..data.dataset import MEAN, STD
from .common import freeze_bn_stats, wmean


I10_FIELDS = (
    "i10_pos_n", "i10_neg_n", "i10_empty_pos", "i10_clip_fraction", "i10_perturbation",
    "i10_active_pos_n", "i10_active_neg_n", "i10_active_same_n", "i10_gap_hit_n",
    "i10_low_pos_sum", "i10_high_neg_sum", "i10_same_pos_sum", "i10_same_neg_sum",
    "i10_low_pos", "i10_high_neg", "i10_same_pos", "i10_same_neg", "i10_gap_hit_fraction",
    "i10_loss_pos", "i10_loss_neg", "i10_loss_same", "i10_loss_gap",
    "i10_pool_n", "i10_pool_pos_n", "i10_pool_no_p_pos_n",
    "i10_sample_n", "i10_sample_pos_n", "i10_sample_no_p_pos_n",
    "i10_q_n", "i10_q_pixels_n", "i10_q_gap_hit_n", "i10_active_q_n", "i10_loss_q",
    "i10_shadow_n", "i10_spectral_delta",
)


def summarize_i10_stats(stats):
    """Average scores over eligible blocks, including batches with only one class."""
    out = stats.as_dict()
    for side, names in (("pos", ("low_pos", "same_pos")), ("neg", ("high_neg", "same_neg"))):
        count = out.get(f"i10_{side}_n", 0)
        for name in names:
            key = "i10_" + name
            out[key] = out[key + "_sum"] / count if count else None
    pos = out.get("i10_pos_n", 0)
    out["i10_gap_hit_fraction"] = out["i10_gap_hit_n"] / pos if pos else None
    return out


def block_mean(x):
    """Average a B x H x W map in non-overlapping 4x4 cells."""
    batch, height, width = x.shape
    return x.float().reshape(batch, height // 4, 4, width // 4, 4).mean((2, 4))


def _coverage(mask):
    fraction = block_mean(mask == 1)
    valid = block_mean(mask != 255) == 1
    return fraction, valid, valid & (fraction >= 0.75)


@torch.no_grad()
def region_masks(mask):
    """P has at least 12 foreground pixels. N excludes the four-pixel GT halo."""
    _, valid, pos = _coverage(mask)
    foreground = mask == 1
    # Four pixels on each side of the 4x4 cell form a 12x12 receptive field.
    near = F.max_pool2d(foreground.float(), kernel_size=12, stride=4, padding=4) > 0
    return pos, valid & ~near


def foreground_mean(margin, foreground):
    """Pool only valid GT foreground pixels within each cell."""
    fraction = block_mean(foreground)
    return block_mean(margin.float() * foreground) / fraction.clamp_min(1 / 16)


@torch.no_grad()
def sample_pairs(mask, count, generator):
    """Reserve a P image and one with maximal non-P foreground share, then fill at random."""
    fraction, _, pos = _coverage(mask)
    total = fraction.sum((1, 2))
    has_fg, has_p = total > 0, pos.any((1, 2))
    no_p = has_fg & ~has_p
    share = (fraction * ~pos).sum((1, 2)) / total.clamp_min(1 / 16)
    # A common permutation breaks ties and fixes the order of the remaining images.
    order = torch.randperm(len(mask), device=mask.device, generator=generator)
    slots = torch.arange(len(mask), device=mask.device)
    first = (has_p.int() + has_fg.int())[order].argmax()
    second = share.masked_fill(~has_fg, -1)[order].masked_fill(slots == first, -2).argmax()
    priority = 2 * (slots == first).int() + (slots == second).int()
    indices = order[priority.argsort(descending=True, stable=True)[:count]]
    return indices, {
        "i10_pool_n": len(mask), "i10_pool_pos_n": has_fg.sum(), "i10_pool_no_p_pos_n": no_p.sum(),
        "i10_sample_n": len(indices), "i10_sample_pos_n": has_fg[indices].sum(),
        "i10_sample_no_p_pos_n": no_p[indices].sum(),
    }


@torch.no_grad()
def photometric(a, gain, bias, *, spectral=1., shade=1.):
    """Apply global and channel gains, offset and local attenuation in RGB space."""
    mean = torch.as_tensor(MEAN, device=a.device).view(1, 3, 1, 1)
    std = torch.as_tensor(STD, device=a.device).view(1, 3, 1, 1)
    rgb = (a.float() * std + mean).clamp(0, 1)
    gain = torch.as_tensor(gain, device=a.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    bias = torch.as_tensor(bias, device=a.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    raw = (rgb * gain * spectral + bias) * shade
    changed = raw.clamp(0, 1)
    return (changed - mean) / std, {
        "i10_clip_fraction": (raw != changed).float().mean(),
        "i10_perturbation": (changed - rgb).abs().mean(),
    }


@torch.no_grad()
def make_views(t1, t2, generator, count=None, mask=None):
    """Draw without replacement for training. Diagnostics retain the full input order."""
    if generator is None:
        raise ValueError("I10 needs an independent ictpd_view generator")
    selection = {}
    if count is None:
        indices = torch.arange(len(t1), device=t1.device)
    else:
        if mask is None:
            indices = torch.randperm(len(t1), device=t1.device, generator=generator)[:count]
        else:
            indices, selection = sample_pairs(mask, count, generator)
        t1, t2 = t1[indices], t2[indices]
    draws = torch.rand(11, len(indices), device=t1.device, generator=generator)
    choice, gain, bias = draws[:3]
    swap = choice[:, None, None, None] < 0.5
    a, b = torch.where(swap, t2, t1), torch.where(swap, t1, t2)
    spectral = 0.95 + 0.10 * draws[3:6].T[:, :, None, None]
    active, depth, width, cx, cy = draws[6:, :, None, None, None]
    height, length = a.shape[-2:]
    x = (torch.arange(length, device=a.device) + 0.5) / length
    y = (torch.arange(height, device=a.device)[:, None] + 0.5) / height
    distance2 = (x - cx).square() + (y - cy).square()
    attenuation = (active < 0.5) * (0.10 + 0.20 * depth)
    shade = 1 - attenuation * torch.exp(-distance2 / (2 * (0.10 + 0.15 * width).square()))
    ap, stats = photometric(a, 0.90 + 0.20 * gain, -0.04 + 0.08 * bias,
                            spectral=spectral, shade=shade)
    stats.update(selection, i10_shadow_n=(active < 0.5).sum(), i10_spectral_delta=(spectral - 1).abs().mean())
    return a, b, ap, indices, stats


def triplet_scores(model, a, b, ap, *, foreground=None):
    """Encode the three images once. Decode AB, A'B and AA' with shared frozen BN."""
    with freeze_bn_stats(model):
        features = model.encoder(torch.cat([a, b, ap], dim=0))
        left, right = [], []
        for proj, feature in zip(model.proj, features):
            x, y, xp = proj(feature).chunk(3, dim=0)
            left.append(torch.cat([x, xp, x], dim=0))
            right.append(torch.cat([y, y, xp], dim=0))
        logits, _ = model.decode_c10(left, right, a.shape[-2:])
    margin = logits[:, 1].float() - logits[:, 0].float()
    scores = block_mean(margin).chunk(3, dim=0)
    if foreground is None:
        return scores
    return scores, foreground_mean(margin, foreground.repeat(3, 1, 1)).chunk(3, dim=0)


def evidence_loss(s, sp, n, pos, neg):
    """Compare the weaker foreground and stronger background with absolute margins."""
    low, high = torch.minimum(s.float(), sp.float()), torch.maximum(s.float(), sp.float())
    n = n.float()
    loss_pos = wmean(F.relu(1 - low), pos)
    loss_neg = wmean(F.relu(1 + high), neg)
    same = F.relu(1 + n)
    loss_same = 0.5 * (wmean(same, pos) + wmean(same, neg))
    loss_gap = wmean(F.relu(2 + n.detach() - low), pos)
    with torch.no_grad():
        stats = {
            "i10_pos_n": pos.sum(), "i10_neg_n": neg.sum(), "i10_empty_pos": ~pos.any(),
            "i10_active_pos_n": (pos & ((low < 1) | (low < 2 + n))).sum(),
            "i10_active_neg_n": (neg & (high > -1)).sum(),
            "i10_active_same_n": ((pos | neg) & (n > -1)).sum(),
            "i10_gap_hit_n": (pos & (low - n >= 2)).sum(),
            "i10_low_pos_sum": (low * pos).sum(), "i10_high_neg_sum": (high * neg).sum(),
            "i10_same_pos_sum": (n * pos).sum(), "i10_same_neg_sum": (n * neg).sum(),
            "i10_loss_pos": loss_pos.detach(), "i10_loss_neg": loss_neg.detach(),
            "i10_loss_same": loss_same.detach(), "i10_loss_gap": loss_gap.detach(),
        }
    return (loss_pos + loss_neg + loss_same + loss_gap) / 4, stats


def sparse_evidence_loss(s, sp, n, q):
    """Q uses the same foreground, gap and same-source terms as P."""
    low, n = torch.minimum(s.float(), sp.float()), n.float()
    positive = F.relu(1 - low)
    gap = F.relu(2 + n.detach() - low)
    same = F.relu(1 + n)
    loss = wmean(positive + gap + 0.5 * same, q) / 4
    return loss, {
        "i10_q_n": q.sum(), "i10_q_gap_hit_n": (q & (low - n >= 2)).sum(),
        "i10_active_q_n": (q & ((positive > 0) | (gap > 0))).sum(),
        "i10_loss_q": loss.detach(),
    }


def ictpd_loss(model, t1, t2, mask, generator):
    a, b, ap, indices, stats = make_views(t1, t2, generator, count=4, mask=mask)
    labels = mask[indices]
    foreground = labels == 1
    pos, neg = region_masks(labels)
    scores, sparse_scores = triplet_scores(model, a, b, ap, foreground=foreground)
    loss, evidence = evidence_loss(*scores, pos, neg)
    pixels = 16 * block_mean(foreground)
    q = (pixels > 0) & ~pos
    extra, sparse = sparse_evidence_loss(*sparse_scores, q)
    stats.update(evidence)
    stats.update(sparse, i10_q_pixels_n=(pixels * q).sum())
    return loss + 0.25 * extra, stats
