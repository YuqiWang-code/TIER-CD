"""Native-scale auxiliary supervision for deep-supervision training (D1)."""

import torch
import torch.nn.functional as F


def native_aux_ce(logits, mask):
    """Soft CE at a low-resolution head.

    logits: (B, 2, h, w); mask: (B, H, W) with 0/1/255. GT foreground and valid
    fractions are area-averaged to the head resolution, so small objects are not
    erased by nearest-neighbour downsampling.
    """
    size = logits.shape[-2:]
    valid = (mask != 255).float().unsqueeze(1)
    fg = (mask == 1).float().unsqueeze(1)
    w = F.adaptive_avg_pool2d(valid, size)
    q = F.adaptive_avg_pool2d(fg, size) / w.clamp_min(1e-6)
    logp = F.log_softmax(logits.float(), dim=1)
    ce = -(q[:, 0] * logp[:, 1] + (1 - q[:, 0]) * logp[:, 0])
    return (ce * w[:, 0]).sum() / w.sum().clamp_min(1e-6)
