"""Shared helpers for the v1_tier training-only mechanisms (ICTPD / ECSR).

Everything here is training-only: deployment strips ``ictpd.*`` / ``ecsr.*`` and
runs the exact C1 graph. Inputs are assumed to be 256x256 two-temporal pairs.
"""

import hashlib
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


def wmean(x, w):
    """Weighted mean that stays differentiable and returns 0 when nothing is weighted."""
    w = w.to(dtype=x.dtype)
    return (x * w).sum() / w.sum().clamp_min(1e-6)


def cell_targets(mask, size):
    """Downsample a 0/1/255 mask to a feature grid.

    Returns ``(y, v)``: foreground coverage and valid fraction per cell. ``255``
    (ignore) is excluded from ``v``; ``y`` is clamped to [0, 1].
    """
    valid = (mask != 255).float().unsqueeze(1)
    fg = (mask == 1).float().unsqueeze(1)
    v = F.adaptive_avg_pool2d(valid, size)
    y = F.adaptive_avg_pool2d(fg, size) / v.clamp_min(1e-6)
    return y.clamp(0.0, 1.0), v


@contextmanager
def freeze_bn_stats(*roots):
    """Temporarily switch every BatchNorm under ``roots`` to eval and restore later.

    The photometric intervention pass needs gradients but must not update the
    running statistics of the shared encoder/projection (that would let the
    auxiliary image silently change C1 statistics).
    """
    bns = [m for root in roots for m in root.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    states = [m.training for m in bns]
    for m in bns:
        m.eval()
    try:
        yield
    finally:
        for m, state in zip(bns, states):
            m.train(state)


@contextmanager
def no_bn_update_stats(*roots):
    """Run BatchNorms with current-batch statistics but never write running buffers.

    Used by the Run5 E5 replay views: normal forward already updated the running
    statistics once this step, and each replay must use the current batch's mean /
    variance while leaving running_mean / running_var / num_batches_tracked intact.
    """
    bns = [
        m for root in roots for m in root.modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and getattr(m, "track_running_stats", False)
    ]
    for m in bns:
        m.track_running_stats = False
    try:
        yield
    finally:
        for m in bns:
            m.track_running_stats = True


def make_generator(device, seed):
    """Deterministic per-(seed, epoch, step, rank) generator independent of DataLoader RNG."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) % (2 ** 63 - 1))
    return gen


def stream_seed(seed, epoch, step, rank, stream):
    """Independent per-stream seed (Run2): sha256 of ``seed:epoch:step:rank:stream``.

    Never use Python's built-in ``hash`` (randomized per process) and never re-seed
    the global torch RNG; streams are fixed strings like ``ictpd_view``, ``ictpd_gate``,
    ``ecsr_cf``, ``ecsr_gate``.
    """
    payload = f"{int(seed)}:{int(epoch)}:{int(step)}:{int(rank)}:{stream}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2 ** 63 - 1)


def stream_generator(device, seed, epoch, step, rank, stream):
    return make_generator(device, stream_seed(seed, epoch, step, rank, stream))


def pulse_schedule(epoch, start, ramp, decay_start=30, end=60):
    """Run2 finite-window innovation schedule (0 outside [start, end))."""
    if epoch < start or epoch >= end:
        return 0.0
    rise = min(1.0, (epoch - start + 1) / max(ramp, 1))
    fade = 1.0 if epoch < decay_start else (end - epoch) / (end - decay_start)
    return rise * fade


STREAM_NAMES = ("ictpd_view", "ictpd_gate", "ecsr_cf", "ecsr_gate")


class InnovationStats:
    """Accumulate per-batch scalars for logging.

    Means are averaged across batches; counts (names ending in ``_n`` or explicitly
    declared) are summed. Keeping the two kinds apart avoids reporting fractions as
    averages when batches differ in empty-class content.
    """

    def __init__(self):
        self.sums = {}
        self.counts = {}
        self.n = 0

    def update(self, stats):
        self.n += 1
        for key, value in stats.items():
            if torch.is_tensor(value):
                value = value.detach().float().item() if value.numel() == 1 else float(value.detach().float().sum())
            value = float(value)
            if key.endswith("_n") or key.endswith("_sum") or "_n_" in key:
                self.counts[key] = self.counts.get(key, 0.0) + value
            else:
                self.sums[key] = self.sums.get(key, 0.0) + value

    def as_dict(self):
        out = {k: v / max(self.n, 1) for k, v in self.sums.items()}
        out.update({f"{k}": v for k, v in self.counts.items()})
        return out
