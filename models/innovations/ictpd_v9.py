"""Run9 evidence transfer between errors of the same image and direction."""

import torch
from torch.nn import functional as F

from .ictpd_v8 import DIRECTIONS, I8_FIELDS, I8_MODULE_FIELDS, ICTPDV8, _support_fractions

MODES = ("v9_full",)
BANDS = ("critical", "middle", "deep")
I9_MODULE_FIELDS = tuple(k.replace("i8_", "i9_") for k in I8_MODULE_FIELDS) + tuple(
    f"i9_{g}_{key}" for g in DIRECTIONS for key in (
        "images_n", "no_receiver_images_n", "transferred_images_n", "transfer_sum",
        "donor_capacity_sum", "receiver_grad_sum",
    )
) + tuple(
    f"i9_{g}_{band}_{key}" for g in DIRECTIONS for band in BANDS for key in (
        "support_n", "mass_sum", "grad_before_sum", "grad_after_sum",
    )
)
I9_FIELDS = I9_MODULE_FIELDS + tuple(
    k.replace("i8_", "i9_") for k in I8_FIELDS if k not in I8_MODULE_FIELDS
) + tuple(
    f"i9_{g}_{key}" for g in DIRECTIONS for key in ("no_receiver_fraction", "transfer_fraction")
)


def summarize_i9_stats(stats):
    out = _support_fractions(stats.as_dict(), "i9")
    for g in DIRECTIONS:
        p = f"i9_{g}_"
        if p + "images_n" in out:
            n = out[p + "images_n"]
            grad = out[p + "margin_grad_sum"]
            out[p + "no_receiver_fraction"] = out[p + "no_receiver_images_n"] / n if n else None
            out[p + "transfer_fraction"] = out[p + "transfer_sum"] / grad if grad else None
    return out


@torch.no_grad()
def _transfer(signed_error, coeff, residual, stats):
    """Move at most half the original margin gradient to critical supported errors."""
    size = signed_error.abs()[:, None]
    critical, deep = size < 1, size >= 2
    middle = ~critical & ~deep
    fraction = 0.25 * middle + 0.5 * deep
    grad = coeff * signed_error.sigmoid()[:, None]
    donor = (fraction * grad).sum((2, 3), keepdim=True)
    receiver = (critical * grad).sum((2, 3), keepdim=True)
    q = torch.minimum(donor, receiver * 0.5)
    change = critical * (q / receiver.clamp_min(1e-30)) - fraction * (q / donor.clamp_min(1e-30))
    owned = residual > 0
    after = grad * (1 + change)
    for i, g in enumerate(DIRECTIONS):
        p = f"i9_{g}_"
        stats[p + "images_n"] = len(signed_error)
        stats[p + "no_receiver_images_n"] = (receiver[:, i] == 0).sum()
        stats[p + "transferred_images_n"] = (q[:, i] > 0).sum()
        stats[p + "transfer_sum"] = q[:, i].sum()
        stats[p + "donor_capacity_sum"] = donor[:, i].sum()
        stats[p + "receiver_grad_sum"] = receiver[:, i].sum()
    for band, region in zip(BANDS, (critical, middle, deep)):
        for key, data in (("support_n", owned), ("mass_sum", residual),
                          ("grad_before_sum", grad), ("grad_after_sum", after)):
            sums = (region * data).sum((0, 2, 3))
            for i, g in enumerate(DIRECTIONS):
                stats[f"i9_{g}_{band}_{key}"] = sums[i]
    return coeff * change, owned


class ICTPDV9(ICTPDV8):
    """Keep the two-view teacher, original exclusions and batch-level strength cap."""

    def __init__(self, scales=(96, 160), k=16, mode="v9_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v9 mode: {mode}")
        super().__init__(scales=scales, k=k)
        self.mode = mode

    def teacher_evidence(self, t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode=None):
        anchor, loss, stats, evidence = super().teacher_evidence(
            t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode=mode
        )
        return anchor, loss, {k.replace("i8_", "i9_"): v for k, v in stats.items()}, evidence

    def student_loss(self, main, mask, evidence, mode=None, *, selected=None):
        """Return the loss, stats, detached ownership and unweighted change from I8."""
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ICTPD v9 mode: {mode}")
        z, coeff, residual, stats = self._student_coefficients(main, mask, evidence, selected)
        stats = {k.replace("i8_", "i9_"): v for k, v in stats.items()}
        diff, owned = _transfer(z, coeff, residual, stats)
        point = F.softplus(z)
        delta = (diff.sum(1) * point).sum()
        loss = ((coeff + diff).sum(1) * point).sum()
        stats["i9_student"] = loss.detach()
        return loss, stats, owned, delta

    def summary(self):
        return dict(super().summary(), module="ICTPDV9", algorithm_version="ictpd-v9-transfer-1",
                    transfer_scope="image_direction", margin_edges=[1, 2],
                    donor_fractions=[0., 0.25, 0.5], receiver_cap=0.5)
