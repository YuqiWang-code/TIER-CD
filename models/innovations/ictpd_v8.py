"""Run8 label-supported prototype evidence for errors outside the ECSR repair set."""

import torch
from torch.nn import functional as F

from .ecsr_v7 import error_groups
from .ictpd_v6 import ICTPDV6, _as_mask, _margin
from .ictpd_v7 import ICTPDV7, I7_FIELDS

MODES = ("v8_full",)
MASS_FLOOR = 0.25
DIRECTIONS = ("fn", "fp")
I8_MODULE_FIELDS = tuple(
    "i8_" + key[3:] for key in I7_FIELDS if key.startswith(("i7_teacher", "i7_scale"))
) + ("i8_student", "i8_no_reference_n") + tuple(
    f"i8_{g}_{key}" for g in DIRECTIONS for key in (
        "px_n", "positive_n", "remaining_px_n", "remaining_n", "raw_mass_sum", "residual_mass_sum",
        "empty_batch_fraction", "depleted_batch_fraction",
        "z_before", "z", "eta", "pre_grad_sum", "uncompensated_margin_grad_sum", "margin_grad_sum",
    )
) + tuple(
    f"joint_{g}_{key}" for g in DIRECTIONS for key in ("overlap_n", "remaining_overlap_n")
)
I8_FIELDS = I8_MODULE_FIELDS + tuple(
    f"i8_{g}_{key}" for g in DIRECTIONS for key in (
        "weighted_margin_grad_sum", "positive_fraction", "residual_mass_fraction",
    )
)


def summarize_i8_stats(stats):
    """Pool counts and evidence mass before computing fractions."""
    return _support_fractions(stats.as_dict(), "i8")


def _support_fractions(out, version):
    for g in DIRECTIONS:
        prefix = f"{version}_{g}_"
        if prefix + "px_n" not in out:
            continue
        n = out[prefix + "px_n"]
        mass = out[prefix + "raw_mass_sum"]
        out[prefix + "positive_fraction"] = out[prefix + "positive_n"] / n if n else None
        out[prefix + "residual_mass_fraction"] = out[prefix + "residual_mass_sum"] / mass if mass else None
    return out


class ICTPDV8(ICTPDV7):
    """Reuse the two-view teacher. Give the student detached, balanced evidence."""

    def __init__(self, scales=(96, 160), k=16, mode="v8_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v8 mode: {mode}")
        super().__init__(scales=scales, k=k)
        self.mode = mode

    def teacher_evidence(self, t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode=None):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ICTPD v8 mode: {mode}")
        anchor, loss, stats, evidence = ICTPDV6.teacher_evidence(
            self, t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode="v6_full"
        )
        evidence["mode"] = self.mode
        return anchor, loss, {"i8_" + key[3:]: value for key, value in stats.items()}, evidence

    @torch.no_grad()
    def support_maps(self, mask, evidence):
        """Rectify after mixing raw C/V/N across all valid scales and neighbours."""
        c, v, n = self.evidence_maps(mask, evidence)
        u = v - c
        return (u - n).relu(), (-u - n).relu()

    def _student_coefficients(self, main, mask, evidence, selected):
        """Retain both direction maps until the student applies the point loss."""
        mask = _as_mask(mask)
        m = _margin(main)[:, 0]
        signed_error = torch.where(mask == 1, -m, m)
        with torch.no_grad():
            # E7's four error groups share the training margin and mask conventions.
            regions = error_groups(main, mask)[:, (0, 3)]
            support = torch.cat(self.support_maps(mask, evidence), dim=1)
            w = regions * support
            owned = torch.zeros_like(regions) if selected is None else torch.stack(
                (selected[:, :2].any(1), selected[:, 2:].any(1)), 1
            )
            dims = (0, 2, 3)
            count = regions.sum(dims)
            raw_mass = w.sum(dims)
            z_before = torch.maximum(raw_mass, MASS_FLOOR * count.float()).clamp_min(1)
            residual = w.masked_fill(owned, 0)
            remaining = (regions & ~owned).sum(dims)
            mass = residual.sum(dims)
            # Retain half the removed mass in the denominator. The density floor
            # includes every residual error, even when the teacher has no support.
            z = torch.maximum((raw_mass + mass) * 0.5, MASS_FLOOR * remaining.float()).clamp_min(1)
            b = residual / (2 * z[None, :, None, None])
            grad = (b * signed_error.sigmoid()[:, None]).sum(dims)
            # Compare the same residual pixels with and without compensation.
            before = grad * (z / z_before)
            before = torch.minimum(before, before.mean())
            # Halve only the excess of the stronger direction. Empty sides stay empty.
            eta = torch.where(grad > 0, grad.mean() / grad.clamp_min(1e-30), 0.).clamp_max(1)
            coeff = b * eta[None, :, None, None]
            stats = {"i8_no_reference_n": int(not any(s["active"] for s in evidence["scales"]))}
            for i, g in enumerate(DIRECTIONS):
                active, kept = w[:, i] > 0, residual[:, i] > 0
                stats.update({
                    f"i8_{g}_px_n": count[i],
                    f"i8_{g}_positive_n": active.sum(),
                    f"i8_{g}_remaining_px_n": remaining[i],
                    f"i8_{g}_remaining_n": kept.sum(),
                    f"i8_{g}_empty_batch_fraction": (mass[i] == 0).float(),
                    f"i8_{g}_depleted_batch_fraction": ((raw_mass[i] > 0) & (mass[i] == 0)).float(),
                    f"i8_{g}_raw_mass_sum": raw_mass[i],
                    f"i8_{g}_residual_mass_sum": mass[i],
                    f"i8_{g}_z_before": z_before[i],
                    f"i8_{g}_z": z[i],
                    f"i8_{g}_eta": eta[i],
                    f"i8_{g}_pre_grad_sum": grad[i],
                    f"i8_{g}_uncompensated_margin_grad_sum": before[i],
                    f"i8_{g}_margin_grad_sum": eta[i] * grad[i],
                    f"joint_{g}_overlap_n": (active & owned[:, i]).sum(),
                    f"joint_{g}_remaining_overlap_n": (kept & owned[:, i]).sum(),
                })
        return signed_error, coeff, residual, stats

    def student_loss(self, main, mask, evidence, mode=None, *, selected=None):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ICTPD v8 mode: {mode}")
        signed_error, coeff, _, stats = self._student_coefficients(main, mask, evidence, selected)
        loss = (coeff.sum(1) * F.softplus(signed_error)).sum()
        stats["i8_student"] = loss.detach()
        return loss, stats

    def summary(self):
        return dict(super().summary(), module="ICTPDV8", algorithm_version="ictpd-v8-support-2",
                    mass_floor=MASS_FLOOR)
