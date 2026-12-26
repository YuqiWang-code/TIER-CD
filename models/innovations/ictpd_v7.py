"""Run7 ICTPD: label-dependent support from stable two-view conflicts."""

import torch
from torch.nn import functional as F

from .ecsr import dilate
from .ecsr_v7 import interior_mask
from .ictpd_v6 import BG_RADIUS, H_MARGIN, ICTPDV6, _as_mask, _margin, _upsample_to

MODES = ("v7_full",)
REGIONS = ("fn_interior", "fn_edge", "weak_tp", "fp_far", "weak_tn")
I7_FIELDS = (
    "i7_teacher", "i7_teacher_self", "i7_teacher_cross",
    "i7_student", "i7_no_reference_n", "i7_H0_n", "i7_H1_n",
    "i7_H0_mass", "i7_H1_mass", "i7_H0_empty", "i7_H1_empty",
) + tuple(
    f"i7_scale{s}_{key}" for s in (0, 1) for key in (
        "bg_cells_n", "q50", "q90", "q50_raw", "q90_raw", "q50_eff", "q90_eff",
        "gap", "ref_valid", "ref_epoch", "e0_mean", "e1_mean", "a_mean", "b_mean",
        "c_mean", "C_mean", "V_mean", "N_mean", "teacher",
    )
) + tuple(
    f"i7_{name}_{key}" for name in REGIONS for key in (
        "n", "boost_n", "boost_sum", "boost_mean", "boost_fraction",
        "weight_share", "abs_margin_grad_sum",
    )
)


def summarize_i7_stats(stats):
    """Pool boost statistics by pixel across batches. Empty regions have no rate."""
    out = stats.as_dict()
    for name in REGIONS:
        prefix = f"i7_{name}_"
        count = out.get(prefix + "n")
        if count is None:
            continue
        out[prefix + "boost_mean"] = out[prefix + "boost_sum"] / count if count else None
        out[prefix + "boost_fraction"] = out[prefix + "boost_n"] / count if count else None
    return out


class ICTPDV7(ICTPDV6):
    """Keep the v6 predictor and train-only quantiles. Reweight the normal margin."""

    def __init__(self, scales=(96, 160), k=16, mode="v7_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v7 mode: {mode}")
        super().__init__(scales=scales, k=k)
        self.mode = mode

    def teacher_evidence(self, t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode=None):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ICTPD v7 mode: {mode}")
        anchor, loss, stats, evidence = super().teacher_evidence(
            t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode="v6_full"
        )
        return anchor, loss, {"i7_" + key[3:]: value for key, value in stats.items()}, evidence

    @staticmethod
    @torch.no_grad()
    def _image_maps(mask, evidence, conflicts):
        mask = _as_mask(mask)
        hw = mask.shape[-2:]
        b = mask.shape[0]
        total = torch.zeros((b, 2 if conflicts else 3, *hw), device=mask.device)
        norm = torch.zeros_like(total[:, :1])
        for scale in evidence["scales"]:
            if not scale["active"]:
                continue
            C, V, N = (scale[key].float() for key in ("C", "V", "N"))
            valid = F.adaptive_avg_pool2d((mask != 255).float()[:, None], C.shape[-2:]) > 0.5
            # Rectify on the native grid, before averaging opposing views/scales.
            if conflicts:
                maps = torch.cat((F.relu(C - V - N), F.relu(V - C - N)), 1)
            else:
                maps = torch.cat((C, V, N), 1)
            total += _upsample_to(maps * valid, hw)
            norm += _upsample_to(valid.float(), hw)
        result = total / norm.clamp_min(1e-8)
        return (result * (mask != 255)[:, None]).split(1, dim=1)

    def conflict_maps(self, mask, evidence):
        """Return detached d_fg and d_bg, each with shape (B,1,H,W)."""
        return self._image_maps(mask, evidence, conflicts=True)

    def evidence_maps(self, mask, evidence):
        return self._image_maps(mask, evidence, conflicts=False)

    def student_loss(self, main, mask, evidence, mode=None, *, return_boost=False):
        if mode is not None and mode != self.mode:
            raise ValueError(f"unknown ICTPD v7 mode: {mode}")
        m = _margin(main)[:, 0]
        mask = _as_mask(mask)
        y = mask == 1
        with torch.no_grad():
            d_fg, d_bg = self.conflict_maps(mask, evidence)
            inside = interior_mask(y)
            near = dilate(y[:, None], BG_RADIUS)[:, 0]
            h0 = (mask == 0) & ~near & (m > -H_MARGIN)
            h1 = y & (m < H_MARGIN)
            pred = m > 0
            fn, fp = h1 & ~pred, h0 & pred
            boost = (fn & inside) * d_fg[:, 0] + fp * d_bg[:, 0]
            w0, w1 = h0 * (1 + boost), h1 * (1 + boost)
            mass0, mass1 = w0.sum(), w1.sum()
            coef = 0.5 * (w0 / mass0.clamp_min(1) + w1 / mass1.clamp_min(1))
            grad = coef * torch.sigmoid(torch.where(y, -m, m))
            stats = {
                "i7_no_reference_n": int(not any(s["active"] for s in evidence["scales"])),
                "i7_H0_n": h0.sum(), "i7_H1_n": h1.sum(),
                "i7_H0_mass": mass0, "i7_H1_mass": mass1,
                "i7_H0_empty": (mass0 == 0).float(), "i7_H1_empty": (mass1 == 0).float(),
            }
            regions = (fn & inside, fn & ~inside, h1 & pred, fp, h0 & ~pred)
            for name, region in zip(REGIONS, regions):
                n = region.sum()
                inc = (region * boost).sum()
                boosted = (region & (boost > 0)).sum()
                stats.update({
                    f"i7_{name}_n": n,
                    f"i7_{name}_boost_n": boosted,
                    f"i7_{name}_boost_sum": inc,
                    f"i7_{name}_boost_mean": inc / n.clamp_min(1),
                    f"i7_{name}_boost_fraction": boosted / n.clamp_min(1),
                    f"i7_{name}_weight_share": (region * coef).sum(),
                    f"i7_{name}_abs_margin_grad_sum": (region * grad).sum(),
                })
        loss = (coef * F.softplus(torch.where(y, -m, m))).sum()
        stats["i7_student"] = loss.detach()
        if return_boost:
            return loss, stats, boost > 0
        return loss, stats

    def summary(self):
        return dict(super().summary(), module="ICTPDV7", algorithm_version="ictpd-v7-conflict-1")
