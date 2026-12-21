"""ICTPD v5: cross-time prototype evidence weights for ECSR region supervision.

Run5 I5 keeps the two-scale prototype predictor from Run3 but removes the router
and the validation-centre statistics.  The predictor is trained from epoch 5 on
the clean-vs-photometric views; it only emits detached teacher evidence:

    self/cross errors -> e = cross - self
    r = percentile rank of clean e among valid cells of this batch/scale
    h = 1 - exp(-|e_aug - e_clean| / 0.5)
    c = exp(-0.5 * (self_clean + self_aug))
    q_FN = c * r * (1 - h)
    q_FP = c * (1 - r * (1 - h))

The two scales are bilinearly upsampled to the image grid and averaged.  The
resulting ``q_fn`` / ``q_fp`` maps are consumed by ``ECSR v5`` as pixel weights
``w = 0.5 + q``.  Modes:

* ``v5_full``      - teacher trains on clean + photometric views (h from views).
* ``v5_no_interv`` - control: clean view only, h := 0.
* ``v5_shuffle``   - same as v5_full, evidence shuffled inside ECSR windows.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import cell_targets, wmean
from .ictpd import ICTPD, _autocast_off, _match_size, photometric
from .ictpd_v2 import pair_errors
from .ictpd_v3 import PredictScaleV3, _as_mask, _proj_feature

MODES = ("v5_full", "v5_no_interv", "v5_shuffle")
ALGORITHM_VERSION = "ictpd-v5-evidence-1"
EVIDENCE_TEMP = 0.5


def needs_bank(mode: str) -> bool:
    if mode not in MODES:
        raise ValueError(f"unknown ICTPD v5 mode: {mode}")
    return True


def percentile_rank(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-batch percentile rank (0..1) over valid cells, average ranks on ties.

    ``values`` and ``valid`` have matching shape (B,1,H,W) (or (B,H,W)).
    Invalid entries receive 0.  With ``n`` valid values, the 0-based average
    rank is ``(count_less + count_greater) / 2`` and is divided by ``n - 1``;
    a single valid value gets 0.5.  Equal values all receive the same mid-rank.
    """
    if values.shape != valid.shape:
        raise ValueError(f"values {tuple(values.shape)} and valid {tuple(valid.shape)} differ")
    with torch.no_grad():
        flat = values.detach().float().reshape(-1)
        vm = valid.detach().reshape(-1) > 0.5
        vals = flat[vm]
        n = int(vals.numel())
        out = torch.zeros_like(flat)
        if n == 0:
            return out.view_as(values)
        if n == 1:
            out[vm] = 0.5
            return out.view_as(values)
        sorted_vals, _ = torch.sort(vals)
        vq = flat[vm]
        left = torch.searchsorted(sorted_vals, vq, right=False)
        right = torch.searchsorted(sorted_vals, vq, right=True)
        midrank = (left.float() + right.float() - 1.0) / 2.0
        rank = (midrank / float(n - 1)).clamp(0.0, 1.0)
        out[vm] = rank
        return out.view_as(values)


def _upsample_to(q: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if tuple(q.shape[-2:]) == tuple(size):
        return q
    return F.interpolate(q, size=tuple(size), mode="bilinear", align_corners=False)


class ICTPDV5(ICTPD):
    """Run5 I5: prototype-evidence teacher; no router, no centre statistics."""

    def __init__(self, scales: Sequence[int] = (96, 160), k: int = 16, mode: str = "v5_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v5 mode: {mode}")
        if len(scales) != 2:
            raise ValueError(f"ICTPDV5 expects 2 scales, got {len(scales)}")
        super().__init__(scales=scales, k=k)
        self.mode = mode
        self.scales = nn.ModuleList([PredictScaleV3(c, k=k, mode="v3_full") for c in scales])

    # ------------------------------------------------------------------ validation
    def _validate_views(
        self,
        p1: Sequence[torch.Tensor],
        p2: Sequence[torch.Tensor],
        ev1: Sequence[torch.Tensor],
        ev2: Sequence[torch.Tensor],
        g1: Optional[Sequence[torch.Tensor]],
        g2: Optional[Sequence[torch.Tensor]],
        mask: torch.Tensor,
    ):
        p1f = [_proj_feature(p1, s + 1, "p1") for s in range(2)]
        p2f = [_proj_feature(p2, s + 1, "p2") for s in range(2)]
        ev1f = [_proj_feature(ev1, s + 1, "ev1") for s in range(2)]
        ev2f = [_proj_feature(ev2, s + 1, "ev2") for s in range(2)]
        batch = int(p1f[0].shape[0])
        mask_t = _as_mask(mask)
        if int(mask_t.shape[0]) != batch:
            raise ValueError(f"mask batch {mask_t.shape[0]} != feature batch {batch}")
        for nm, f in (("p2", p2f), ("ev1", ev1f), ("ev2", ev2f)):
            if int(f[0].shape[0]) != batch:
                raise ValueError(f"{nm} batch {f[0].shape[0]} != {batch}")
        if self.mode == "v5_no_interv":
            g1f, g2f = ev1f, ev2f
        else:
            if g1 is None or g2 is None:
                raise ValueError(f"{self.mode} requires g1 and g2 teacher views")
            g1f = [_proj_feature(g1, s + 1, "g1") for s in range(2)]
            g2f = [_proj_feature(g2, s + 1, "g2") for s in range(2)]
            if int(g1f[0].shape[0]) != batch or int(g2f[0].shape[0]) != batch:
                raise ValueError("g1/g2 batch sizes differ from p1")
        for s in range(2):
            head = self.scales[s]
            ref = p1f[s]
            if ref.ndim != 4:
                raise ValueError(f"stage {s} projected features must be 4D, got {tuple(ref.shape)}")
            if int(ref.shape[1]) != head.channels:
                raise ValueError(
                    f"stage {s} expected {head.channels} channels, got {ref.shape[1]}"
                )
            for nm, f in (("p1", p1f), ("p2", p2f), ("ev1", ev1f), ("ev2", ev2f), ("g1", g1f), ("g2", g2f)):
                t = f[s]
                if tuple(t.shape) != tuple(ref.shape):
                    raise ValueError(
                        f"stage {s} {nm} shape {tuple(t.shape)} != p1 shape {tuple(ref.shape)}"
                    )
        return p1f, p2f, ev1f, ev2f, g1f, g2f, mask_t, batch

    # ------------------------------------------------------------------ evidence
    def teacher_evidence(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        p1: Sequence[torch.Tensor],
        p2: Sequence[torch.Tensor],
        ev1: Sequence[torch.Tensor],
        ev2: Sequence[torch.Tensor],
        g1: Optional[Sequence[torch.Tensor]],
        g2: Optional[Sequence[torch.Tensor]],
        mask: torch.Tensor,
        mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
        """Train the predictor and return ``(student_zero, teacher_loss, stats, evidence)``."""
        resolved = self.mode if mode is None else mode
        if resolved not in MODES:
            raise ValueError(f"unknown ICTPD v5 mode: {resolved}")
        old_mode = self.mode
        self.mode = resolved
        try:
            p1f, p2f, ev1f, ev2f, g1f, g2f, mask_t, batch = self._validate_views(
                p1, p2, ev1, ev2, g1, g2, mask
            )
        finally:
            self.mode = old_mode
        device = p1f[0].device
        image_hw = (int(mask_t.shape[-2]), int(mask_t.shape[-1]))

        with _autocast_off(device):
            with torch.no_grad():
                targets = self._prototype_targets(t1.float(), t2.float())
            if len(targets) < 2:
                raise ValueError("prototype targets must cover 2 scales")
            teacher_terms: List[torch.Tensor] = []
            q_fn_scales: List[torch.Tensor] = []
            q_fp_scales: List[torch.Tensor] = []
            stats: Dict[str, torch.Tensor] = {}
            self_terms: List[torch.Tensor] = []
            cross_terms: List[torch.Tensor] = []
            for s in range(2):
                head = self.scales[s]
                p1s = p1f[s].float()
                p2s = p2f[s].float()
                size = (int(p1s.shape[-2]), int(p1s.shape[-1]))
                y, v = cell_targets(mask_t, size)
                y = y.detach().float()
                v = v.detach().float()
                soft_s = v * (1.0 - y)
                q1, q2 = targets[s]
                q1 = _match_size(q1.detach().float(), size).detach()
                q2 = _match_size(q2.detach().float(), size).detach()
                ev1s = ev1f[s].detach().float()
                ev2s = ev2f[s].detach().float()
                e1 = ev1s.chunk(2, 1)[0]
                e2 = ev2s.chunk(2, 1)[0]
                predict = head.predict
                se0, ce0, ex0 = pair_errors(predict, e1, e2, q1, q2)
                if resolved == "v5_no_interv":
                    se1, ce1, ex1 = se0, ce0, ex0
                    teacher_self_s = wmean(se0, v)
                    teacher_cross_s = wmean(ce0, soft_s)
                else:
                    a1s = g1f[s].detach().float()
                    a2s = g2f[s].detach().float()
                    a1 = a1s.chunk(2, 1)[0]
                    a2 = a2s.chunk(2, 1)[0]
                    se1, ce1, ex1 = pair_errors(predict, a1, a2, q1, q2)
                    teacher_self_s = 0.5 * (wmean(se0, v) + wmean(se1, v))
                    teacher_cross_s = 0.5 * (wmean(ce0, soft_s) + wmean(ce1, soft_s))
                teacher_loss_s = 0.5 * (teacher_self_s + teacher_cross_s)
                teacher_terms.append(teacher_loss_s)
                self_terms.append(teacher_self_s)
                cross_terms.append(teacher_cross_s)

                with torch.no_grad():
                    e0 = ex0.detach().float()
                    e1m = ex1.detach().float()
                    r = percentile_rank(e0, v)
                    if resolved == "v5_no_interv":
                        h = torch.zeros_like(e0)
                    else:
                        h = 1.0 - torch.exp(-(e1m - e0).abs() / EVIDENCE_TEMP)
                    c = torch.exp(-0.5 * (se0.detach().float() + se1.detach().float()))
                    q_fn = (c * r * (1.0 - h)).clamp(0.0, 1.0)
                    q_fp = (c * (1.0 - r * (1.0 - h))).clamp(0.0, 1.0)
                    # Invalid cells carry no evidence (they never enter the region loss).
                    q_fn = q_fn * (v > 0.5).float()
                    q_fp = q_fp * (v > 0.5).float()
                    q_fn_scales.append(_upsample_to(q_fn, image_hw))
                    q_fp_scales.append(_upsample_to(q_fp, image_hw))
                    valid_sum = v.sum().clamp_min(1.0)
                    stats[f"i5_scale{s}_e_mean"] = ((e0.abs() * v).sum() / valid_sum).detach()
                    stats[f"i5_scale{s}_h_mean"] = ((h * v).sum() / valid_sum).detach()
                    stats[f"i5_scale{s}_c_mean"] = ((c * v).sum() / valid_sum).detach()
                    stats[f"i5_scale{s}_r_mean"] = ((r * v).sum() / valid_sum).detach()
                    stats[f"i5_scale{s}_q_fn_mean"] = ((q_fn * v).sum() / valid_sum).detach()
                    stats[f"i5_scale{s}_q_fp_mean"] = ((q_fp * v).sum() / valid_sum).detach()
                    stats[f"i5_scale{s}_valid_n"] = v.sum().detach()
            teacher_loss = 0.5 * (teacher_terms[0] + teacher_terms[1])
            q_fn = 0.5 * (q_fn_scales[0] + q_fn_scales[1])
            q_fp = 0.5 * (q_fp_scales[0] + q_fp_scales[1])
            evidence = {
                "q_fn": q_fn.detach(),
                "q_fp": q_fp.detach(),
                "shuffle": resolved == "v5_shuffle",
                "mode": resolved,
            }
            stats["i5_teacher"] = teacher_loss.detach()
            stats["i5_teacher_self"] = (0.5 * (self_terms[0] + self_terms[1])).detach()
            stats["i5_teacher_cross"] = (0.5 * (cross_terms[0] + cross_terms[1])).detach()
            for st in (0, 1):
                stats[f"i5_scale{st}_teacher"] = teacher_terms[st].detach()
            stats["i5_q_fn_mean"] = q_fn.mean().detach()
            stats["i5_q_fp_mean"] = q_fp.mean().detach()
            stats["i5_shuffle"] = torch.tensor(1.0 if resolved == "v5_shuffle" else 0.0)
            anchor = p1f[0].sum() * 0.0 + p2f[0].sum() * 0.0
            return anchor, teacher_loss, stats, evidence

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        p1: Sequence[torch.Tensor],
        p2: Sequence[torch.Tensor],
        ev1: Sequence[torch.Tensor],
        ev2: Sequence[torch.Tensor],
        g1: Optional[Sequence[torch.Tensor]],
        g2: Optional[Sequence[torch.Tensor]],
        router_g: Any,
        mask: torch.Tensor,
        main: torch.Tensor,
        mode: Optional[str] = None,
        generator: Optional[torch.Generator] = None,
        return_evidence: bool = False,
    ):
        """Return ``(student_zero, teacher_loss, stats[, evidence])`` for I5."""
        anchor, teacher_loss, stats, evidence = self.teacher_evidence(
            t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode=mode
        )
        if return_evidence:
            return anchor, teacher_loss, stats, evidence
        return anchor, teacher_loss, stats

    @torch.no_grad()
    def diagnose_batch(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        p1: Sequence[torch.Tensor],
        p2: Sequence[torch.Tensor],
        ev1: Sequence[torch.Tensor],
        ev2: Sequence[torch.Tensor],
        g1: Optional[Sequence[torch.Tensor]],
        g2: Optional[Sequence[torch.Tensor]],
        mask: torch.Tensor,
        mode: Optional[str] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Scalar teacher-evidence diagnostics for the fixed validation view."""
        resolved = self.mode if mode is None else mode
        _, _, stats, _ = self.forward(
            t1, t2, p1, p2, ev1, ev2, g1, g2, None, mask, None,
            mode=resolved, generator=generator, return_evidence=True,
        )
        scalars = {k: float(v.detach().float()) for k, v in stats.items() if torch.is_tensor(v)}
        return {"scalars": scalars, "series": {}}

    def summary(self) -> Dict[str, Any]:
        return {
            "module": "ICTPDV5",
            "mode": self.mode,
            "algorithm_version": ALGORITHM_VERSION,
            "scales": [s.channels for s in self.scales],
            "k": self.k,
            "evidence_temp": EVIDENCE_TEMP,
        }
