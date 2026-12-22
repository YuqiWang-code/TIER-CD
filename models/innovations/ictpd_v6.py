"""ICTPD v6: batch-background-quantile evidence and the dedicated I6 student loss.

Run6 I6 keeps the two-scale (stride 8/16) prototype predictor and the existing
photometric view.  Teacher inputs are the clean pair and a same-position view
that only changes brightness/contrast/channel gains; both predict the SAME clean
image prototype targets.  ``self`` is the mean KL of each temporal prediction to
its own target, ``cross`` the mean KL after swapping targets, and
``e = cross - self``.

The reference is no longer a batch percentile rank nor validation-derived
centres.  For each scale, the clean-view excess error ``e0`` is collected on
cells that are entirely valid background and farther than 4 pixels from GT
foreground.  Epochs 5-9 only train the teacher and accumulate these values; from
epoch 10 on, each epoch uses the Q50/Q90 computed from the previous complete
training epoch (fixed within the epoch).

Reference bookkeeping keeps two sets of buffers:

* ``q50/q90/ref_valid/ref_epoch`` hold the *updated* raw quantiles produced by
  ``commit_epoch`` (they become active in the next epoch);
* ``used_q50/used_q90/used_ref_valid/used_ref_epoch`` hold the values actually
  used during the current epoch (snapshotted by ``begin_epoch`` at epoch start).

Checkpoints therefore carry both what the finished epoch used and what the next
epoch will use, and ``teacher_evidence`` only ever reads the ``used_*`` buffers.
Raw quantiles are kept for diagnostics; evidence uses ``l = max(0, Q50)``,
``u = Q90``.

Per scale, with l = max(0, Q50), u = Q90, and a scale inactive when there is no
valid background or ``u - l <= 1e-6``::

    a = clip((e0 - l) / (u - l), 0, 1)
    b = clip((e1 - l) / (u - l), 0, 1)
    c = exp(-(self0 + self1) / 2)
    C = c * (1-a) * (1-b)     # predictable in both views
    V = c * a * b             # extra difficulty in both views
    N = c * |a - b|           # sensitive to photometric intervention

Maps are bilinearly upsampled to the image grid and averaged over the two
scales (invalid positions zero).  The student loss on the normal main logits
(with margin ``m = logit1 - logit0``, valid pixels only) is::

    H0 = valid background farther than 4 px from GT foreground and m > -1
    H1 = valid GT foreground with m < 1
    L_I = 0.5 * A(H0, C * sp(m) + N * sp(m + 1))
        + 0.5 * A(H1, V * sp(-m))
    A(H, f) = sum(H * f) / max(1, sum(H))    (over the current batch)

``C/V/N`` are detached; ``m`` keeps gradients to the shared main network.
"""

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import cell_targets, wmean
from .ecsr import dilate
from .ictpd import ICTPD, _autocast_off, _match_size
from .ictpd_v2 import pair_errors
from .ictpd_v3 import PredictScaleV3, _as_mask, _proj_feature

MODES = ("v6_full",)
ALGORITHM_VERSION = "ictpd-v6-evidence-1"
BG_START = 5
BG_END = 60
EVIDENCE_START = 10
BG_RADIUS = 4
REF_MIN_GAP = 1e-6
H_MARGIN = 1.0


def needs_bank(mode: str) -> bool:
    if mode not in MODES:
        raise ValueError(f"unknown ICTPD v6 mode: {mode}")
    return True


def _margin(main: torch.Tensor) -> torch.Tensor:
    if main.dim() != 4 or main.shape[1] != 2:
        raise ValueError(f"main logits must be (B,2,H,W), got {tuple(main.shape)}")
    return main[:, 1:2].float() - main[:, 0:1].float()


def _upsample_to(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    return F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=False)


@torch.no_grad()
def background_cell_mask(mask: torch.Tensor, size: Tuple[int, int], radius: int = BG_RADIUS) -> torch.Tensor:
    """Cells whose whole support is valid background farther than ``radius`` from GT FG."""
    mask_t = _as_mask(mask)
    fg = mask_t == 1
    valid = mask_t != 255
    fg_near = dilate(fg.unsqueeze(1), radius)[:, 0]
    safe = valid & (~fg) & (~fg_near)
    cell = F.adaptive_avg_pool2d(safe.float().unsqueeze(1), size)
    return cell >= (1.0 - 1e-6)


class ICTPDV6(ICTPD):
    """Run6 I6 prototype-evidence teacher plus Q50/Q90 background reference."""

    def __init__(self, scales: Sequence[int] = (96, 160), k: int = 16, mode: str = "v6_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v6 mode: {mode}")
        if len(scales) != 2:
            raise ValueError(f"ICTPDV6 expects 2 scales, got {len(scales)}")
        super().__init__(scales=scales, k=k)
        self.mode = mode
        self.scales = nn.ModuleList([PredictScaleV3(c, k=k, mode="v3_full") for c in scales])
        # Reference buffers live under ``ictpd.`` so deploy_state_dict strips them and
        # training checkpoints carry them automatically (resumeable).
        self.register_buffer("q50", torch.zeros(len(scales), dtype=torch.float32))
        self.register_buffer("q90", torch.zeros(len(scales), dtype=torch.float32))
        self.register_buffer("ref_valid", torch.zeros(len(scales), dtype=torch.float32))
        self.register_buffer("ref_epoch", torch.full((len(scales),), -1, dtype=torch.long))
        self.register_buffer("used_q50", torch.zeros(len(scales), dtype=torch.float32))
        self.register_buffer("used_q90", torch.zeros(len(scales), dtype=torch.float32))
        self.register_buffer("used_ref_valid", torch.zeros(len(scales), dtype=torch.float32))
        self.register_buffer("used_ref_epoch", torch.full((len(scales),), -1, dtype=torch.long))
        # Per-epoch background accumulators (plain Python lists of CPU tensors).
        self._bg_values: List[List[torch.Tensor]] = [[], []]

    @torch.no_grad()
    def begin_epoch(self, epoch: Optional[int] = None) -> Dict[str, Any]:
        """Snapshot the currently active reference as the values used this epoch.

        The quantiles updated at the end of epoch ``e`` are reused for epoch
        ``e + 1``; copying them into ``used_*`` at epoch start makes the
        checkpoint for epoch ``e`` explicitly store both the used and the next
        reference state.
        """
        self.used_q50.copy_(self.q50)
        self.used_q90.copy_(self.q90)
        self.used_ref_valid.copy_(self.ref_valid)
        self.used_ref_epoch.copy_(self.ref_epoch)
        return self.reference_state()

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
            for nm, f in (("p2", p2f), ("ev1", ev1f), ("ev2", ev2f), ("g1", g1f), ("g2", g2f)):
                t = f[s]
                if tuple(t.shape) != tuple(ref.shape):
                    raise ValueError(
                        f"stage {s} {nm} shape {tuple(t.shape)} != p1 shape {tuple(ref.shape)}"
                    )
        return p1f, p2f, ev1f, ev2f, g1f, g2f, mask_t, batch

    # ------------------------------------------------------------------ reference
    @torch.no_grad()
    def _collect_background(
        self, ex0: torch.Tensor, mask_t: torch.Tensor, size: Tuple[int, int], scale: int
    ) -> Tuple[int, int]:
        """Append this batch's clean-view e0 on fully-background safe cells (CPU)."""
        eligible = background_cell_mask(mask_t, size)
        n = int(eligible.sum().item())
        if not self.training or n == 0:
            return 0, n
        values = ex0.detach().float()[eligible.expand_as(ex0)].cpu()
        self._bg_values[scale].append(values)
        return n, n

    def reset_accumulators(self):
        self._bg_values = [[], []]

    @torch.no_grad()
    def commit_epoch(self, epoch: int):
        """At the end of a complete epoch, rebuild Q50/Q90 from that epoch's cells.

        Epochs 5-9 train the teacher and accumulate; from epoch 10 the student uses
        the quantiles of the previous complete epoch (fixed within the epoch).
        A scale with no eligible background cells, or a degenerate gap, is marked
        inactive for the next epoch.
        """
        dev = self.q50.device
        for s in range(2):
            values = self._bg_values[s]
            self._bg_values[s] = []
            if epoch < BG_START or epoch >= BG_END:
                continue
            if not values:
                self.ref_valid[s] = 0.0
                continue
            allv = torch.cat(values)
            if allv.numel() == 0:
                self.ref_valid[s] = 0.0
                continue
            raw_lo = float(torch.quantile(allv.float(), 0.5).item())
            raw_hi = float(torch.quantile(allv.float(), 0.9).item())
            lo = max(0.0, raw_lo)
            hi = raw_hi
            self.q50[s] = torch.tensor(raw_lo, device=dev, dtype=self.q50.dtype)
            self.q90[s] = torch.tensor(raw_hi, device=dev, dtype=self.q90.dtype)
            self.ref_valid[s] = 1.0 if (hi - lo) > REF_MIN_GAP else 0.0
            self.ref_epoch[s] = int(epoch)
        return self.reference_state()

    def reference_state(self) -> Dict[str, Any]:
        raw_q50 = [float(v) for v in self.q50.detach().cpu().tolist()]
        raw_q90 = [float(v) for v in self.q90.detach().cpu().tolist()]
        used_raw_q50 = [float(v) for v in self.used_q50.detach().cpu().tolist()]
        used_raw_q90 = [float(v) for v in self.used_q90.detach().cpu().tolist()]
        return {
            # Raw empirical quantiles last committed (become active next epoch).
            "q50": raw_q50,
            "q90": raw_q90,
            "q50_eff": [max(0.0, v) for v in raw_q50],
            "q90_eff": raw_q90,
            "ref_valid": [float(v) for v in self.ref_valid.detach().cpu().tolist()],
            "ref_epoch": [int(v) for v in self.ref_epoch.detach().cpu().tolist()],
            # Values actually used during the current epoch.
            "used": {
                "q50": used_raw_q50,
                "q90": used_raw_q90,
                "q50_eff": [max(0.0, v) for v in used_raw_q50],
                "q90_eff": used_raw_q90,
                "ref_valid": [float(v) for v in self.used_ref_valid.detach().cpu().tolist()],
                "ref_epoch": [int(v) for v in self.used_ref_epoch.detach().cpu().tolist()],
            },
        }

    # ------------------------------------------------------------------ teacher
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, Any]]:
        """Train the predictor and return (anchor, teacher_loss, stats, evidence)."""
        resolved = self.mode if mode is None else mode
        if resolved not in MODES:
            raise ValueError(f"unknown ICTPD v6 mode: {resolved}")
        p1f, p2f, ev1f, ev2f, g1f, g2f, mask_t, _batch = self._validate_views(
            p1, p2, ev1, ev2, g1, g2, mask
        )
        device = p1f[0].device
        image_hw = (int(mask_t.shape[-2]), int(mask_t.shape[-1]))
        with _autocast_off(device):
            with torch.no_grad():
                targets = self._prototype_targets(t1.float(), t2.float())
            if len(targets) < 2:
                raise ValueError("prototype targets must cover 2 scales")
            teacher_terms: List[torch.Tensor] = []
            self_terms: List[torch.Tensor] = []
            cross_terms: List[torch.Tensor] = []
            scale_maps: List[Dict[str, Any]] = []
            stats: Dict[str, torch.Tensor] = {}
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
                a1s = g1f[s].detach().float()
                a2s = g2f[s].detach().float()
                e1 = ev1s.chunk(2, 1)[0]
                e2 = ev2s.chunk(2, 1)[0]
                a1 = a1s.chunk(2, 1)[0]
                a2 = a2s.chunk(2, 1)[0]
                predict = head.predict
                se0, ce0, ex0 = pair_errors(predict, e1, e2, q1, q2)
                se1, ce1, ex1 = pair_errors(predict, a1, a2, q1, q2)
                self_s = 0.5 * (wmean(se0, v) + wmean(se1, v))
                cross_s = 0.5 * (wmean(ce0, soft_s) + wmean(ce1, soft_s))
                teacher_s = 0.5 * (self_s + cross_s)
                teacher_terms.append(teacher_s)
                self_terms.append(self_s)
                cross_terms.append(cross_s)

                with torch.no_grad():
                    bg_n, _ = self._collect_background(ex0, mask_t, size, s)
                    e0 = ex0.detach().float()
                    e1m = ex1.detach().float()
                    raw_lo_t = self.used_q50[s].to(device=device, dtype=torch.float32)
                    raw_hi_t = self.used_q90[s].to(device=device, dtype=torch.float32)
                    raw_lo = float(raw_lo_t.item())
                    raw_hi = float(raw_hi_t.item())
                    lo = raw_lo_t.clamp_min(0.0)
                    hi = raw_hi_t
                    active = bool(float(self.used_ref_valid[s].item()) > 0.5) and float(hi - lo) > REF_MIN_GAP
                    valid_f = (v > 0.5).float()
                    width = (hi - lo).clamp_min(REF_MIN_GAP)
                    if active:
                        a = ((e0 - lo) / width).clamp(0.0, 1.0)
                        b = ((e1m - lo) / width).clamp(0.0, 1.0)
                    else:
                        a = torch.zeros_like(e0)
                        b = torch.zeros_like(e0)
                    c = torch.exp(-0.5 * (se0.detach().float() + se1.detach().float()))
                    C = c * (1.0 - a) * (1.0 - b)
                    V = c * a * b
                    N = c * (a - b).abs()
                    C = C * valid_f
                    V = V * valid_f
                    N = N * valid_f
                    scale_maps.append(
                        {"C": C.detach(), "V": V.detach(), "N": N.detach(), "active": active, "size": size}
                    )
                    valid_sum = v.sum().clamp_min(1.0)
                    stats[f"i6_scale{s}_bg_cells_n"] = torch.tensor(float(bg_n), device=device)
                    stats[f"i6_scale{s}_q50"] = torch.tensor(raw_lo, device=device)
                    stats[f"i6_scale{s}_q90"] = torch.tensor(raw_hi, device=device)
                    stats[f"i6_scale{s}_q50_raw"] = torch.tensor(raw_lo, device=device)
                    stats[f"i6_scale{s}_q90_raw"] = torch.tensor(raw_hi, device=device)
                    stats[f"i6_scale{s}_q50_eff"] = lo.detach()
                    stats[f"i6_scale{s}_q90_eff"] = hi.detach()
                    stats[f"i6_scale{s}_gap"] = (hi - lo).detach()
                    stats[f"i6_scale{s}_ref_valid"] = torch.tensor(1.0 if active else 0.0, device=device)
                    stats[f"i6_scale{s}_ref_epoch"] = self.used_ref_epoch[s].to(device=device).float()
                    stats[f"i6_scale{s}_e0_mean"] = ((e0.abs() * v).sum() / valid_sum).detach()
                    stats[f"i6_scale{s}_e1_mean"] = ((e1m.abs() * v).sum() / valid_sum).detach()
                    stats[f"i6_scale{s}_a_mean"] = ((a * v).sum() / valid_sum).detach()
                    stats[f"i6_scale{s}_b_mean"] = ((b * v).sum() / valid_sum).detach()
                    stats[f"i6_scale{s}_c_mean"] = ((c * v).sum() / valid_sum).detach()
                    stats[f"i6_scale{s}_C_mean"] = ((C * v).sum() / valid_sum).detach()
                    stats[f"i6_scale{s}_V_mean"] = ((V * v).sum() / valid_sum).detach()
                    stats[f"i6_scale{s}_N_mean"] = ((N * v).sum() / valid_sum).detach()
            teacher_loss = 0.5 * (teacher_terms[0] + teacher_terms[1])
            evidence = {
                "scales": scale_maps,
                "image_hw": image_hw,
                "mode": resolved,
            }
            stats["i6_teacher"] = teacher_loss.detach()
            stats["i6_teacher_self"] = (0.5 * (self_terms[0] + self_terms[1])).detach()
            stats["i6_teacher_cross"] = (0.5 * (cross_terms[0] + cross_terms[1])).detach()
            for st in (0, 1):
                stats[f"i6_scale{st}_teacher"] = teacher_terms[st].detach()
            anchor = p1f[0].sum() * 0.0 + p2f[0].sum() * 0.0
            return anchor, teacher_loss, stats, evidence

    # ------------------------------------------------------------------ student
    def evidence_maps(
        self, mask: torch.Tensor, evidence: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Average C/V/N over the two scales on the image grid (invalid cells zero)."""
        mask_t = _as_mask(mask)
        image_hw = (int(mask_t.shape[-2]), int(mask_t.shape[-1]))
        batch = int(mask_t.shape[0])
        device = mask_t.device
        scales = evidence.get("scales") if isinstance(evidence, dict) else None
        if not scales:
            z = torch.zeros((batch, 1, image_hw[0], image_hw[1]), device=device)
            return z, z.clone(), z.clone()
        totals = []
        for key in ("C", "V", "N"):
            acc = None
            for item in scales:
                if not item.get("active", False):
                    continue
                m = item[key].detach().float().to(device)
                m = _upsample_to(m, image_hw)
                acc = m if acc is None else acc + m
            if acc is None:
                acc = torch.zeros((batch, 1, image_hw[0], image_hw[1]), device=device)
            totals.append(acc / float(len(scales)))
        return totals[0], totals[1], totals[2]

    def student_loss(
        self,
        main: torch.Tensor,
        mask: torch.Tensor,
        evidence: Dict[str, Any],
        mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """L_I on the normal main logits; evidence is detached, m keeps gradients."""
        resolved = self.mode if mode is None else mode
        if resolved not in MODES:
            raise ValueError(f"unknown ICTPD v6 mode: {resolved}")
        mask_t = _as_mask(mask).to(main.device)
        m = _margin(main)[:, 0]  # (B,H,W)
        C, V, N = self.evidence_maps(mask_t, evidence)
        C = C[:, 0].detach()
        V = V[:, 0].detach()
        N = N[:, 0].detach()
        valid = mask_t != 255
        y = mask_t == 1
        near_fg = dilate(y.unsqueeze(1), BG_RADIUS)[:, 0]
        H0 = valid & (~y) & (~near_fg) & (m.detach() > -H_MARGIN)
        H1 = valid & y & (m.detach() < H_MARGIN)
        h0 = H0.float()
        h1 = H1.float()
        sp_pos = F.softplus(m)
        sp_shift = F.softplus(m + H_MARGIN)
        sp_neg = F.softplus(-m)
        # Keep m in the graph even when an H mask is empty.
        num0 = (h0 * (C * sp_pos + N * sp_shift)).sum()
        num1 = (h1 * (V * sp_neg)).sum()
        a0 = num0 / h0.sum().clamp_min(1.0)
        a1 = num1 / h1.sum().clamp_min(1.0)
        loss = 0.5 * a0 + 0.5 * a1
        with torch.no_grad():
            den0 = h0.sum().clamp_min(1.0)
            den1 = h1.sum().clamp_min(1.0)
            eq_a0 = (h0 * sp_pos.detach()).sum() / den0
            eq_a1 = (h1 * sp_neg.detach()).sum() / den1
            eq_shift0 = (h0 * sp_shift.detach()).sum() / den0
            w_a0 = a0.detach()
            w_a1 = a1.detach()
            stats = {
                "i6_student": loss.detach(),
                "i6_H0_n": h0.sum(),
                "i6_H1_n": h1.sum(),
                "i6_H0_C_mean": (h0 * C).sum() / den0,
                "i6_H0_V_mean": (h0 * V).sum() / den0,
                "i6_H0_N_mean": (h0 * N).sum() / den0,
                "i6_H0_sp_m_mean": (h0 * sp_pos.detach()).sum() / den0,
                "i6_H0_sp_shift_mean": (h0 * sp_shift.detach()).sum() / den0,
                "i6_H0_equal_loss": eq_a0,
                "i6_H0_weighted_loss": w_a0,
                "i6_H0_weight_C_mean": (h0 * C).sum() / den0,
                "i6_H0_weight_N_mean": (h0 * N).sum() / den0,
                "i6_H1_C_mean": (h1 * C).sum() / den1,
                "i6_H1_V_mean": (h1 * V).sum() / den1,
                "i6_H1_N_mean": (h1 * N).sum() / den1,
                "i6_H1_sp_neg_m_mean": (h1 * sp_neg.detach()).sum() / den1,
                "i6_H1_equal_loss": eq_a1,
                "i6_H1_weighted_loss": w_a1,
                "i6_H1_weight_V_mean": (h1 * V).sum() / den1,
                "i6_equal_loss": 0.5 * eq_a0 + 0.5 * eq_a1,
                "i6_weighted_loss": loss.detach(),
                "i6_equal_shift_term": eq_shift0,
                "i6_a0": a0.detach(),
                "i6_a1": a1.detach(),
            }
        return loss, stats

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
        _, _, stats, evidence = self.teacher_evidence(
            t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode=mode
        )
        scalars = {k: float(v.detach().float()) for k, v in stats.items() if torch.is_tensor(v)}
        C, V, N = self.evidence_maps(mask, evidence)
        return {"scalars": scalars, "evidence": {"C": C, "V": V, "N": N}}

    def summary(self) -> Dict[str, Any]:
        return {
            "module": "ICTPDV6",
            "mode": self.mode,
            "algorithm_version": ALGORITHM_VERSION,
            "scales": [s.channels for s in self.scales],
            "k": self.k,
            "bg_start": BG_START,
            "bg_end": BG_END,
            "evidence_start": EVIDENCE_START,
            "bg_radius": BG_RADIUS,
            "quantiles": [0.5, 0.9],
        }
