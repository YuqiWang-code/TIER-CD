"""ICTPD v2: calibrated evidence-gated predictability disentanglement (Run2).

Training-only auxiliary mechanism for ``v1_tier`` Run2.  It keeps the fixed
prototype reference encoder / bank of :mod:`models.innovations.ictpd` and
replaces the Run1 heads with the Run2 definitions from the audit spec:

* ``L_I2 = .35 L_pred + .15 L_common + .25 L_rank + .10 L_inv + .50 L_evidence``
  averaged over the two projected scales (stage2 96ch/stride 8, stage3
  160ch/stride 16).
* Evidence gates are computed only from clean_eval / aug_eval calibrated
  errors (never from train-BN errors) and are detached.
* ``v2_full``: predictor + calibrated evidence gates + all loss terms.
* ``v2_no_pred``: GT-only control.  No reference encoder, bank buffers or
  predictor parameters are constructed; ``pred = 0`` and gates are the GT
  stable/changed cells with ``r = 1``.
* ``v2_no_interv``: no photometric intervention; the model passes ``g1=ev1``
  and ``g2=ev2``; ``L_inv`` is exactly zero and the aug branch is not used.
* ``v2_match``: same predictor/teacher as ``v2_full`` but gates are moved to
  uniformly sampled GT stable/changed cells with the full gate's per-image
  per-class counts and permuted reliability weights (uses ``generator``).

All arithmetic is FP32; the module disables autocast internally and casts its
inputs to ``.float()``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import cell_targets, wmean
from .ictpd import (
    ICTPD,
    _autocast_off,
    _match_size,
    cosdist,
    kl_map,
)

MODES = ("v2_full", "v2_no_pred", "v2_no_interv", "v2_match")
STAGES = ("stage2", "stage3")
FLOAT_STATS = ("pred", "common", "rank", "inv", "evidence")
COUNT_STATS = ("stable_n", "changed_n", "gs_n", "gc_n")
EXCESS_STATS = ("excess_stable_sum", "excess_changed_sum")

#: Modes that need the frozen reference encoder and the prototype bank.
_BANK_MODES = ("full", "no_pred", "no_interv", "v2_full", "v2_no_interv", "v2_match")
#: Modes that must not construct/use reference, bank or predictor.
_NO_BANK_MODES = ("off", "v2_no_pred")


def needs_bank(mode):
    """Whether ``mode`` needs the prototype bank / reference encoder.

    True for ``full/no_pred/no_interv/v2_full/v2_no_interv/v2_match``; False
    for ``off`` and ``v2_no_pred``.  Unknown modes raise ``ValueError``.
    """
    if mode in _BANK_MODES:
        return True
    if mode in _NO_BANK_MODES:
        return False
    raise ValueError(f"unknown ICTPD mode: {mode}")


def pair_errors(predict, c1, c2, q1, q2):
    """Self / cross prototype-prediction errors and their signed excess.

    ``se = .5*(KL(q1||h(c1)) + KL(q2||h(c2)))``,
    ``ce = .5*(KL(q2||h(c1)) + KL(q1||h(c2)))``,
    ``excess = ce - se`` (signed; positive means cross-frame prediction is
    harder than same-frame prediction).  Inputs are cast to FP32.
    """
    with _autocast_off(c1.device if torch.is_tensor(c1) else c1[0].device):
        l1 = predict(c1.float())
        l2 = predict(c2.float())
        se = 0.5 * (kl_map(l1, q1) + kl_map(l2, q2))
        ce = 0.5 * (kl_map(l1, q2) + kl_map(l2, q1))
        return se, ce, ce - se


def covered_mean(loss, gate, base, reliability=None):
    """Weighted mean over ``gate`` with the denominator given by ``base``.

    The reliability weight is detached; empty gates return 0 while staying
    connected to ``loss`` so backward never breaks on empty selections.
    """
    w = gate.float()
    if reliability is not None:
        w = w * reliability.detach().float()
    return (loss.float() * w).sum() / base.float().sum().clamp_min(1.0)


def evidence_gates(se, excess, se_aug, excess_aug, stable, changed, mode):
    """Detached reliability and reliable evidence gates (spec thresholds).

    ``r = exp(-|excess_aug - excess| / .5)``; ``good = (r >= .7) & (se <= 1) &
    (se_aug <= 1)``.  ``gs = stable & good & |excess| <= .1 & |excess_aug| <=
    .1`` and ``gc = changed & good & excess >= .2 & excess_aug >= .2``.

    ``v2_no_pred`` returns the GT gates ``(stable, changed, ones)``.
    ``v2_no_interv`` calibrates with clean errors only (aug := clean).
    """
    with torch.no_grad():
        if mode == "v2_no_pred":
            # GT-only control: no prototype-based selection.
            return stable, changed, torch.ones_like(excess)
        if mode == "v2_no_interv":
            se_aug, excess_aug = se, excess
        r = torch.exp(-(excess_aug - excess).abs() / 0.5)
        good = (r >= 0.7) & (se <= 1.0) & (se_aug <= 1.0)
        gs = stable & good & (excess.abs() <= 0.1) & (excess_aug.abs() <= 0.1)
        gc = changed & good & (excess >= 0.2) & (excess_aug >= 0.2)
    return gs, gc, r


# --------------------------------------------------------------------------- RNG


def _rand(shape, generator, device):
    """Uniform draws from ``generator`` (or the global stream) moved to ``device``."""
    draw = torch.device(device) if generator is None else generator.device
    out = torch.rand(shape, generator=generator, device=draw)
    if out.device != torch.device(device):
        out = out.to(device=device)
    return out


def _randperm(n, generator, device):
    """Random permutation of ``range(n)`` from ``generator`` moved to ``device``."""
    draw = torch.device(device) if generator is None else generator.device
    out = torch.randperm(int(n), generator=generator, device=draw)
    if out.device != torch.device(device):
        out = out.to(device=device)
    return out


def _sample_from_mask(mask, counts, generator):
    """Sample ``counts[i]`` cells per image uniformly from bool ``mask``.

    ``mask`` is ``(B, 1, h, w)``; ``counts`` is a per-image count tensor or
    sequence.  ``k = 0`` yields an empty selection; ``k >= available`` selects
    every available cell.  Deterministic for a given generator state.
    """
    b = mask.shape[0]
    out = torch.zeros_like(mask)
    flat_mask = mask.reshape(b, -1)
    flat_out = out.view(b, -1)
    if torch.is_tensor(counts):
        counts = counts.reshape(-1).tolist()
    for i in range(b):
        k = int(counts[i])
        if k <= 0:
            continue
        idx = flat_mask[i].nonzero(as_tuple=False).flatten()
        n = idx.numel()
        if n == 0:
            continue
        if k >= n:
            sel = idx
        else:
            scores = _rand((n,), generator, mask.device)
            sel = idx[scores.topk(k).indices]
        flat_out[i, sel] = True
    return out


def _match_gates(gs_full, gc_full, r_full, stable, changed, generator=None):
    """Match full-gate counts per image/class and permute the r weights.

    For each image, ``k_s = gs_full[i].sum()`` (and ``k_c`` for changed) cells
    are sampled without replacement from ``stable`` (resp. ``changed``).  The
    ``r_full`` values on the full gate cells are randomly permuted (per image
    and class) and assigned to the sampled cells; all other weights are zero.
    """
    b = r_full.shape[0]
    counts_s = gs_full.reshape(b, -1).sum(1)
    counts_c = gc_full.reshape(b, -1).sum(1)
    gs = _sample_from_mask(stable, counts_s, generator)
    gc = _sample_from_mask(changed, counts_c, generator)
    r_matched = torch.zeros_like(r_full)
    r_flat = r_matched.view(b, -1)
    r_full_flat = r_full.reshape(b, -1)
    full_flat = (gs_full.reshape(b, -1), gc_full.reshape(b, -1))
    matched_flat = (gs.view(b, -1), gc.view(b, -1))
    counts = (counts_s.tolist(), counts_c.tolist())
    for i in range(b):
        for which in (0, 1):
            k = int(counts[which][i])
            if k <= 0:
                continue
            vals = r_full_flat[i][full_flat[which][i]]
            if vals.numel() != k:
                k = min(k, int(vals.numel()))
                vals = vals[:k]
            if k <= 0:
                continue
            perm = _randperm(k, generator, r_full.device)
            sel = matched_flat[which][i].nonzero(as_tuple=False).flatten()[:k]
            r_flat[i, sel] = vals[perm]
    return gs, gc, r_matched


# --------------------------------------------------------------------------- head


class PredictScaleV2(nn.Module):
    """Run2 conditional prototype predictor + evidence-gated loss for one scale.

    The predictor is exactly ``Conv2d(c, c, 3, padding=1, groups=c) ->
    Conv2d(c, 32, 1) -> GELU -> Conv2d(32, k, 1)`` with ``c = channels // 2``;
    there is no extra read head.  For ``mode='v2_no_pred'`` ``self.predict`` is
    not constructed at all (zero parameters).

    ``forward(p1, p2, ev1, ev2, g1, g2, q1, q2, mask, main, mode=None,
    generator=None)`` takes per-scale feature tensors; ``p1/p2`` are clean
    train-BN projected features, ``ev1/ev2`` detached clean_eval features,
    ``g1/g2`` aug_eval features (equal to ``ev1/ev2`` / unused for
    ``v2_no_interv``) and ``q1/q2`` fixed detached prototype targets (``None``
    for ``v2_no_pred``).  Returns ``(loss, stats)``.
    """

    def __init__(self, channels, k=16, mode="v2_full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v2 mode: {mode}")
        if channels % 2:
            raise ValueError(f"channels must be even for the common/change split, got {channels}")
        self.channels = int(channels)
        self.k = int(k)
        self.mode = mode
        c = self.channels // 2
        if mode != "v2_no_pred":
            self.predict = nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, groups=c),
                nn.Conv2d(c, 32, 1),
                nn.GELU(),
                nn.Conv2d(32, self.k, 1),
            )

    def forward(self, p1, p2, ev1, ev2, g1, g2, q1, q2, mask, main, mode=None, generator=None):
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v2 mode: {mode}")
        if mode != "v2_no_pred" and not hasattr(self, "predict"):
            raise RuntimeError("PredictScaleV2 was built for v2_no_pred and has no predictor")
        with _autocast_off(p1.device):
            p1f = p1.float()
            p2f = p2.float()
            c1, z1 = p1f.chunk(2, 1)
            c2, z2 = p2f.chunk(2, 1)
            e1 = ev1.float().detach().chunk(2, 1)[0]
            e2 = ev2.float().detach().chunk(2, 1)[0]
            a1 = g1.float().chunk(2, 1)[0]
            a2 = g2.float().chunk(2, 1)[0]
            y, v = cell_targets(mask, p1f.shape[-2:])
            valid = v >= 0.99
            stable = valid & (y <= 0.05)
            changed = valid & (y >= 0.5)

            if mode == "v2_no_pred":
                zero = torch.zeros_like(y)
                pred = c1.sum() * 0.0
                se0 = ea0 = se1 = ea1 = zero
            else:
                se, ce, _ = pair_errors(self.predict, c1, c2, q1, q2)
                pred = 0.5 * wmean(se, valid.float()) + 0.5 * wmean(ce, stable.float())
                with torch.no_grad():
                    se0, _, ea0 = pair_errors(self.predict, e1, e2, q1, q2)
                    if mode == "v2_no_interv":
                        # No intervention: calibrate with the clean errors only.
                        se1, ea1 = se0, ea0
                    else:
                        se1, _, ea1 = pair_errors(
                            self.predict, a1.detach(), a2.detach(), q1, q2
                        )

            if mode == "v2_match":
                gs_full, gc_full, r_full = evidence_gates(
                    se0, ea0, se1, ea1, stable, changed, "v2_full"
                )
                gs, gc, r = _match_gates(gs_full, gc_full, r_full, stable, changed, generator)
            else:
                gs, gc, r = evidence_gates(se0, ea0, se1, ea1, stable, changed, mode)

            dc = cosdist(c1, c2)
            dz = cosdist(z1, z2)
            cm = covered_mean(dc, gs, stable, r)
            rank = covered_mean(F.relu(dz - dc - 0.1), gs, stable, r) + covered_mean(
                F.relu(0.2 + dc - dz), gc, changed, r
            )
            if mode == "v2_no_interv":
                # No intervention pass: L_inv is exactly zero and detached from g1/g2.
                inv = c1.sum() * 0.0
            else:
                inv = covered_mean(
                    0.5 * (cosdist(a1, e1) + cosdist(a2, e2)), gs, stable, r
                )

            margin = main[:, 1:2].float() - main[:, 0:1].float()
            m = F.adaptive_avg_pool2d(margin, p1f.shape[-2:])
            evidence = 0.5 * (
                covered_mean(F.softplus(m), gs, stable, r)
                + covered_mean(F.softplus(-m), gc, changed, r)
            )
            loss = 0.35 * pred + 0.15 * cm + 0.25 * rank + 0.10 * inv + 0.50 * evidence

            stats = {
                "i2_pred": pred.detach(),
                "i2_common": cm.detach(),
                "i2_rank": rank.detach(),
                "i2_inv": inv.detach(),
                "i2_evidence": evidence.detach(),
                "i2_stable_n": stable.sum(),
                "i2_changed_n": changed.sum(),
                "i2_gs_n": gs.sum(),
                "i2_gc_n": gc.sum(),
                "i2_excess_stable_sum": (ea0.float() * stable.float()).sum(),
                "i2_excess_changed_sum": (ea0.float() * changed.float()).sum(),
            }
            return loss, stats


# --------------------------------------------------------------------------- module


class ICTPDV2(ICTPD):
    """Two-scale Run2 ICTPD head.

    ``scales=(96, 160)``, ``k=16``, ``mode`` in :data:`MODES`.  For
    ``v2_no_pred`` no reference encoder, bank buffers or predictor parameters
    are constructed (``Model.parameters()`` is empty and there are no
    buffers).  For all other v2 modes the parent reference/bank initialization
    is reused and the Run1 heads are replaced by :class:`PredictScaleV2`
    (predictor parameter names ``scales.<n>.predict.*``).
    """

    def __init__(self, scales=(96, 160), k=16, mode="v2_full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v2 mode: {mode}")
        if len(scales) != 2:
            raise ValueError(f"ICTPDV2 expects two scales, got {len(scales)}")
        if mode == "v2_no_pred":
            nn.Module.__init__(self)
            self.k = int(k)
            self.mode = mode
            self.bank_meta = {}
            self.scales = nn.ModuleList(
                [PredictScaleV2(c, k=self.k, mode=mode) for c in scales]
            )
        else:
            super().__init__(scales=scales, k=k)
            self.mode = mode
            self.scales = nn.ModuleList(
                [PredictScaleV2(c, k=self.k, mode=mode) for c in scales]
            )

    def init_from_student(self, encoder_state_dict, bank_payload=None):
        """Initialize reference/bank provenance from the student encoder.

        ``v2_no_pred`` has neither reference nor bank: this is a no-op that
        returns ``{'source': 'none', 'bank_meta': {}}`` without inspecting the
        payload.  All other v2 modes delegate to :meth:`ICTPD.init_from_student`.
        """
        if self.mode == "v2_no_pred" or not hasattr(self, "reference") or not hasattr(self, "bank2"):
            return {"source": "none", "bank_meta": {}}
        return super().init_from_student(encoder_state_dict, bank_payload)

    def load_bank(self, payload):
        """Load prototype banks; no-op for ``v2_no_pred`` (no bank buffers)."""
        if self.mode == "v2_no_pred" or not hasattr(self, "bank2"):
            return None
        return super().load_bank(payload)

    def forward(self, t1, t2, p1, p2, ev1, ev2, g1, g2, mask, main, mode=None, generator=None):
        """Return ``(loss, stats)`` for the two scales.

        ``p1/p2`` are the full 4-level clean train-BN projected feature lists
        (indices 1 and 2 are stage2/stage3); ``ev1/ev2`` (clean_eval, detached)
        and ``g1/g2`` (aug_eval, or equal to ``ev1/ev2`` for ``v2_no_interv``)
        are 3-level lists whose indices 1 and 2 are stage2/stage3.
        ``t1/t2`` are raw images used only for the frozen reference targets
        under ``no_grad`` (never touched by ``v2_no_pred``).

        Stats keys: the eleven scale-averaged/summed keys
        ``i2_pred, i2_common, i2_rank, i2_inv, i2_evidence, i2_stable_n,
        i2_changed_n, i2_gs_n, i2_gc_n, i2_excess_stable_sum,
        i2_excess_changed_sum`` plus, for ``stage2``/``stage3``,
        ``i2_{stage}_{pred,common,rank,inv,evidence,stable_n,changed_n,gs_n,
        gc_n,excess_stable_sum,excess_changed_sum}``.  Float terms are averaged
        over scales; ``_n`` counts are int64 tensors summed over scales;
        ``_sum`` excess sums are FP32 tensors summed over scales.
        """
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v2 mode: {mode}")
        if len(self.scales) != 2:
            raise ValueError(f"ICTPDV2 expects two scales, got {len(self.scales)}")
        if mode != "v2_no_pred" and not hasattr(self, "reference"):
            raise RuntimeError("ICTPDV2 built for v2_no_pred has no reference/bank")
        for name, value in (("p1", p1), ("p2", p2)):
            if len(value) < 3:
                raise ValueError(f"{name} must be a projected feature list with >= 3 levels")
        for name, value in (("ev1", ev1), ("ev2", ev2), ("g1", g1), ("g2", g2)):
            if len(value) < 3:
                raise ValueError(f"{name} must be a projected feature list with >= 3 levels")

        device = p1[1].device
        with _autocast_off(device):
            targets = None
            if mode != "v2_no_pred":
                with torch.no_grad():
                    targets = self._prototype_targets(t1.float(), t2.float())
            total = None
            float_totals = {}
            count_totals = {}
            excess_totals = {}
            out = {}
            for scale_index, (stage, head) in enumerate(zip(STAGES, self.scales)):
                feature_index = scale_index + 1
                if targets is None:
                    q1 = q2 = None
                else:
                    q1, q2 = targets[scale_index]
                    size = p1[feature_index].shape[-2:]
                    q1 = _match_size(q1.float(), size)
                    q2 = _match_size(q2.float(), size)
                loss, stats = head(
                    p1[feature_index],
                    p2[feature_index],
                    ev1[feature_index],
                    ev2[feature_index],
                    g1[feature_index],
                    g2[feature_index],
                    q1,
                    q2,
                    mask,
                    main,
                    mode=mode,
                    generator=generator,
                )
                total = loss if total is None else total + loss
                for name in FLOAT_STATS:
                    value = stats[f"i2_{name}"].detach().float()
                    out[f"i2_{stage}_{name}"] = value
                    float_totals[name] = value if name not in float_totals else float_totals[name] + value
                for name in COUNT_STATS:
                    value = stats[f"i2_{name}"].to(torch.long)
                    out[f"i2_{stage}_{name}"] = value
                    count_totals[name] = value if name not in count_totals else count_totals[name] + value
                for name in EXCESS_STATS:
                    value = stats[f"i2_{name}"].detach().float()
                    out[f"i2_{stage}_{name}"] = value
                    excess_totals[name] = value if name not in excess_totals else excess_totals[name] + value
            n_scales = len(self.scales)
            for name in FLOAT_STATS:
                out[f"i2_{name}"] = float_totals[name] / n_scales
            for name in COUNT_STATS:
                out[f"i2_{name}"] = count_totals[name]
            for name in EXCESS_STATS:
                out[f"i2_{name}"] = excess_totals[name]
            return total / n_scales, out

    @torch.no_grad()
    def evidence_maps(self, t1, t2, p1, p2, ev1, ev2, g1, g2, mask, main, mode=None):
        """Per-scale evidence/calibration maps for ``tools/diagnose_v2.py``.

        Diagnostics entry point (no gradients, FP32).  Returns
        ``{'available': True, 'mode': mode, 'scales': {'stage2': {...},
        'stage3': {...}}}``.  Each per-scale dict contains:

        * FP32 ``(B, 1, h, w)`` maps: ``se, ce, excess`` (train-BN self/cross/
          excess from ``p1/p2``), ``se_eval, excess_eval`` (clean_eval from
          ``ev1/ev2``), ``se_aug, excess_aug`` (aug_eval from ``g1/g2``; equal
          to the eval maps for ``v2_no_interv``), ``r`` (reliability),
          ``dc, dz`` (cosine distances of common/change halves), ``margin``
          (pooled main logit margin) and ``evidence`` (main evidence map
          weighted by gate and r).
        * bool maps: ``stable, changed`` (GT cell classes) and ``gs, gc``
          (evidence gates for this mode; ``v2_match`` reports the full gates).
        * prototype targets ``q1, q2`` of shape ``(B, K, h, w)`` (all zeros
          for ``v2_no_pred``).
        * Python-float summaries: ``gate_coverage_stable,
          gate_coverage_changed, gate_precision_stable,
          gate_precision_changed, prototype_entropy`` (alias ``q_entropy``)
          and ``evidence_loss``.

        ``v2_no_pred`` reports ``available=True`` with zero predictor maps and
        GT gates (plus zeros for q).  For non-``v2_no_pred`` modes the model
        must have been built with the reference/bank/predictor.
        """
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD v2 mode: {mode}")
        if len(self.scales) != 2:
            raise ValueError(f"ICTPDV2 expects two scales, got {len(self.scales)}")
        if mode != "v2_no_pred" and not hasattr(self, "reference"):
            raise RuntimeError("ICTPDV2 built for v2_no_pred has no reference/bank")
        for name, value in (("p1", p1), ("p2", p2), ("ev1", ev1), ("ev2", ev2), ("g1", g1), ("g2", g2)):
            if len(value) < 3:
                raise ValueError(f"{name} must be a projected feature list with >= 3 levels")
        device = t1.device if torch.is_tensor(t1) else p1[1].device
        with _autocast_off(device):
            targets = None
            if mode != "v2_no_pred":
                targets = self._prototype_targets(t1.float(), t2.float())
            scales_out = {}
            for scale_index, (stage, head) in enumerate(zip(STAGES, self.scales)):
                feature_index = scale_index + 1
                p1f = p1[feature_index].float()
                p2f = p2[feature_index].float()
                size = p1f.shape[-2:]
                c1, z1 = p1f.chunk(2, 1)
                c2, z2 = p2f.chunk(2, 1)
                e1 = ev1[feature_index].float().detach().chunk(2, 1)[0]
                e2 = ev2[feature_index].float().detach().chunk(2, 1)[0]
                a1 = g1[feature_index].float().chunk(2, 1)[0]
                a2 = g2[feature_index].float().chunk(2, 1)[0]
                y, v = cell_targets(mask, size)
                valid = v >= 0.99
                stable = valid & (y <= 0.05)
                changed = valid & (y >= 0.5)
                b = p1f.shape[0]
                if mode == "v2_no_pred":
                    zero = torch.zeros_like(y, dtype=torch.float32)
                    se = ce = excess = zero
                    se_eval = excess_eval = zero
                    se_aug = excess_aug = zero
                    q1 = torch.zeros(b, self.k, size[0], size[1], device=p1f.device, dtype=torch.float32)
                    q2 = q1.clone()
                else:
                    predict = getattr(head, "predict", None)
                    if predict is None:
                        raise RuntimeError("PredictScaleV2 has no predictor for this mode")
                    q1, q2 = targets[scale_index]
                    q1 = _match_size(q1.float(), size).detach()
                    q2 = _match_size(q2.float(), size).detach()
                    se, ce, excess = pair_errors(predict, c1, c2, q1, q2)
                    se_eval, _, excess_eval = pair_errors(predict, e1, e2, q1, q2)
                    if mode == "v2_no_interv":
                        se_aug, excess_aug = se_eval, excess_eval
                    else:
                        se_aug, _, excess_aug = pair_errors(predict, a1, a2, q1, q2)
                gs, gc, r = evidence_gates(
                    se_eval, excess_eval, se_aug, excess_aug, stable, changed, mode
                )
                dc = cosdist(c1, c2)
                dz = cosdist(z1, z2)
                margin = main[:, 1:2].float() - main[:, 0:1].float()
                m = F.adaptive_avg_pool2d(margin, size)
                evidence_map = r * (F.softplus(m) * gs.float() + F.softplus(-m) * gc.float())
                evidence_loss = 0.5 * (
                    covered_mean(F.softplus(m), gs, stable, r)
                    + covered_mean(F.softplus(-m), gc, changed, r)
                )

                def _ratio(num, den):
                    return float(num.float() / den.float().clamp_min(1.0))

                if mode == "v2_no_pred":
                    entropy = 0.0
                else:
                    def _entropy(q):
                        q = q.float().clamp_min(1e-8)
                        return -(q * q.log()).sum(1).mean()

                    entropy = float(0.5 * (_entropy(q1) + _entropy(q2)))

                scales_out[stage] = {
                    "se": se.detach().float(),
                    "ce": ce.detach().float(),
                    "excess": excess.detach().float(),
                    "se_eval": se_eval.detach().float(),
                    "excess_eval": excess_eval.detach().float(),
                    "se_aug": se_aug.detach().float(),
                    "excess_aug": excess_aug.detach().float(),
                    "r": r.detach().float(),
                    "stable": stable,
                    "changed": changed,
                    "gs": gs,
                    "gc": gc,
                    "dc": dc.detach().float(),
                    "dz": dz.detach().float(),
                    "q1": q1.detach().float(),
                    "q2": q2.detach().float(),
                    "margin": m.detach().float(),
                    "evidence": evidence_map.detach().float(),
                    "evidence_loss": float(evidence_loss),
                    "gate_coverage_stable": _ratio(gs.sum(), stable.sum()),
                    "gate_coverage_changed": _ratio(gc.sum(), changed.sum()),
                    "gate_precision_stable": _ratio((gs & stable).sum(), gs.sum()),
                    "gate_precision_changed": _ratio((gc & changed).sum(), gc.sum()),
                    "prototype_entropy": entropy,
                    "q_entropy": entropy,
                }
            return {"available": True, "mode": mode, "scales": scales_out}


__all__ = [
    "MODES",
    "PredictScaleV2",
    "ICTPDV2",
    "needs_bank",
    "pair_errors",
    "covered_mean",
    "evidence_gates",
]
