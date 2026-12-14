"""ICTPD: Intervention-aware Cross-Temporal Predictability Disentanglement.

Training-only auxiliary mechanism for ``v1_tier``.  On the projected features at
stride 8/16 it splits each scale into a common half and a change half (no new
deployment channel), predicts the *other* time step's fixed prototype
distribution from the common half, observes the same quantity under a small
photometric intervention, and reads a soft change map from the change half.

The prototype anchors are built once by ``tools/build_ictpd_bank.py`` from a
frozen ImageNet MobileNetV2 reference encoder.  That reference is created here
without pretrained weights and is filled from the student encoder on the first
fresh training run (``ICTPD.init_from_student``).  ``models/model.py`` constructs
this module only for ``ictpd_mode != 'off'``; deployment strips ``ictpd.*``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..backbones.mobilenetv2 import MobileNetV2Encoder
from .common import cell_targets, wmean

#: Softmax temperature of the prototype target distribution (spec 3.3).
BANK_TEMPERATURE = 0.10
#: Projected feature-list index -> raw reference-encoder channel count.
BANK_SPECS = (("bank2", 1, 32), ("bank3", 2, 96))
MODES = ("full", "no_pred", "no_interv")


def _autocast_off(device):
    """Context manager disabling autocast for the FP32 auxiliary maths."""
    return torch.autocast(device_type=torch.device(device).type, enabled=False)


def _uniform(batch, channels, lo, hi, generator, device, dtype):
    """Draw ``[batch, channels, 1, 1]`` uniform factors from ``generator``.

    The generator may live on a different device than the image (the engine
    allocates a CUDA generator); draws happen on the generator device and are
    moved afterwards, which keeps ``photometric`` usable on CPU-only setups.
    """
    draw_device = device if generator is None else generator.device
    noise = torch.rand(batch, channels, 1, 1, generator=generator, device=draw_device, dtype=torch.float32)
    if noise.device != torch.device(device) or noise.dtype != dtype:
        noise = noise.to(device=device, dtype=dtype)
    return noise * (hi - lo) + lo


def photometric(x, generator=None):
    """Apply a geometry-preserving photometric intervention to normalized RGB.

    Per image: brightness in ``[-0.04, 0.04]`` (additive), contrast in
    ``[0.90, 1.10]`` around the image mean, and a per-channel gain in
    ``[0.95, 1.05]``.  Values are de-normalized with the ImageNet mean/std,
    clipped to ``[0, 1]`` and re-normalized.  Only pixel values change, so the
    spatial layout (and therefore every cell/label assignment) is identical.
    """
    x = x.float()
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rgb = x * std + mean
    batch = rgb.shape[0]
    bright = _uniform(batch, 1, -0.04, 0.04, generator, rgb.device, rgb.dtype)
    contrast = _uniform(batch, 1, 0.90, 1.10, generator, rgb.device, rgb.dtype)
    gain = _uniform(batch, 3, 0.95, 1.05, generator, rgb.device, rgb.dtype)
    center = rgb.mean(dim=(2, 3), keepdim=True)
    rgb = ((rgb - center) * contrast + center + bright) * gain
    return (rgb.clamp(0.0, 1.0) - mean) / std


def kl_map(logits, q):
    """Per-cell ``KL(q || softmax(logits))`` for a detached prototype target."""
    q = q.float()
    logq = q.clamp_min(1e-8).log()
    return (q * (logq - logits.float().log_softmax(1))).sum(1, keepdim=True).clamp_min(0.0)


def cosdist(a, b):
    """Per-cell cosine distance in ``[0, 2]`` between two feature maps."""
    return (1.0 - F.cosine_similarity(a.float(), b.float(), dim=1, eps=1e-6)).unsqueeze(1)


def balanced_bce(logit, y, valid, wp, wn):
    """Soft-target BCE with class-balanced foreground/background normalisation.

    ``y`` is the fractional foreground coverage of a cell and ``valid`` the
    valid fraction (0/1/255 masks are already pooled into those fractions).  An
    absent class contributes zero instead of shrinking the loss.
    """
    a, b = valid * y, valid * (1.0 - y)
    lp = wmean(F.softplus(-logit), a * wp)
    ln = wmean(F.softplus(logit), b * wn)
    count = (a.sum() > 0).float() + (b.sum() > 0).float()
    return (lp + ln) / count.clamp_min(1.0)


def prototype_q(feat, bank):
    """Cosine prototype assignment ``q = softmax(<normalize(f), normalize(bank)> / T)``.

    ``feat`` is ``B x C x H x W`` raw reference-encoder features, ``bank`` is
    ``K x C``.  The result is ``B x K x H x W`` and always detached: the anchors
    and the target distribution are fixed, only the student features learn.
    """
    feat = F.normalize(feat.float(), dim=1, eps=1e-6)
    bank = F.normalize(bank.float(), dim=1, eps=1e-6)
    return (F.conv2d(feat, bank[:, :, None, None]) / BANK_TEMPERATURE).softmax(1).detach()


class PredictScale(nn.Module):
    """Conditional prototype predictor + change readout for one projected scale.

    ``p1/p2`` are clean projected features, ``g1/g2`` the same features from the
    photometric-intervention pass, ``q1/q2`` the fixed prototype targets of the
    two time steps.  ``mode`` follows the spec: ``full`` trains everything,
    ``no_pred`` zeroes the prediction term and the surprise weights, and
    ``no_interv`` keeps the prediction but zeroes the intervention/invariance
    terms.
    """

    def __init__(self, channels, k=16):
        super().__init__()
        if channels % 2:
            raise ValueError(f"channels must be even for the common/change split, got {channels}")
        c = channels // 2
        self.channels = int(channels)
        self.k = int(k)
        self.predict = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c),
            nn.Conv2d(c, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, self.k, 1),
        )
        self.read = nn.Conv2d(c, 1, 1)

    def forward(self, p1, p2, g1, g2, q1, q2, mask, mode="full"):
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD mode: {mode}")
        with _autocast_off(p1.device):
            p1, p2, g1, g2 = p1.float(), p2.float(), g1.float(), g2.float()
            c1, z1 = p1.chunk(2, 1)
            c2, z2 = p2.chunk(2, 1)
            cg1, zg1 = g1.chunk(2, 1)
            cg2, zg2 = g2.chunk(2, 1)
            y, v = cell_targets(mask, p1.shape[-2:])
            stable = ((y <= 0.05) & (v >= 0.99)).float()

            e = 0.5 * (kl_map(self.predict(c1), q2) + kl_map(self.predict(c2), q1))
            eg = 0.5 * (kl_map(self.predict(cg1), q2) + kl_map(self.predict(cg2), q1))
            # Surprise and reliability only reweight examples; never let the
            # model lower its loss by manipulating them.
            s = (-torch.expm1(-e.detach())).clamp(0.0, 1.0)
            reliability = torch.exp(-(eg.detach() - e.detach()).abs())

            pred = wmean(0.5 * (e + eg), stable)
            common = wmean(cosdist(c1, c2), stable)
            if mode == "no_pred":
                pred = pred * 0.0
                wp, wn = torch.ones_like(s), torch.ones_like(s)
            elif mode == "no_interv":
                pred = wmean(e, stable)
                wp, wn = 1.0 + 0.5 * s, 1.0 + 0.5 * s
            else:
                wp = 1.0 + 0.5 * s * reliability
                wn = 1.0 + 0.5 * torch.maximum(s, 1.0 - reliability)

            # Weights rebalance hard examples inside each class, not prevalence.
            a = self.read((z1 - z2).abs())
            ag = self.read((zg1 - zg2).abs())
            change = balanced_bce(a, y, v, wp, wn)
            if mode != "no_interv":
                change = 0.5 * (change + balanced_bce(ag, y, v, wp, wn))

            inv = wmean(
                0.25
                * (
                    cosdist(cg1, c1.detach())
                    + cosdist(cg2, c2.detach())
                    + cosdist(zg1, z1.detach())
                    + cosdist(zg2, z2.detach())
                ),
                v,
            )
            inv = inv + wmean((ag.sigmoid() - a.detach().sigmoid()).abs(), v)
            if mode == "no_interv":
                inv = inv * 0.0

            total = 0.4 * pred + 0.2 * common + 1.0 * change + 0.2 * inv
            stats = {
                "ictpd_pred": pred.detach(),
                "ictpd_common": common.detach(),
                "ictpd_change": change.detach(),
                "ictpd_inv": inv.detach(),
                "ictpd_surprise": wmean(s, v).detach(),
                "ictpd_reliability": wmean(reliability, v).detach(),
                "ictpd_stable_cells_n": torch.as_tensor(int(stable.sum().item()), dtype=torch.long),
                "ictpd_cells_n": torch.as_tensor(
                    int(y.shape[0] * y.shape[2] * y.shape[3]), dtype=torch.long
                ),
            }
            return total, stats


class ICTPD(nn.Module):
    """Two-scale ICTPD head with a frozen prototype reference encoder.

    ``p1/p2`` are the clean projected feature lists from the student (index 1
    and 2 are the 96/160-wide scales, stride 8/16); ``pg1/pg2`` are the same
    features for the photometric-intervention pass.  ``t1/t2`` are the raw
    normalized clean images and are consumed only by the frozen reference
    encoder under ``no_grad``/``eval``.
    """

    def __init__(self, scales=(96, 160), k=16):
        super().__init__()
        self.k = int(k)
        self.scales = nn.ModuleList([PredictScale(c, k=self.k) for c in scales])
        self.reference = MobileNetV2Encoder(weights_path=None, pretrained=False)
        self.reference.eval()
        for param in self.reference.parameters():
            param.requires_grad_(False)
        self.register_buffer("bank2", torch.zeros(self.k, 32))
        self.register_buffer("bank3", torch.zeros(self.k, 96))
        self.bank_meta = {}

    # ------------------------------------------------------------------ init
    def init_from_student(self, encoder_state_dict, bank_payload=None):
        """Copy the student encoder into the frozen reference; optionally load banks.

        ``encoder_state_dict`` may be the encoder's own state dict (``features.*``
        keys), a full-model state dict (``encoder.features.*``) or a checkpoint
        wrapping either.  ``bank_payload`` is the asset written by
        ``tools/build_ictpd_bank.py`` (or a checkpoint containing its banks).

        Returns provenance metadata ``{'source': 'student'|'bank', 'bank_meta': {...}}``.
        """
        state = _encoder_features_state(encoder_state_dict)
        target = self.reference.state_dict()
        mapped = {}
        for key, value in state.items():
            name = key
            stripped = True
            while stripped:
                stripped = False
                for prefix in ("module.", "encoder."):
                    if name.startswith(prefix):
                        name = name[len(prefix):]
                        stripped = True
            if name not in target and not name.startswith("features."):
                name = "features." + name
            mapped[name] = value
        missing = sorted(set(target) - set(mapped))
        unexpected = sorted(set(mapped) - set(target))
        if missing or unexpected:
            raise RuntimeError(
                "student encoder state dict does not strictly match the reference: "
                f"missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        with torch.no_grad():
            self.reference.load_state_dict(mapped, strict=True)
        meta = {"source": "student", "bank_meta": {}}
        payload = _find_bank_payload(bank_payload)
        if payload is not None:
            self.load_bank(payload)
            meta["source"] = "bank"
            meta["bank_meta"] = dict(self.bank_meta)
        return meta

    def load_bank(self, payload):
        """Load ``{'bank2','bank3','meta'}`` anchors into the fixed buffers."""
        found = _find_bank_payload(payload)
        if found is None:
            raise KeyError("bank payload must contain both 'bank2' and 'bank3' tensors")
        with torch.no_grad():
            for name in ("bank2", "bank3"):
                buffer = getattr(self, name)
                value = found[name].detach().to(device=buffer.device, dtype=torch.float32)
                if value.shape != buffer.shape:
                    raise ValueError(
                        f"{name} shape {tuple(value.shape)} does not match expected {tuple(buffer.shape)}"
                    )
                buffer.copy_(value)
        self.bank_meta = dict(found.get("meta") or {})

    # --------------------------------------------------------------- forward
    def _prototype_targets(self, t1, t2):
        """Fixed prototype distributions for both frames at both bank scales."""
        with torch.no_grad():
            self.reference.eval()
            with _autocast_off(t1.device):
                f1 = self.reference(t1.float())
                f2 = self.reference(t2.float())
            targets = []
            for _, feature_index, _ in BANK_SPECS:
                bank = self.bank2 if feature_index == 1 else self.bank3
                targets.append((prototype_q(f1[feature_index], bank), prototype_q(f2[feature_index], bank)))
        return targets

    def forward(self, t1, t2, p1, p2, pg1, pg2, mask, mode="full"):
        """Return ``(loss, stats)`` where stats are scale-averaged (counts summed)."""
        if mode not in MODES:
            raise ValueError(f"unknown ICTPD mode: {mode}")
        if len(self.scales) != len(BANK_SPECS):
            raise ValueError(f"expected {len(BANK_SPECS)} scales, got {len(self.scales)}")
        for name, value in (("p1", p1), ("p2", p2), ("pg1", pg1), ("pg2", pg2)):
            if len(value) < 3:
                raise ValueError(f"{name} must be a 4-level projected feature list")
        with _autocast_off(t1.device):
            targets = self._prototype_targets(t1, t2)
            total = None
            float_stats, count_stats = {}, {}
            for scale_index, head in enumerate(self.scales):
                feature_index = scale_index + 1
                q1, q2 = targets[scale_index]
                size = p1[feature_index].shape[-2:]
                q1 = _match_size(q1, size)
                q2 = _match_size(q2, size)
                loss, stats = head(
                    p1[feature_index],
                    p2[feature_index],
                    pg1[feature_index],
                    pg2[feature_index],
                    q1,
                    q2,
                    mask,
                    mode=mode,
                )
                total = loss if total is None else total + loss
                for key, value in stats.items():
                    if key.endswith("_n"):
                        count_stats[key] = count_stats.get(key, 0) + int(value)
                    else:
                        float_stats[key] = float_stats.get(key, 0.0) + value
            n_scales = len(self.scales)
            out = {key: value / n_scales for key, value in float_stats.items()}
            out.update({key: torch.as_tensor(int(value), dtype=torch.long) for key, value in count_stats.items()})
            return total / n_scales, out


def _match_size(q, size):
    """Resize a prototype distribution to a feature grid (no-op in normal use)."""
    if tuple(q.shape[-2:]) == tuple(int(s) for s in size):
        return q
    return F.interpolate(q, size=size, mode="bilinear", align_corners=False)


def _encoder_features_state(obj, depth=0):
    """Extract a ``features.*`` encoder state dict from common checkpoint wrappers."""
    if not isinstance(obj, dict):
        raise TypeError(f"expected a state dict, got {type(obj).__name__}")
    keys = list(obj.keys())
    if keys and all(isinstance(k, str) for k in keys):
        if any(k.startswith("features.") for k in keys):
            return obj
        if any(k.startswith("encoder.features.") for k in keys):
            return {k[len("encoder."):]: v for k, v in obj.items()}
        if any(k.startswith("module.encoder.features.") for k in keys):
            return {k[len("module.encoder."):]: v for k, v in obj.items()}
        if any(k.startswith("module.features.") for k in keys):
            return {k[len("module."):]: v for k, v in obj.items()}
    if depth < 4:
        for key in ("state_dict", "model", "encoder"):
            nested = obj.get(key)
            if isinstance(nested, dict):
                try:
                    return _encoder_features_state(nested, depth + 1)
                except (TypeError, RuntimeError):
                    continue
    raise RuntimeError("could not locate a MobileNetV2 'features.*' state dict in the payload")


def _find_bank_payload(obj, depth=0):
    """Locate ``bank2``/``bank3`` tensors inside an asset or checkpoint."""
    if not isinstance(obj, dict) or depth > 5:
        return None
    if torch.is_tensor(obj.get("bank2")) and torch.is_tensor(obj.get("bank3")):
        meta = obj.get("meta")
        return {"bank2": obj["bank2"], "bank3": obj["bank3"], "meta": dict(meta) if isinstance(meta, dict) else {}}
    for key in ("bank", "banks", "ictpd", "innovations", "aux", "state_dict", "model"):
        nested = obj.get(key)
        if isinstance(nested, dict):
            found = _find_bank_payload(nested, depth + 1)
            if found is not None:
                return found
    b2, b3 = obj.get("ictpd.bank2"), obj.get("ictpd.bank3")
    if torch.is_tensor(b2) and torch.is_tensor(b3):
        return {"bank2": b2, "bank3": b3, "meta": {}}
    return None


__all__ = [
    "BANK_TEMPERATURE",
    "ICTPD",
    "PredictScale",
    "balanced_bce",
    "cosdist",
    "kl_map",
    "photometric",
    "prototype_q",
]
