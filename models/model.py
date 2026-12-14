"""TIER-CD baseline: shared MobileNetV2 encoder + four-level TFM decoder.

Architecture (256x256 input):
    T1, T2 -> shared MobileNetV2 -> 64/32/16/8 feature maps
    TFM_i: concat or [|F1-F2|, (F1+F2)/2] -> 1x1 Conv-BN-ReLU
    Decoder: top-down bilinear upsample + concat + DW 3x3 + PW 1x1
    Head: 1x1 Conv (2 classes) -> bilinear upsample to input size

Run1 switches (defaults reproduce Run0 exactly):
    tfm_mode='concat' | 'diff_mean'
    joint_encode=False | True   (T1/T2 stacked in one encoder pass)
    deep_supervision=False | True (d2/d3 auxiliary heads, training only)

v1_tier training-only mechanisms (deployment graph unchanged):
    ictpd_mode='off' | 'full' | 'no_pred' | 'no_interv'
    ecsr_mode='off'  | 'full' | 'no_cf'   | 'weight'
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import MobileNetV2Encoder
from .backbones.mobilenetv2 import DEFAULT_WEIGHTS
from .innovations.common import freeze_bn_stats
from .innovations.ecsr import ECSR, error_weight_control
from .innovations.ictpd import ICTPD, photometric

DEFAULT_CHANNELS = (64, 96, 160, 256)
TFM_MODES = ("concat", "diff_mean")
AUX_PREFIXES = ("aux2.", "aux3.", "ictpd.", "ecsr.")
ICTPD_MODES = ("off", "full", "no_pred", "no_interv")
ECSR_MODES = ("off", "full", "no_cf", "weight")


class TFM(nn.Module):
    """Temporal Feature Modulation: 1x1 conv over temporal features."""

    def __init__(self, channels, mode="concat"):
        super().__init__()
        if mode not in TFM_MODES:
            raise ValueError(f"unknown tfm mode: {mode}")
        self.mode = mode
        self.conv = nn.Conv2d(2 * channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, f1, f2):
        if self.mode == "diff_mean":
            x = torch.cat([(f1 - f2).abs(), (f1 + f2) * 0.5], dim=1)
        else:
            x = torch.cat([f1, f2], dim=1)
        return self.act(self.bn(self.conv(x)))


class FusionBlock(nn.Module):
    """Upsample high-level feature, concat low-level feature, DW3x3 + PW1x1."""

    def __init__(self, channels_high, channels_low):
        super().__init__()
        merged = channels_high + channels_low
        self.dw = nn.Conv2d(merged, merged, 3, padding=1, groups=merged, bias=False)
        self.bn_dw = nn.BatchNorm2d(merged)
        self.pw = nn.Conv2d(merged, channels_low, 1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels_low)
        self.act = nn.ReLU(inplace=True)

    def forward(self, high, low):
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([high, low], dim=1)
        x = self.act(self.bn_dw(self.dw(x)))
        x = self.act(self.bn_pw(self.pw(x)))
        return x


class TIERBaseline(nn.Module):
    def __init__(
        self,
        encoder_weights=DEFAULT_WEIGHTS,
        channels=DEFAULT_CHANNELS,
        num_classes=2,
        pretrained=True,
        tfm_mode="concat",
        deep_supervision=False,
        joint_encode=False,
        ictpd_mode="off",
        ecsr_mode="off",
    ):
        super().__init__()
        if ictpd_mode not in ICTPD_MODES:
            raise ValueError(f"unknown ictpd mode: {ictpd_mode}")
        if ecsr_mode not in ECSR_MODES:
            raise ValueError(f"unknown ecsr mode: {ecsr_mode}")
        if (ictpd_mode != "off" or ecsr_mode != "off") and deep_supervision:
            raise ValueError("v1 does not mix innovations with failed C1 deep supervision")
        self.encoder = MobileNetV2Encoder(weights_path=encoder_weights, pretrained=pretrained)
        in_channels = self.encoder.out_channels
        assert len(in_channels) == len(channels) == 4

        self.tfm_mode = tfm_mode
        self.deep_supervision = deep_supervision
        self.ictpd_mode = ictpd_mode
        self.ecsr_mode = ecsr_mode
        self.joint_encode = joint_encode
        self.num_classes = num_classes

        self.proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(cin, cout, 1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                )
                for cin, cout in zip(in_channels, channels)
            ]
        )
        self.tfm = nn.ModuleList([TFM(c, mode=tfm_mode) for c in channels])
        self.dec3 = FusionBlock(channels[3], channels[2])
        self.dec2 = FusionBlock(channels[2], channels[1])
        self.dec1 = FusionBlock(channels[1], channels[0])
        self.head = nn.Conv2d(channels[0], num_classes, 1)
        if deep_supervision:
            # Native-scale auxiliary heads: d2 32x32 (96ch), d3 16x16 (160ch).
            self.aux2 = nn.Conv2d(channels[1], num_classes, 1)
            self.aux3 = nn.Conv2d(channels[2], num_classes, 1)
        # Auxiliary modules use their own CPU RNG stream so enabling them cannot shift
        # the initialization of the main graph (B/I/E stay weight-identical at epoch 0).
        with torch.random.fork_rng(devices=[]):
            if ictpd_mode != "off":
                self.ictpd = ICTPD(scales=(channels[1], channels[2]))
            if ecsr_mode in ("full", "no_cf"):
                self.ecsr = ECSR()

    def encode(self, t1, t2):
        if self.joint_encode:
            b = t1.shape[0]
            feats = self.encoder(torch.cat([t1, t2], dim=0))
            return [f[:b] for f in feats], [f[b:] for f in feats]
        return self.encoder(t1), self.encoder(t2)

    def forward(self, t1, t2, mask=None, aux_generator=None):
        f1, f2 = self.encode(t1, t2)
        p1 = [proj(f) for proj, f in zip(self.proj, f1)]
        p2 = [proj(f) for proj, f in zip(self.proj, f2)]
        feats = [tfm(a, b) for tfm, a, b in zip(self.tfm, p1, p2)]

        d4 = feats[3]
        d3 = self.dec3(d4, feats[2])
        d2 = self.dec2(d3, feats[1])
        d1 = self.dec1(d2, feats[0])
        logits = self.head(d1)
        main = F.interpolate(logits, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        if self.training and (self.ictpd_mode != "off" or self.ecsr_mode != "off"):
            if mask is None or aux_generator is None:
                raise ValueError("innovation modes require mask= and aux_generator=")
            gens = aux_generator if isinstance(aux_generator, dict) else {"ictpd": aux_generator, "ecsr": aux_generator}
            losses, stats = {}, {}
            if self.ictpd_mode != "off":
                # Intervention pass: same encoder/proj, gradients flow, BN stats frozen.
                with freeze_bn_stats(self.encoder, self.proj):
                    fg1, fg2 = self.encode(
                        photometric(t1, gens["ictpd"]), photometric(t2, gens["ictpd"])
                    )
                    pg1 = [proj(f) for proj, f in zip(self.proj, fg1)]
                    pg2 = [proj(f) for proj, f in zip(self.proj, fg2)]
                with torch.autocast(device_type=t1.device.type, enabled=False):
                    losses["ictpd"], s = self.ictpd(
                        t1.float(), t2.float(), p1, p2, pg1, pg2, mask, mode=self.ictpd_mode
                    )
                stats.update(s)
            if self.ecsr_mode in ("full", "no_cf"):
                losses["ecsr"], s = self.ecsr(
                    d1, d2, main, mask, gens["ecsr"], mode=self.ecsr_mode
                )
                stats.update(s)
            elif self.ecsr_mode == "weight":
                losses["ecsr"] = error_weight_control(main, mask)
            return main, {"innovation_losses": losses, "innovation_stats": stats}
        if self.training and self.deep_supervision:
            return main, (self.aux2(d2), self.aux3(d3))
        return main


def unwrap_inference(output):
    """Model may return (main, aux) in training; inference always uses main."""
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def deploy_state_dict(state_dict):
    """Remove training-only auxiliary heads for deployment/FLOPs counting."""
    return {k: v for k, v in state_dict.items() if not k.startswith(AUX_PREFIXES)}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


class TwoInputWrapper(nn.Module):
    """Wrapper for fvcore FLOPs counting of the two-input model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t1, t2):
        return unwrap_inference(self.model(t1, t2))
