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
    ictpd_mode='off' | 'full' | 'no_pred' | 'no_interv' | v2_* | v3_*
        | v4_full | v4_no_interv | v4_sign
    ecsr_mode='off'  | 'full' | 'no_cf'   | 'weight'      | v2_* | v3_*
        | v4_full | v4_point | v4_pair

Run3 addition (deployment graph change, explicitly reported):
    router_mode='off' | 'v3'
    With router_mode='v3', two zero-initialised EvidenceRouter modules sit inside
    the deployment graph at stages 2/3 and modulate the diff channel of TFM:
        D = |p1 - p2|, M = (p1 + p2) / 2
        g = tanh(router(cat([D, M])))
        TFM input = [D * (1 + 0.25 * g), M]
    All other modes keep the exact C1 deployment graph.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import MobileNetV2Encoder
from .backbones.mobilenetv2 import DEFAULT_WEIGHTS
from .innovations.common import freeze_bn_stats
from .innovations.ecsr import ECSR, error_weight_control
from .innovations.ecsr_v2 import ECSRV2
from .innovations.ecsr_v3 import ECSRV3
from .innovations.ecsr_v4 import ECSRV4
from .innovations.ictpd import ICTPD, photometric
from .innovations.ictpd_v2 import ICTPDV2
from .innovations.ictpd_v3 import ICTPDV3
from .innovations.ictpd_v4 import ICTPDV4

DEFAULT_CHANNELS = (64, 96, 160, 256)
TFM_MODES = ("concat", "diff_mean")
AUX_PREFIXES = ("aux2.", "aux3.", "ictpd.", "ecsr.")
ICTPD_MODES = (
    "off", "full", "no_pred", "no_interv",
    "v2_full", "v2_no_pred", "v2_no_interv", "v2_match",
    "v3_full", "v3_no_pred", "v3_no_interv", "v3_match",
    "v4_full", "v4_no_interv", "v4_sign",
)
ECSR_MODES = (
    "off", "full", "no_cf", "weight",
    "v2_full", "v2_no_cf", "v2_weight", "v2_match",
    "v3_full", "v3_weight", "v3_match", "v3_nocf",
    "v4_full", "v4_point", "v4_pair",
)
ROUTER_MODES = ("off", "v3")
ROUTER_STAGES = (1, 2)  # feature-map indices -> stage2 (96ch,32x32), stage3 (160ch,16x16)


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

    def forward(self, f1, f2, dm=None):
        if dm is not None:
            if self.mode != "diff_mean":
                raise ValueError("precomputed (D, M) temporal features require tfm_mode='diff_mean'")
            x = torch.cat([dm[0], dm[1]], dim=1)
        elif self.mode == "diff_mean":
            x = torch.cat([(f1 - f2).abs(), (f1 + f2) * 0.5], dim=1)
        else:
            x = torch.cat([f1, f2], dim=1)
        return self.act(self.bn(self.conv(x)))


class EvidenceRouter(nn.Module):
    """Symmetric per-pixel router g = tanh(Conv1x1(16)(GELU(Conv1x1(2C)(cat([D, M]))))).

    The last layer is zero-initialised so g == 0 at initialization and the
    modulated graph is weight-identical to C1 at epoch 0.
    """

    def __init__(self, channels, hidden=16):
        super().__init__()
        self.fc1 = nn.Conv2d(2 * channels, hidden, 1, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, 1, 1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, d, m):
        x = torch.cat([d, m], dim=1)
        return torch.tanh(self.fc2(self.act(self.fc1(x))))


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
        router_mode="off",
    ):
        super().__init__()
        if ictpd_mode not in ICTPD_MODES:
            raise ValueError(f"unknown ictpd mode: {ictpd_mode}")
        if ecsr_mode not in ECSR_MODES:
            raise ValueError(f"unknown ecsr mode: {ecsr_mode}")
        if router_mode not in ROUTER_MODES:
            raise ValueError(f"unknown router mode: {router_mode}")
        if ictpd_mode.startswith("v3_") and router_mode != "v3":
            raise ValueError("ICTPD v3 modes require router_mode='v3'")
        if ictpd_mode.startswith("v4_") and router_mode != "v3":
            raise ValueError("ICTPD v4 modes require router_mode='v3'")
        if router_mode == "v3" and tfm_mode != "diff_mean":
            raise ValueError("router_mode='v3' requires tfm_mode='diff_mean'")
        if (ictpd_mode != "off" or ecsr_mode != "off") and deep_supervision:
            raise ValueError("v1 does not mix innovations with failed C1 deep supervision")
        self.encoder = MobileNetV2Encoder(weights_path=encoder_weights, pretrained=pretrained)
        in_channels = self.encoder.out_channels
        assert len(in_channels) == len(channels) == 4

        self.tfm_mode = tfm_mode
        self.deep_supervision = deep_supervision
        self.ictpd_mode = ictpd_mode
        self.ecsr_mode = ecsr_mode
        self.router_mode = router_mode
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
            if router_mode == "v3":
                self.routers = nn.ModuleList([EvidenceRouter(channels[s]) for s in ROUTER_STAGES])
            if ictpd_mode != "off":
                if ictpd_mode.startswith("v4_"):
                    self.ictpd = ICTPDV4(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode.startswith("v3_"):
                    self.ictpd = ICTPDV3(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode.startswith("v2_"):
                    self.ictpd = ICTPDV2(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                else:
                    self.ictpd = ICTPD(scales=(channels[1], channels[2]))
            if ecsr_mode.startswith("v4_"):
                self.ecsr = ECSRV4(mode=ecsr_mode)
            elif ecsr_mode.startswith("v3_"):
                self.ecsr = ECSRV3(mode=ecsr_mode)
            elif ecsr_mode.startswith("v2_"):
                self.ecsr = ECSRV2(mode=ecsr_mode)
            elif ecsr_mode in ("full", "no_cf"):
                self.ecsr = ECSR()

    def encode(self, t1, t2):
        if self.joint_encode:
            b = t1.shape[0]
            feats = self.encoder(torch.cat([t1, t2], dim=0))
            return [f[:b] for f in feats], [f[b:] for f in feats]
        return self.encoder(t1), self.encoder(t2)

    def project_until3(self, t1, t2):
        """Projected features for stages 1..3 only (Run2 eval views stop before stage 4)."""
        f1 = self.encoder.forward_until(t1, 3)
        f2 = self.encoder.forward_until(t2, 3)
        p1 = [proj(f) for proj, f in zip(self.proj, f1)]
        p2 = [proj(f) for proj, f in zip(self.proj, f2)]
        return p1, p2

    def forward(self, t1, t2, mask=None, aux_generator=None, innovation_active=True, student_active=True):
        f1, f2 = self.encode(t1, t2)
        p1 = [proj(f) for proj, f in zip(self.proj, f1)]
        p2 = [proj(f) for proj, f in zip(self.proj, f2)]
        router_g = None
        if self.router_mode == "v3":
            router_g = []
            for stage in ROUTER_STAGES:
                d = (p1[stage] - p2[stage]).abs()
                m = (p1[stage] + p2[stage]) * 0.5
                router_g.append(self.routers[stage - 1](d, m))
            feats = []
            for idx, (tfm, a, b) in enumerate(zip(self.tfm, p1, p2)):
                if idx in ROUTER_STAGES:
                    g = router_g[idx - 1]
                    d = (a - b).abs() * (1.0 + 0.25 * g)
                    m = (a + b) * 0.5
                    feats.append(tfm(None, None, dm=(d, m)))
                else:
                    feats.append(tfm(a, b))
        else:
            feats = [tfm(a, b) for tfm, a, b in zip(self.tfm, p1, p2)]

        d4 = feats[3]
        d3 = self.dec3(d4, feats[2])
        d2 = self.dec2(d3, feats[1])
        d1 = self.dec1(d2, feats[0])
        logits = self.head(d1)
        main = F.interpolate(logits, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        innovations_on = self.ictpd_mode != "off" or self.ecsr_mode != "off"
        if self.training and innovations_on and innovation_active:
            if mask is None or aux_generator is None:
                raise ValueError("innovation modes require mask= and aux_generator=")
            gens = aux_generator if isinstance(aux_generator, dict) else {"ictpd": aux_generator, "ecsr": aux_generator}
            losses, teacher_losses, stats = {}, {}, {}
            if self.ictpd_mode != "off":
                view_gen = gens.get("ictpd_view", gens.get("ictpd"))
                gate_gen = gens.get("ictpd_gate")
                if self.ictpd_mode.startswith("v4_"):
                    ev1 = ev2 = g1 = g2 = None
                    if self.ictpd_mode != "v4_sign":
                        with freeze_bn_stats(self.encoder, self.proj):
                            with torch.no_grad():
                                ev1, ev2 = self.project_until3(t1, t2)
                            if self.ictpd_mode == "v4_no_interv":
                                g1, g2 = ev1, ev2
                            else:
                                with torch.no_grad():
                                    g1, g2 = self.project_until3(
                                        photometric(t1, view_gen), photometric(t2, view_gen)
                                    )
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        s_loss, t_loss, s = self.ictpd(
                            t1, t2, p1, p2, ev1, ev2, g1, g2, router_g, mask, main,
                            mode=self.ictpd_mode, generator=gate_gen,
                        )
                    if student_active:
                        losses["ictpd"] = s_loss
                    teacher_losses["ictpd"] = t_loss
                    stats.update(s)
                elif self.ictpd_mode.startswith("v3_"):
                    ev1 = ev2 = g1 = g2 = None
                    if self.ictpd_mode != "v3_no_pred":
                        with freeze_bn_stats(self.encoder, self.proj):
                            with torch.no_grad():
                                ev1, ev2 = self.project_until3(t1, t2)
                            if self.ictpd_mode == "v3_no_interv":
                                g1, g2 = ev1, ev2
                            else:
                                # Teacher/evidence views are detached targets: no
                                # encoder/proj gradient may flow through them.
                                with torch.no_grad():
                                    g1, g2 = self.project_until3(
                                        photometric(t1, view_gen), photometric(t2, view_gen)
                                    )
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        s_loss, t_loss, s = self.ictpd(
                            t1, t2, p1, p2, ev1, ev2, g1, g2, router_g, mask, main,
                            mode=self.ictpd_mode, generator=gate_gen,
                        )
                    if student_active:
                        losses["ictpd"] = s_loss
                    teacher_losses["ictpd"] = t_loss
                    stats.update(s)
                elif self.ictpd_mode.startswith("v2_"):
                    # Both views must share the eval BN mode: clean_eval is no-grad,
                    # aug_eval keeps gradients, and neither may update running stats.
                    with freeze_bn_stats(self.encoder, self.proj):
                        with torch.no_grad():
                            ev1, ev2 = self.project_until3(t1, t2)
                        if self.ictpd_mode == "v2_no_interv":
                            g1, g2 = ev1, ev2
                        else:
                            g1, g2 = self.project_until3(photometric(t1, view_gen), photometric(t2, view_gen))
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        losses["ictpd"], s = self.ictpd(
                            t1, t2, p1, p2, ev1, ev2, g1, g2, mask, main,
                            mode=self.ictpd_mode, generator=gate_gen,
                        )
                    stats.update(s)
                else:
                    # Intervention pass: same encoder/proj, gradients flow, BN stats frozen.
                    with freeze_bn_stats(self.encoder, self.proj):
                        fg1, fg2 = self.encode(
                            photometric(t1, view_gen), photometric(t2, view_gen)
                        )
                        pg1 = [proj(f) for proj, f in zip(self.proj, fg1)]
                        pg2 = [proj(f) for proj, f in zip(self.proj, fg2)]
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        losses["ictpd"], s = self.ictpd(
                            t1.float(), t2.float(), p1, p2, pg1, pg2, mask, mode=self.ictpd_mode
                        )
                    stats.update(s)
            if self.ecsr_mode != "off":
                if self.ecsr_mode.startswith("v4_"):
                    cf_gen = gens.get("ecsr_cf", gens.get("ecsr"))
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        s_loss, t_loss, s = self.ecsr(
                            d1.float(), d2.float(), main.float(), mask, cf_gen,
                            mode=self.ecsr_mode,
                        )
                    if student_active:
                        losses["ecsr"] = s_loss
                    teacher_losses["ecsr"] = t_loss
                    stats.update(s)
                elif self.ecsr_mode.startswith("v3_"):
                    cf_gen = gens.get("ecsr_cf", gens.get("ecsr"))
                    match_gen = gens.get("ecsr_gate", cf_gen)
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        s_loss, t_loss, s = self.ecsr(
                            d1.float(), d2.float(), main.float(), mask, cf_gen,
                            mode=self.ecsr_mode, match_generator=match_gen,
                        )
                    if student_active:
                        losses["ecsr"] = s_loss
                    teacher_losses["ecsr"] = t_loss
                    stats.update(s)
                elif self.ecsr_mode.startswith("v2_"):
                    cf_gen = gens.get("ecsr_cf", gens.get("ecsr"))
                    match_gen = gens.get("ecsr_gate", cf_gen)
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        s_loss, t_loss, s = self.ecsr(
                            d1.float(), d2.float(), main.float(), mask, cf_gen,
                            mode=self.ecsr_mode, match_generator=match_gen,
                        )
                    if student_active:
                        losses["ecsr"] = s_loss
                    teacher_losses["ecsr"] = t_loss
                    stats.update(s)
                elif self.ecsr_mode in ("full", "no_cf"):
                    losses["ecsr"], s = self.ecsr(
                        d1, d2, main, mask, gens["ecsr"], mode=self.ecsr_mode
                    )
                    stats.update(s)
                elif self.ecsr_mode == "weight":
                    losses["ecsr"] = error_weight_control(main, mask)
            return main, {
                "innovation_losses": losses,
                "teacher_losses": teacher_losses,
                "innovation_stats": stats,
            }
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
