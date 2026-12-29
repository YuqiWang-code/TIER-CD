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
        | v4_full | v4_no_interv | v4_sign | v5_* | v6_full | v7_full | v8_full | v9_full | v10_full
    ecsr_mode='off'  | 'full' | 'no_cf'   | 'weight'      | v2_* | v3_*
        | v4_full | v4_point | v4_pair | v5_* | v6_full | v7_full | v8_full | v9_full | v10_full

Run3 addition (deployment graph change, explicitly reported):
    router_mode='off' | 'v3'
    With router_mode='v3', two zero-initialised EvidenceRouter modules sit inside
    the deployment graph at stages 2/3 and modulate the diff channel of TFM:
        D = |p1 - p2|, M = (p1 + p2) / 2
        g = tanh(router(cat([D, M])))
        TFM input = [D * (1 + 0.25 * g), M]

Run10 architecture='C10':
    Bidirectional matching at strides 8 and 16, multiscale context at stride 8
    and zero-mean detail from strides 2 and 4. I10 and E10 are training losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import MobileNetV2Encoder
from .backbones.mobilenetv2 import DEFAULT_WEIGHTS
from .innovations import ecsr_v5 as _ecsr_v5
from .innovations.common import freeze_bn_stats, no_bn_update_stats
from .innovations.ecsr import ECSR, error_weight_control
from .innovations.ecsr_v2 import ECSRV2
from .innovations.ecsr_v3 import ECSRV3
from .innovations.ecsr_v4 import ECSRV4
from .innovations.ecsr_v5 import ECSRV5, windows_to_feature
from .innovations.ecsr_v6 import ECSRV6, INTERVENTION_STRENGTH as E6_STRENGTH
from .innovations.ecsr_v7 import ECSRV7
from .innovations.ecsr_v8 import ECSRV8
from .innovations.ictpd import ICTPD, photometric
from .innovations.ictpd_v2 import ICTPDV2
from .innovations.ictpd_v3 import ICTPDV3
from .innovations.ictpd_v4 import ICTPDV4
from .innovations.ictpd_v5 import ICTPDV5
from .innovations.ictpd_v6 import ICTPDV6
from .innovations.ictpd_v7 import ICTPDV7
from .innovations.ictpd_v8 import ICTPDV8

DEFAULT_CHANNELS = (64, 96, 160, 256)
TFM_MODES = ("concat", "diff_mean")
AUX_PREFIXES = ("aux2.", "aux3.", "ictpd.", "ecsr.")
ICTPD_MODES = (
    "off", "full", "no_pred", "no_interv",
    "v2_full", "v2_no_pred", "v2_no_interv", "v2_match",
    "v3_full", "v3_no_pred", "v3_no_interv", "v3_match",
    "v4_full", "v4_no_interv", "v4_sign",
    "v5_full", "v5_no_interv", "v5_shuffle",
    "v6_full", "v7_full", "v8_full", "v9_full", "v10_full",
)
ECSR_MODES = (
    "off", "full", "no_cf", "weight",
    "v2_full", "v2_no_cf", "v2_weight", "v2_match",
    "v3_full", "v3_weight", "v3_match", "v3_nocf",
    "v4_full", "v4_point", "v4_pair",
    "v5_region", "v5_noprotect", "v5_evidence", "v5_full", "v5_random", "v5_joint",
    "v6_full", "v7_full", "v8_full", "v9_full", "v10_full",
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


def zero_mean_detail(h):
    """Project each non-overlapping 4x4 detail block onto the zero-mean subspace."""
    batch, height, width = h.shape
    blocks = h.float().reshape(batch, height // 4, 4, width // 4, 4)
    return (blocks - blocks.mean((2, 4), keepdim=True)).reshape_as(h)


class LocalCorrespondence(nn.Module):
    """Add symmetric 3x3 matching evidence to the unmodified diff/mean fusion."""

    def __init__(self, channels, hidden):
        super().__init__()
        self.project = nn.Conv2d(channels, hidden, 1, bias=False)
        self.mix = nn.Sequential(
            nn.Conv2d(2 * hidden + 4, hidden, 1, bias=False), nn.GroupNorm(4, hidden), nn.SiLU(),
        )
        self.out = nn.Conv2d(hidden, channels, 1, bias=False)

    @staticmethod
    def scores(x, y):
        """Cosine at the center, mean best match, gain and directional disagreement."""
        x = F.normalize(x.float(), dim=1, eps=1e-4)
        y = F.normalize(y.float(), dim=1, eps=1e-4)
        center = (x * y).sum(1, keepdim=True)
        forward, reverse = [center], [center]
        h, w = x.shape[-2:]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                # A single dot product serves both directions. Only valid pairs
                # compete in the maximum, including when every cosine is negative.
                top, bottom = max(-dy, 0), max(dy, 0)
                left, right = max(-dx, 0), max(dx, 0)
                a = x[:, :, top:h-bottom, left:w-right]
                b = y[:, :, bottom:h-top, right:w-left]
                dot = (a * b).sum(1, keepdim=True)
                forward.append(F.pad(dot, (left, right, top, bottom), value=-2.0))
                reverse.append(F.pad(dot, (right, left, bottom, top), value=-2.0))
        xy = torch.cat(forward, dim=1).amax(1, keepdim=True)
        yx = torch.cat(reverse, dim=1).amax(1, keepdim=True)
        best = (xy + yx) * 0.5
        return torch.cat([center, best, best - center, (xy - yx).abs()], dim=1)

    def forward(self, a, b, fused):
        x, y = self.project(a), self.project(b)
        scores = self.scores(x, y)
        evidence = torch.cat([(x - y).abs(), (x + y) * 0.5, scores], dim=1)
        return fused + self.out(self.mix(evidence))


class ResidualContext(nn.Module):
    """Local, dilated, horizontal, vertical and regional context at stride 8."""

    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(96, 80, 1, bias=False), nn.GroupNorm(8, 80), nn.SiLU())
        self.local = nn.Conv2d(16, 16, 3, groups=16, padding=1, bias=False)
        self.wide = nn.Conv2d(16, 16, 3, groups=16, padding=3, dilation=3, bias=False)
        self.horizontal = nn.Conv2d(16, 16, (1, 9), groups=16, padding=(0, 4), bias=False)
        self.vertical = nn.Conv2d(16, 16, (9, 1), groups=16, padding=(4, 0), bias=False)
        self.region = nn.Conv2d(16, 16, 1, bias=False)
        self.out = nn.Conv2d(80, 96, 1, bias=False)

    def forward(self, d2):
        local, wide, horizontal, vertical, region = self.reduce(d2).chunk(5, dim=1)
        n, c, h, w = region.shape
        cells = region.float().reshape(n, c, h // 4, 4, w // 4, 4).mean((3, 5))
        pooled = F.interpolate(self.region(cells), size=(h, w), mode="bilinear", align_corners=False)
        combined = torch.cat([self.local(local), self.wide(wide), self.horizontal(horizontal),
                              self.vertical(vertical), pooled], dim=1)
        return d2 + self.out(combined)


class DetailDecoder(nn.Module):
    """Use detached features to redistribute the margin within each 4x4 block."""

    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(64, 16, 1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(48, 24, 1, bias=False), nn.GroupNorm(6, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False), nn.GroupNorm(6, 24), nn.SiLU(),
        )
        self.out = nn.Conv2d(24, 4, 1, bias=False)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, d1, shallow1, shallow2):
        a, b = shallow1.detach(), shallow2.detach()
        p = F.interpolate(self.project(d1.detach()), size=a.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse(torch.cat([(a - b).abs(), (a + b) * 0.5, p], dim=1))
        return zero_mean_detail(self.shuffle(self.out(x))[:, 0])


class TIERBaseline(nn.Module):
    def __init__(
        self,
        encoder_weights=DEFAULT_WEIGHTS,
        channels=DEFAULT_CHANNELS,
        num_classes=2,
        pretrained=True,
        tfm_mode=None,
        deep_supervision=False,
        joint_encode=False,
        ictpd_mode="off",
        ecsr_mode="off",
        router_mode="off",
        architecture="C1",
    ):
        super().__init__()
        self.architecture = architecture
        if tfm_mode is None:
            tfm_mode = "diff_mean" if architecture == "C10" else "concat"
        if architecture not in ("C1", "C10"):
            raise ValueError(f"unknown architecture: {architecture}")
        if architecture == "C10":
            if tfm_mode != "diff_mean" or router_mode != "off" or deep_supervision:
                raise ValueError("C10 requires diff_mean without routers or deep supervision")
            if tuple(channels) != DEFAULT_CHANNELS or num_classes != 2:
                raise ValueError("C10 requires the four standard decoder widths and two classes")
            if not {ictpd_mode, ecsr_mode} <= {"off", "v10_full"}:
                raise ValueError("C10 supports only off and v10_full")
        elif "v10_full" in (ictpd_mode, ecsr_mode):
            raise ValueError("v10_full requires architecture='C10'")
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
        for version in (7, 8, 9):
            mode = f"v{version}_full"
            if mode in (ictpd_mode, ecsr_mode):
                if router_mode != "off" or tfm_mode != "diff_mean":
                    raise ValueError(f"Run{version} requires router_mode='off' and tfm_mode='diff_mean'")
                if not {ictpd_mode, ecsr_mode} <= {"off", mode}:
                    raise ValueError(f"Run{version} modes only combine with 'off' or '{mode}'")
        if (ictpd_mode.startswith(("v5_", "v6_")) or ecsr_mode.startswith(("v5_", "v6_"))) and router_mode != "off":
            raise ValueError("Run5/Run6 v5/v6 modes require router_mode='off' (router removed)")
        if ictpd_mode.startswith("v6_") and ecsr_mode not in ("off", "v6_full"):
            raise ValueError("ICTPD v6 modes only combine with ecsr_mode='off' or 'v6_full'")
        if ecsr_mode == "v6_full" and ictpd_mode not in ("off", "v6_full"):
            raise ValueError("ECSR v6_full only combines with ictpd_mode='off' or 'v6_full'")
        if ecsr_mode == "v5_evidence" and not ictpd_mode.startswith("v5_"):
            raise ValueError("ECSR v5_evidence requires an ICTPD v5 teacher")
        if ecsr_mode == "v5_joint" and not ictpd_mode.startswith("v5_"):
            raise ValueError("ECSR v5_joint requires an ICTPD v5 teacher for evidence weights")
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
            if architecture == "C10":
                self.context = ResidualContext()
                self.detail = DetailDecoder()
                self.match8 = LocalCorrespondence(96, 16)
                self.match16 = LocalCorrespondence(160, 24)
                for branch in (self.context, self.detail, self.match8, self.match16):
                    for layer in branch.modules():
                        if layer is branch.out:
                            nn.init.zeros_(layer.weight)
                        elif isinstance(layer, nn.Conv2d):
                            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                return
            if router_mode == "v3":
                self.routers = nn.ModuleList([EvidenceRouter(channels[s]) for s in ROUTER_STAGES])
            if ictpd_mode != "off":
                if ictpd_mode == "v9_full":
                    from .innovations.ictpd_v9 import ICTPDV9
                    self.ictpd = ICTPDV9(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode == "v8_full":
                    self.ictpd = ICTPDV8(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode == "v7_full":
                    self.ictpd = ICTPDV7(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode.startswith("v6_"):
                    self.ictpd = ICTPDV6(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode.startswith("v5_"):
                    self.ictpd = ICTPDV5(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode.startswith("v4_"):
                    self.ictpd = ICTPDV4(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode.startswith("v3_"):
                    self.ictpd = ICTPDV3(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                elif ictpd_mode.startswith("v2_"):
                    self.ictpd = ICTPDV2(scales=(channels[1], channels[2]), k=16, mode=ictpd_mode)
                else:
                    self.ictpd = ICTPD(scales=(channels[1], channels[2]))
            if ecsr_mode == "v9_full":
                from .innovations.ecsr_v9 import ECSRV9
                self.ecsr = ECSRV9(mode=ecsr_mode)
            elif ecsr_mode == "v8_full":
                self.ecsr = ECSRV8(mode=ecsr_mode)
            elif ecsr_mode == "v7_full":
                self.ecsr = ECSRV7(mode=ecsr_mode)
            elif ecsr_mode.startswith("v6_"):
                self.ecsr = ECSRV6(mode=ecsr_mode)
            elif ecsr_mode.startswith("v5_"):
                self.ecsr = ECSRV5(mode=ecsr_mode)
            elif ecsr_mode.startswith("v4_"):
                self.ecsr = ECSRV4(mode=ecsr_mode)
            elif ecsr_mode.startswith("v3_"):
                self.ecsr = ECSRV3(mode=ecsr_mode)
            elif ecsr_mode.startswith("v2_"):
                self.ecsr = ECSRV2(mode=ecsr_mode)
            elif ecsr_mode in ("full", "no_cf"):
                self.ecsr = ECSR()

    def encode(self, t1, t2, *, with_shallow=False):
        if self.joint_encode:
            b = t1.shape[0]
            feats = self.encoder(torch.cat([t1, t2], dim=0), with_shallow=with_shallow)
            return [f[:b] for f in feats], [f[b:] for f in feats]
        if with_shallow:
            return self.encoder(t1, with_shallow=True), self.encoder(t2, with_shallow=True)
        return self.encoder(t1), self.encoder(t2)

    def decode_c10(self, p1, p2, size):
        """Decode projected pairs. I10 shares this regional path with the main pair."""
        f1, f2, f3, f4 = [tfm(a, b) for tfm, a, b in zip(self.tfm, p1, p2)]
        f2 = self.match8(p1[1], p2[1], f2)
        f3 = self.match16(p1[2], p2[2], f3)
        d3 = self.dec3(f4, f3)
        d2 = self.context(self.dec2(d3, f2))
        d1 = self.dec1(d2, f1)
        logits = F.interpolate(self.head(d1), size=size, mode="bilinear", align_corners=False)
        return logits.float(), d1

    def forward_c10(self, t1, t2):
        """Return final logits, regional margin b and zero-mean correction r."""
        f1, f2 = self.encode(t1, t2, with_shallow=True)
        p1 = [proj(f) for proj, f in zip(self.proj, f1[1:])]
        p2 = [proj(f) for proj, f in zip(self.proj, f2[1:])]
        region, d1 = self.decode_c10(p1, p2, t1.shape[-2:])
        r = self.detail(d1, f1[0], f2[0])
        half = r * 0.5
        main = torch.stack([region[:, 0] - half, region[:, 1] + half], dim=1)
        return main, region[:, 1] - region[:, 0], r

    def _run10(self, t1, t2, mask, aux_generator, innovation_active):
        main, b, r = self.forward_c10(t1, t2)
        if not self.training:
            return main
        losses, stats = {}, {}
        if innovation_active and (self.ictpd_mode != "off" or self.ecsr_mode != "off"):
            if mask is None:
                raise ValueError("Run10 losses require mask=")
            if self.ictpd_mode != "off":
                from .innovations.ictpd_v10 import ictpd_loss

                gen = aux_generator
                if isinstance(gen, dict):
                    gen = gen.get("ictpd_view", gen.get("ictpd"))
                losses["ictpd"], i_stats = ictpd_loss(self, t1, t2, mask, gen)
                stats.update(i_stats)
            if self.ecsr_mode != "off":
                from .innovations.ecsr_v10 import ecsr_loss

                losses["ecsr"], e_stats = ecsr_loss(b, r, mask)
                stats.update(e_stats)
        return main, {"b": b, "r": r, "innovation_losses": losses,
                      "teacher_losses": {}, "innovation_stats": stats}

    def project_until3(self, t1, t2):
        """Projected features for stages 1..3 only (Run2 eval views stop before stage 4)."""
        f1 = self.encoder.forward_until(t1, 3)
        f2 = self.encoder.forward_until(t2, 3)
        p1 = [proj(f) for proj, f in zip(self.proj, f1)]
        p2 = [proj(f) for proj, f in zip(self.proj, f2)]
        return p1, p2

    def _ecsr_v5_e5(self, p1, p2, feats, main, mask, gens, strength=None, evidence=None):
        """E5: region loss on normal/+20%/-20% local-difference replays.

        The selected error groups, windows and protection masks come from the normal
        view and stay fixed across the three losses.  Encoder/proj features are not
        recomputed; only TFM stages 2/3, decoder and head are replayed with current
        batch BN statistics and without writing running buffers.
        """
        cf_gen = gens.get("ecsr_cf", gens.get("ecsr"))
        sel_gen = gens.get("ecsr_sel", cf_gen)
        rand_gen = gens.get("ecsr_rand", sel_gen)
        shuffle_gen = gens.get("ecsr_shuffle", gens.get("ecsr_gate", cf_gen))
        device_type = p1[0].device.type
        eps = _ecsr_v5.INTERVENTION_STRENGTH if strength is None else float(strength)
        with torch.autocast(device_type=device_type, enabled=False):
            main_f = main.float()
            state = self.ecsr.select(
                main_f, mask, mode=self.ecsr_mode, generator=sel_gen, random_generator=rand_gen
            )
            area_normal, normal_stats = self.ecsr.region_loss(
                main_f, mask, state, evidence=evidence, shuffle_generator=shuffle_gen
            )
            stats = {}
            stats.update(self.ecsr.select_stats(state))
            stats.update(normal_stats)
            m2 = windows_to_feature(state["intervention_win"], tuple(feats[1].shape[-2:]), torch.float32)
            m3 = windows_to_feature(state["intervention_win"], tuple(feats[2].shape[-2:]), torch.float32)
            p1_2, p2_2 = p1[1].float(), p2[1].float()
            p1_3, p2_3 = p1[2].float(), p2[2].float()
            d2 = (p1_2 - p2_2).abs()
            mean2 = (p1_2 + p2_2) * 0.5
            d3 = (p1_3 - p2_3).abs()
            mean3 = (p1_3 + p2_3) * 0.5
            d4 = feats[3].float()
            f0 = feats[0].float()
            replay_areas = {}
            with no_bn_update_stats(self.tfm[1], self.tfm[2], self.dec3, self.dec2, self.dec1):
                for sign, label in ((1.0, "plus"), (-1.0, "minus")):
                    f2 = self.tfm[1](
                        None, None, dm=(d2 * (1.0 + sign * eps * m2), mean2)
                    )
                    f3 = self.tfm[2](
                        None, None, dm=(d3 * (1.0 + sign * eps * m3), mean3)
                    )
                    e3 = self.dec3(d4, f3)
                    e2 = self.dec2(e3, f2)
                    e1 = self.dec1(e2, f0)
                    logits_r = self.head(e1)
                    main_r = F.interpolate(
                        logits_r, size=mask.shape[-2:], mode="bilinear", align_corners=False
                    )
                    area_r, stats_r = self.ecsr.region_loss(
                        main_r, mask, state, evidence=evidence,
                        shuffle_generator=shuffle_gen, suffix=f"_{label}",
                    )
                    replay_areas[label] = area_r
                    stats.update(stats_r)
            loss = 0.5 * area_normal + 0.25 * (replay_areas["plus"] + replay_areas["minus"])
            stats["e5_loss"] = loss.detach()
        return loss, stats

    def _v6_replay_logits(self, p1, p2, feats, mask, state, strength=1.0):
        """Replay +strength/-strength local difference views for E6 through E8.

        Runs in the *same* precision policy as the caller's normal forward: no
        autocast switch is forced here, and only BatchNorm running-stat updates
        are disabled.  The loss helpers later cast margins to fp32.
        """
        eps = float(E6_STRENGTH) * float(strength)
        m2 = windows_to_feature(
            state["intervention_win"], tuple(feats[1].shape[-2:]), dtype=feats[1].dtype
        )
        m3 = windows_to_feature(
            state["intervention_win"], tuple(feats[2].shape[-2:]), dtype=feats[2].dtype
        )
        p1_2, p2_2 = p1[1], p2[1]
        p1_3, p2_3 = p1[2], p2[2]
        d2 = (p1_2 - p2_2).abs()
        mean2 = (p1_2 + p2_2) * 0.5
        d3 = (p1_3 - p2_3).abs()
        mean3 = (p1_3 + p2_3) * 0.5
        d4 = feats[3]
        f0 = feats[0]
        replays = {}
        with no_bn_update_stats(self.tfm[1], self.tfm[2], self.dec3, self.dec2, self.dec1):
            for sign, label in ((1.0, "plus"), (-1.0, "minus")):
                f2 = self.tfm[1](
                    None, None, dm=(d2 * (1.0 + sign * eps * m2), mean2)
                )
                f3 = self.tfm[2](
                    None, None, dm=(d3 * (1.0 + sign * eps * m3), mean3)
                )
                e3 = self.dec3(d4, f3)
                e2 = self.dec2(e3, f2)
                e1 = self.dec1(e2, f0)
                logits_r = self.head(e1)
                replays[label] = F.interpolate(
                    logits_r, size=mask.shape[-2:], mode="bilinear", align_corners=False
                )
        return replays

    def _ecsr_v6_e6(self, p1, p2, feats, main, mask, gens, strength=1.0):
        """E6: fixed-window region loss with per-pixel worst-view replays (Run6).

        Selection, quotas and protection region come from the normal view and
        stay fixed.  Stage-2/3 local-difference features are replayed as
        ``D * (1 + eps*W)`` and ``D * (1 - eps*W)``; mean features, stage 1 and
        stage 4 are unchanged.  For every valid pixel the worse of normal and
        best replay (ties prefer normal) enters the loss.
        """
        cf_gen = gens.get("ecsr_cf", gens.get("ecsr"))
        sel_gen = gens.get("ecsr_sel", cf_gen)
        state = self.ecsr.select(main, mask, mode=self.ecsr_mode, generator=sel_gen)
        replays = self._v6_replay_logits(p1, p2, feats, mask, state, strength=strength)
        loss, stats = self.ecsr.region_loss(
            (main, replays["plus"], replays["minus"]), mask, state, mode=self.ecsr_mode
        )
        out = self.ecsr.select_stats(state)
        out.update(stats)
        return loss, out

    def _ecsr_v7_e7(self, p1, p2, feats, main, mask, gens, boost):
        sel_gen = gens.get("ecsr_sel", gens.get("ecsr"))
        with torch.no_grad():
            state = self.ecsr.select(main, mask, generator=sel_gen)
            replays = self._v6_replay_logits(p1, p2, feats, mask, state)
            stats = self.ecsr.select_stats(state)
            if boost is not None:
                # Every FN lies in H1. Only far FP lie in H0.
                fn = state["selected"][:, :2].any(1)
                fp = state["selected"][:, 3]
                stats.update({
                    "joint_fn_n": fn.sum(), "joint_fp_n": fp.sum(),
                    "joint_fn_boost_n": (fn & boost).sum(),
                    "joint_fp_boost_n": (fp & boost).sum(),
                })
        loss, repair = self.ecsr.region_loss((main, replays["plus"], replays["minus"]), mask, state)
        stats.update(repair)
        return loss, stats

    def forward(
        self, t1, t2, mask=None, aux_generator=None, innovation_active=True,
        student_active=True, evidence_active=True,
    ):
        if self.architecture == "C10":
            return self._run10(t1, t2, mask, aux_generator, innovation_active)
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
            evidence = None
            boost = None
            selection = None
            i_owned = None
            deltas = {}
            if self.ecsr_mode in ("v8_full", "v9_full") and student_active:
                # Both losses use the same original draw, before receiver selection.
                with torch.no_grad():
                    selection = self.ecsr.select(main, mask, generator=gens.get("ecsr_sel", gens.get("ecsr")))
            if self.ictpd_mode != "off":
                view_gen = gens.get("ictpd_view", gens.get("ictpd"))
                gate_gen = gens.get("ictpd_gate")
                if self.ictpd_mode.startswith("v5_"):
                    ev1 = ev2 = g1 = g2 = None
                    with freeze_bn_stats(self.encoder, self.proj):
                        with torch.no_grad():
                            ev1, ev2 = self.project_until3(t1, t2)
                        if self.ictpd_mode == "v5_no_interv":
                            g1, g2 = ev1, ev2
                        else:
                            with torch.no_grad():
                                g1, g2 = self.project_until3(
                                    photometric(t1, view_gen), photometric(t2, view_gen)
                                )
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        s_loss, t_loss, s, evidence = self.ictpd(
                            t1, t2, p1, p2, ev1, ev2, g1, g2, None, mask, main,
                            mode=self.ictpd_mode, generator=gate_gen, return_evidence=True,
                        )
                    if student_active:
                        losses["ictpd"] = s_loss
                    teacher_losses["ictpd"] = t_loss
                    stats.update(s)
                elif self.ictpd_mode in ("v6_full", "v7_full", "v8_full", "v9_full"):
                    ev1 = ev2 = g1 = g2 = None
                    with freeze_bn_stats(self.encoder, self.proj):
                        with torch.no_grad():
                            ev1, ev2 = self.project_until3(t1, t2)
                        with torch.no_grad():
                            g1, g2 = self.project_until3(
                                photometric(t1, view_gen), photometric(t2, view_gen)
                            )
                    with torch.autocast(device_type=t1.device.type, enabled=False):
                        anchor, t_loss, s, evidence = self.ictpd(
                            t1, t2, p1, p2, ev1, ev2, g1, g2, None, mask, main,
                            mode=self.ictpd_mode, generator=gate_gen, return_evidence=True,
                        )
                        if student_active and evidence_active:
                            if self.ictpd_mode == "v9_full":
                                s_loss, s_student, i_owned, deltas["ictpd"] = self.ictpd.student_loss(
                                    main, mask, evidence,
                                    selected=None if selection is None else selection["selected"],
                                )
                            elif self.ictpd_mode == "v8_full":
                                s_loss, s_student = self.ictpd.student_loss(
                                    main, mask, evidence,
                                    selected=None if selection is None else selection["selected"],
                                )
                            elif self.ictpd_mode == "v7_full" and self.ecsr_mode == "v7_full":
                                s_loss, s_student, boost = self.ictpd.student_loss(
                                    main, mask, evidence, return_boost=True
                                )
                            else:
                                s_loss, s_student = self.ictpd.student_loss(
                                    main, mask, evidence, mode=self.ictpd_mode
                                )
                            s.update(s_student)
                            losses["ictpd"] = s_loss
                        else:
                            losses["ictpd"] = anchor
                    teacher_losses["ictpd"] = t_loss
                    stats.update(s)
                elif self.ictpd_mode.startswith("v4_"):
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
                if self.ecsr_mode in ("v8_full", "v9_full"):
                    if selection is not None:
                        with torch.no_grad():
                            replays = self._v6_replay_logits(p1, p2, feats, mask, selection)
                            stats.update(self.ecsr.select_stats(selection))
                        with torch.autocast(device_type=t1.device.type, enabled=False):
                            views = main, replays["plus"], replays["minus"]
                            if self.ecsr_mode == "v9_full":
                                losses["ecsr"], repair, deltas["ecsr"] = self.ecsr.region_loss(
                                    views, mask, selection, i_owned=i_owned
                                )
                            else:
                                losses["ecsr"], repair = self.ecsr.region_loss(views, mask, selection)
                        stats.update(repair)
                    teacher_losses["ecsr"] = None
                elif self.ecsr_mode == "v7_full":
                    s_loss, s = self._ecsr_v7_e7(p1, p2, feats, main, mask, gens, boost)
                    if student_active:
                        losses["ecsr"] = s_loss
                    teacher_losses["ecsr"] = None
                    stats.update(s)
                elif self.ecsr_mode.startswith("v6_"):
                    s_loss, s = self._ecsr_v6_e6(p1, p2, feats, main, mask, gens)
                    if student_active:
                        losses["ecsr"] = s_loss
                    teacher_losses["ecsr"] = None
                    stats.update(s)
                elif self.ecsr_mode.startswith("v5_"):
                    cf_gen = gens.get("ecsr_cf", gens.get("ecsr"))
                    sel_gen = gens.get("ecsr_sel", cf_gen)
                    rand_gen = gens.get("ecsr_rand", sel_gen)
                    shuf_gen = gens.get("ecsr_shuffle", gens.get("ecsr_gate", cf_gen))
                    if self.ecsr_mode in ("v5_full", "v5_random", "v5_joint"):
                        eff = evidence if (self.ecsr_mode == "v5_joint" and evidence_active) else None
                        if self.ecsr_mode == "v5_joint" and evidence_active and eff is None:
                            raise RuntimeError(
                                "ECSR v5_joint with evidence_active=True requires evidence "
                                "from an ICTPD v5 teacher"
                            )
                        s_loss, s = self._ecsr_v5_e5(
                            p1, p2, feats, main, mask, gens, evidence=eff
                        )
                        if student_active:
                            losses["ecsr"] = s_loss
                        teacher_losses["ecsr"] = None
                        stats.update(s)
                    else:
                        eff = evidence if (self.ecsr_mode == "v5_evidence" and evidence_active) else None
                        if self.ecsr_mode == "v5_evidence" and evidence_active and eff is None:
                            raise RuntimeError(
                                "ECSR v5_evidence with evidence_active=True requires evidence "
                                "from an ICTPD v5 teacher"
                            )
                        with torch.autocast(device_type=t1.device.type, enabled=False):
                            s_loss, t_loss, s = self.ecsr(
                                d1.float(), d2.float(), main.float(), mask,
                                generator=sel_gen, mode=self.ecsr_mode, evidence=eff,
                                shuffle_generator=shuf_gen, random_generator=rand_gen,
                            )
                        if student_active:
                            losses["ecsr"] = s_loss
                        teacher_losses["ecsr"] = t_loss
                        stats.update(s)
                elif self.ecsr_mode.startswith("v4_"):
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
                **({"innovation_deltas": deltas} if deltas else {}),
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
