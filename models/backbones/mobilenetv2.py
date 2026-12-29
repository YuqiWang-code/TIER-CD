"""Shared frozen-architecture MobileNetV2 encoder (pretrained, fully fine-tuned).

Feature taps (torchvision ``mobilenet_v2().features``):
    features[:2]   -> stride 2,  16 channels (C10 detail tap)
    features[:4]   -> stride 4,  24 channels
    features[4:7]  -> stride 8,  32 channels
    features[7:14] -> stride 16, 96 channels
    features[14:19]-> stride 32, 1280 channels

Both temporal inputs use the same module instance (weights shared); the two
forward passes are both counted in FLOPs.
"""

import os

import torch
import torch.nn as nn
import torchvision

DEFAULT_WEIGHTS = "/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth"
FEATURE_CHANNELS = (24, 32, 96, 1280)
TAPS = ((0, 4), (4, 7), (7, 14), (14, 19))


def _extract_state_dict(obj):
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise RuntimeError("unsupported checkpoint format for MobileNetV2 weights")
    return obj


class MobileNetV2Encoder(nn.Module):
    def __init__(self, weights_path=DEFAULT_WEIGHTS, pretrained=True):
        super().__init__()
        backbone = torchvision.models.mobilenet_v2(weights=None)
        self.features = backbone.features
        self.out_channels = FEATURE_CHANNELS
        self.load_report = {"path": str(weights_path), "loaded": 0, "total": 0, "missing": [], "unexpected": []}
        if pretrained:
            if not weights_path or not os.path.isfile(weights_path):
                raise FileNotFoundError(f"MobileNetV2 weights not found: {weights_path}")
            state = _extract_state_dict(torch.load(weights_path, map_location="cpu"))
            # Accept both features-only keys ("0.0.weight") and full-model keys ("features.0.0.weight").
            if any(k.startswith("features.") for k in state):
                state = {k[len("features."):]: v for k, v in state.items() if k.startswith("features.")}
            target = self.features.state_dict()
            missing = [k for k in target if k not in state]
            unexpected = [k for k in state if k not in target]
            merged = dict(target)
            merged.update({k: v for k, v in state.items() if k in target})
            self.features.load_state_dict(merged)
            self.load_report.update(
                loaded=len(target) - len(missing), total=len(target), missing=missing, unexpected=unexpected
            )
            if len(missing) > 0:
                raise RuntimeError(f"MobileNetV2 weights incomplete, missing keys: {missing[:5]}")

    def forward(self, x, *, with_shallow=False):
        feats = []
        for start, end in TAPS:
            if with_shallow and start == 0:
                x = self.features[:2](x)
                feats.append(x)
                start = 2
            x = self.features[start:end](x)
            feats.append(x)
        return feats

    def forward_until(self, x, stage=3):
        """Run only the first ``stage`` feature taps (Run2 eval views stop at stage 3).

        Shared weights/BN with ``forward``; calling this does not alter the main path.
        """
        stage = int(stage)
        if stage < 1 or stage > len(TAPS):
            raise ValueError(f"stage must be in 1..{len(TAPS)}, got {stage}")
        feats = []
        for start, end in TAPS[:stage]:
            x = self.features[start:end](x)
            feats.append(x)
        return feats
