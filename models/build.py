"""Shared model construction/loading so train.py and test.py interpret a checkpoint identically."""

import torch

from .backbones.mobilenetv2 import DEFAULT_WEIGHTS
from .model import TIERBaseline, deploy_state_dict


def model_config(args_dict):
    """Extract architecture switches; old Run0 checkpoints lack them and get Run0 defaults."""
    architecture = args_dict.get("architecture", "C1")
    return {
        "architecture": architecture,
        "tfm_mode": args_dict.get("tfm_mode", "diff_mean" if architecture == "C10" else "concat"),
        "deep_supervision": bool(args_dict.get("deep_supervision", False)),
        "joint_encode": bool(args_dict.get("joint_encode", False)),
        # v1 innovations: training-only, not part of the deployment graph.
        "ictpd_mode": args_dict.get("ictpd_mode", "off"),
        "ecsr_mode": args_dict.get("ecsr_mode", "off"),
        # Run3: router_mode='v3' IS part of the deployment graph (EvidenceRouter).
        "router_mode": args_dict.get("router_mode", "off"),
    }


def build_model(args_dict, encoder_weights=DEFAULT_WEIGHTS, pretrained=True):
    return TIERBaseline(encoder_weights=encoder_weights, pretrained=pretrained, **model_config(args_dict))


def build_deploy_model(args_dict):
    """Rebuild the recorded deployment graph, including C10 context and detail."""
    cfg = model_config(args_dict)
    cfg["deep_supervision"] = False
    cfg["ictpd_mode"] = "off"
    cfg["ecsr_mode"] = "off"
    return TIERBaseline(encoder_weights=None, pretrained=False, **cfg)


def load_model(path, device="cuda"):
    """Rebuild the exact architecture recorded in the checkpoint and strict-load weights."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    model = build_model(ckpt.get("args", {}), encoder_weights=None, pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model, ckpt


def load_deploy_model(path, device="cuda"):
    """Deployment model: same architecture minus aux heads, weights filtered and strict-loaded."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = deploy_state_dict(ckpt["model"])
    model = build_deploy_model(ckpt.get("args", {}))
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model, ckpt
