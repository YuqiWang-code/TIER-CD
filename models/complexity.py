"""Parameter / FLOPs reporting. FLOPs counted with fvcore for two 256x256 inputs."""

import torch

from .model import TwoInputWrapper


@torch.no_grad()
def model_complexity(model, input_size=256, device="cuda", verbose=False):
    model = model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result = {
        "params": int(params),
        "params_m": params / 1e6,
        "trainable": int(trainable),
        "trainable_m": trainable / 1e6,
        "input_size": int(input_size),
        "flops": None,
        "flops_g": None,
    }
    try:
        from fvcore.nn import FlopCountAnalysis

        wrapper = TwoInputWrapper(model).eval()
        x1 = torch.randn(1, 3, input_size, input_size, device=device)
        x2 = torch.randn(1, 3, input_size, input_size, device=device)
        fca = FlopCountAnalysis(wrapper, (x1, x2))
        fca.unsupported_ops_warnings(verbose)
        fca.uncalled_modules_warnings(verbose)
        total = fca.total()
        result["flops"] = int(total)
        result["flops_g"] = total / 1e9
    except Exception as exc:  # fvcore missing or unsupported op
        result["flops_error"] = repr(exc)
    model.train()
    return result
