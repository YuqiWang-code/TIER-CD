"""Parameter / FLOPs reporting. FLOPs counted with fvcore for two 256x256 inputs."""

import torch

from .model import TwoInputWrapper, count_parameters


@torch.no_grad()
def model_complexity(model, input_size=256, device="cuda", verbose=False, deploy_model=None):
    """Report deploy/train parameter counts and deploy-model FLOPs.

    Deep-supervision auxiliary heads are training-only; ``deploy_model`` (if given)
    defines deployment parameters and FLOPs, while ``model`` gives train parameters.
    """
    was_training = model.training
    model = model.to(device).eval()
    train_params = count_parameters(model)
    deploy = (deploy_model or model).to(device).eval()
    deploy_params = count_parameters(deploy)
    result = {
        "params": int(deploy_params),
        "params_m": deploy_params / 1e6,
        "deploy_params": int(deploy_params),
        "deploy_params_m": deploy_params / 1e6,
        "train_params": int(train_params),
        "train_params_m": train_params / 1e6,
        "input_size": int(input_size),
        "flops": None,
        "flops_g": None,
        "unsupported_ops": [],
    }
    try:
        from fvcore.nn import FlopCountAnalysis

        wrapper = TwoInputWrapper(deploy).eval()
        x1 = torch.randn(1, 3, input_size, input_size, device=device)
        x2 = torch.randn(1, 3, input_size, input_size, device=device)
        fca = FlopCountAnalysis(wrapper, (x1, x2))
        fca.unsupported_ops_warnings(verbose)
        fca.uncalled_modules_warnings(verbose)
        total = fca.total()
        result["flops"] = int(total)
        result["flops_g"] = total / 1e9
        result["flops_by_operator"] = {op: int(count) for op, count in fca.by_operator().items()}
        try:
            result["unsupported_ops"] = sorted(fca.unsupported_operations())
        except Exception:
            pass
    except Exception as exc:  # fvcore missing or unsupported op
        result["flops_error"] = repr(exc)
    model.train(was_training)
    if deploy is not model:
        deploy.eval()
    return result
