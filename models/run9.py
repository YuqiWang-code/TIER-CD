"""Run9 auxiliary loss increments on the shared 1x1 classification head."""

import torch


def head_delta_probe(head, main_loss, deltas, wi, we):
    """Compare weighted v9-v8 differences on the same forward, before clipping."""
    def gradient(loss):
        return torch.autograd.grad(loss, head.weight, retain_graph=True)[0].float().flatten()

    main = gradient(main_loss)
    main_norm = main.norm().item()
    result = {"head_main_grad_norm": main_norm}
    vectors = {}
    for name, weight in (("ictpd", wi), ("ecsr", we)):
        if weight > 0:
            vectors[name] = gradient(weight * deltas[name].float())
    if len(vectors) == 2:
        # Sum before crossing the BF16 classifier so the combined gradient rounds once.
        vectors["joint"] = gradient(wi * deltas["ictpd"].float() + we * deltas["ecsr"].float())
    for name, vector in vectors.items():
        norm = vector.norm().item()
        prefix = f"head_{name}_delta_"
        result[prefix + "grad_norm"] = norm
        result[prefix + "ratio"] = norm / main_norm if main_norm else None
        result[prefix + "cos"] = (
            (main.dot(vector) / (main_norm * norm)).clamp(-1, 1).item()
            if norm and main_norm else None
        )
    return result
