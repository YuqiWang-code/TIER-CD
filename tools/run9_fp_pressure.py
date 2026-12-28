"""Run9 §8.4. Compare near-FP transfer pressure on fixed Run8-ALL validation outputs."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from tools import diagnose_v8 as d8
from models.innovations import ecsr_v9 as e9


def fp_pressure(m, state, reference, coeff, mass, reward):
    """Aggregate the same donor and receiver gradients before and after TP protection."""
    tp = state["y"] & state["pred"]
    p = tp * m.clamp(0, 1)
    h0 = torch.maximum(F.max_pool2d(p, 3, 1, 1), 0.5 * F.max_pool2d(p, 9, 1, 4))
    near, selected = state["groups"][:, 2], state["selected"][:, 2]
    slope = m.abs().sigmoid()
    weak = tp & (m > 0) & (m < 1)
    critical = near & (m > 0) & (m < 1)
    results = {}
    for name, ref in (("A", h0), ("B", reference[:, 1]), ("C", reference[:, 1])):
        donor = selected & (reward[:, 1] == 0)
        if name == "C":
            donor &= m >= 1
        candidate = near & ~selected & (ref > 0) & (m.abs() < 2)
        take, capacity = e9._receivers(state, candidate[:, None], ref[:, None],
                                       2 * mass[1].clamp_min(1), slope[:, None])
        give = donor * coeff * slope
        budget = give.sum((1, 2), keepdim=True)
        capacity = capacity[:, 0]
        q = torch.minimum(e9.TRANSFER_CAP * budget, capacity)
        delta = q * (take[:, 0] * slope / capacity.clamp_min(1e-30)
                     - give / budget.clamp_min(1e-30))
        with torch.enable_grad():
            grid = m.new_zeros((len(m), 1, m.shape[-2] // 4, m.shape[-1] // 4), requires_grad=True)
            up = F.interpolate(grid, scale_factor=4, mode="bilinear", align_corners=False)
            grad, = torch.autograd.grad(up, grid, delta[:, None])
        r = F.interpolate(grad, scale_factor=4, mode="bilinear", align_corners=False)[:, 0]
        results[name] = dict(q=float(q.sum()), weak_pressure=float(r[weak].relu().sum()),
                             critical_net=float(r[critical].sum()), added_n=int((candidate & (q > 0)).sum()))
    return results


def aggregate(batches):
    result = {}
    for name in ("A", "B", "C"):
        sums = {key: sum(batch[name][key] for batch in batches) for key in batches[0][name]}
        q = sums["q"]
        sums["pressure_per_q"] = sums["weak_pressure"] / q if q else None
        result[name] = sums
    return result


@torch.no_grad()
def replay(args, label, epoch):
    dataset = f"{label}-CD-256"
    folder = Path("v1_tier") / f"Run8_ALL_{label}_seed42_strict" / dataset
    device = torch.device("cpu")
    record = d8.d6._load_checkpoint(args.ckpt_root / folder / f"diagnostic_epoch_{epoch:03d}.pth",
                                    args.output_root / folder / "config.json", device)
    model = record["model"].eval()
    data = d8.build_eval_dataset(args.data_root, dataset, "val", 0, 256)
    indices = d8.select_samples(data.records, 256, 42)[0]
    selector = e9.ECSRV9()
    batches = []
    for index, (a, b, mask, _) in enumerate(DataLoader(Subset(data, indices), batch_size=8)):
        clean = d8.encode_forward(model, a, b)
        logits = clean[-1]
        state = selector.select(logits, mask, generator=d8.d7._seeded(device, 42, index, 17))
        views = model._v6_replay_logits(*clean[:3], mask, state)
        m = e9._margin(logits)[:, 0]
        interior, reference = e9._references(m, state)
        terms = selector._region_terms((logits, views["plus"], views["minus"]), state, interior)
        # I9 only claims internal FN and far FP. The near-FP direction is independent.
        batches.append(fp_pressure(m, state, reference, *terms[-3:]))
    return dict(dataset=dataset, epoch=epoch, samples=len(indices), variants=aggregate(batches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/TIER-CD"))
    parser.add_argument("--output-root", type=Path, default=Path("/home/yqwang/outputs/TIER-CD"))
    parser.add_argument("--data-root", default="/share_datasets/CD")
    args = parser.parse_args()
    torch.set_num_threads(4)
    d8.deterministic_setup()
    print(json.dumps(dict(source="Run8_ALL", split="val", device="cpu", precision="fp32",
                          seed=42, batch_size=8, unweighted=True,
                          rows=[replay(args, label, epoch) for label in ("LEVIR", "SYSU")
                                for epoch in (30, 10, 59)]), indent=2))
