"""Run10 paired training, confidence penalty, branch probes and full-val detail accounting."""

import math
from collections import Counter
from copy import deepcopy

import torch
import torch.nn.functional as F

from .metrics import ConfusionMatrix

PROBE_EPOCHS = (10, 30, 59, 100)
PARAMS = 2_925_610
MAX_GFLOPS = 1.20
CONF_MARGIN = math.log(19)
TRAIN_FIELDS = ("confidence_weight", "confidence_loss", "clip_fraction", "clipped_grad_norm")
FLIPS = ("fn_to_tp", "tp_to_fn", "fp_to_tn", "tn_to_fp")
VAL_FIELDS = ("region_tp", "region_fp", "region_fn", "region_tn", "region_f1",
              "extreme_fn", "extreme_fp", "balanced_brier", "detail_mean_abs_max", *FLIPS)


def check_budget(profile, *, require_flops=True):
    if profile["deploy_params"] != PARAMS:
        raise ValueError(f"Run10 expected {PARAMS} deploy parameters, got {profile['deploy_params']}")
    flops = profile.get("flops_g")
    if flops is None and not require_flops:
        return
    if flops is None or not 0 < flops <= MAX_GFLOPS:
        raise ValueError(f"Run10 FLOPs missing or over budget: {flops}, {profile.get('flops_error', '')}")


SYSU_EMA = dict(start=5, update_every=10, decay=0.99, validation="ema")


def ema_config(args):
    return SYSU_EMA if args.dataset == "SYSU-CD-256" else None


def make_ema(model, args):
    """Start averaging at the SYSU fork, including the separate raw control."""
    if not ema_config(args) or args.run10_prefix:
        return None
    return deepcopy(model).eval().requires_grad_(False)


@torch.no_grad()
def update_ema(ema, online):
    """Keep FP32 parameters and running BN moments on the same time scale."""
    for target, value in zip(ema.parameters(), online.parameters(), strict=True):
        target.lerp_(value, 1. - SYSU_EMA["decay"])
    for target, value in zip(ema.buffers(), online.buffers(), strict=True):
        if target.is_floating_point():
            target.lerp_(value, 1. - SYSU_EMA["decay"])
        else:
            target.copy_(value)


def confidence_weight(args, epoch):
    if args.dataset != "SYSU-CD-256" or args.run10_raw:
        return 0.0
    return 0.01 * min(1.0, max(0.0, (epoch - 19) / 10))


def confidence_loss(logits, mask):
    """One half per class, including the non-violating pixels in each denominator."""
    margin = logits[:, 1].float() - logits[:, 0].float()
    pos, neg = mask == 1, mask == 0
    return 0.5 * (
        (F.relu(margin - CONF_MARGIN) * pos).sum() / pos.sum().clamp_min(1)
        + (F.relu(-margin - CONF_MARGIN) * neg).sum() / neg.sum().clamp_min(1)
    )


def flip_masks(region, final, mask):
    pos, neg = mask == 1, mask == 0
    return torch.stack((pos & ~region & final, pos & region & ~final,
                        neg & region & ~final, neg & ~region & final))


def bn_counts(model):
    """Batch counters from the two single-image passes and one fused pass."""
    return {name: module.num_batches_tracked.clone() for name, module in model.named_modules()
            if isinstance(module, torch.nn.BatchNorm2d)}


@torch.no_grad()
def probe_detail(model, previous, aux, mask, logits):
    updates = Counter()
    now = bn_counts(model)
    for name, n in zip(now, torch.stack([now[k] - previous[k] for k in now]).tolist()):
        single = name.startswith(("encoder.", "proj."))
        if n != (2 if single else 1):
            raise RuntimeError(f"Run10 unexpected BN updates in {name}: {n}")
        updates["twice" if single else "once"] += 1

    b, r = aux["b"], aux["r"].float()
    pred = logits.argmax(1).bool()
    batch, height, width = mask.shape
    cells = (batch, height // 4, 4, width // 4, 4)
    drift = r.reshape(cells).mean((2, 4)).abs()
    gt = mask.reshape(cells)
    pure = (gt == 1).all((2, 4)) | (gt == 0).all((2, 4))
    mixed = ~pure & (gt != 255).all((2, 4))
    # Opening with a 3x3 square removes thin foreground and narrow tips.
    fg, bg = mask == 1, mask == 0
    core = F.max_pool2d((~fg).float(), 3, 1, 1) == 0
    thin = fg & (F.max_pool2d(core.float(), 3, 1, 1) == 0)
    band = bg & (F.max_pool2d(thin.float(), 3, 1, 1) > 0)
    empty = bg & ~fg.any((1, 2), keepdim=True)
    result = dict(bn_updates=dict(updates),
                  pure_drift_max=drift.masked_fill(~pure, 0).max().item(),
                  mixed_drift_max=drift.masked_fill(~mixed, 0).max().item(),
                  phase_errors=((pred != fg) & (fg | bg)).reshape(cells).sum((0, 1, 3)).flatten().tolist())
    for key, pixels in (("thin", thin), ("thin_band", band), ("empty", empty)):
        result[key] = dict(pixels=int(pixels.sum()), region_positive=int(((b > 0) & pixels).sum()),
                           final_positive=int((pred & pixels).sum()), margin_shift=float((r * pixels).sum()
                           / pixels.sum().clamp_min(1)))
    return result


def gradient_probe(model, main, losses, wi, we, step, aux, mask, logits, previous_bn):
    """Compare each weighted objective to the main loss on its own output weights."""
    targets = (model.head.weight, model.detail.out.weight)
    gmain = torch.autograd.grad(main, targets, retain_graph=True)
    result = dict(step=step, ictpd_ecsr_cos=None)
    for i, (name, weight) in enumerate((("ictpd", wi), ("ecsr", we))):
        if weight == 0:
            continue
        grad = torch.autograd.grad(weight * losses[name], targets, retain_graph=True, allow_unused=True)
        if grad[1-i] is not None and torch.count_nonzero(grad[1-i]):
            raise RuntimeError(f"{name} reached the other Run10 output head")
        a, b = gmain[i].flatten(), grad[i].flatten()
        na, nb = a.norm().item(), b.norm().item()
        result[name + "_main_grad_norm"] = na
        result[name + "_grad_norm"] = nb
        result[name + "_ratio"] = nb / na if na else None
        result[name + "_cos"] = F.cosine_similarity(a, b, dim=0).item() if na and nb else None
    result.update({k: int(v) for k, v in aux["innovation_stats"].items() if k.endswith("_n")})
    changes = flip_masks(aux["b"].detach() > 0, logits.detach().argmax(1).bool(), mask)
    result.update(zip(FLIPS, changes.sum((1, 2, 3)).tolist()))
    result.update(probe_detail(model, previous_bn, aux, mask, logits))
    return result


class DetailValidation:
    """Single pass over all validation pairs. The official selection still uses final logits."""

    def __init__(self, dataset, device):
        self.dataset = dataset
        self.cm = ConfusionMatrix(device=device)
        self.counts = torch.zeros(4, 20, dtype=torch.int64, device=device)
        self.objects = Counter()
        self.extreme = torch.zeros(2, dtype=torch.int64, device=device)
        self.squared = torch.zeros(2, dtype=torch.float64, device=device)
        self.mean_error = torch.zeros((), device=device)

    @torch.no_grad()
    def update(self, b, r, logits, pred, mask):
        from .run10_objects import object_flips

        region = b > 0
        self.cm.update(region.long(), mask)
        self.objects.update(object_flips(region, pred.bool(), mask, self.dataset))
        flips = flip_masks(region, pred.bool(), mask)
        n, h, w = mask.shape
        tiles = mask.reshape(n, h // 4, 4, w // 4, 4)
        fg, bg = (tiles == 1).all((2, 4)), (tiles == 0).all((2, 4))
        mixed = (tiles != 255).all((2, 4)) & ~fg & ~bg
        grid = flips.reshape(4, n, h // 4, 4, w // 4, 4)
        phase = grid.sum((1, 2, 4)).reshape(4, 16)
        self.counts[:, 0] += phase.sum(1)
        self.counts[:, 4:] += phase
        per_tile = grid.sum((3, 5))
        for i, sel in enumerate((fg, bg, mixed), 1):
            self.counts[:, i] += (per_tile * sel).sum((1, 2, 3))
        p = (logits[:, 1].float() - logits[:, 0].float()).sigmoid()
        pos, neg = mask == 1, mask == 0
        self.extreme += torch.stack(((pos & (p <= .05)).sum(), (neg & (p > .95)).sum()))
        self.squared += torch.stack((((1 - p).square() * pos).sum(), (p.square() * neg).sum()))
        drift = r.float().reshape_as(tiles).mean((2, 4)).abs().max()
        self.mean_error = torch.maximum(self.mean_error, drift)

    def compute(self, final):
        a = self.cm.compute()
        region = {"region_" + k: a[k] for k in ("tp", "fp", "fn", "tn", "f1")}
        rows = self.counts.T.tolist()
        changes = [dict(zip(FLIPS, row)) for row in rows]
        gain, lost, removed, added = rows[0]
        if (a["tp"] + gain - lost != final["tp"] or a["fp"] + added - removed != final["fp"]):
            raise RuntimeError("Run10 detail transitions differ from the full validation matrix")
        brier = self.squared.tolist()
        fn, fp = self.extreme.tolist()
        return dict(**region, **changes[0], extreme_fn=fn, extreme_fp=fp,
                    balanced_brier=0.5 * (brier[0] / max(1, a["tp"] + a["fn"])
                                          + brier[1] / max(1, a["tn"] + a["fp"])),
                    detail_mean_abs_max=self.mean_error.item(),
                    detail_groups=dict(pure_fg=changes[1], pure_bg=changes[2], mixed=changes[3],
                                       phase=changes[4:], objects={k: int(v) for k, v in self.objects.items()}))
