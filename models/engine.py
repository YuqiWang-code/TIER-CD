"""Training / evaluation utilities (DDP, BF16, CE + Lovasz, cosine schedule)."""

import glob
import math
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler, Subset

from . import run7, run8, run9, run10
from .data import ChangeDetectionDataset
from .innovations.common import InnovationStats, make_generator, pulse_schedule, stream_generator
from .innovations.ictpd_v7 import summarize_i7_stats
from .innovations.ictpd_v8 import summarize_i8_stats
from .innovations.ecsr_v8 import summarize_e8_stats
from .losses import binary_lovasz_loss, binary_lovasz_softmax_loss, native_aux_ce
from .metrics import ConfusionMatrix
from .model import unwrap_inference


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_distributed() else 0


def get_world_size():
    return dist.get_world_size() if is_distributed() else 1


def is_main_process():
    return get_rank() == 0


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def build_optimizer(model, lr_backbone, lr_head, weight_decay):
    backbone_params, head_params, aux_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            backbone_params.append(param)
        elif name.startswith(("ictpd.", "ecsr.")):
            aux_params.append(param)
        else:
            head_params.append(param)
    groups = [
        {"params": backbone_params, "lr": lr_backbone, "base_lr": lr_backbone, "name": "backbone"},
        {"params": head_params, "lr": lr_head, "base_lr": lr_head, "name": "head"},
    ]
    if aux_params:
        # Run2: auxiliary parameters (ICTPD predictor / ECSR teacher) get their own group
        # after the two main groups so the main parameter order matches B exactly.
        groups.append({"params": aux_params, "lr": lr_head, "base_lr": lr_head, "name": "aux"})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def lr_at(step, total_steps, warmup_steps, base_lr, min_lr):
    if warmup_steps > 0 and step < warmup_steps:
        return min_lr + (base_lr - min_lr) * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lrs(optimizer, step, total_steps, warmup_steps, min_lr, *, backbone_scale=1.0):
    lrs = {}
    for group in optimizer.param_groups:
        lr = lr_at(step, total_steps, warmup_steps, group["base_lr"], min_lr)
        if backbone_scale != 1.0 and group.get("name") == "backbone":
            lr = min_lr + backbone_scale * (lr - min_lr)
        group["lr"] = lr
        lrs[group.get("name", "group")] = lr
    return lrs


def build_loaders(args, world_size, generator=None):
    train_set = ChangeDetectionDataset(
        args.data_root,
        args.dataset,
        "train",
        crop_size=args.crop_size,
        train=True,
        limit=args.limit_train,
        aug=args.aug,
    )
    if getattr(args, "impl_version_num", None) in (8, 9, 10) and train_set.dataset_dir == "SYSU-CD-256":
        train_set.weak_photo_seed = args.seed
    eval_split = "val" if args.protocol == "strict" else "test"
    eval_set = ChangeDetectionDataset(
        args.data_root,
        args.dataset,
        eval_split,
        crop_size=args.crop_size,
        train=False,
        limit=args.limit_test,
    )
    if world_size > 1:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size, shuffle=True, drop_last=True)
    else:
        train_sampler = None
    per_gpu = max(1, args.batch_size // world_size)
    train_loader = DataLoader(
        train_set,
        batch_size=per_gpu,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
        persistent_workers=args.workers > 0 and getattr(args, "impl_version_num", None) not in (7, 8, 9, 10),
        generator=generator,
    )
    return train_set, eval_set, train_loader, train_sampler, eval_split


@torch.no_grad()
def evaluate(model, dataset, device, batch_size=1, num_workers=4, amp=True, thresholds=None, error_partition=False):
    """Exact evaluation over every sample exactly once, independent of batch padding.

    ``thresholds=None`` uses argmax (the official 0.50 operating point). A list of
    thresholds accumulates one global confusion matrix per threshold in a single pass.
    """
    raw = unwrap(model)
    was_training = raw.training
    raw.eval()
    world, rank = get_world_size(), get_rank()

    if world > 1:
        for buf in raw.buffers():
            dist.broadcast(buf.data, src=0)

    indices = list(range(rank, len(dataset), world))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    keys = [0.5] if thresholds is None else list(thresholds)
    cms = {k: ConfusionMatrix(num_classes=2, device=device) for k in keys}
    bins = torch.zeros(len(run8.ERROR_FIELDS), dtype=torch.int64, device=device) if error_partition else None
    details = None
    if error_partition and thresholds is None and getattr(raw, "architecture", None) == "C10":
        details = run10.DetailValidation(dataset.dataset_dir, device)
    total = 0
    for t1, t2, mask, _ in loader:
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            if details is not None:
                logits, b, r = raw.forward_c10(t1, t2)
            else:
                logits = unwrap_inference(raw(t1, t2))
        logits = logits.float()
        if thresholds is None:
            pred = logits.argmax(dim=1)
            cms[0.5].update(pred, mask)
            if bins is not None:
                bins += run8.error_counts(pred, mask)
            if details is not None:
                details.update(b, r, logits, pred, mask)
        else:
            prob = logits.softmax(dim=1)[:, 1]
            for th in keys:
                cms[th].update((prob > th).long(), mask)
        total += mask.shape[0]

    total_t = torch.tensor([total], dtype=torch.int64, device=device)
    if world > 1:
        dist.all_reduce(total_t, op=dist.ReduceOp.SUM)
        if bins is not None:
            dist.all_reduce(bins, op=dist.ReduceOp.SUM)
    for cm in cms.values():
        cm.all_reduce()
    if int(total_t.item()) != len(dataset):
        raise RuntimeError(f"evaluation covered {int(total_t.item())} samples, expected {len(dataset)}")

    def pack(cm):
        m = cm.compute()
        pixels = int(cm.mat.sum().item())
        m["num_images"] = int(total_t.item())
        m["total_pixels"] = pixels
        m["pred_fg_ratio"] = (m["tp"] + m["fp"]) / max(pixels, 1)
        m["gt_fg_ratio"] = (m["tp"] + m["fn"]) / max(pixels, 1)
        return m

    raw.train(was_training)
    if thresholds is None:
        metrics = pack(cms[0.5])
        if bins is not None:
            counts = bins.tolist()
            if sum(counts[:2]) != metrics["fn"] or sum(counts[2:5]) != metrics["fp"]:
                raise RuntimeError("Validation error partition differs from confusion matrix")
            metrics.update(zip(run8.ERROR_FIELDS, counts))
        if details is not None:
            metrics.update(details.compute(metrics))
        return metrics
    return {float(k): pack(cm) for k, cm in cms.items()}


def cutmix_batch(t1, t2, mask, prob):
    """Paired CutMix: the same donor image/region is pasted into T1, T2 and GT."""
    if prob <= 0 or random.random() >= prob:
        return t1, t2, mask
    b, _, h, w = t1.shape
    if b < 2:
        return t1, t2, mask
    perm = torch.randperm(b, device=t1.device)
    lam = float(np.random.beta(1.0, 1.0))
    ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_w, cut_h = int(w * ratio), int(h * ratio)
    if cut_w < 1 or cut_h < 1:
        return t1, t2, mask
    cx, cy = random.randint(0, w - 1), random.randint(0, h - 1)
    x0, y0 = max(cx - cut_w // 2, 0), max(cy - cut_h // 2, 0)
    x1, y1 = min(x0 + cut_w, w), min(y0 + cut_h, h)
    src1, src2, srcm = t1[perm].clone(), t2[perm].clone(), mask[perm].clone()
    t1[:, :, y0:y1, x0:x1] = src1[:, :, y0:y1, x0:x1]
    t2[:, :, y0:y1, x0:x1] = src2[:, :, y0:y1, x0:x1]
    mask[:, y0:y1, x0:x1] = srcm[:, y0:y1, x0:x1]
    return t1, t2, mask


def innovation_ramp(epoch, start, ramp):
    """Per-epoch weight of the innovation losses (0 before ``start``, then linear)."""
    ramp = max(int(ramp), 1)
    return min(1.0, max(0.0, (int(epoch) - int(start) + 1) / ramp))


def _innovation_grad_diag(model, main_loss, innovation_losses, i_weight_eff, e_weight_eff, epoch):
    """Pre-backward gradient norm / cosine between main_loss and weighted innovation loss.

    Uses ``torch.autograd.grad`` (never writes ``.grad``) with ``retain_graph=True`` so the
    normal ``loss.backward()`` afterwards is unaffected. Only called on a few probe epochs.
    """
    base_model = model.module if hasattr(model, "module") else model
    named = [
        (name, p) for name, p in base_model.named_parameters()
        if p.requires_grad and not name.startswith(("ictpd.", "ecsr."))
    ]
    weighted = []
    if "ictpd" in innovation_losses and i_weight_eff > 0:
        weighted.append(i_weight_eff * innovation_losses["ictpd"].float())
    if "ecsr" in innovation_losses and e_weight_eff > 0:
        weighted.append(e_weight_eff * innovation_losses["ecsr"].float())
    if not weighted or not named:
        return None
    innov = sum(weighted)
    params = [p for _, p in named]
    g_main = torch.autograd.grad(main_loss, params, retain_graph=True, allow_unused=True)
    g_innov = torch.autograd.grad(innov, params, retain_graph=True, allow_unused=True)

    def flat(grads):
        return torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, (_, p) in zip(grads, named)
        ])

    gm, gi = flat(g_main), flat(g_innov)
    main_norm, innov_norm = float(gm.norm()), float(gi.norm())
    if main_norm > 0 and innov_norm > 0:
        cos = float(torch.dot(gm, gi) / (gm.norm() * gi.norm()))
    else:
        cos = 0.0
    return {
        "epoch": int(epoch),
        "main_grad_norm": main_norm,
        "innovation_grad_norm": innov_norm,
        "cos": cos,
    }


def train_one_epoch(model, loader, optimizer, device, epoch, steps_per_epoch, total_steps, args, print_fn=None, *, probe_steps=None, ema=None):
    model.train()
    version = getattr(args, "impl_version_num", None)
    paired = version in (7, 8, 9, 10)
    probe_epochs = run8.PROBE_EPOCHS if version in (8, 9) else (10, 30, 59)
    if probe_steps is None:
        probe_steps = (0, steps_per_epoch // 2, steps_per_epoch - 1)
    if version == 10:
        probe_epochs = run10.PROBE_EPOCHS
        conf_weight = run10.confidence_weight(args, epoch)
    slow_backbone = version == 9 and args.dataset == "SYSU-CD-256" and epoch >= 60
    if paired and torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    base_model = model.module if hasattr(model, "module") else model
    if (not paired or epoch < 60) and hasattr(base_model, "ictpd") and hasattr(base_model.ictpd, "begin_epoch"):
        # Snapshot the reference actually used by this epoch before any training
        # batches run; commit_epoch at the end only prepares the next epoch.
        base_model.ictpd.begin_epoch(epoch)
    amp = not args.no_amp
    policy = getattr(args, "innovation_policy", "legacy")
    ictpd_mode = getattr(args, "ictpd_mode", "off")
    ecsr_mode = getattr(args, "ecsr_mode", "off")
    innovation_on = ictpd_mode != "off" or ecsr_mode != "off"
    start = int(getattr(args, "innovation_start", 0))
    ramp_epochs = int(getattr(args, "innovation_ramp", 1))
    decay_start = int(getattr(args, "innovation_decay_start", 30))
    end = int(getattr(args, "innovation_end", 60))
    ecsr_student_start = int(getattr(args, "ecsr_student_start", 10))
    ictpd_student_start = int(getattr(args, "ictpd_student_start", start))
    wi = float(getattr(args, "ictpd_weight", 0.5))
    we = float(getattr(args, "ecsr_weight", 0.5))
    ictpd_teacher_modes = ("v3_full", "v3_no_interv", "v3_match",
                           "v4_full", "v4_no_interv",
                           "v5_full", "v5_no_interv", "v5_shuffle",
                           "v6_full", "v7_full", "v8_full", "v9_full")
    ecsr_teacher_modes = ("v2_full", "v2_no_cf", "v2_match", "v3_full", "v3_match", "v3_nocf")
    evidence_start = int(getattr(args, "evidence_start", 10))

    if innovation_on and policy == "pulse":
        i_pulse = pulse_schedule(epoch, ictpd_student_start, ramp_epochs, decay_start, end) if ictpd_mode != "off" else 0.0
        e_pulse = pulse_schedule(epoch, ecsr_student_start, ramp_epochs, decay_start, end) if ecsr_mode != "off" else 0.0
        # Teacher losses (ICTPD v3 predictor / ECSR predictor or repair head) train in
        # the active window [start, end) independent of the student pulse; they are
        # added to the total loss without multiplying by the student pulse.
        i_teacher_active = bool(ictpd_mode in ictpd_teacher_modes and start <= epoch < end)
        e_teacher_active = bool(ecsr_mode in ecsr_teacher_modes and start <= epoch < end)
        teacher_active = bool(i_teacher_active or e_teacher_active)
        innovation_active = bool(i_pulse > 0 or e_pulse > 0 or teacher_active)
        student_active = bool(i_pulse > 0 or e_pulse > 0)
        i_weight_eff = wi * i_pulse
        e_weight_eff = we * e_pulse
        ramp = i_pulse if ictpd_mode != "off" else e_pulse
    else:
        innovation_active = innovation_on
        student_active = innovation_on
        teacher_active = False
        ramp = innovation_ramp(epoch, start, ramp_epochs) if innovation_on else 0.0
        i_weight_eff = wi * ramp
        e_weight_eff = we * ramp

    sums = {"loss": 0.0, "ce": 0.0, "lovasz": 0.0, "main": 0.0, "aux2": 0.0, "aux3": 0.0,
            "i_weight_eff": 0.0, "e_weight_eff": 0.0, "e_teacher_loss": 0.0,
            "i_teacher_loss": 0.0,
            "main_grad_norm": 0.0, "aux_grad_norm": 0.0}
    if version == 10:
        sums.update(confidence_weight=0., confidence_loss=0., clip_fraction=0., clipped_grad_norm=0.)
    stats = InnovationStats() if innovation_on else None
    grad_diag = []
    # Per-step generators: seed/epoch/step/rank/stream, independent of the DataLoader RNG and
    # of each other, so joint arms cannot shift the I or E random stream.
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    seed0 = int(getattr(args, "seed", 2026))
    n = 0
    if paired and hasattr(loader, "generator") and loader.generator is not None:
        loader.generator.manual_seed(seed0 * 1000 + epoch)
    for step, (t1, t2, mask, names) in enumerate(loader):
        global_step = epoch * steps_per_epoch + step
        lrs = set_lrs(optimizer, global_step, total_steps, args.warmup_steps, args.min_lr,
                      backbone_scale=0.5 if slow_backbone else 1.0)
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        if getattr(args, "cutmix_prob", 0.0) > 0:
            t1, t2, mask = cutmix_batch(t1, t2, mask, args.cutmix_prob)

        gens = None
        if innovation_on and innovation_active:
            gens = {}
            if policy == "pulse":
                for stream in ("ictpd_view", "ictpd_gate", "ecsr_cf", "ecsr_gate",
                               "ecsr_sel", "ecsr_rand", "ecsr_shuffle"):
                    gens[stream] = stream_generator(device, seed0, epoch, step, rank, stream)
                gens["ictpd"] = gens["ictpd_view"]
                gens["ecsr"] = gens["ecsr_cf"]
            else:
                for name, salt in (("ictpd", 101), ("ecsr", 203)):
                    value = (seed0 * 1000003 + epoch * 100003 + step * 101 + rank * 17 + salt) % (2 ** 63 - 1)
                    gens[name] = make_generator(device, value)

        optimizer.zero_grad(set_to_none=True)
        probing = paired and student_active and epoch in probe_epochs and step in probe_steps
        if probing and version == 10:
            previous_bn = run10.bn_counts(base_model)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            if innovation_on and innovation_active:
                out = model(t1, t2, mask=mask, aux_generator=gens,
                            innovation_active=True, student_active=student_active,
                            evidence_active=epoch >= evidence_start and (version != 9 or i_weight_eff > 0))
            else:
                # Pulse policy with ramp=0: innovations exist but must not run a forward.
                # Pass innovation_active=False so the model keeps the pure main path.
                out = model(t1, t2, innovation_active=False)
        if isinstance(out, (tuple, list)):
            logits, aux = out[0], out[1]
        else:
            logits, aux = out, None
        logits = logits.float()
        if paired:
            # Avoid the spatial NLL CUDA reduction under strict determinism.
            logp = logits.log_softmax(1)
            ce = -torch.where(mask == 1, logp[:, 1], logp[:, 0])
            ce = ce.masked_fill(mask == 255, 0).sum() / (mask != 255).sum().clamp_min(1)
        else:
            ce = F.cross_entropy(logits, mask, ignore_index=255)
        if args.loss_type == "softmax":
            lov = binary_lovasz_softmax_loss(logits, mask, ignore=255)
        else:
            lov = binary_lovasz_loss(logits, mask, ignore=255)
        main_loss = ce + args.lovasz_weight * lov
        if paired and epoch == run7.PREFIX_EPOCHS and step == 0:
            run7.compare_batch(args, names, t1, t2, mask, logits, main_loss)
        loss = main_loss
        if version == 10:
            sums["confidence_weight"] += conf_weight
            if conf_weight:
                penalty = run10.confidence_loss(logits, mask)
                loss = loss + conf_weight * penalty
                sums["confidence_loss"] += penalty.detach().item()
        aux2 = aux3 = logits.sum() * 0.0
        innovation_losses = {}
        i_teacher_term = None
        e_teacher_term = None
        if isinstance(aux, dict):
            innovation_losses = dict(aux.get("innovation_losses", {}))
            if policy == "pulse":
                term_i = innovation_losses.get("ictpd")
                term_e = innovation_losses.get("ecsr")
                if term_i is not None and i_weight_eff > 0:
                    loss = loss + i_weight_eff * term_i
                if term_e is not None and e_weight_eff > 0:
                    loss = loss + e_weight_eff * term_e
                t_losses = aux.get("teacher_losses", {})
                if teacher_active and t_losses:
                    if t_losses.get("ictpd") is not None:
                        i_teacher_term = t_losses["ictpd"]
                        loss = loss + i_teacher_term
                    if t_losses.get("ecsr") is not None:
                        e_teacher_term = t_losses["ecsr"]
                        loss = loss + e_teacher_term
            else:
                for name, weight in (("ictpd", wi), ("ecsr", we)):
                    term = innovation_losses.get(name)
                    if term is not None:
                        loss = loss + ramp * weight * term
            if stats is not None:
                stats.update(aux.get("innovation_stats", {}))
        elif aux is not None:
            aux2 = native_aux_ce(aux[0], mask)
            aux3 = native_aux_ce(aux[1], mask)
            loss = main_loss + 0.4 * aux2 + 0.2 * aux3

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"non-finite loss at rank={rank} epoch={epoch} step={step} "
                f"loss={float(loss.detach())} main={float(main_loss.detach())} "
                f"innov={ {k: float(v.detach()) for k, v in innovation_losses.items()} }"
            )

        if probing:
            if version == 10:
                diag = run10.gradient_probe(base_model, main_loss, innovation_losses,
                                            i_weight_eff, e_weight_eff, step, aux, mask, logits, previous_bn)
            else:
                diag = run7.gradient_probe(base_model, main_loss, innovation_losses, i_weight_eff, e_weight_eff,
                                           step, null_zero_cos=version in (8, 9))
            if version == 9:
                diag.update(run9.head_delta_probe(
                    base_model.head, main_loss, aux["innovation_deltas"], i_weight_eff, e_weight_eff
                ))
            diag.update({k: int(v) for k, v in aux["innovation_stats"].items() if k.startswith("joint_")})
            grad_diag.append(diag)
        elif not paired and policy == "pulse" and innovation_active and step == 0 and epoch in (5, 6, 10, 30, 59, 60):
            diag = _innovation_grad_diag(model, main_loss, innovation_losses, i_weight_eff, e_weight_eff, epoch)
            if diag is not None:
                grad_diag.append(diag)
                if print_fn and is_main_process():
                    print_fn(
                        f"[grad-diag] epoch={epoch} main_norm={diag['main_grad_norm']:.4f} "
                        f"innov_norm={diag['innovation_grad_norm']:.4f} cos={diag['cos']:.4f}",
                        flush=True,
                    )

        loss.backward()
        if innovation_on and step % max(args.print_freq, 1) == 0:
            base_model = model.module if hasattr(model, "module") else model
            for name, param in base_model.named_parameters():
                if name.startswith(("ictpd.", "ecsr.")) and param.grad is not None:
                    if not torch.isfinite(param.grad).all():
                        raise RuntimeError(
                            f"non-finite innovation grad {name} rank={rank} epoch={epoch} step={step}"
                        )
        base_model = model.module if hasattr(model, "module") else model
        if policy == "pulse":
            main_params = [p for name, p in base_model.named_parameters()
                           if p.requires_grad and not name.startswith(("ictpd.", "ecsr."))]
            aux_params = [p for name, p in base_model.named_parameters()
                          if p.requires_grad and name.startswith(("ictpd.", "ecsr."))]
            main_norm = aux_norm = 0.0
            if args.clip_grad > 0 and main_params:
                main_norm = float(torch.nn.utils.clip_grad_norm_(main_params, args.clip_grad,
                                                                 error_if_nonfinite=version == 10))
            if args.clip_grad > 0 and aux_params:
                aux_norm = float(torch.nn.utils.clip_grad_norm_(aux_params, args.clip_grad))
            sums["main_grad_norm"] += main_norm
            sums["aux_grad_norm"] += aux_norm
            if version == 10:
                clipped = main_norm * min(1., args.clip_grad / (main_norm + 1e-6))
                sums["clipped_grad_norm"] += clipped
                sums["clip_fraction"] += float(main_norm > args.clip_grad)
                if grad_diag and grad_diag[-1]["step"] == step:
                    grad_diag[-1].update(before_clip=main_norm, after_clip=clipped,
                                         clipped=main_norm > args.clip_grad)
        elif args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        optimizer.step()
        if ema is not None and ((step + 1) % run10.SYSU_EMA['update_every'] == 0 or step + 1 == steps_per_epoch):
            run10.update_ema(ema, base_model)

        sums["loss"] += loss.item()
        sums["ce"] += ce.item()
        sums["lovasz"] += lov.item()
        sums["main"] += main_loss.item()
        sums["aux2"] += float(aux2.detach())
        sums["aux3"] += float(aux3.detach())
        sums["i_weight_eff"] += i_weight_eff
        sums["e_weight_eff"] += e_weight_eff
        if i_teacher_term is not None:
            sums["i_teacher_loss"] += float(i_teacher_term.detach())
        if e_teacher_term is not None:
            sums["e_teacher_loss"] += float(e_teacher_term.detach())
        for name, term in innovation_losses.items():
            key = f"{name}_loss"
            sums[key] = sums.get(key, 0.0) + float(term.detach())
        n += 1
        if print_fn and is_main_process() and (step + 1) % args.print_freq == 0:
            extra = ""
            if stats is not None:
                cur = stats.as_dict()
                extra = " ".join(
                    f"{k}={cur[k]:.4f}" for k in ("ictpd_pred", "ictpd_common", "ictpd_change", "ictpd_inv",
                                                   "i2_pred", "i2_common", "i2_rank", "i2_inv", "i2_evidence",
                                                   "i3_route", "i3_partition", "i3_w_mean", "i3_teacher",
                                                   "i4_route", "i4_pos_loss", "i4_neg_loss", "i4_teacher",
                                                   "i5_teacher", "i5_q_fn_mean", "i5_q_fp_mean",
                                                   "i6_teacher", "i6_teacher_self", "i6_teacher_cross",
                                                   "i6_student", "i6_H0_n", "i6_H1_n",
                                                   "i6_scale0_C_mean", "i6_scale0_V_mean",
                                                   "i6_scale0_N_mean", "i6_scale0_q50", "i6_scale0_q90",
                                                   "i6_scale0_ref_valid", "i6_scale1_C_mean",
                                                   "i6_scale1_V_mean", "i6_scale1_N_mean",
                                                   "ecsr_action", "ecsr_fixed_rate", "ecsr_damage_rate",
                                                   "e2_teacher", "e2_student",
                                                   "e3_student", "e3_teacher", "e3_raw_precision",
                                                   "e4_student", "e4_pair_selected_frac",
                                                   "e5_loss", "e5_error", "e5_protect", "e5_area",
                                                   "e6_loss", "e6_error", "e6_protect", "e6_protect_n",
                                                   "i7_student", "e7_loss", "i8_student", "e8_loss")
                    if k in cur
                )
            schedule = f"ramp={ramp:.2f} " if innovation_on else ""
            if paired and innovation_on:
                schedule = f"i_weight_eff={i_weight_eff:.6f} e_weight_eff={e_weight_eff:.6f} "
            print_fn(
                f"[epoch {epoch}][step {step + 1}/{steps_per_epoch}] "
                f"loss={loss.item():.4f} ce={ce.item():.4f} lovasz={lov.item():.4f} "
                + (f"aux2={float(aux2):.4f} aux3={float(aux3):.4f} " if aux is not None and not isinstance(aux, dict) else "")
                + schedule
                + (f"{extra} " if extra else "")
                + f"lr_bb={lrs.get('backbone', 0):.2e} lr_head={lrs.get('head', 0):.2e}",
                flush=True,
            )
    base_model = model.module if hasattr(model, "module") else model
    if (not paired or epoch < 60) and hasattr(base_model, "ictpd") and hasattr(base_model.ictpd, "commit_epoch"):
        base_model.ictpd.commit_epoch(epoch)
    out = {k: v / max(n, 1) for k, v in sums.items()}
    if stats is not None:
        if version == 10:
            from .innovations.ictpd_v10 import summarize_i10_stats
            from .innovations.ecsr_v10 import summarize_e10_stats
            if i_weight_eff:
                out.update(summarize_i10_stats(stats))
            if e_weight_eff:
                out.update(summarize_e10_stats(stats))
        elif version in (8, 9):
            if version == 9:
                from .innovations.ictpd_v9 import summarize_i9_stats
                from .innovations.ecsr_v9 import summarize_e9_stats
                summarize_i, summarize_e = summarize_i9_stats, summarize_e9_stats
            else:
                summarize_i, summarize_e = summarize_i8_stats, summarize_e8_stats
            if ictpd_mode != "off":
                out.update(summarize_i(stats))
                for direction in ("fn", "fp"):
                    prefix = f"i{version}_{direction}_"
                    out[prefix + "weighted_margin_grad_sum"] = i_weight_eff * out.get(prefix + "margin_grad_sum", 0.0)
            if ecsr_mode != "off":
                out.update(summarize_e(stats))
        else:
            out.update(summarize_i7_stats(stats) if ictpd_mode == "v7_full" else stats.as_dict())
        out["innovation_ramp"] = ramp
    if innovation_on:
        out["i_weight_eff"] = i_weight_eff
        out["e_weight_eff"] = e_weight_eff
        out["evidence_active"] = float(i_weight_eff > 0 if paired else epoch >= evidence_start)
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        out["peak_alloc_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        out["peak_reserved_mb"] = float(torch.cuda.max_memory_reserved(device) / (1024 ** 2))
    if grad_diag:
        out["_grad_diag"] = grad_diag
    return out


def save_checkpoint(path, model, optimizer, epoch, best_f1, args, metrics=None, generator=None, *, ema=None):
    state = {
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_f1": best_f1,
        "args": vars(args),
        "metrics": metrics or {},
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
    }
    if ema is not None:
        # Diagnostics and deployment consume the exact weights used to select best.
        state["online_model"] = state["model"]
        state["model"] = ema.state_dict()
    if generator is not None:
        state["train_generator"] = generator.get_state()
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer=None, device="cuda", strict=True, *, ema=None):
    # Checkpoints carry numpy/python RNG state and args metadata, which are not
    # weights_only-safe objects; the files are trusted training outputs.
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ema is not None:
        ema.load_state_dict(ckpt["model"], strict=strict)
        if ckpt["epoch"] >= run10.SYSU_EMA["start"] and "online_model" not in ckpt:
            raise RuntimeError("Run10 SYSU resume requires matching online weights")
    weights = ckpt.get("online_model", ckpt["model"]) if ema is not None else ckpt["model"]
    unwrap(model).load_state_dict(weights, strict=strict)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def restore_rng(ckpt, generator=None):
    """Restore RNG state saved by ``save_checkpoint`` (best effort for older checkpoints)."""
    def _cpu_byte(state):
        if torch.is_tensor(state):
            return state.detach().to("cpu", dtype=torch.uint8)
        return torch.tensor(list(state), dtype=torch.uint8)

    rng = ckpt.get("rng")
    if rng:
        try:
            if "python" in rng:
                random.setstate(rng["python"])
            if "numpy" in rng:
                np.random.set_state(rng["numpy"])
            if "torch" in rng:
                torch.set_rng_state(_cpu_byte(rng["torch"]))
            if "cuda" in rng and torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([_cpu_byte(s) for s in rng["cuda"]])
        except Exception:
            pass
    if generator is not None and "train_generator" in ckpt:
        generator.set_state(_cpu_byte(ckpt["train_generator"]))


def remove_old_best(ckpt_dir, keep_path):
    for path in glob.glob(os.path.join(ckpt_dir, "*_best_F1=*.pth")):
        if os.path.abspath(path) != os.path.abspath(keep_path):
            os.remove(path)
