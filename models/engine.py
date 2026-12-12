"""Training / evaluation utilities (DDP, BF16, CE + 2*Lovasz, cosine schedule)."""

import glob
import math
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from .data import ChangeDetectionDataset
from .losses import binary_lovasz_loss
from .metrics import ConfusionMatrix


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
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            backbone_params.append(param)
        else:
            head_params.append(param)
    groups = [
        {"params": backbone_params, "lr": lr_backbone, "base_lr": lr_backbone, "name": "backbone"},
        {"params": head_params, "lr": lr_head, "base_lr": lr_head, "name": "head"},
    ]
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def lr_at(step, total_steps, warmup_steps, base_lr, min_lr):
    if warmup_steps > 0 and step < warmup_steps:
        return min_lr + (base_lr - min_lr) * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lrs(optimizer, step, total_steps, warmup_steps, min_lr):
    lrs = {}
    for group in optimizer.param_groups:
        lr = lr_at(step, total_steps, warmup_steps, group["base_lr"], min_lr)
        group["lr"] = lr
        lrs[group.get("name", "group")] = lr
    return lrs


def build_loaders(args, world_size):
    train_set = ChangeDetectionDataset(
        args.data_root, args.dataset, "train", crop_size=args.crop_size, train=True, limit=args.limit_train
    )
    test_set = ChangeDetectionDataset(
        args.data_root, args.dataset, "test", crop_size=args.crop_size, train=False, limit=args.limit_test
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
        persistent_workers=args.workers > 0,
    )
    return train_set, test_set, train_loader, train_sampler


@torch.no_grad()
def evaluate(model, dataset, device, batch_size=1, num_workers=4, amp=True):
    model.eval()
    world = get_world_size()
    sampler = (
        DistributedSampler(dataset, num_replicas=world, shuffle=False, drop_last=False) if world > 1 else None
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    cm = ConfusionMatrix(num_classes=2, device=device)
    total = 0
    for t1, t2, mask, _ in loader:
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(t1, t2)
        pred = logits.float().argmax(dim=1)
        cm.update(pred, mask)
        total += mask.shape[0]
    cm.all_reduce()
    metrics = cm.compute()
    metrics["total_pixels"] = int(cm.mat.sum().item())
    metrics["num_images"] = int(total)
    model.train()
    return metrics


def train_one_epoch(model, loader, optimizer, device, epoch, steps_per_epoch, total_steps, args, print_fn=None):
    model.train()
    amp = not args.no_amp
    sum_loss = sum_ce = sum_lov = 0.0
    n = 0
    for step, (t1, t2, mask, _) in enumerate(loader):
        global_step = epoch * steps_per_epoch + step
        lrs = set_lrs(optimizer, global_step, total_steps, args.warmup_steps, args.min_lr)
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(t1, t2)
        logits = logits.float()
        ce = F.cross_entropy(logits, mask, ignore_index=255)
        lov = binary_lovasz_loss(logits, mask, ignore=255)
        loss = ce + 2.0 * lov
        loss.backward()
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        optimizer.step()

        sum_loss += loss.item()
        sum_ce += ce.item()
        sum_lov += lov.item()
        n += 1
        if print_fn and is_main_process() and (step + 1) % args.print_freq == 0:
            print_fn(
                f"[epoch {epoch}][step {step + 1}/{steps_per_epoch}] "
                f"loss={loss.item():.4f} ce={ce.item():.4f} lovasz={lov.item():.4f} "
                f"lr_bb={lrs.get('backbone', 0):.2e} lr_head={lrs.get('head', 0):.2e}",
                flush=True,
            )
    return {"loss": sum_loss / max(n, 1), "ce": sum_ce / max(n, 1), "lovasz": sum_lov / max(n, 1)}


def save_checkpoint(path, model, optimizer, epoch, best_f1, args, metrics=None):
    state = {
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_f1": best_f1,
        "args": vars(args),
        "metrics": metrics or {},
    }
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None, device="cuda"):
    ckpt = torch.load(path, map_location=device)
    unwrap(model).load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def remove_old_best(ckpt_dir, keep_path):
    for path in glob.glob(os.path.join(ckpt_dir, "*_best_F1=*.pth")):
        if os.path.abspath(path) != os.path.abspath(keep_path):
            os.remove(path)
