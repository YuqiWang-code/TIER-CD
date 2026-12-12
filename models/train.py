"""Run 0 baseline training entry point.

Launch (server, 2 GPUs):
    torchrun --nproc_per_node=2 --master_port=29501 models/train.py \
        --dataset SYSU --version v0_baseline --run Run0_sysu_seed42 --seed 42 \
        --epochs 20 --batch-size 16

Epoch = one full pass over the training split; the test split is evaluated after
every epoch (test-as-val protocol), and the best checkpoint is named with its F1.
"""

import argparse
import csv
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TIERBaseline  # noqa: E402
from models.complexity import model_complexity  # noqa: E402
from models.data import canonical_dataset  # noqa: E402
from models.engine import (  # noqa: E402
    build_loaders,
    build_optimizer,
    evaluate,
    is_main_process,
    load_checkpoint,
    remove_old_best,
    save_checkpoint,
    seed_everything,
    train_one_epoch,
    get_world_size,
)

DEFAULT_WEIGHTS = "/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth"


def parse_args():
    p = argparse.ArgumentParser("TIER-CD Run-0 baseline training")
    p.add_argument("--dataset", required=True, help="LEVIR | WHU | SYSU | CDD (mapped to *-256 dirs)")
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--output-root", default="/home/yqwang/outputs/TIER-CD")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--version", default="v0_baseline")
    p.add_argument("--run", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoder-weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16, help="global batch size across GPUs")
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=float, default=5.0)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--resume", default="auto", help="auto | path | none")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-test", type=int, default=0)
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--master-port", type=int, default=29501)
    return p.parse_args()


def main():
    args = parse_args()
    args.dataset = canonical_dataset(args.dataset)
    if args.run is None:
        args.run = f"Run0_{args.dataset.lower()}_seed{args.seed}"

    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world = dist.get_world_size()
        torch.cuda.set_device(local_rank)
    else:
        rank, local_rank, world = 0, 0, 1
    device = torch.device("cuda", local_rank)

    seed_everything(args.seed)

    train_set, test_set, train_loader, train_sampler = build_loaders(args, world)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    args.warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    args_dict = vars(args)

    run_dir = os.path.join(args.output_root, args.version, args.run, args.dataset)
    ckpt_dir = os.path.join(args.ckpt_root, args.version, args.run, args.dataset)
    if is_main_process():
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
    if distributed:
        dist.barrier()

    model = TIERBaseline(encoder_weights=args.encoder_weights).to(device)

    complexity = {}
    if is_main_process():
        complexity = model_complexity(model, input_size=args.crop_size, device=device)
        with open(os.path.join(run_dir, "complexity.json"), "w") as f:
            json.dump(complexity, f, indent=2)
        print(
            f"[model] params={complexity['params_m']:.3f}M trainable={complexity['trainable_m']:.3f}M "
            f"flops={complexity['flops_g']:.3f}G @ {args.crop_size}",
            flush=True,
        )
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**args_dict, "world_size": world, "steps_per_epoch": steps_per_epoch}, f, indent=2)

    if distributed:
        ddp_model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
        )
    else:
        ddp_model = model

    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)

    start_epoch = 0
    best_f1 = 0.0
    if args.resume != "none":
        resume_path = args.resume
        if resume_path == "auto":
            candidate = os.path.join(ckpt_dir, "last.pth")
            resume_path = candidate if os.path.exists(candidate) else ""
        if resume_path:
            ckpt = load_checkpoint(resume_path, ddp_model, optimizer, device=device)
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_f1 = float(ckpt.get("best_f1", 0.0))
            if is_main_process():
                print(f"[resume] {resume_path} -> epoch {start_epoch}, best_f1={best_f1:.4f}", flush=True)

    csv_path = os.path.join(run_dir, "train_log.csv")
    csv_fields = [
        "epoch", "global_step", "loss", "ce", "lovasz", "lr_backbone", "lr_head",
        "recall", "precision", "oa", "f1", "iou", "kappa",
        "params_m", "flops_g", "seconds", "best_f1",
    ]
    if is_main_process() and not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(csv_fields)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        losses = train_one_epoch(
            ddp_model, train_loader, optimizer, device, epoch, steps_per_epoch, total_steps, args, print_fn=print
        )
        metrics = None
        if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1):
            metrics = evaluate(
                ddp_model, test_set, device, batch_size=args.eval_batch_size,
                num_workers=args.eval_workers, amp=not args.no_amp
            )
        elapsed = time.time() - t0

        if is_main_process():
            f1 = metrics["f1"] if metrics else float("nan")
            improved = metrics is not None and f1 > best_f1
            if improved:
                best_f1 = f1
            last_path = os.path.join(ckpt_dir, "last.pth")
            save_checkpoint(last_path, ddp_model, optimizer, epoch, best_f1, args, metrics)
            if improved:
                best_path = os.path.join(ckpt_dir, f"{args.dataset}_best_F1={best_f1:.4f}.pth")
                save_checkpoint(best_path, ddp_model, optimizer, epoch, best_f1, args, metrics)
                remove_old_best(ckpt_dir, best_path)

            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    epoch * steps_per_epoch + steps_per_epoch,
                    f"{losses['loss']:.6f}",
                    f"{losses['ce']:.6f}",
                    f"{losses['lovasz']:.6f}",
                    f"{optimizer.param_groups[0]['lr']:.3e}",
                    f"{optimizer.param_groups[1]['lr']:.3e}",
                    f"{metrics['recall']:.6f}" if metrics else "",
                    f"{metrics['precision']:.6f}" if metrics else "",
                    f"{metrics['oa']:.6f}" if metrics else "",
                    f"{metrics['f1']:.6f}" if metrics else "",
                    f"{metrics['iou']:.6f}" if metrics else "",
                    f"{metrics['kappa']:.6f}" if metrics else "",
                    f"{complexity.get('params_m', 0):.4f}",
                    f"{complexity.get('flops_g', 0):.4f}",
                    f"{elapsed:.1f}",
                    f"{best_f1:.6f}",
                ])
            if metrics:
                print(
                    f"[epoch {epoch}] loss={losses['loss']:.4f} F1={metrics['f1']:.4f} "
                    f"Rec={metrics['recall']:.4f} Pre={metrics['precision']:.4f} OA={metrics['oa']:.4f} "
                    f"IoU={metrics['iou']:.4f} Kappa={metrics['kappa']:.4f} "
                    f"params={complexity.get('params_m', 0):.3f}M flops={complexity.get('flops_g', 0):.3f}G "
                    f"time={elapsed:.0f}s best={best_f1:.4f}",
                    flush=True,
                )
        if distributed:
            dist.barrier()

    if is_main_process():
        summary = {
            "dataset": args.dataset,
            "run": args.run,
            "best_f1": best_f1,
            "epochs": args.epochs,
            "params_m": complexity.get("params_m"),
            "flops_g": complexity.get("flops_g"),
            "csv": csv_path,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[done] best_f1={best_f1:.4f} -> {run_dir}", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
