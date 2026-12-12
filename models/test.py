"""Evaluate a checkpoint on the test split and report the 6 metrics + complexity.

    torchrun --nproc_per_node=2 models/test.py --dataset SYSU \
        --checkpoint /share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/Run0_sysu_seed42/SYSU/SYSU_best_F1=0.8123.pth
"""

import argparse
import glob
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TIERBaseline  # noqa: E402
from models.complexity import model_complexity  # noqa: E402
from models.data import ChangeDetectionDataset, canonical_dataset  # noqa: E402
from models.engine import evaluate, get_world_size, is_main_process, load_checkpoint  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser("TIER-CD test")
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--checkpoint", default=None, help="path to .pth, or a run/checkpoint directory")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--version", default="v0_baseline")
    p.add_argument("--run", default=None)
    p.add_argument("--output", default=None, help="json output path; default next to checkpoint")
    p.add_argument("--split", default="test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--crop-size", type=int, default=256)
    return p.parse_args()


def resolve_checkpoint(args):
    path = args.checkpoint
    if path is None:
        if not args.run:
            raise SystemExit("--checkpoint or --run is required")
        path = os.path.join(args.ckpt_root, args.version, args.run, args.dataset)
    if os.path.isdir(path):
        best = sorted(glob.glob(os.path.join(path, "*_best_F1=*.pth")))
        if best:
            return best[-1]
        last = os.path.join(path, "last.pth")
        if os.path.exists(last):
            return last
        raise FileNotFoundError(f"no checkpoint under {path}")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def main():
    args = parse_args()
    args.dataset = canonical_dataset(args.dataset)
    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        world = dist.get_world_size()
    else:
        local_rank, world = 0, 1
    device = torch.device("cuda", local_rank)

    ckpt_path = resolve_checkpoint(args)
    model = TIERBaseline(pretrained=False).to(device)
    ckpt = load_checkpoint(ckpt_path, model, device=device)

    complexity = model_complexity(model, input_size=args.crop_size, device=device)
    if distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False)

    dataset = ChangeDetectionDataset(
        args.data_root, args.dataset, args.split, crop_size=args.crop_size, train=False, limit=args.limit
    )
    metrics = evaluate(model, dataset, device, batch_size=1, num_workers=args.workers, amp=not args.no_amp)

    if is_main_process():
        result = {
            "checkpoint": os.path.abspath(ckpt_path),
            "dataset": args.dataset,
            "split": args.split,
            "seed": ckpt.get("args", {}).get("seed"),
            "epoch": ckpt.get("epoch"),
            "metrics": {k: metrics[k] for k in ("recall", "precision", "oa", "f1", "iou", "kappa")},
            "params_m": complexity["params_m"],
            "trainable_m": complexity["trainable_m"],
            "flops_g": complexity.get("flops_g"),
            "num_images": metrics["num_images"],
            "total_pixels": metrics["total_pixels"],
        }
        out = args.output or os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "test_metrics.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
        print(
            f"[test] {args.dataset} {args.split} epoch={result['epoch']} "
            f"F1={metrics['f1']:.6f} Rec={metrics['recall']:.6f} Pre={metrics['precision']:.6f} "
            f"OA={metrics['oa']:.6f} IoU={metrics['iou']:.6f} Kappa={metrics['kappa']:.6f} "
            f"params={complexity['params_m']:.3f}M flops={complexity.get('flops_g', 0):.3f}G images={metrics['num_images']}",
            flush=True,
        )
        print(f"[test] json -> {out}", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
