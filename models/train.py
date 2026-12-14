"""TIER-CD training entry point (Run0 defaults preserved; Run1 switches opt-in).

Launch (server, 2 GPUs):
    torchrun --nproc_per_node=2 --master_port=29501 models/train.py \\
        --dataset SYSU --version v0_baseline --run Run1_R0_sysu_seed42_strict \\
        --protocol strict --seed 42

protocol=test-as-val evaluates the test split every epoch and saves the best test
F1 (Run0 behaviour, optimistic). protocol=strict evaluates val every epoch, saves
the best val F1, and never touches test during training; run models/test.py once
on the frozen checkpoint for the final test metrics.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TIERBaseline  # noqa: E402
from models.build import build_deploy_model, build_model  # noqa: E402
from models.complexity import model_complexity  # noqa: E402
from models.data import canonical_dataset  # noqa: E402
from models.engine import (  # noqa: E402
    build_loaders,
    build_optimizer,
    evaluate,
    get_world_size,
    is_main_process,
    load_checkpoint,
    remove_old_best,
    save_checkpoint,
    seed_everything,
    train_one_epoch,
)

DEFAULT_WEIGHTS = "/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth"

# v1_tier freezes the C1 recipe: these are not tunables inside the version.
V1_C1 = {
    "protocol": "strict",
    "loss_type": "hinge",
    "lovasz_weight": 2.0,
    "aug": "basic",
    "cutmix_prob": 0.0,
    "tfm_mode": "diff_mean",
    "deep_supervision": False,
    "joint_encode": False,
    "sync_bn": False,
    "batch_size": 16,
    "crop_size": 256,
    "epochs": 200,
}
V1_DEPLOY_PARAMS_M = 2.894018
V1_FLOPS_G = 1.062109184
INNOV_CSV_FIELDS = [
    "ictpd_loss", "ecsr_loss", "innovation_ramp",
    "ictpd_pred", "ictpd_common", "ictpd_change", "ictpd_inv", "ictpd_surprise", "ictpd_reliability",
    "ictpd_cells_n", "ictpd_stable_cells_n",
    "ecsr_action", "ecsr_cf", "ecsr_kd", "ecsr_fixed_rate", "ecsr_damage_rate",
    "ecsr_fn_n", "ecsr_fp_n", "ecsr_add_n", "ecsr_remove_n", "ecsr_reliable_add_n",
    "ecsr_reliable_remove_n", "ecsr_correct_n", "ecsr_fixed_n", "ecsr_damaged_n",
]


def parse_args():
    p = argparse.ArgumentParser("TIER-CD training")
    p.add_argument("--dataset", required=True, help="LEVIR | WHU | SYSU | CDD (mapped to *-256 dirs)")
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--output-root", default="/home/yqwang/outputs/TIER-CD")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--version", default="v0_baseline")
    p.add_argument("--run", default=None)
    p.add_argument("--protocol", choices=("test-as-val", "strict"), default="test-as-val")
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
    # Run1 candidates (defaults = Run0)
    p.add_argument("--loss-type", choices=("hinge", "softmax"), default="hinge")
    p.add_argument("--lovasz-weight", type=float, default=2.0)
    p.add_argument("--aug", choices=("basic", "strong"), default="basic")
    p.add_argument("--cutmix-prob", type=float, default=0.0)
    p.add_argument("--tfm-mode", choices=("concat", "diff_mean"), default="concat")
    p.add_argument("--deep-supervision", action="store_true")
    p.add_argument("--sync-bn", action="store_true")
    p.add_argument("--joint-encode", action="store_true")
    # v1_tier training-only mechanisms (defaults = off, i.e. bit-for-bit C1 recipe)
    p.add_argument("--ictpd-mode", choices=("off", "full", "no_pred", "no_interv"), default="off")
    p.add_argument("--ecsr-mode", choices=("off", "full", "no_cf", "weight"), default="off")
    p.add_argument("--ictpd-bank", default="", help="bank .pt built by tools/build_ictpd_bank.py")
    p.add_argument("--ictpd-bank-sha", default="", help="expected bank sha256 when resuming")
    p.add_argument("--ictpd-weight", type=float, default=0.10)
    p.add_argument("--ecsr-weight", type=float, default=0.10)
    p.add_argument("--innovation-start", type=int, default=5, help="0-based epoch where innovation losses start")
    p.add_argument("--innovation-ramp", type=int, default=5)
    return p.parse_args()


def validate_v1(args):
    """Refuse to train a v1_tier run that silently drifts from the frozen C1 recipe."""
    if args.version != "v1_tier":
        return
    smoke = bool(args.limit_train or args.limit_test)
    for key, want in V1_C1.items():
        # Smoke runs may shrink the schedule and the batch; they must not change the recipe.
        if smoke and key in ("epochs", "batch_size"):
            continue
        got = getattr(args, key)
        if got != want:
            raise SystemExit(f"v1_tier freezes {key}={want!r} (got {got!r}); use another --version for exploration")
    if args.ictpd_mode != "off" and not args.ictpd_bank:
        raise SystemExit("v1_tier: --ictpd-bank is required when --ictpd-mode != off")
    if args.ictpd_mode == "off" and args.ecsr_mode == "off":
        print("[v1] both innovations off -> B arm (strict baseline)", flush=True)


def load_ictpd_bank(args, model, fresh):
    """Attach the frozen prototype bank; on resume only the hash is re-validated."""
    if getattr(args, "ictpd_mode", "off") == "off":
        return None
    if not os.path.isfile(args.ictpd_bank):
        raise SystemExit(f"ICTPD bank not found: {args.ictpd_bank}")
    digest = _sha256(args.ictpd_bank)
    if not fresh and args.ictpd_bank_sha and digest != args.ictpd_bank_sha:
        raise SystemExit(f"ICTPD bank hash changed: {digest} != {args.ictpd_bank_sha}")
    payload = torch.load(args.ictpd_bank, map_location="cpu")
    meta = payload.get("meta", {})
    if meta.get("dataset") and meta["dataset"] != args.dataset:
        raise SystemExit(f"ICTPD bank dataset {meta['dataset']!r} != {args.dataset!r}")
    if fresh:
        model.ictpd.init_from_student(model.encoder.state_dict(), payload)
    if is_main_process():
        print(f"[ictpd] bank={args.ictpd_bank} sha256={digest} fresh_fit={fresh} meta={meta}", flush=True)
    return {"path": args.ictpd_bank, "sha256": digest, "fresh_fit": fresh, "meta": meta}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_fingerprints(data_root, dataset):
    list_dir = os.path.join(data_root, dataset, "list")
    out = {}
    for split in ("train", "val", "test"):
        path = os.path.join(list_dir, f"{split}.txt")
        if os.path.isfile(path):
            digest = _sha256(path)
            out[split] = {
                "sha256": digest,
                "sha256_16": digest[:16],
                "lines": sum(1 for line in open(path) if line.strip()),
            }
    return out


def environment_info():
    """Record the actual runtime so random-seed files are not mistaken for determinism."""
    import platform
    import socket

    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "gpu_names": [],
        "gpu_count": torch.cuda.device_count(),
    }
    try:
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return info


def git_commit():
    env = os.environ.get("TIERCD_GIT_COMMIT")
    if env:
        return env.strip()
    marker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".commit")
    if os.path.isfile(marker):
        with open(marker, "r", encoding="utf-8") as fh:
            value = fh.read().strip()
        if value:
            return value
    try:
        return subprocess.check_output(["git", "-C", os.path.dirname(os.path.dirname(__file__)), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def core_config(args):
    return {
        "dataset": args.dataset,
        "version": args.version,
        "run": args.run,
        "protocol": args.protocol,
        "seed": args.seed,
        "loss_type": args.loss_type,
        "aug": args.aug,
        "tfm_mode": args.tfm_mode,
        "deep_supervision": args.deep_supervision,
        "joint_encode": args.joint_encode,
        "ictpd_mode": args.ictpd_mode,
        "ecsr_mode": args.ecsr_mode,
    }


def main():
    args = parse_args()
    args.dataset = canonical_dataset(args.dataset)
    validate_v1(args)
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
    train_set, eval_set, train_loader, train_sampler, eval_split = build_loaders(args, world)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    args.warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    args.eval_split = eval_split

    run_dir = os.path.join(args.output_root, args.version, args.run, args.dataset)
    ckpt_dir = os.path.join(args.ckpt_root, args.version, args.run, args.dataset)
    if is_main_process():
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
    if distributed:
        dist.barrier()

    model = build_model(vars(args), encoder_weights=args.encoder_weights, pretrained=True).to(device)
    if args.sync_bn and distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    if args.resume == "auto":
        cand = os.path.join(ckpt_dir, "last.pth")
        resume_will_load = os.path.exists(cand)
    else:
        resume_will_load = args.resume != "none"
    # Fresh runs fit the frozen bank from the just-initialized student; resumes get it back
    # from the checkpoint and only re-validate the bank file hash.
    bank_info = load_ictpd_bank(args, model, fresh=not resume_will_load)

    complexity = {}
    if is_main_process():
        deploy = build_deploy_model(vars(args)).to(device)
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
            complexity = model_complexity(model, input_size=args.crop_size, device=device, deploy_model=deploy)
        with open(os.path.join(run_dir, "complexity.json"), "w") as f:
            json.dump(complexity, f, indent=2)
        if args.version == "v1_tier":
            got_params, got_flops = complexity["deploy_params_m"], complexity["flops_g"]
            if abs(got_params - V1_DEPLOY_PARAMS_M) > 1e-9 or abs(got_flops - V1_FLOPS_G) > 1e-5 * V1_FLOPS_G:
                raise SystemExit(
                    f"v1_tier deployment graph drifted: params={got_params:.6f}M flops={got_flops:.6f}G "
                    f"(expected {V1_DEPLOY_PARAMS_M}M / {V1_FLOPS_G}G)"
                )
        config = {
            **vars(args),
            "world_size": world,
            "steps_per_epoch": steps_per_epoch,
            "git_commit": git_commit(),
            "environment": environment_info(),
            "split_fingerprints": split_fingerprints(args.data_root, args.dataset),
            "ictpd_bank": bank_info,
            "innovation": {
                "ictpd_mode": args.ictpd_mode,
                "ecsr_mode": args.ecsr_mode,
                "ictpd_weight": args.ictpd_weight,
                "ecsr_weight": args.ecsr_weight,
                "start": args.innovation_start,
                "ramp": args.innovation_ramp,
            },
            "hash_note": "split_fingerprints.sha256 is full SHA256; sha256_16 is the legacy truncated form",
        }
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        print(
            f"[model] deploy={complexity['deploy_params_m']:.3f}M train={complexity['train_params_m']:.3f}M "
            f"flops={complexity['flops_g']:.3f}G @ {args.crop_size}",
            flush=True,
        )

    if distributed:
        # During the warm-up epochs the innovation terms are scaled by ramp=0, so the
        # auxiliary losses exist in the graph but contribute nothing; their parameters
        # legitimately receive no gradient until the ramp starts.
        innovations_on = args.ictpd_mode != "off" or args.ecsr_mode != "off"
        ddp_model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=innovations_on,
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
            old = ckpt.get("args", {})
            for key, value in core_config(args).items():
                if key in old and old[key] != value:
                    raise RuntimeError(f"resume config mismatch {key}: ckpt={old[key]!r} args={value!r}")
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_f1 = float(ckpt.get("best_f1", 0.0))
            csv_path = os.path.join(run_dir, "train_log.csv")
            if os.path.exists(csv_path):
                with open(csv_path, newline="") as fh:
                    rows = list(csv.DictReader(fh))
                if rows and int(rows[-1]["epoch"]) != start_epoch - 1:
                    raise RuntimeError("resume: last csv epoch does not match checkpoint epoch")
            if is_main_process():
                print(f"[resume] {resume_path} -> epoch {start_epoch}, best_f1={best_f1:.4f}", flush=True)

    csv_path = os.path.join(run_dir, "train_log.csv")
    csv_fields = [
        "epoch", "global_step", "loss", "ce", "lovasz", "lr_backbone", "lr_head",
        "recall", "precision", "oa", "f1", "iou", "kappa",
        "params_m", "flops_g", "seconds", "best_f1",
        "eval_split", "protocol", "tp", "fp", "tn", "fn", "pred_fg_ratio", "gt_fg_ratio",
        "main_loss", "aux2_loss", "aux3_loss", "train_params_m",
    ]
    if args.version == "v1_tier" or args.ictpd_mode != "off" or args.ecsr_mode != "off":
        csv_fields = csv_fields + INNOV_CSV_FIELDS
    header = csv_fields
    if is_main_process():
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(header)
        else:
            with open(csv_path, newline="") as fh:
                header = next(csv.reader(fh))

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
                ddp_model, eval_set, device, batch_size=args.eval_batch_size,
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
                with open(os.path.join(run_dir, "summary.json"), "w") as f:
                    json.dump({
                        "dataset": args.dataset, "run": args.run, "protocol": args.protocol,
                        "eval_split": eval_split, "best_f1": best_f1, "best_epoch": epoch,
                        "best_checkpoint": best_path, "epochs_planned": args.epochs,
                        "params_m": complexity.get("deploy_params_m"),
                        "train_params_m": complexity.get("train_params_m"),
                        "flops_g": complexity.get("flops_g"),
                    }, f, indent=2)

            row = {
                "epoch": epoch,
                "global_step": epoch * steps_per_epoch + steps_per_epoch,
                "loss": f"{losses['loss']:.6f}",
                "ce": f"{losses['ce']:.6f}",
                "lovasz": f"{losses['lovasz']:.6f}",
                "lr_backbone": f"{optimizer.param_groups[0]['lr']:.3e}",
                "lr_head": f"{optimizer.param_groups[1]['lr']:.3e}",
                "recall": f"{metrics['recall']:.6f}" if metrics else "",
                "precision": f"{metrics['precision']:.6f}" if metrics else "",
                "oa": f"{metrics['oa']:.6f}" if metrics else "",
                "f1": f"{metrics['f1']:.6f}" if metrics else "",
                "iou": f"{metrics['iou']:.6f}" if metrics else "",
                "kappa": f"{metrics['kappa']:.6f}" if metrics else "",
                "params_m": f"{complexity.get('deploy_params_m', 0):.4f}",
                "flops_g": f"{complexity.get('flops_g', 0):.4f}",
                "seconds": f"{elapsed:.1f}",
                "best_f1": f"{best_f1:.6f}",
                "eval_split": eval_split,
                "protocol": args.protocol,
                "tp": metrics["tp"] if metrics else "",
                "fp": metrics["fp"] if metrics else "",
                "tn": metrics["tn"] if metrics else "",
                "fn": metrics["fn"] if metrics else "",
                "pred_fg_ratio": f"{metrics['pred_fg_ratio']:.6f}" if metrics else "",
                "gt_fg_ratio": f"{metrics['gt_fg_ratio']:.6f}" if metrics else "",
                "main_loss": f"{losses['main']:.6f}",
                "aux2_loss": f"{losses['aux2']:.6f}" if args.deep_supervision else "",
                "aux3_loss": f"{losses['aux3']:.6f}" if args.deep_supervision else "",
                "train_params_m": f"{complexity.get('train_params_m', 0):.4f}",
            }
            innovation_keys = [k for k in INNOV_CSV_FIELDS if k in losses]
            for key in innovation_keys:
                row[key] = f"{losses[key]:.6f}" if not key.endswith("_n") else f"{int(losses[key])}"
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writerow({k: row.get(k, "") for k in header})
            if innovation_keys:
                with open(os.path.join(run_dir, "innovation_stats.jsonl"), "a") as f:
                    f.write(json.dumps({"epoch": epoch, **{k: losses[k] for k in innovation_keys}}) + "\n")
            if metrics:
                print(
                    f"[epoch {epoch}] loss={losses['loss']:.4f} F1={metrics['f1']:.4f} "
                    f"Rec={metrics['recall']:.4f} Pre={metrics['precision']:.4f} OA={metrics['oa']:.4f} "
                    f"IoU={metrics['iou']:.4f} Kappa={metrics['kappa']:.4f} "
                    f"params={complexity.get('deploy_params_m', 0):.3f}M flops={complexity.get('flops_g', 0):.3f}G "
                    f"time={elapsed:.0f}s best={best_f1:.4f}"
                    + (
                        " " + " ".join(
                            f"{k}={losses[k]:.4f}" for k in ("ictpd_loss", "ecsr_loss", "innovation_ramp")
                            if k in losses
                        )
                        if args.ictpd_mode != "off" or args.ecsr_mode != "off" else ""
                    ),
                    flush=True,
                )
        if distributed:
            dist.barrier()

    if is_main_process():
        summary_path = os.path.join(run_dir, "summary.json")
        summary = json.loads(open(summary_path).read()) if os.path.exists(summary_path) else {}
        summary.update({
            "dataset": args.dataset,
            "run": args.run,
            "protocol": args.protocol,
            "eval_split": eval_split,
            "best_f1": best_f1,
            "epochs": args.epochs,
            "params_m": complexity.get("deploy_params_m"),
            "train_params_m": complexity.get("train_params_m"),
            "flops_g": complexity.get("flops_g"),
            "csv": csv_path,
            "ictpd_bank": bank_info,
            "innovation": {
                "ictpd_mode": args.ictpd_mode,
                "ecsr_mode": args.ecsr_mode,
                "start": args.innovation_start,
                "ramp": args.innovation_ramp,
            },
            "test_pending": args.protocol == "strict",
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[done] best_f1={best_f1:.4f} -> {run_dir}", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
