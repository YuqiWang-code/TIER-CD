"""Evaluate a checkpoint and report the six metrics, confusion counts and complexity.

Examples:
    # final test once a strict run is frozen
    torchrun --nproc_per_node=2 --master_port=29561 models/test.py \
        --dataset SYSU --run Run1_R0_sysu_seed42_strict --split test

    # threshold diagnostic on validation (best/last Run0 checkpoint)
    python models/test.py --dataset SYSU --checkpoint /path/best.pth \
        --split val --threshold-sweep --output /path/diag/best_val.json
"""

import argparse
import glob
import hashlib
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.build import load_deploy_model, load_model  # noqa: E402
from models.complexity import model_complexity  # noqa: E402
from models.data import ChangeDetectionDataset, canonical_dataset  # noqa: E402
from models.engine import evaluate, get_rank, get_world_size, is_main_process  # noqa: E402

METRIC_KEYS = ("recall", "precision", "oa", "f1", "iou", "kappa", "tp", "fp", "tn", "fn",
               "pred_fg_ratio", "gt_fg_ratio")


def parse_args():
    p = argparse.ArgumentParser("TIER-CD test")
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--checkpoint", default=None, help="path to .pth, or a run/checkpoint directory")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--version", default="v0_baseline")
    p.add_argument("--run", default=None)
    p.add_argument("--output", default=None, help="json output path or directory")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--threshold-sweep", action="store_true")
    p.add_argument("--verify-deploy", action="store_true")
    p.add_argument(
        "--allow-last",
        action="store_true",
        help="debug only: allow falling back to last.pth when a directory has no best; "
        "formal tests must name the frozen best checkpoint explicitly",
    )
    return p.parse_args()


def resolve_checkpoint(args):
    path = args.checkpoint
    if path is None:
        if not args.run:
            raise SystemExit("--checkpoint or --run is required")
        path = os.path.join(args.ckpt_root, args.version, args.run, args.dataset)
    if os.path.isdir(path):
        summary_path = os.path.join(path, "summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path, encoding="utf-8") as f:
                frozen = json.load(f).get("best_checkpoint")
            if frozen:
                if not os.path.isfile(frozen):
                    raise FileNotFoundError(
                        f"summary.json points to a missing best checkpoint: {frozen}"
                    )
                return frozen
        best = sorted(glob.glob(os.path.join(path, "*_best_F1=*.pth")))
        if best:
            return best[-1]
        last = os.path.join(path, "last.pth")
        if os.path.exists(last) and args.allow_last:
            return last
        raise FileNotFoundError(
            f"no best checkpoint under {path}; formal test must use the frozen best "
            f"(pass an explicit --checkpoint or fix summary.json). "
            f"--allow-last is debug-only."
        )
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_best_name_f1(base):
    marker = "_best_F1="
    if marker not in base or not base.endswith(".pth"):
        return None
    try:
        return float(base.split(marker, 1)[1][:-len(".pth")])
    except ValueError:
        return None


def main():
    args = parse_args()
    args.dataset = canonical_dataset(args.dataset)
    if args.threshold_sweep and args.split != "val":
        raise SystemExit("--threshold-sweep is only allowed with --split val")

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
    model, ckpt = load_model(ckpt_path, device=device)
    deploy, _ = load_deploy_model(ckpt_path, device=device)
    complexity = model_complexity(model, input_size=args.crop_size, device=device, deploy_model=deploy)

    ckpt_args_early = ckpt.get("args", {})
    if ckpt_args_early.get("impl_version_num") in (7, 8, 9, 10):
        from models import run7
        run7.deterministic_setup()
        torch.use_deterministic_algorithms(True)
    base_early = os.path.basename(ckpt_path)
    kind_early = "best" if "_best_F1=" in base_early else ("last" if base_early == "last.pth" else "explicit")
    # Formal strict test only accepts the frozen best (or an explicit file); last is debug-only.
    if ckpt_args_early.get("protocol", "test-as-val") == "strict" and args.split == "test":
        if kind_early == "last" and not args.allow_last:
            raise SystemExit("strict final test must use the frozen best checkpoint (--allow-last is debug-only)")
    if ckpt_args_early.get("dataset") and canonical_dataset(ckpt_args_early["dataset"]) != args.dataset:
        raise SystemExit(
            f"dataset mismatch: CLI {args.dataset} vs checkpoint args {ckpt_args_early['dataset']}"
        )
    if kind_early == "best":
        name_f1 = _parse_best_name_f1(base_early)
        ckpt_best = ckpt.get("best_f1")
        if name_f1 is not None and ckpt_best is not None and abs(name_f1 - float(ckpt_best)) > 1e-4:
            raise SystemExit(
                f"best checkpoint name F1 {name_f1} != checkpoint best_f1 {ckpt_best}"
            )
    innovation_on = ckpt_args_early.get("ictpd_mode", "off") != "off" or ckpt_args_early.get("ecsr_mode", "off") != "off"
    router_mode = ckpt_args_early.get("router_mode", "off")
    graph_changed = router_mode != "off" or model.architecture == "C10"
    deploy_verify = None
    if (args.verify_deploy or innovation_on or graph_changed) and is_main_process():
        tolerance = 1e-6
        was = model.training
        model.eval()
        deploy.eval()
        # Real validation samples (>=2) when available, otherwise a fixed random pair.
        probe_ds = ChangeDetectionDataset(
            args.data_root, args.dataset, "val", crop_size=args.crop_size, train=False, limit=2
        )
        samples = []
        for idx in range(min(2, len(probe_ds))):
            item = probe_ds[idx]
            samples.append((item[0], item[1]))
        if len(samples) < 2:
            gen = torch.Generator().manual_seed(2026)
            samples = [
                (torch.randn(3, args.crop_size, args.crop_size, generator=gen),
                 torch.randn(3, args.crop_size, args.crop_size, generator=gen))
                for _ in range(2)
            ]
        with torch.no_grad():
            max_abs_diff = 0.0
            for x1, x2 in samples:
                x1 = x1.unsqueeze(0).to(device)
                x2 = x2.unsqueeze(0).to(device)
                a = model(x1, x2)
                b = deploy(x1, x2)
                max_abs_diff = max(max_abs_diff, float((a.float() - b.float()).abs().max()))
        model.train(was)
        passed = max_abs_diff <= tolerance
        deploy_verify = {
            "max_abs_diff": max_abs_diff,
            "tolerance": tolerance,
            "passed": passed,
            "dtype": "float32",
            "samples": len(samples),
            "sample_source": "val" if len(probe_ds) >= 2 else "random",
            "checkpoint": os.path.abspath(ckpt_path),
        }
        print(
            f"[verify] deploy vs train logits max|diff|={max_abs_diff:.3e} "
            f"(tolerance {tolerance:g}) passed={passed}",
            flush=True,
        )
        if not passed:
            raise SystemExit(
                f"deploy verification failed: max|diff|={max_abs_diff:.3e} > {tolerance:g}"
            )

    dataset = ChangeDetectionDataset(
        args.data_root, args.dataset, args.split, crop_size=args.crop_size, train=False, limit=args.limit
    )

    if args.threshold_sweep:
        thresholds = [round(0.20 + 0.05 * i, 2) for i in range(13)]
        if 0.5 not in thresholds:
            thresholds.append(0.5)
        thresholds = sorted(set(thresholds))
        per_threshold = evaluate(
            deploy, dataset, device, batch_size=args.eval_batch_size, num_workers=args.workers,
            amp=not args.no_amp, thresholds=thresholds,
        )
        metrics = None
    else:
        per_threshold = None
        metrics = evaluate(
            deploy, dataset, device, batch_size=args.eval_batch_size, num_workers=args.workers,
            amp=not args.no_amp,
        )

    if not is_main_process():
        if distributed:
            dist.destroy_process_group()
        return

    ckpt_args = ckpt.get("args", {})
    base = os.path.basename(ckpt_path)
    checkpoint_kind = "best" if "_best_F1=" in base else ("last" if base == "last.pth" else "explicit")
    meta = {
        "checkpoint": os.path.abspath(ckpt_path),
        "checkpoint_sha256": _sha256(ckpt_path),
        "checkpoint_kind": checkpoint_kind,
        "dataset_requested": args.dataset,
        "dataset": args.dataset,
        "version": ckpt_args.get("version", "v0_baseline"),
        "run": ckpt_args.get("run"),
        "split": args.split,
        "protocol": ckpt_args.get("protocol", "test-as-val"),
        "seed": ckpt_args.get("seed"),
        "epoch": ckpt.get("epoch"),
        "best_f1_in_ckpt": ckpt.get("best_f1"),
        "architecture": model.architecture,
        "tfm_mode": ckpt_args.get("tfm_mode", "concat"),
        "deep_supervision": bool(ckpt_args.get("deep_supervision", False)),
        "joint_encode": bool(ckpt_args.get("joint_encode", False)),
        "ictpd_mode": ckpt_args.get("ictpd_mode", "off"),
        "ecsr_mode": ckpt_args.get("ecsr_mode", "off"),
        "router_mode": ckpt_args.get("router_mode", "off"),
        "innovation_policy": ckpt_args.get("innovation_policy", "legacy"),
        "impl_version": ckpt_args.get("impl_version"),
        "git_commit": ckpt_args.get("git_commit"),
        "eval_split": args.split,
        "num_images": int(metrics["num_images"]) if metrics else int(next(iter(per_threshold.values()))["num_images"]),
        "total_pixels": int(metrics["total_pixels"]) if metrics else int(next(iter(per_threshold.values()))["total_pixels"]),
        "params_m": complexity["deploy_params_m"],
        "train_params_m": complexity["train_params_m"],
        "flops_g": complexity.get("flops_g"),
        "unsupported_ops": complexity.get("unsupported_ops", []),
        "world_size": world,
        "evaluated_model": "deploy",
        "innovation_on": innovation_on,
    }
    if deploy_verify is not None:
        meta["deploy_verify"] = deploy_verify
    elif args.verify_deploy or innovation_on or graph_changed:
        meta["deploy_verify"] = {"requested": True, "passed": None, "note": "non-main rank skipped"}

    if args.threshold_sweep:
        payload = {**meta, "thresholds": {
            f"{th:.2f}": {k: per_threshold[th][k] for k in METRIC_KEYS} for th in per_threshold
        }}
        default_name = "threshold_sweep.json"
    else:
        payload = {**meta, "threshold": 0.5, "metrics": {k: metrics[k] for k in METRIC_KEYS}}
        default_name = "test_metrics.json" if args.split == "test" else f"{args.split}_metrics.json"

    out = args.output
    if out is None:
        out = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), default_name)
    elif os.path.isdir(out) or out.endswith(os.sep):
        out = os.path.join(out, default_name)
    else:
        if os.path.splitext(out)[1] == "":
            os.makedirs(out, exist_ok=True)
            out = os.path.join(out, default_name)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)

    if args.threshold_sweep:
        print(f"[sweep] {args.dataset} {args.split} epoch={ckpt.get('epoch')} images={meta['num_images']}")
        print("th    F1      Rec     Pre     IoU     Kappa   pred_fg  gt_fg")
        for th in per_threshold:
            m = per_threshold[th]
            print(f"{th:.2f}  {m['f1']:.4f}  {m['recall']:.4f}  {m['precision']:.4f}  {m['iou']:.4f}  {m['kappa']:.4f}  {m['pred_fg_ratio']:.4f}  {m['gt_fg_ratio']:.4f}")
    else:
        print(
            f"[test] {args.dataset} {args.split} epoch={ckpt.get('epoch')} "
            f"F1={metrics['f1']:.6f} Rec={metrics['recall']:.6f} Pre={metrics['precision']:.6f} "
            f"OA={metrics['oa']:.6f} IoU={metrics['iou']:.6f} Kappa={metrics['kappa']:.6f} "
            f"params={complexity['deploy_params_m']:.3f}M flops={complexity.get('flops_g', 0):.3f}G "
            f"images={metrics['num_images']}"
        )
    print(f"[test] json -> {out}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
