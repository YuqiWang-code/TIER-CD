"""Paired C1 warm-up and branch measurements shared by Run7–Run9."""

import csv
import json
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F

PREFIX_EPOCHS = 5


def run_name(args, arm):
    label = args.dataset.split("-")[0]
    return f"Run{args.impl_version_num}_{arm}_{label}_seed{args.seed}_strict"


def validate(args):
    version = args.impl_version_num
    mode = f"v{version}_full"
    prefix = getattr(args, f"run{version}_prefix")
    arm = {("off", "off"): "B", (mode, "off"): "I",
           ("off", mode): "E", (mode, mode): "ALL"}.get((args.ictpd_mode, args.ecsr_mode))
    if arm is None or (prefix and arm != "B"):
        raise SystemExit(f"Run{version} expects off/{mode} and a C1-only prefix")
    expected = run_name(args, "PREFIX" if prefix else arm)
    if args.run != expected or args.dataset not in ("LEVIR-CD-256", "SYSU-CD-256"):
        raise SystemExit(f"Run{version} requires LEVIR/SYSU and --run {expected}")
    fixed = dict(seed=42, batch_size=16, epochs=200, limit_train=0, limit_test=0,
                 innovation_policy="pulse", router_mode="off", innovation_start=5,
                 innovation_ramp=5, innovation_decay_start=30, innovation_end=60,
                 ictpd_student_start=10, ecsr_student_start=5, evidence_start=10,
                 ictpd_weight=0.008 if arm in ("I", "ALL") else 0.0,
                 ecsr_weight=0.025 if arm in ("E", "ALL") else 0.0,
                 workers=8, eval_workers=4, eval_batch_size=8,
                 no_amp=False, lr_backbone=1e-4, lr_head=3e-4, weight_decay=5e-4,
                 warmup_epochs=5, min_lr=1e-6, clip_grad=1.0, eval_every=1,
                 save_diagnostic_epochs="10,30,59")
    for key, expected in fixed.items():
        if getattr(args, key) != expected:
            raise SystemExit(f"Run{version} requires {key}={expected}")


def deterministic_setup():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _path(args, root, arm):
    return Path(root) / args.version / run_name(args, arm) / args.dataset


def read_prefix(args, config, steps):
    """Validate the pairing before creating any branch outputs."""
    src = _path(args, args.output_root, "PREFIX")
    weights = _path(args, args.ckpt_root, "PREFIX")
    meta = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    old = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if not old[f"run{args.impl_version_num}_prefix"] or old["run"] != run_name(args, "PREFIX") or meta.get("epochs") != PREFIX_EPOCHS:
        raise RuntimeError(f"Run{args.impl_version_num} needs a complete epoch 0..4 C1 prefix")
    for key in ("dataset", "impl_version", "seed", "git_commit", "split_fingerprints",
                "encoder_weights_sha256", "workers", "eval_workers", "eval_batch_size", "physical_gpu"):
        if old[key] != config[key]:
            raise RuntimeError(f"Run{args.impl_version_num} prefix mismatch: {key}")
    with (src / "train_log.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if ([int(r["epoch"]) for r in rows] != list(range(PREFIX_EPOCHS))
            or int(rows[-1]["global_step"]) != PREFIX_EPOCHS * steps):
        raise RuntimeError(f"Run{args.impl_version_num} prefix epoch/step history mismatch")
    last = torch.load(weights / "last.pth", map_location="cpu", weights_only=False)
    best = torch.load(weights / Path(meta["best_checkpoint"]).name, map_location="cpu", weights_only=False)
    if (last["epoch"] != PREFIX_EPOCHS - 1 or best["epoch"] != meta["best_epoch"]
            or last["best_f1"] != best["best_f1"] or best["best_f1"] != meta["best_f1"]
            or any(c["args"]["run"] != old["run"] for c in (best, last))):
        raise RuntimeError(f"Run{args.impl_version_num} prefix last/best checkpoint mismatch")
    return src, last, best


def branch_checkpoint(prefix, model, optimizer, args):
    """Attach fresh auxiliary state to a C1 checkpoint, retaining AdamW state for C1."""
    state = model.state_dict()
    main_keys = {k for k in state if not k.startswith(("ictpd.", "ecsr."))}
    if prefix["model"].keys() != main_keys:
        raise RuntimeError(f"Run{args.impl_version_num} prefix must contain exactly the C1 state, including BN buffers")
    state.update(prefix["model"])
    groups = optimizer.state_dict()["param_groups"]
    saved = prefix["optimizer"]["param_groups"]
    if ([g["name"] for g in saved] != ["backbone", "head"]
            or any(g["params"] != groups[i]["params"] for i, g in enumerate(saved))):
        raise RuntimeError(f"Run{args.impl_version_num} C1 optimizer parameter order changed")
    opt = dict(prefix["optimizer"], param_groups=saved + groups[2:])
    return dict(prefix, model=state, optimizer=opt, args=vars(args).copy(), prefix_best=True)


def start_branch(prefix, model, optimizer, args, generator, run_dir, ckpt_dir, complexity):
    """Fork after bank initialization. Both best and last must strict-load as this arm."""
    from .engine import restore_rng

    src, last, best = prefix
    run_dir, ckpt_dir = Path(run_dir), Path(ckpt_dir)
    best_path = ckpt_dir / f"{args.dataset}_best_F1={best['best_f1']:.4f}.pth"
    torch.save(branch_checkpoint(best, model, optimizer, args), best_path)
    initial = branch_checkpoint(last, model, optimizer, args)
    initial.pop("prefix_best")
    model.load_state_dict(initial["model"], strict=True)
    optimizer.load_state_dict(initial["optimizer"])
    for name in ("train_log.csv", "innovation_stats.jsonl"):
        shutil.copyfile(src / name, run_dir / name)
    summary = dict(dataset=args.dataset, run=args.run, seed=args.seed, protocol="strict",
                   eval_split="val", best_epoch=best["epoch"], best_f1=best["best_f1"],
                   best_checkpoint=str(best_path), prefix_best=True, epochs_planned=args.epochs,
                   impl_version=args.impl_version, params_m=complexity["deploy_params_m"],
                   train_params_m=complexity["train_params_m"], flops_g=complexity["flops_g"])
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(initial, ckpt_dir / "last.pth")
    restore_rng(initial, generator)
    return PREFIX_EPOCHS, initial["best_f1"]


def compare_batch(args, names, t1, t2, mask, logits):
    """The baseline records the first post-fork batch before any optimizer update."""
    path = _path(args, args.ckpt_root, "B") / "first_batch.pth"
    batch = dict(names=list(names), t1=t1.detach().cpu(), t2=t2.detach().cpu(),
                 mask=mask.detach().cpu(), logits=logits.detach().cpu())
    if args.run == run_name(args, "B"):
        torch.save(batch, path)
        return
    ref = torch.load(path, map_location="cpu", weights_only=True)
    if batch["names"] != ref["names"]:
        raise RuntimeError(f"Run{args.impl_version_num} first batch mismatch: sample order")
    for key in ("t1", "t2", "mask", "logits"):
        if not torch.equal(batch[key], ref[key]):
            raise RuntimeError(f"Run{args.impl_version_num} first batch mismatch: {key}")


def compare_early_epoch(args, row):
    """During teacher warm-up I must track B, and ALL must track E."""
    if args.ictpd_mode == "off":
        return
    arm = "B" if args.ecsr_mode == "off" else "E"
    with (_path(args, args.output_root, arm) / "train_log.csv").open(newline="") as fh:
        ref = next((r for r in csv.DictReader(fh) if int(r["epoch"]) == row["epoch"]), None)
    if ref is None:
        raise RuntimeError(f"Missing Run{args.impl_version_num} {arm} pairing epoch {row['epoch']}")
    for key in ("main_loss", "tp", "fp", "fn", "tn"):
        if str(row[key]) != ref[key]:
            raise RuntimeError(f"Run{args.impl_version_num} teacher warm-up diverged from {arm} at epoch {row['epoch']}: {key}")


def cost_summary(csv_path, args, steps, best_epoch):
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    prefix = sum(float(r["seconds"]) for r in rows[:PREFIX_EPOCHS])
    branch = sum(float(r["seconds"]) for r in rows[PREFIX_EPOCHS:])
    is_prefix = getattr(args, f"run{args.impl_version_num}_prefix")
    own = rows if is_prefix else rows[PREFIX_EPOCHS:]
    seconds = prefix if is_prefix else branch
    summary = dict(prefix_run=run_name(args, "PREFIX"), prefix_seconds=prefix, branch_seconds=branch,
                prefix_best=best_epoch < PREFIX_EPOCHS, steps_per_epoch=steps, pairing_ok=True,
                throughput_pairs_s=len(own) * steps * args.batch_size / max(seconds, 1e-6),
                peak_alloc_mb=max(float(r["peak_alloc_mb"] or 0) for r in own),
                peak_reserved_mb=max(float(r["peak_reserved_mb"] or 0) for r in own))
    if args.impl_version_num in (8, 9):
        summary["phase_costs"] = {}
        for start, stop in ((5, 10), (10, 60), (60, 200)):
            phase = rows[start:stop]
            if not phase:
                continue
            duration = sum(float(r["seconds"]) for r in phase)
            summary["phase_costs"][f"{start}_{stop - 1}"] = {
                "seconds_per_epoch": duration / len(phase),
                "throughput_pairs_s": len(phase) * steps * args.batch_size / max(duration, 1e-6),
                "peak_alloc_mb": max(float(r["peak_alloc_mb"] or 0) for r in phase),
            }
    return summary


def gradient_probe(model, main, losses, wi, we, step, *, null_zero_cos=False):
    """Separate weighted gradients on shared parameters before clipping or backward."""
    params = [p for n, p in model.named_parameters()
              if p.requires_grad and not n.startswith(("ictpd.", "ecsr."))]

    def flat(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                          for g, p in zip(grads, params)])

    def cosine(left, right):
        if null_zero_cos and (left.norm().item() == 0 or right.norm().item() == 0):
            return None
        return F.cosine_similarity(left, right, dim=0).item()

    gm = flat(main)
    norm = gm.norm()
    out = {"step": step, "main_grad_norm": norm.item()}
    vectors = {}
    for key, weight in (("ictpd", wi), ("ecsr", we)):
        if weight > 0:
            g = vectors[key] = flat(losses[key].float() * weight)
            out[key + "_grad_norm"] = g.norm().item()
            out[key + "_ratio"] = (g.norm() / norm.clamp_min(1e-12)).item()
            out[key + "_cos"] = cosine(gm, g)
    if len(vectors) == 2:
        out["ictpd_ecsr_cos"] = cosine(vectors["ictpd"], vectors["ecsr"])
    return out
