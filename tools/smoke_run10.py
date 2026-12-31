"""Run10 C10 deployment, four paired datasets, restore, diagnostics and train-only preflight."""

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import tempfile
from itertools import islice
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models import run7, run10
from models.build import build_deploy_model, build_model
from models.complexity import model_complexity
from models.data import canonical_dataset
from models.engine import (build_loaders, build_optimizer, evaluate, load_checkpoint, restore_rng,
                           save_checkpoint, train_one_epoch)
from models.model import deploy_state_dict
from models.train import impl_version, parse_args, validate_v1
from tools.queue_run10 import PLAN, SMOKE_CUDA_OOM, diagnostic_cmd, load_plan, train_cmd
from tools.smoke_run7 import measure_deploy
from tools.smoke_run8 import _memory_report, _process_mib, check_worker_pairing, synthetic_val


def training_args(plan, arm, ckpt_root, data_root=Path("/share_datasets/CD")):
    cmd = train_cmd(plan, arm, ROOT, Path("outputs"), ckpt_root, data_root, "torchrun", "none")
    args = parse_args(cmd[cmd.index("--") + 2:])
    args.dataset = canonical_dataset(args.dataset)
    args.impl_version = impl_version(args)
    args.sysu_ema = run10.ema_config(args)
    validate_v1(args)
    return args


def sample_memory(out):
    return dict(peak_alloc_mb=out["peak_alloc_mb"], peak_reserved_mb=out["peak_reserved_mb"],
                process_mib=_process_mib())


def check_arm(arm, args, device, work, strict):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
    torch.manual_seed(args.seed)
    model = build_model(vars(args), pretrained=strict).to(device)
    ema = run10.make_ema(model, args)
    selected = ema if ema is not None else model
    opt = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    args.ckpt_root, args.warmup_steps, args.no_amp = str(work), 5, not cuda
    batch, size = (args.batch_size, 256) if cuda else (4, 64)
    gen = torch.Generator().manual_seed(42)
    a, b = (torch.randn(batch, 3, size, size, generator=gen) for _ in range(2))
    y = torch.zeros(batch, size, size, dtype=torch.long)
    y[1::4] = 1
    y[2::4, 5, 5] = 1
    y[3::4, size//4:3*size//4, size//4:3*size//4] = 1
    loader = [(a, b, y, [str(i) for i in range(batch)])]
    folder = run7._path(args, work, arm["arm"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(vars(args)), encoding="utf-8")
    samples = []

    def step(epoch):
        out = train_one_epoch(model, loader, opt, device, epoch, 1, 200, args, ema=ema)
        if cuda:
            samples.append(sample_memory(out))
        if not math.isfinite(out["loss"]):
            raise RuntimeError(f"{arm['id']}: nonfinite training loss")
        for key in ("ictpd", "ecsr"):
            active = epoch < 120 and arm[key + "_mode"] == "v10_full"
            if (key + "_loss" in out) != active:
                raise RuntimeError(f"{arm['id']}: {key} activation at {epoch}")
        if epoch in (10, 30):
            snapshot = dict(model=selected.state_dict(), epoch=epoch, args=vars(args))
            if ema is not None:
                snapshot["online_model"] = model.state_dict()
            torch.save(snapshot, folder / f"diagnostic_epoch_{epoch:03}.pth")
        return out

    step(5)
    probe = step(10).get("_grad_diag", [{}])[0]
    for key in ("ictpd", "ecsr"):
        if arm[key + "_weight"] and not (0 < probe[key + "_ratio"] < math.inf):
            raise RuntimeError(f"{arm['id']}: inactive {key} output head")
    step(30)
    if arm["arm"] == "ALL":
        step(59)
        filename = str(folder / "diagnostic_epoch_059.pth")
        save_checkpoint(filename, model, opt, 59, 0., args, generator=gen, ema=ema)
        continuous = step(60)
        expected = [p.detach().clone() for p in model.parameters()]
        expected_ema = {k: v.clone() for k, v in ema.state_dict().items()} if ema is not None else {}
        restore_rng(load_checkpoint(filename, model, opt, device, ema=ema), gen)
        resumed = step(60)
        if continuous["loss"] != resumed["loss"] or any(
                not torch.equal(p, q) for p, q in zip(model.parameters(), expected)):
            raise RuntimeError("Run10 resume changed the trajectory")
        if any(not torch.equal(ema.state_dict()[k], v) for k, v in expected_ema.items()):
            raise RuntimeError("Run10 SYSU EMA resume changed the validation model")
        del expected, expected_ema
        step(100)
    step(120)
    deploy = build_deploy_model(vars(args)).to(device).eval()
    deploy.load_state_dict(deploy_state_dict(selected.state_dict()), strict=True)
    with torch.no_grad():
        selected.eval()
        pair = (a[:1].to(device), b[:1].to(device))
        logits, base, r = selected.forward_c10(*pair)
        diff = (logits - deploy(*pair)).abs().max().item()
        swap = (logits - deploy(*reversed(pair))).abs().max().item()
        drift = r.reshape(1, size//4, 4, size//4, 4).mean((2, 4)).abs().max().item()
    if not max(diff, swap, drift) <= 1e-6:
        raise RuntimeError(f"{arm['id']}: deployment, swap or detail mismatch {diff, swap, drift}")
    result = dict(arm_id=arm["id"], deploy_params=sum(p.numel() for p in deploy.parameters()),
                  logits_max_abs=diff, swap_max_abs=swap, detail_drift=drift,
                  gradients=probe, resume_checked=arm["arm"] == "ALL", ema_checked=ema is not None)
    if samples:
        result.update(_memory_report(samples))
    return result


def check_diagnostic(plan, work, device, label):
    from tools import diagnose_v10
    from models.data import ChangeDetectionDataset

    dataset = f"{label}-CD-256"
    if label != "SYSU":
        shutil.copytree(work / "SYSU-CD-256" / "val", work / dataset / "val")
    refs = {a["arm"]: a for a in plan["arms"] if a["label"] == label}
    checks = {}
    for name, arm in refs.items():
        cmd = diagnostic_cmd(arm, refs["B"], "epoch_030", ROOT, work, work,
                             work, sys.executable, e_ref=refs["E"], i_ref=refs["I"])
        opts = diagnose_v10.build_parser().parse_args(cmd[2:])
        opts.workers, opts.device = 0, str(device)
        report = diagnose_v10.run_diagnostics(opts)
        json.dumps(report, allow_nan=False)
        weights = "ema" if label == "SYSU" else "online"
        if report["checkpoint"]["validation_weights"] != weights:
            raise RuntimeError(f"{arm['id']}: wrong validation weights in diagnostic")
        if report["subset"]["size"] != 2 or report["errors"]:
            raise RuntimeError(f"{name}: incomplete diagnostic")
        if name == "ALL" and set(report["cross_epoch"]["paired"]) != {"B", "I", "E"}:
            raise RuntimeError("missing ALL reference")
        checks[name] = dict(images=2, elapsed_seconds=report["elapsed_seconds"])
    ds = ChangeDetectionDataset(str(work), dataset, "val", train=False)
    model = build_deploy_model({"architecture": "C10"}).to(device)
    checks["full_val"] = evaluate(model, ds, device, num_workers=0, amp=device.type == "cuda",
                                  error_partition=True)
    json.dumps(checks["full_val"]["detail_groups"], allow_nan=False)
    return checks


def preflight(args, device, batches):
    """Disposable ALL updates over the same deterministic train slice, never validation data."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    train, _, loader, _, _ = build_loaders(args, 1, generator=gen)
    if len(loader) < batches:
        raise RuntimeError(f"Need {batches} complete train batches")
    train.set_epoch(10)
    gen.manual_seed(args.seed * 1000 + 10)
    model = build_model(vars(args), pretrained=True).to(device)
    ema = run10.make_ema(model, args)
    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    args.warmup_steps = args.warmup_epochs * len(loader)
    args.no_amp = device.type != "cuda"
    # Use the registered learning rate curve rather than compressing 200 epochs to 32 steps.
    out = train_one_epoch(model, islice(loader, batches), optimizer, device, 10,
                          len(loader), args.epochs * len(loader), args, ema=ema, probe_steps=(0, batches//2, batches-1))
    probes = out.pop("_grad_diag")
    if not all(out[k] > 0 for k in ("i10_pos_n", "i10_neg_n", "i10_perturbation", "i10_q_n", "i10_shadow_n",
                                  "e10_edges_n", "e10_protect_neg_n")):
        raise RuntimeError(f"{args.dataset}: missing real training support")
    for key in ("ictpd_ratio", "ecsr_ratio"):
        ratios = [p[key] for p in probes if p[key] is not None]
        if not ratios or not max(ratios) > 0 or min(ratios) > 1:
            raise RuntimeError(f"{args.dataset}: inspect {key} before training: {ratios}")
    return dict(batches=batches, epoch=10, gradients=probes, stats=out, ema_checked=ema is not None,
                pretrained_features_loaded=model.encoder.load_report["loaded"],
                memory=sample_memory(out) if device.type == "cuda" else None)


def run_smoke(args):
    plan = load_plan(args.plan)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and (str(plan["gpu"]) != os.environ.get("CUDA_VISIBLE_DEVICES")
                 or not torch.cuda.is_bf16_supported() or not args.strict_assets):
        raise RuntimeError("Run10 GPU smoke requires --strict-assets, matching GPU and BF16")
    if args.preflight_batches and not args.strict_assets:
        raise RuntimeError("real train preflight requires --strict-assets")
    run7.deterministic_setup()
    parsed = {a["id"]: training_args(plan, a, args.ckpt_root, args.data_root)
              for a in plan["prefixes"] + plan["arms"] + [plan["raw"]]}
    deploy = build_deploy_model(vars(parsed["B_LEVIR"])).to(device).eval()
    profile = model_complexity(deploy, device=device)
    run10.check_budget(profile, require_flops=cuda or args.strict_assets)
    profile.update(measure_deploy(deploy, device))
    del deploy
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="tiercd-run10-") as tmp:
        work = Path(tmp)
        checks = [check_arm(a, parsed[a["id"]], device, work, args.strict_assets) for a in plan["arms"]]
        synthetic_val(work)
        diagnosis = {label: check_diagnostic(plan, work, device, label)
                     for label in plan["dataset_labels"].values()}
        workers = check_worker_pairing(parsed, work) if args.strict_assets else None
        trials = {}
        if args.preflight_batches:
            for label in plan["dataset_labels"].values():
                trials[label] = preflight(parsed["ALL_" + label], device, args.preflight_batches)
    memory = None
    if cuda:
        data = [s for c in checks for s in c["samples"]] + [x["memory"] for x in trials.values()]
        memory = _memory_report(data)
        memory.update(batch_size=16, image_size=256, precision="bf16",
                      device_total_mib=torch.cuda.get_device_properties(device).total_memory // 2**20)
    return dict(schema="run10-smoke-2", training_memory=memory, impl_version=plan["impl_version"],
                device=str(device), physical_gpu=plan["gpu"] if cuda else None, passed=True,
                preflight=trials, diagnostic=diagnosis, sysu_loader=workers, commands_checked=len(parsed),
                deployment=profile, arms_checked=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--ckpt-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/TIER-CD"))
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--preflight-batches", type=int, default=0)
    parser.add_argument("--strict-assets", action="store_true")
    opts = parser.parse_args()
    if opts.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    with contextlib.redirect_stdout(sys.stderr):
        try:
            result = run_smoke(opts)
        except torch.cuda.OutOfMemoryError as exc:
            if opts.device != "cuda" or not opts.strict_assets or "CUDA out of memory" not in str(exc):
                raise
            print(exc, file=sys.stderr, flush=True)
            raise SystemExit(SMOKE_CUDA_OOM) from None
    print(json.dumps(result, allow_nan=False))
