"""Verify Run8 commands, paired training steps, recovery and C1 deployment on synthetic pairs."""

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time
import tempfile
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models import run7
from models.build import build_deploy_model, build_model
from models.complexity import model_complexity
from models.data import canonical_dataset
from models.engine import (
    build_loaders, build_optimizer, load_checkpoint, restore_rng, save_checkpoint, train_one_epoch,
)
from models.model import deploy_state_dict
from models.train import V1_FLOPS_G, impl_version, load_ictpd_bank, parse_args, validate_v1
from tools.queue_run8 import PLAN, diagnostic_cmd, load_plan, train_cmd
from tools.smoke_run6 import _synthetic_bank, check_assets
from tools.smoke_run7 import measure_deploy


def training_args(plan, arm, ckpt_root):
    cmd = train_cmd(plan, arm, ROOT, Path("outputs"), ckpt_root, Path("/share_datasets/CD"), "torchrun", "none")
    args = parse_args(cmd[cmd.index("--") + 2:])
    args.dataset = canonical_dataset(args.dataset)
    args.impl_version = impl_version(args)
    with contextlib.redirect_stdout(sys.stderr):
        validate_v1(args)
    return args


def _process_mib():
    """Sample this single-GPU process, excluding other users of the physical card."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True)
    for row in rows.splitlines():
        pid, used = row.split(",", 1)
        if int(pid) == os.getpid():
            return int(used)
    raise RuntimeError("nvidia-smi did not report memory for the smoke process")


def _memory_report(samples):
    return dict(samples=samples,
                peak_alloc_mb=max(s["peak_alloc_mb"] for s in samples),
                peak_reserved_mb=max(s["peak_reserved_mb"] for s in samples),
                max_sampled_process_mib=max(s["process_mib"] for s in samples))


def check_arm(arm, args, device, work, strict, pairs):
    measure = args.impl_version_num == 9 and device.type == "cuda"
    samples = []
    if measure:
        torch.cuda.empty_cache()
    torch.manual_seed(args.seed)
    model = build_model(vars(args), pretrained=strict).to(device)
    if arm["needs_bank"]:
        if strict:
            with contextlib.redirect_stdout(sys.stderr):
                load_ictpd_bank(args, model, fresh=True)
        else:
            model.ictpd.init_from_student(model.encoder.state_dict(), _synthetic_bank())
    args.ckpt_root = str(work)
    args.warmup_steps = 5
    args.no_amp = device.type == "cpu"
    opt = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    size = 256 if device.type == "cuda" else 64
    # Keep the batch independent of the module initialization and include empty images.
    gen = torch.Generator().manual_seed(123)
    batch = args.batch_size if device.type == "cuda" else 2
    a, b = (torch.randn(batch, 3, size, size, generator=gen) for _ in range(2))
    mask = torch.zeros(batch, size, size, dtype=torch.long)
    mask[::2, size // 4:3 * size // 4, size // 4:3 * size // 4] = 1
    loader = [(a, b, mask, [str(i) for i in range(batch)])]
    run7._path(args, work, "B").mkdir(parents=True, exist_ok=True)

    def step(epoch, *, resumed=False):
        if measure:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
        out = train_one_epoch(model, loader, opt, device, epoch, 1, 200, args)
        if measure:
            torch.cuda.synchronize(device)
            samples.append(dict(epoch=epoch, resumed=resumed, seconds=time.perf_counter() - start,
                                peak_alloc_mb=out["peak_alloc_mb"], peak_reserved_mb=out["peak_reserved_mb"],
                                process_mib=_process_mib()))
        if not math.isfinite(out["loss"]):
            raise RuntimeError(f"{arm['id']}: non-finite loss at {epoch}")
        return out

    version = args.impl_version_num
    warm = step(5)
    if version == 9 and arm["needs_bank"]:
        if warm["i_teacher_loss"] <= 0 or warm["i_weight_eff"] or warm.get("i9_fn_remaining_n", 0):
            raise RuntimeError(f"{arm['id']}: I9 must be teacher-only at epoch 5")
    key = (args.dataset, args.ecsr_mode)
    if args.ictpd_mode == "off":
        pairs[key] = (warm["main"], model.head.weight.detach().clone())
    else:
        loss, weight = pairs[key]
        if warm["main"] != loss or not torch.equal(model.head.weight, weight):
            raise RuntimeError(f"{arm['id']}: teacher warmup changed the paired main path")
        # Skip to the first student step with a known valid previous reference.
        model.ictpd.q50.zero_()
        model.ictpd.q90.fill_(0.5)
        model.ictpd.ref_valid.fill_(1)
        model.ictpd.ref_epoch.fill_(9)

    out = step(10)
    probes = out.get("_grad_diag", [{}])[0]
    for name in ("ictpd", "ecsr"):
        active = arm[name + "_mode"] == f"v{version}_full"
        if (name + "_loss" in out) != active:
            raise RuntimeError(f"{arm['id']}: wrong {name} activation")
        if active:
            ratio = probes[name + "_ratio"]
            supported = name == "ecsr" or out[f"i{version}_fn_remaining_n"] + out[f"i{version}_fp_remaining_n"] > 0
            if not math.isfinite(ratio) or (supported and ratio <= 0):
                raise RuntimeError(f"{arm['id']}: invalid {name} gradient")
            if version == 9 and not math.isfinite(probes[f"head_{name}_delta_ratio"]):
                raise RuntimeError(f"{arm['id']}: invalid delta gradient")
    if arm["needs_bank"] and not (out["i_teacher_loss"] > 0 and out[f"i{version}_scale0_ref_epoch"] == 9):
        raise RuntimeError(f"{arm['id']}: wrong teacher reference")
    if arm["id"] in ("B_SYSU", "E_SYSU", "ALL_SYSU") or (version == 9 and arm["id"] == "I_SYSU"):
        folder = run7._path(args, work, arm["arm"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(vars(args)), encoding="utf-8")

        def snapshot(e):
            torch.save(dict(model=model.state_dict(), epoch=e, args=vars(args)),
                       folder / f"diagnostic_epoch_{e:03}.pth")

        if arm["arm"] == "ALL" or version == 9:
            snapshot(10)
        step(30)
        snapshot(30)
    elif version == 9:
        step(30)

    if version == 9 and arm["arm"] != "ALL":
        step(59)
        step(60)

    if arm["arm"] == "ALL":
        if probes["joint_fn_remaining_overlap_n"] or probes["joint_fp_remaining_overlap_n"]:
            raise RuntimeError(f"E{version} errors were reused by I{version}")
        step(59)
        path = str(work / "diagnostic_epoch_059.pth")
        save_checkpoint(path, model, opt, 59, 0., args, generator=gen)
        continuous = step(60)
        expected = model.head.weight.detach().clone()
        backbone = next(model.encoder.parameters()).detach().clone()
        saved = load_checkpoint(path, model, opt, device)
        restore_rng(saved, gen)
        resumed = step(60, resumed=True)
        if (continuous["loss"] != resumed["loss"] or not torch.equal(expected, model.head.weight)
                or not torch.equal(backbone, next(model.encoder.parameters()))
                or "ictpd_loss" in resumed or "ecsr_loss" in resumed):
            raise RuntimeError(f"{arm['id']}: 59 to 60 resume or auxiliary shutdown mismatch")

        if version == 9:
            from models.engine import lr_at
            raw = lr_at(60, 200, 5, args.lr_backbone, args.min_lr)
            bb = args.min_lr + 0.5 * (raw - args.min_lr) if arm["label"] == "SYSU" else raw
            if opt.param_groups[0]["lr"] != bb:
                raise RuntimeError(f"{arm['id']}: wrong post-resume backbone rate")

    deploy = build_deploy_model(vars(args)).to(device).eval()
    deploy.load_state_dict(deploy_state_dict(model.state_dict()), strict=True)
    params = sum(p.numel() for p in deploy.parameters())
    trained = sum(p.numel() for p in model.parameters())
    if params != 2_894_018 or trained != (5_124_386 if arm["needs_bank"] else params):
        raise RuntimeError(f"{arm['id']}: unexpected deploy/train parameters {params}/{trained}")
    with torch.no_grad():
        model.eval()
        pair = [torch.randn(1, 3, 256, 256, device=device) for _ in range(2)]
        diff = (model(*pair) - deploy(*pair)).abs().max().item()
    if not diff <= 1e-6:
        raise RuntimeError(f"{arm['id']}: deployment logits drift {diff}")
    result = dict(arm_id=arm["id"], deploy_params=params, train_params=trained, logits_max_abs=diff,
                gradients=probes, peak_alloc_mb=out.get("peak_alloc_mb"),
                resume_checked=arm["arm"] == "ALL",
                deploy_timing=measure_deploy(deploy, device) if arm["id"] == "ALL_SYSU" else None)
    if samples:
        result.update(_memory_report(samples))
    return result


def synthetic_val(work):
    gen = torch.Generator().manual_seed(42)
    for folder in ("T1", "T2", "GT"):
        directory = work / "SYSU-CD-256" / "val" / folder
        directory.mkdir(parents=True)
        for i in range(2):
            if folder == "GT":
                image = torch.zeros(256, 256, dtype=torch.uint8)
                if i:
                    image[12:32, 24:50] = 255
            else:
                image = torch.randint(256, (256, 256, 3), generator=gen, dtype=torch.uint8)
            Image.fromarray(image.numpy()).save(directory / f"{i}.png")


def check_diagnostic(plan, work, device):
    """Exercise the real ALL command with matching B, E and previous-epoch weights."""
    from tools import diagnose_v8
    from tools.summarize_v8_val import _check_transitions, _support_bins

    refs = {a["arm"]: a for a in plan["arms"] if a["label"] == "SYSU"}
    cmd = diagnostic_cmd(refs["ALL"], refs["B"], "epoch_030", ROOT, work, work,
                         work, sys.executable, e_ref=refs["E"])
    opts = diagnose_v8.build_parser().parse_args(cmd[2:])
    opts.workers = 0
    opts.device = str(device)
    opts.small_object_threshold_px = 1444
    synthetic_val(work)
    report = diagnose_v8.run_diagnostics(opts)
    for name in ("reference_comparison", "e_reference_comparison", "cross_epoch"):
        source = _check_transitions(report[name]["normal_transitions"], report["backbone"])
        if name == "cross_epoch":
            _support_bins(report[name], source, temporal=True)
    bins = _support_bins(report["ictpd_v8"]["evidence_strata"], report["error_groups"])
    if (report["subset"]["size"] != 2 or not report["ecsr_v8"]["scalars"]
            or not report["ictpd_v8"]["evidence_strata"]["available"]):
        raise RuntimeError("incomplete ALL diagnostic")
    return dict(amp=report["diagnostic_protocol"]["amp"], images=report["subset"]["size"],
                elapsed_seconds=report["elapsed_seconds"], evidence_bins=len(bins),
                references=["B", "E", "epoch_010"])


def check_worker_pairing(parsed, work):
    """Follow SYSU through the photo switch, including a new loader after resume."""
    # Identical dates expose the first independent photometric perturbation.
    sample = torch.arange(256, dtype=torch.uint8).expand(256, 256).contiguous()
    count = 2 * parsed["B_SYSU"].batch_size
    for folder in ("T1", "T2", "GT"):
        directory = work / "SYSU-CD-256" / "train" / folder
        directory.mkdir(parents=True)
        for i in range(count):
            image = sample.roll(i, dims=1)
            if folder == "GT":
                image = (image >= 128).byte() * 255
            Image.fromarray(image.numpy()).save(directory / f"{i:03}.png")

    def loader_for(arm):
        args = argparse.Namespace(**vars(parsed[arm + "_SYSU"]))
        args.data_root = str(work)
        generator = torch.Generator().manual_seed(args.seed)
        ds, _, loader, _, _ = build_loaders(args, 1, generator)
        return ds, loader

    def batches(ds, loader, epoch):
        ds.set_epoch(epoch)
        loader.generator.manual_seed(parsed["B_SYSU"].seed * 1000 + epoch)
        return list(loader)

    ds, loader = loader_for("ALL")
    if any(not torch.equal(a, b) for a, b, _, _ in batches(ds, loader, 59)):
        raise RuntimeError("weak photo active before SYSU epoch 60")
    generator_state = loader.generator.get_state()
    expected = batches(ds, loader, 60)
    changed = sum(int((a != b).flatten(1).any(1).sum()) for a, b, _, _ in expected)
    if not 0 < changed < count:
        raise RuntimeError("SYSU photo switch did not produce a mixed batch")
    for arm in ("B", "I", "E", "ALL"):
        ds, loader = loader_for(arm)
        if arm == "ALL":
            loader.generator.set_state(generator_state)
        observed = batches(ds, loader, 60)
        for ref, actual in zip(expected, observed, strict=True):
            if ref[3] != actual[3] or any(not torch.equal(ref[k], actual[k]) for k in range(3)):
                raise RuntimeError(f"{arm}_SYSU: epoch 60 sample order, image or label mismatch")
    return dict(workers=loader.num_workers, samples=count, changed_pairs=changed,
                continuous_vs_restarted=True, paired_arms=["B", "I", "E", "ALL"])


def run_smoke(args):
    plan = load_plan(args.plan)
    device = torch.device(args.device)
    if device.type == "cuda" and str(plan["gpu"]) != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must match Run8 plan gpu")
    run7.deterministic_setup()
    banks = check_assets(plan, ROOT, args.ckpt_root, args.strict_assets)
    parsed = {a["id"]: training_args(plan, a, args.ckpt_root) for a in plan["prefixes"] + plan["arms"]}
    deploy = build_deploy_model(vars(parsed["B_LEVIR"])).to(device).eval()
    profile = model_complexity(deploy, device=device)
    if profile["flops"] is None:
        if args.strict_assets or device.type == "cuda":
            raise RuntimeError(profile["flops_error"])
    elif abs(profile["flops_g"] - V1_FLOPS_G) > 1e-5 * V1_FLOPS_G:
        raise RuntimeError(f"Unexpected FLOPs {profile['flops']}")
    torch.use_deterministic_algorithms(True)
    profile.update(measure_deploy(deploy, device))
    pairs = {}
    with tempfile.TemporaryDirectory(prefix="tiercd-run8-") as tmp:
        checks = [check_arm(a, parsed[a["id"]], device, Path(tmp), args.strict_assets, pairs)
                  for a in plan["arms"]]
        diagnosis = check_diagnostic(plan, Path(tmp), device)
        workers = check_worker_pairing(parsed, Path(tmp)) if args.strict_assets else None
    return dict(schema="run8-smoke-2", impl_version=plan["impl_version"], device=str(device),
                passed=True, bank_assets=banks, diagnostic=diagnosis, sysu_loader=workers,
                commands_checked=len(parsed), deployment=profile, arms_checked=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--ckpt-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/TIER-CD"))
    parser.add_argument("--strict-assets", action="store_true", help="use frozen banks and pretrained encoder")
    opts = parser.parse_args()
    if opts.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps(run_smoke(opts), indent=2))
