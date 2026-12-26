"""Exercise the ten Run7 command lines and the eight student paths without real data."""

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models import run7
from models.build import build_deploy_model, build_model
from models.complexity import model_complexity
from models.data import canonical_dataset
from models.engine import build_optimizer, train_one_epoch
from models.model import deploy_state_dict
from models.train import V1_FLOPS_G, impl_version, parse_args, validate_v1
from tools.queue_run7 import PLAN, load_plan, train_cmd
from tools.smoke_run6 import _synthetic_bank, check_assets


def training_args(plan, arm, ckpt_root):
    cmd = train_cmd(plan, arm, ROOT, Path("outputs"), ckpt_root, Path("datasets"), "torchrun", "none")
    args = parse_args(cmd[cmd.index("--") + 2:])
    args.dataset = canonical_dataset(args.dataset)
    args.impl_version = impl_version(args)
    validate_v1(args)
    return args


@torch.inference_mode()
def measure_deploy(model, device):
    pair = [torch.randn(1, 3, 256, 256, device=device) for _ in range(2)]
    model.eval()
    for _ in range(3):
        model(*pair)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(9):
        start = time.perf_counter()
        model(*pair)
        if gpu:
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return dict(median_ms=statistics.median(times), batch=1, size=256, precision="fp32",
                activation_peak_mib=(torch.cuda.max_memory_allocated(device) - base) / 2**20 if gpu else None)


def check_arm(item, args, device):
    torch.manual_seed(args.seed)
    model = build_model(vars(args), pretrained=False).to(device)
    if item["needs_bank"]:
        model.ictpd.init_from_student(model.encoder.state_dict(), _synthetic_bank())
        model.ictpd.q50.zero_()
        model.ictpd.q90.fill_(0.5)
        model.ictpd.ref_valid.fill_(1)
        model.ictpd.ref_epoch.fill_(9)
    opt = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    args.no_amp = device.type != "cuda"
    args.warmup_steps = 5
    size = 256 if device.type == "cuda" else 64
    a, b = (torch.randn(2, 3, size, size) for _ in range(2))
    mask = torch.zeros(2, size, size, dtype=torch.long)
    mask[0, size // 4:3 * size // 4, size // 4:3 * size // 4] = 1
    loader = [(a, b, mask, ["change", "empty"])]
    out = train_one_epoch(model, loader, opt, device, 10, 1, 200, args)
    if not math.isfinite(out["loss"]):
        raise RuntimeError(f"{item['id']}: non-finite loss")
    probes = out.get("_grad_diag", [{}])[0]
    for key in ("ictpd", "ecsr"):
        active = item[key + "_mode"] == "v7_full"
        if (key + "_loss" in out) != active:
            raise RuntimeError(f"{item['id']}: wrong {key} activation")
        if active and not (0 < probes[key + "_ratio"] < math.inf):
            raise RuntimeError(f"{item['id']}: invalid {key} gradient")
    if item["needs_bank"] and not (out["i_teacher_loss"] > 0 and out["i7_scale0_ref_epoch"] == 9):
        raise RuntimeError(f"{item['id']}: teacher did not use the previous reference")
    deploy = build_deploy_model(vars(args)).to(device).eval()
    deploy.load_state_dict(deploy_state_dict(model.state_dict()), strict=True)
    params = sum(p.numel() for p in deploy.parameters())
    if params != 2_894_018:
        raise RuntimeError(f"deploy graph changed: {params}")
    with torch.no_grad():
        model.eval()
        pair = [torch.randn(1, 3, 256, 256, device=device) for _ in range(2)]
        diff = (model(*pair) - deploy(*pair)).abs().max().item()
    if not diff <= 1e-6:
        raise RuntimeError(f"{item['id']}: deployment logits drift {diff}")
    return dict(arm_id=item["id"], deploy_params=params, logits_max_abs=diff,
                train_params=sum(p.numel() for p in model.parameters()), gradients=probes)


def run_smoke(args):
    plan = load_plan(args.plan)
    device = torch.device(args.device)
    if device.type == "cuda":
        if str(plan["gpu"]) != os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("CUDA_VISIBLE_DEVICES must match Run7 plan gpu")
    run7.deterministic_setup()
    banks = check_assets(plan, ROOT, args.ckpt_root, args.strict_assets)
    parsed = {arm["id"]: training_args(plan, arm, args.ckpt_root)
              for arm in plan["prefixes"] + plan["arms"]}
    deploy = build_deploy_model(vars(parsed["B_LEVIR"])).to(device).eval()
    profile = model_complexity(deploy, device=device)
    if profile["flops"] is None:
        if args.strict_assets or device.type == "cuda":
            raise RuntimeError(profile["flops_error"])
    elif abs(profile["flops_g"] - V1_FLOPS_G) > 1e-5 * V1_FLOPS_G:
        raise RuntimeError(f"Unexpected deployment FLOPs {profile['flops']}")
    profile.update(measure_deploy(deploy, device))
    torch.use_deterministic_algorithms(True)
    checks = [check_arm(arm, parsed[arm["id"]], device) for arm in plan["arms"]]
    return dict(schema="run7-smoke-1", device=str(device), passed=True, bank_assets=banks,
                commands_checked=len(parsed), deployment=profile, arms_checked=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--ckpt-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/TIER-CD"))
    parser.add_argument("--strict-assets", action="store_true")
    opts = parser.parse_args()
    if opts.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps(run_smoke(opts), indent=2))
