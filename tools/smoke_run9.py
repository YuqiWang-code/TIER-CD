"""Run9 paired training, head gradients and deployment on synthetic image pairs."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models import run7
from models.build import build_deploy_model
from models.complexity import model_complexity
from models.train import V1_FLOPS_G
from tools.queue_run8 import diagnostic_cmd
from tools.queue_run9 import PLAN, load_plan
from tools.smoke_run6 import check_assets
from tools.smoke_run7 import measure_deploy
from tools.smoke_run8 import check_arm, check_worker_pairing, synthetic_val, training_args


def check_diagnostic(plan, work, device):
    """Run all SYSU arms with the actual epoch-10 and epoch-30 reference paths."""
    from tools import diagnose_v9
    from tools.summarize_v8_val import _check_transitions, _support_bins

    synthetic_val(work)
    refs = {a["arm"]: a for a in plan["arms"] if a["label"] == "SYSU"}
    checks = {}
    for name, arm in refs.items():
        cmd = diagnostic_cmd(arm, refs["B"], "epoch_030", ROOT, work, work,
                             work, sys.executable, e_ref=refs["E"], version=9)
        opts = diagnose_v9.build_parser().parse_args(cmd[2:])
        opts.workers = 0
        opts.device = str(device)
        opts.small_object_threshold_px = 1444
        report = diagnose_v9.run_diagnostics(opts)
        if report["subset"]["size"] != 2:
            raise RuntimeError(f"{name}: incomplete diagnostic")
        cross = report["cross_epoch"]
        start = _check_transitions(cross["normal_transitions"], report["backbone"])
        if arm["needs_bank"]:
            _support_bins(cross, start, temporal=True)
            _support_bins(report["ictpd_v9"]["evidence_strata"], report["error_groups"])
        if name in ("E", "ALL") and not report["ecsr_v9"]["scalars"]:
            raise RuntimeError(f"{name}: missing repair totals")
        if name != "B" and not cross["paired"]["transitions"]:
            raise RuntimeError(f"{name}: missing paired transitions")
        checks[name] = dict(amp=report["diagnostic_protocol"]["amp"], images=2,
                            elapsed_seconds=report["elapsed_seconds"])
    return checks


def run_smoke(args):
    plan = load_plan(args.plan)
    device = torch.device(args.device)
    if device.type == "cuda" and str(plan["gpu"]) != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must match Run9 plan gpu")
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
    del deploy
    pairs = {}
    with tempfile.TemporaryDirectory(prefix="tiercd-run9-") as tmp:
        checks = [check_arm(a, parsed[a["id"]], device, Path(tmp), args.strict_assets, pairs)
                  for a in plan["arms"]]
        diagnosis = check_diagnostic(plan, Path(tmp), device)
        workers = check_worker_pairing(parsed, Path(tmp)) if args.strict_assets else None
    memory = None
    if device.type == "cuda":
        memory = {key: max(check[key] for check in checks)
                  for key in ("peak_alloc_mb", "peak_reserved_mb", "max_sampled_process_mib")}
        memory.update(batch_size=parsed["B_LEVIR"].batch_size, image_size=256,
                      precision="bf16", device_total_mib=torch.cuda.get_device_properties(device).total_memory // 2**20)
    return dict(schema="run9-smoke-2", training_memory=memory, impl_version=plan["impl_version"], device=str(device),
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
