#!/usr/bin/env python3
"""Run10 C10 paired training, fixed validation diagnostics and SYSU raw control."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from tools import queue_run8 as paired
from tools.queue_run6 import wait_gpu_free
from tools.queue_run8 import (ARMS, DIAG_KINDS, ERROR_FIELDS, PREVIOUS_KIND,
                              QueueError, build_tasks, dependency_ready, gpu_policy_check,
                              resolve_command, stage_arms, train_cmd)

SMOKE_CUDA_OOM = 75
SCHEMA = "run10-queue-2"
STAGE_LABELS = {"main": ("LEVIR", "SYSU"), "extension": ("WHU", "CDD")}
LABELS = {f"{label}-CD-256": label for labels in STAGE_LABELS.values() for label in labels}
TARGETS = {"LEVIR-CD-256": 92, "SYSU-CD-256": 84, "WHU-CD-256": 95, "CDD-CD-256": 98}
PLAN = ROOT / "docs/experiments/v1_tier/Run10_plan.json"
diagnostic_cmd = partial(paired.diagnostic_cmd, version=10)


def stage_labels(plan, stage):
    return {a["dataset"]: a["label"] for a in stage_arms(plan, stage, require_approved=False)}


def _require(section, values, name):
    for key, value in values.items():
        if section.get(key) != value:
            raise QueueError(f"Run10 {name}.{key} must be {value}")


def _check_arm(entry, arm, label):
    use_i, use_e = arm in ("I", "ALL"), arm in ("E", "ALL")
    aid = f"{arm}_{label}"
    _require(entry, dict(id=aid, arm=arm, label=label, dataset=f"{label}-CD-256",
                         run=f"Run10_{aid}_seed42_strict", needs_bank=False,
                         ictpd_mode="v10_full" if use_i else "off",
                         ecsr_mode="v10_full" if use_e else "off",
                         ictpd_weight=0.02 if use_i else 0, ecsr_weight=0.02 if use_e else 0,
                         ictpd_student_start=5, ecsr_student_start=5), aid)


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(plan, dict(schema="run10-plan-2", run="Run10", version="v1_tier",
                        impl_version="run10-evidence-2", seed=42, resume="none",
                        targets=TARGETS, target_metric="strict_test_f1_percent_gt",
                        datasets=list(LABELS), dataset_labels=LABELS), "plan")
    if type(plan.get("gpu")) is not int or plan["gpu"] < 0 or plan["min_free_mib"] <= 0:
        raise QueueError("Run10 requires a physical GPU index and positive smoke memory threshold")
    _require(plan["protocol"], dict(
        architecture="C10", impl_version=10, protocol="strict", seed=42, batch_size=16,
        epochs=200, prefix_epochs=5, max_parallel=8, persistent_workers=False,
        workers=8, eval_workers=4, eval_batch_size=8, deterministic=True, crop_size=256,
        loader_seed="seed * 1000 + epoch", tfm_mode="diff_mean", aug="basic", loss_type="hinge",
        lovasz_weight=2, router_mode="off", deep_supervision=False, cutmix=False,
        optimizer="AdamW", lr_backbone=1e-4, lr_head=3e-4, weight_decay=5e-4,
        warmup_epochs=5, min_lr=1e-6, clip_grad=1, precision="bf16",
        innovation_policy="pulse", innovation_start=5, innovation_ramp=5,
        innovation_decay_start=60, innovation_end=120, evidence_start=5,
        ictpd_max_weight=0.02, ecsr_max_weight=0.02, ictpd_student_start=5, ecsr_student_start=5,
        diagnostic_epochs=[10, 30, 59], selection_metric="strict_val_f1_unrounded",
        sysu_train_photo=dict(start=60, probability=0.3, brightness=[0.95, 1.05],
                              contrast=[0.95, 1.05], independent_times=True),
        sysu_confidence=dict(start=20, ramp=10, max_weight=0.01, margin="ln19"),
        sysu_ema=dict(start=5, update_every=10, decay=0.99, validation="ema"),
        sysu_b_anchor=19), "protocol")
    for group, names in (("prefixes", ("PREFIX",)), ("arms", ARMS)):
        grid = [(name, label) for label in LABELS.values() for name in names]
        if len(plan[group]) != len(grid):
            raise QueueError(f"Run10 needs {len(grid)} {group}")
        for stage, labels in STAGE_LABELS.items():
            ids = [f"{name}_{label}" for label in labels for name in names]
            if plan["stages"][stage][group] != ids:
                raise QueueError(f"Run10 {stage} {group} must be {ids}")
        for entry, (name, label) in zip(plan[group], grid):
            _check_arm(entry, name, label)
    _check_arm(plan["raw"], "RAW", "SYSU")
    _require(plan["raw"], dict(source="B_SYSU", fork_epoch=19, sysu_confidence=False), "raw")
    _require(plan["stages"]["raw"], dict(arms=["RAW_SYSU"], requires=["main"]), "stages.raw")
    _require(plan["modules"], dict(
        c10=dict(match_strides=[8, 16], match_channels=[16, 24], match_kernel=3,
                 bidirectional=True, context_stride=8, context_dilations=[1, 3],
                 strip_kernels=[[1, 9], [9, 1]], pool_block=4),
        ictpd=dict(mode="v10_full", sample_pairs=4, gain=[0.9, 1.1], bias=[-0.04, 0.04],
                   block_size=4, positive_fraction_min=0.75, negative_distance_exclusive_min=4,
                   absolute_margin=1, gap=2, loss_weights=[0.25] * 4,
                   selection=["random_P", "max_non_P_foreground_fraction", "random", "random"],
                   without_replacement=True, channel_gain=[0.95, 1.05],
                   shadow=dict(probability=0.5, amplitude=[0.1, 0.3], sigma_fraction=[0.1, 0.25]),
                   q_support="valid_non_P_block_foreground_pixels", q_weight=0.25, q_same_source_weight=0.5),
        ecsr=dict(mode="v10_full", block_size=4, connectivity=4, include_block_seams=True,
                  protect_radius=1, pair_margin=2, side_margin=1,
                  pair_weight=0.5, side_weight=0.5, flat_weight=0.1,
                  protect_weight=0.25, protect_margin_cap=1,
                  protect_region="correct_homogeneous_3x3_in_edge_images")), "modules")
    _require(plan["diagnostics"], dict(
        split="val", reference_arm="B", reference_kind="same_as_candidate",
        subset_images=256, subset_seed=42, kinds=list(DIAG_KINDS), previous_kind=PREVIOUS_KIND,
        grad_epochs=[10, 30, 59, 100], grad_steps=["first", "middle", "last"],
        all_reference_arms=["I", "E"], paired_references=dict(I=["B"], E=["B"], ALL=["B", "I", "E"]),
        val_error_fields=list(ERROR_FIELDS), views=["normal", "same_source", "photometric", "shift_1px"],
        late_intervals=[[60, 119], [120, 199]]), "diagnostics")
    _require(plan["gates"], dict(performance=dict(reference_arm="B", f1_gain_pp_min=0.5,
                                                  iou_delta_positive=True, tail20_delta_pp_min=-0.30),
                                 six_metrics_all_positive=True, per_dataset=True), "gates")
    for module, single, other in (("ictpd", "I", "E"), ("ecsr", "E", "I")):
        _require(plan["gates"]["module_contribution"][module], {
            "single": dict(arm=single, vs="B", delta=f"{single}-B"),
            f"with_{'ecsr' if module == 'ictpd' else 'ictpd'}": dict(arm="ALL", vs=other, delta=f"ALL-{other}"),
            "require_single_gain_positive": True, "require_combined_gain_positive": True}, module)
    _require(plan["sysu_stability"], dict(
        reference="RAW_SYSU", tail=[180, 199], require_history_and_sampling_match=True,
        best_f1_min_delta_pp=0, tail_positive_pp=["f1", "recall"],
        tail_nonnegative_pp=["precision", "oa", "iou", "kappa"], tail_negative_px=["fn_interior"],
        tail_nonpositive_px=["fp", "fp_far"], affects_main_gate=False), "sysu_stability")
    _require(plan["preflight"], dict(train_batches_per_dataset=32, precision="bf16",
                                     max_deploy_logit_error=1e-6, params_exclusive_max=5_000_000,
                                     flops_g_max=1.20), "preflight")
    return plan


def memory_budget(memory, limit, minimum=0):
    peak = max(memory["peak_reserved_mb"], memory["max_sampled_process_mib"])
    budget = max(minimum, math.ceil((peak + 512) / 128) * 128)
    slots = min(limit, memory["device_total_mib"] // budget)
    if peak <= 0 or slots < 1:
        raise QueueError("Run10 needs a positive BF16 measurement within physical GPU capacity")
    return budget, slots


def prepare_gpu(args, plan):
    """Use the locked GPU's strict BF16 result for scheduling all training processes."""
    report = args.output_root / "v1_tier/Run10_gpu_smoke.json"
    batches = plan["preflight"]["train_batches_per_dataset"]
    if args.auto_start:
        threshold = max(args.min_free_mib, plan["min_free_mib"])
        report.parent.mkdir(parents=True, exist_ok=True)
        cmd = [args.python, "tools/smoke_run10.py", "--device", "cuda", "--strict-assets",
               "--plan", str(args.plan), "--ckpt-root", str(args.ckpt_root),
               "--preflight-batches", str(batches), "--data-root", str(args.data_root)]
        candidate = report.with_suffix(".json.tmp")
        attempt = 0
        started = time.monotonic()
        while True:
            remaining = args.max_wait_seconds
            if remaining:
                remaining -= time.monotonic() - started
                if remaining <= 0:
                    raise QueueError("Run10 BF16 smoke waiting for GPU memory timed out")
            attempt += 1
            print(f"[Run10] Waiting for GPU{args.gpu} >= {threshold} MiB for BF16 smoke "
                  f"(attempt {attempt})", flush=True)
            wait_gpu_free(threshold, args.poll_seconds, args.gpu, max_wait_seconds=remaining)
            with candidate.open("w", encoding="utf-8") as out:
                result = subprocess.run(cmd, cwd=args.project_root, stdout=out,
                                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu)))
            if result.returncode == 0:
                break
            if result.returncode != SMOKE_CUDA_OOM:
                raise QueueError(f"Run10 strict BF16 smoke failed (exit {result.returncode})")
            # A shared GPU can fill up after the initial free-memory sample.
            threshold = max(threshold, 8192)
            print(f"[Run10] BF16 smoke CUDA OOM on attempt {attempt}. "
                  f"Retry after {args.poll_seconds}s with >= {threshold} MiB free", flush=True)
            time.sleep(args.poll_seconds)
    else:
        candidate = report
    if not candidate.is_file():
        raise QueueError("Run10 strict BF16 preflight is missing, use --auto-start")
    smoke = json.loads(candidate.read_text(encoding="utf-8"))
    deployment = smoke.get("deployment", {})
    params = deployment.get("deploy_params", 0)
    checks = smoke.get("arms_checked", [])
    if (smoke.get("schema") != "run10-smoke-2" or smoke.get("physical_gpu") != args.gpu
            or smoke.get("impl_version") != plan["impl_version"] or not smoke.get("passed")
            or not 0 < params < plan["preflight"]["params_exclusive_max"]
            or not 0 < deployment.get("flops_g", 0) <= plan["preflight"]["flops_g_max"]
            or {a["arm_id"] for a in checks} != {a["id"] for a in plan["arms"]}
            or any(a.get("deploy_params") != params or a.get("ema_checked") != a["arm_id"].endswith("_SYSU")
                   for a in checks)
            or any(smoke.get("preflight", {}).get(label, {}).get("batches") != batches
                   for label in LABELS.values())
            or smoke["training_memory"]["precision"] != "bf16"):
        raise QueueError("incomplete Run10 GPU preflight, use --auto-start")
    args.min_free_mib, args.max_parallel = memory_budget(smoke["training_memory"], args.max_parallel,
                                                         args.min_free_mib)
    if args.auto_start:
        candidate.replace(report)
    print(f"[Run10] GPU{args.gpu} BF16 preflight passed: min_free_mib={args.min_free_mib}, "
          f"max_parallel={args.max_parallel}", flush=True)


def build_parser():
    parser = paired.build_parser(PLAN, __doc__, stages=("main", "extension", "raw"))
    parser.set_defaults(gpu=0, min_free_mib=0)
    parser.add_argument("--auto-start", action="store_true",
                        help="measure BF16 memory and run all four train preflights before launching")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return paired.queue_main(args, "Run10", SCHEMA, load_plan, prepare=prepare_gpu)


if __name__ == "__main__":
    raise SystemExit(main())
