#!/usr/bin/env python3
"""Run9 paired branches and same-kind validation diagnostics on physical GPU0."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from tools import queue_run8 as paired
from tools.queue_run6 import wait_gpu_free
from tools.queue_run8 import (ARMS, DIAG_KINDS, ERROR_FIELDS, LABELS, PREVIOUS_KIND,
                              QueueError, build_tasks, dependency_ready, gpu_policy_check,
                              resolve_bank_path, resolve_command, stage_arms, train_cmd)

SCHEMA = "run9-queue-1"
PLAN = ROOT / "docs/experiments/v1_tier/Run9_plan.json"


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if (plan.get("schema"), plan.get("run"), plan.get("version")) != ("run9-plan-1", "Run9", "v1_tier"):
        raise QueueError("expected Run9_plan.json (run9-plan-1)")
    paired._validate_grid(plan, 9, "run9-evidence-1")
    if plan["gpu"] != 0:
        raise QueueError("Run9 requires physical GPU0")
    protocol = plan["protocol"]
    if protocol["sysu_backbone_lr"] != dict(start=60, excess_scale=0.5):
        raise QueueError("Run9 halves only the SYSU backbone LR above the floor from epoch 60")
    if plan.get("sysu_stability") != dict(
            reference="Run8_B", tail=[180, 199], require_history_and_sampling_match=True,
            tail_recall_recovery=dict(positive_pp=["recall"], negative_px=["fn_interior"]),
            tail_positive_pp=["f1"], tail_nonnegative_pp=["precision", "oa", "iou", "kappa"],
            tail_max_delta_fp_px=0, best_f1_min_delta_pp=0, unpaired_anchor="B8-59",
            paired_no_recovery_anchor="B9-59", affects_main_gate=False):
        raise QueueError("invalid Run9 SYSU stability comparison")
    i, e = plan["modules"]["ictpd"], plan["modules"]["ecsr"]
    if (i["mode"] != "v9_full" or i["targets"] != ["fn_interior", "fp_far"]
            or i["transfer"] != dict(scope="image_direction", margin_edges=[1, 2],
                                     donor_fractions=[0, 0.25, 0.5], max_receiver_increment=0.5)):
        raise QueueError("invalid Run9 ICTPD margin transfer")
    if (e["mode"] != "v9_full" or e["window"] != 16 or e["direction_slots"] != 8
            or e["intervention_strength"] != 0.2 or e["protect_weight"] != 0.25
            or e["repair_gain"] != 0.5 or e["structure_mix"] != 0.25 or not e["require_nonnegative_fn_fp"]
            or e["transfer"] != dict(scope="image_direction", donor_fraction=0.25, fp_donor_min_margin=1,
                                     receiver_max_abs_margin=2, weak_tp_radius=1, exclude_ictpd_positive=True)):
        raise QueueError("invalid Run9 ECSR transfer or replay settings")
    diag = plan["diagnostics"]
    if (diag["paired_references"] != dict(I="B", E="B", ALL="E")
            or diag["head_gradient_deltas"] != ["ictpd", "ecsr", "joint"]):
        raise QueueError("Run9 requires paired trajectories and head-weight gradient deltas")
    return plan


def memory_budget(memory, limit):
    """Round the larger process/reservation measurement plus 512 MiB up to 128 MiB."""
    peak = max(memory["peak_reserved_mb"], memory["max_sampled_process_mib"])
    budget = math.ceil((peak + 512) / 128) * 128
    slots = min(limit, memory["device_total_mib"] // budget)
    if slots < 1:
        raise QueueError("the measured Run9 task exceeds physical GPU memory")
    return budget, slots


def prepare_gpu(args, plan):
    """Run the strict smoke in a separate process under the queue's GPU lock."""
    threshold = plan["min_free_mib"]
    print(f"[Run9] Waiting for GPU{args.gpu} >= {threshold} MiB for BF16 smoke", flush=True)
    free = wait_gpu_free(threshold, args.poll_seconds, args.gpu, max_wait_seconds=args.max_wait_seconds)
    print(f"[Run9] GPU{args.gpu} free={free} MiB, starting strict BF16 smoke", flush=True)
    report = args.output_root / "v1_tier/Run9_gpu_smoke.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    cmd = [args.python, "tools/smoke_run9.py", "--device", "cuda", "--strict-assets",
           "--plan", str(args.plan), "--ckpt-root", str(args.ckpt_root)]
    with report.open("w", encoding="utf-8") as out:
        result = subprocess.run(cmd, cwd=args.project_root, stdout=out,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu)))
    if result.returncode:
        raise QueueError(f"strict BF16 smoke failed (exit {result.returncode})")
    smoke = json.loads(report.read_text(encoding="utf-8"))
    if not smoke["passed"] or len(smoke["arms_checked"]) != len(plan["arms"]):
        raise QueueError("incomplete Run9 smoke")
    memory = smoke["training_memory"]
    args.min_free_mib, args.max_parallel = memory_budget(memory, args.max_parallel)
    print(f"[Run9] BF16 smoke passed {memory}, min_free_mib={args.min_free_mib}, "
          f"max_parallel={args.max_parallel}", flush=True)


def build_parser():
    parser = paired.build_parser(PLAN, __doc__)
    parser.set_defaults(gpu=0)
    parser.add_argument("--auto-start", action="store_true",
                        help="wait for GPU0, measure BF16 memory and size the queue")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return paired.queue_main(args, "Run9", SCHEMA, load_plan,
                             prepare=prepare_gpu if args.auto_start else None)


if __name__ == "__main__":
    raise SystemExit(main())
