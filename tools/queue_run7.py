#!/usr/bin/env python3
"""Serial Run7 training and same-kind validation diagnostics on one physical GPU."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from tools.queue_run6 import (DIAG_KINDS, QueueError, _load_state, _save_state, _utc_now,
                              _write_log_header, build_env, gpu_policy_check, resolve_bank_path,
                              wait_gpu_free)

SCHEMA = "run7-queue-1"
PLAN = ROOT / "docs/experiments/v1_tier/Run7_plan.json"
LABELS = {"LEVIR-CD-256": "LEVIR", "SYSU-CD-256": "SYSU"}
ARMS = ("B", "I", "E", "ALL")


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("schema") != "run7-plan-1" or plan.get("run") != "Run7" or plan.get("version") != "v1_tier":
        raise QueueError("expected Run7_plan.json (run7-plan-1)")
    if plan.get("datasets") != list(LABELS) or plan.get("dataset_labels") != LABELS or plan.get("seed") != 42:
        raise QueueError("Run7 requires LEVIR and SYSU, seed 42")
    if type(plan.get("gpu")) is not int or plan["gpu"] < 0:
        raise QueueError("plan requires a physical GPU index")
    protocol = plan["protocol"]
    expected = dict(impl_version=7, protocol="strict", seed=42, epochs=200, prefix_epochs=5,
                    max_parallel=1, persistent_workers=False, deterministic=True,
                    workers=8, eval_workers=4, eval_batch_size=8, batch_size=16, crop_size=256,
                    aug="basic", tfm_mode="diff_mean", loss_type="hinge", lovasz_weight=2,
                    router_mode="off", deep_supervision=False, cutmix=False, precision="bf16",
                    optimizer="AdamW", lr_backbone=1e-4, lr_head=3e-4, weight_decay=5e-4,
                    clip_grad=1, warmup_epochs=5, min_lr=1e-6, innovation_policy="pulse",
                    innovation_start=5, innovation_ramp=5, innovation_decay_start=30,
                    innovation_end=60, evidence_start=10, ictpd_student_start=10,
                    ecsr_student_start=5, ictpd_max_weight=0.008, ecsr_max_weight=0.025,
                    diagnostic_epochs=[10, 30, 59], selection_metric="strict_val_f1_unrounded")
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise QueueError(f"Run7 protocol.{key} must be {value}")
    for group, names in (("prefixes", ("PREFIX",)), ("arms", ARMS)):
        ids = [f"{name}_{label}" for label in LABELS.values() for name in names]
        if ([a["id"] for a in plan[group]] != ids or plan["stages"]["main"][group] != ids):
            raise QueueError(f"Run7 {group} must be {ids}")
        for entry in plan[group]:
            aid = entry["id"]
            name, label = aid.split("_")
            use_i, use_e = name in ("I", "ALL"), name in ("E", "ALL")
            identity = dict(arm=name, label=label, dataset=f"{label}-CD-256",
                            run=f"Run7_{aid}_seed42_strict", needs_bank=use_i,
                            ictpd_mode="v7_full" if use_i else "off", ecsr_mode="v7_full" if use_e else "off",
                            ictpd_weight=0.008 if use_i else 0, ecsr_weight=0.025 if use_e else 0,
                            ictpd_student_start=10, ecsr_student_start=5)
            for k, want in identity.items():
                if entry.get(k) != want:
                    raise QueueError(f"Run7 {aid}.{k} must be {want}")
    for dataset in LABELS:
        asset = plan["bank_assets"][dataset]
        if not asset.get("path") or not asset.get("sha256"):
            raise QueueError(f"missing frozen train bank for {dataset}")
    g = plan["gates"]
    if (g["performance"] != dict(reference_arm="B", f1_gain_pp_min=0.5, iou_delta_positive=True,
                                 tail20_delta_pp_min=-0.30) or not g["six_metrics_all_positive"] or not g["per_dataset"]):
        raise QueueError("invalid Run7 performance or six-metric gates")
    for module in ("ictpd", "ecsr"):
        c = g["module_contribution"][module]
        if not c.get("require_single_gain_positive") or not c.get("require_combined_gain_positive"):
            raise QueueError("Run7 module contribution requires single and combined gains")
    diag = plan["diagnostics"]
    if (diag["split"], diag["reference_arm"], diag["reference_kind"], diag["subset_images"],
        diag["subset_seed"], tuple(diag["kinds"])) != ("val", "B", "same_as_candidate", 256, 42, DIAG_KINDS):
        raise QueueError("Run7 requires five val diagnostics with matching B checkpoints")
    if diag["grad_epochs"] != protocol["diagnostic_epochs"] or diag["grad_steps"] != ["first", "middle", "last"]:
        raise QueueError("Run7 requires first/middle/last gradient probes at epochs 10, 30 and 59")
    return plan


def stage_arms(plan, stage, require_approved=True):
    if stage != "main":
        raise QueueError("Run7 stage must be main")
    if require_approved and plan["stages"][stage]["approved"] is not True:
        raise QueueError("Run7 main is not approved")
    return plan["arms"]


def train_cmd(plan, arm, root, output, ckpt, data, torchrun, resume):
    port = os.environ.get("MASTER_PORT", "29907")
    if resume == "auto":
        relative = Path("v1_tier") / arm["run"] / arm["dataset"]
        previous = (output / relative / "config.json", output / relative / "train_log.csv")
        # A prefix can fail before epoch 0 has written a checkpoint. The
        # trainer decides whether this is a matching, header-only restart.
        if not all(p.is_file() for p in previous) or (
            arm["arm"] != "PREFIX" and not (ckpt / relative / "last.pth").is_file()
        ):
            resume = "none"
    args = [torchrun, "--nproc_per_node=1", "--master_port", port, "--", str(root / "models/train.py"),
            "--dataset", arm["label"], "--version", "v1_tier", "--run", arm["run"],
            "--master-port", port, "--output-root", str(output), "--data-root", str(data),
            "--ckpt-root", str(ckpt), "--resume", resume, "--save-diagnostic-epochs", "10,30,59"]
    keys = ("protocol seed batch_size epochs crop_size workers eval_workers eval_batch_size "
            "tfm_mode aug loss_type lovasz_weight lr_backbone lr_head weight_decay warmup_epochs "
            "min_lr clip_grad impl_version router_mode innovation_policy innovation_start "
            "innovation_ramp innovation_decay_start innovation_end evidence_start "
            "ictpd_student_start ecsr_student_start")
    for key in keys.split():
        args.extend(("--" + key.replace("_", "-"), str(plan["protocol"][key])))
    for key in ("ictpd_mode", "ecsr_mode", "ictpd_weight", "ecsr_weight"):
        args.extend(("--" + key.replace("_", "-"), str(arm[key])))
    if arm["arm"] == "PREFIX":
        args.append("--run7-prefix")
    if arm["needs_bank"]:
        ds = arm["dataset"]
        args.extend(("--ictpd-bank", str(resolve_bank_path(plan, ds, ckpt)),
                     "--ictpd-bank-sha", plan["bank_assets"][ds]["sha256"]))
    return args


def diagnostic_cmd(arm, baseline, kind, root, output, ckpt, data, python):
    def subpath(a):
        return Path("v1_tier") / a["run"] / a["dataset"]
    run_dir, ref_dir = subpath(arm), subpath(baseline)
    # The exact best filename only exists after training. Resolve it at launch.
    filename = ("*_best_F1=*.pth" if kind == "best" else
                "last.pth" if kind == "last" else f"diagnostic_{kind}.pth")
    return [python, str(root / "tools/diagnose_v7.py"),
            "--checkpoint", str(ckpt / run_dir / filename),
            "--reference-checkpoint", str(ckpt / ref_dir / filename),
            "--config", str(output / run_dir / "config.json"),
            "--reference-config", str(output / ref_dir / "config.json"),
            "--dataset", arm["label"], "--run", arm["run"], "--split", "val",
            "--output", str(output / run_dir / f"diagnostics_val_{kind}.json"),
            "--device", "cuda:0", "--data-root", str(data), "--output-root", str(output),
            "--project-root", str(root), "--batch-size", "8", "--workers", "4",
            "--seed", "42", "--num-images", "256"]


def build_tasks(plan, plan_path, stage, project_root, output_root, seed=None, require_approved=True,
                ckpt_root=None, data_root=None, python_exe="python", torchrun_exe="torchrun", resume="none"):
    arms = stage_arms(plan, stage, require_approved)
    if seed not in (None, 42) or resume not in ("none", "auto"):
        raise QueueError("Run7 requires seed 42 and RESUME=none or auto")
    root, output = Path(project_root), Path(output_root)
    ckpt = Path(ckpt_root or "/share_datasets/yqwang/checkpoints/TIER-CD")
    data = Path(data_root or "/share_datasets/CD")
    log_dir = output / "v1_tier/Run7_logs"
    tasks = []

    def add(tid, kind, entry, cmd, log, deps, **extra):
        tasks.append(dict(id=tid, kind=kind, arm_id=entry.get("id"), run=entry.get("run"),
                          arm=entry.get("arm"), dataset=entry.get("dataset"), seed=42,
                          cmd=cmd, log=str(log_dir / log), status="pending", depends_on=deps, **extra))

    for a in [*plan["prefixes"], *arms]:
        name, label = a["arm"], a["label"]
        deps = [] if name == "PREFIX" else [f"train:PREFIX_{label}"]
        if name in ("I", "E", "ALL"):
            deps.append(f"train:B_{label}")
        if name == "ALL":
            deps.append(f"train:E_{label}")
        train_id = f"train:{a['id']}"
        cmd = train_cmd(plan, a, root, output, ckpt, data, torchrun_exe, resume)
        add(train_id, "prefix" if name == "PREFIX" else "train", a, cmd, f"{a['run']}_train.log", deps)
        if name == "PREFIX":
            continue
        b = next(v for v in arms if v["id"] == f"B_{label}")
        for kind in DIAG_KINDS:
            cmd = diagnostic_cmd(a, b, kind, root, output, ckpt, data, python_exe)
            add(f"diagnose:{a['id']}:{kind}", "diagnose", a, cmd, f"{a['run']}_diagnose_{kind}.log",
                [train_id] if name == "B" else [train_id, f"train:B_{label}"], diag_kind=kind)
    report = output / "v1_tier/Run7_main_report.json"
    cmd = [python_exe, str(root / "tools/summarize_v7_val.py"), "--plan", str(plan_path),
           "--output-root", str(output), "--stage", stage, "--report", str(report), "--emit-stage"]
    add("summarize:main", "summarize", {}, cmd, "main_summarize.log", [t["id"] for t in tasks])
    return tasks


def resolve_command(task):
    cmd = list(task["cmd"])
    if task.get("diag_kind") == "best":
        for side in ("", "reference-"):
            summary_path = Path(cmd[cmd.index(f"--{side}config") + 1]).with_name("summary.json")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            slot = cmd.index(f"--{side}checkpoint") + 1
            cmd[slot] = str(Path(cmd[slot]).with_name(Path(summary["best_checkpoint"]).name))
    return cmd


def run_queue(args, state_path, tasks):
    env = build_env(args.plan, args.output_root, args.ckpt_root, args.data_root, args.project_root,
                    args.python, args.torchrun, args.stage, args.gpu)
    env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
    previous = {} if args.only else _load_state(state_path) or {}
    if previous and (previous.get("schema") != SCHEMA or previous.get("gpu") != args.gpu):
        raise QueueError("use the original Run7 state and physical GPU")
    saved = {t["id"]: t for t in previous.get("tasks", [])}
    for task in tasks:
        prev = saved.get(task["id"])
        if prev and (prev["status"] == "completed" or (prev["status"] == "failed" and not args.reset_failed)):
            task.update(prev)
    state = dict(schema=SCHEMA, plan=str(args.plan), stage=args.stage, gpu=args.gpu,
                 created_utc=previous.get("created_utc", _utc_now()), max_parallel=1,
                 pid=os.getpid(), status="running", tasks=tasks)

    def save():
        if not args.only:
            _save_state(state_path, state)

    by_id = {t["id"]: t for t in tasks}
    save()
    for t in tasks:
        if t["status"] != "pending":
            continue
        blocked = [d for d in t["depends_on"] if d in by_id and by_id[d]["status"] != "completed"]
        if blocked:
            t.update(status="failed", error=f"dependency failed: {blocked[0]}", returncode=125)
            save()
            continue
        try:
            cmd = resolve_command(t)
            if t["kind"] != "summarize":
                wait_gpu_free(args.min_free_mib, args.poll_seconds, args.gpu,
                              max_wait_seconds=args.max_wait_seconds)
            print(f"[Run7] START {t['id']} -> {t['log']}", flush=True)
            t.update(started_utc=_utc_now(), status="running", cmd=cmd)
            save()
            with _write_log_header(Path(t["log"]), cmd) as log:
                proc = subprocess.run(cmd, cwd=args.project_root, env=env, stdout=log, stderr=subprocess.STDOUT)
            t.update(returncode=proc.returncode, status="completed" if proc.returncode == 0 else "failed")
        except (OSError, KeyError, ValueError, QueueError) as exc:
            t.update(returncode=125, status="failed", error=str(exc))
        t["finished_utc"] = _utc_now()
        print(f"[Run7] {t['status']} {t['id']} {t.get('error', '')}", flush=True)
        save()
    ok = all(t["status"] == "completed" for t in tasks)
    state["status"] = "completed" if ok else "failed"
    save()
    return 0 if ok else 5


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    p.add_argument("--ckpt-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/TIER-CD"))
    p.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--torchrun", default="torchrun")
    p.add_argument("--stage", default="main", choices=["main"])
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=42, choices=[42])
    p.add_argument("--max-parallel", type=int, default=1, choices=[1])
    p.add_argument("--min-free-mib", type=int, default=20000)
    p.add_argument("--poll-seconds", type=float, default=60)
    p.add_argument("--max-wait-seconds", type=float, default=0)
    p.add_argument("--state", type=Path)
    p.add_argument("--resume", choices=("none", "auto"), default=os.getenv("RESUME", "none"))
    p.add_argument("--only", help="run one task without reading or changing queue state")
    p.add_argument("--reset-failed", "--retry-failed", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--reset-failed-only", action="store_true")
    mode.add_argument("--check-assets", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.plan = args.plan.resolve()
    args.project_root = args.project_root.resolve()
    args.output_root = args.output_root.resolve()
    state_path = args.state or args.output_root / "v1_tier/Run7_queue_state.json"
    try:
        if args.status:
            state = _load_state(state_path)
            if not state:
                print(f"[Run7] no queue state: {state_path}")
                return 3
            print(json.dumps(dict(status=state["status"], gpu=state["gpu"],
                                  tasks={t["id"]: t["status"] for t in state["tasks"]}), indent=2))
            return 0
        plan = load_plan(args.plan)
        gpu_policy_check(args.gpu, plan["gpu"], os.getenv("CUDA_VISIBLE_DEVICES"))
        if args.check_assets:
            for ds in LABELS:
                bank = resolve_bank_path(plan, ds, args.ckpt_root)
                if not bank or not bank.is_file():
                    raise QueueError(f"missing frozen bank: {bank}")
                print(f"[Run7] {ds} {bank}")
            return 0
        tasks = build_tasks(plan, args.plan, args.stage, args.project_root, args.output_root,
                            args.seed, not args.dry_run, args.ckpt_root, args.data_root, args.python,
                            args.torchrun, args.resume)
        if args.only:
            tasks = [t for t in tasks if t["id"] == args.only or
                     (args.only.endswith(":all") and t["id"].startswith(args.only[:-3]))]
            if not tasks:
                raise QueueError(f"unknown task {args.only}")
        if args.dry_run:
            for t in tasks:
                print(json.dumps(t, ensure_ascii=False))
            print(f"[Run7] dry-run: {len(tasks)} tasks on GPU{args.gpu}, serial")
            return 0
        if os.environ.get("APPROVED") != "1":
            raise QueueError("set APPROVED=1 to execute the approved plan")
        # Linux training host. Hold the same physical-GPU lock as the Run5/6 queues.
        import fcntl
        with open(f"/tmp/tiercd_v1_gpu{args.gpu}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.reset_failed_only:
                state = _load_state(state_path)
                if not state or state["schema"] != SCHEMA or state["gpu"] != args.gpu:
                    raise QueueError("no matching Run7 state")
                for t in state["tasks"]:
                    if t["status"] == "failed":
                        t["status"] = "pending"
                        for key in ("error", "returncode", "started_utc", "finished_utc"):
                            t.pop(key, None)
                state["status"] = "pending"
                _save_state(state_path, state)
                return 0
            return run_queue(args, state_path, tasks)
    except (OSError, KeyError, ValueError, QueueError) as exc:
        print(f"[Run7] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
