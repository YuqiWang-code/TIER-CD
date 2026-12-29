#!/usr/bin/env python3
"""Memory-aware Run8 training and same-kind validation diagnostics on one physical GPU."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from tools.queue_run6 import (DIAG_KINDS, QueueError, _load_state, _save_state, _utc_now,
                              _write_log_header, build_env, gpu_policy_check, resolve_bank_path,
                              gpu_free_mib)

SCHEMA = "run8-queue-1"
PLAN = ROOT / "docs/experiments/v1_tier/Run8_plan.json"
LABELS = {"LEVIR-CD-256": "LEVIR", "SYSU-CD-256": "SYSU"}
ARMS = ("B", "I", "E", "ALL")
PREVIOUS_KIND = {"epoch_030": "epoch_010", "epoch_059": "epoch_030", "last": "epoch_059"}
ERROR_FIELDS = ("fn_interior", "fn_edge", "fp_1px", "fp_2_4px", "fp_far", "fp_empty")


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("schema") != "run8-plan-1" or plan.get("run") != "Run8" or plan.get("version") != "v1_tier":
        raise QueueError("expected Run8_plan.json (run8-plan-1)")
    return _validate_grid(plan, 8, "run8-evidence-2")


def _validate_grid(plan, version, expected_impl):
    """Validate the paired two-dataset protocol shared by Runs 8 and 9."""
    run = plan["run"]
    mode = f"v{version}_full"
    if plan.get("datasets") != list(LABELS) or plan.get("dataset_labels") != LABELS or plan.get("seed") != 42:
        raise QueueError(f"{run} requires LEVIR and SYSU, seed 42")
    if type(plan.get("gpu")) is not int or plan["gpu"] < 0:
        raise QueueError("plan requires a physical GPU index")
    if (plan["impl_version"], plan["min_free_mib"], plan["resume"]) != (expected_impl, 4608, "none"):
        raise QueueError(f"{run} requires {expected_impl} and the GPU{plan['gpu']} parallel queue settings")
    protocol = plan["protocol"]
    expected = dict(impl_version=version, protocol="strict", seed=42, epochs=200, prefix_epochs=5,
                    max_parallel=8, persistent_workers=False, deterministic=True,
                    workers=8, eval_workers=4, eval_batch_size=8, batch_size=16, crop_size=256,
                    aug="basic", tfm_mode="diff_mean", loss_type="hinge", lovasz_weight=2,
                    router_mode="off", deep_supervision=False, cutmix=False, precision="bf16",
                    optimizer="AdamW", lr_backbone=1e-4, lr_head=3e-4, weight_decay=5e-4,
                    clip_grad=1, warmup_epochs=5, min_lr=1e-6, innovation_policy="pulse",
                    innovation_start=5, innovation_ramp=5, innovation_decay_start=30,
                    innovation_end=60, evidence_start=10, ictpd_student_start=10,
                    ecsr_student_start=5, ictpd_max_weight=0.008, ecsr_max_weight=0.025,
                    diagnostic_epochs=[10, 30, 59], selection_metric="strict_val_f1_unrounded")
    expected["sysu_train_photo"] = dict(start=60, probability=0.30, brightness=[0.95, 1.05],
                                        contrast=[0.95, 1.05], independent_times=True)
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise QueueError(f"{run} protocol.{key} must be {value}")
    ictpd, ecsr = plan["modules"]["ictpd"], plan["modules"]["ecsr"]
    if (ictpd["normalization"] != "max(1, (raw_mass + residual_mass) / 2, mass_floor * remaining_px_n)"
            or ictpd["mass_floor"] != 0.25 or not ictpd["exclude_selected_errors"]):
        raise QueueError(f"{run} requires residual evidence compensation after ECSR selection")
    if (ecsr["boundary_radii"] != [1, 2, 3, 4] or ecsr["boundary_outer_max_pairs"] != 1
            or ecsr["interior_steps"] != [4, 8] or ecsr["interior_outer_scale"] != 0.5
            or ecsr["interior_connectivity"] != 8 or ecsr["protect_radius"] != 4):
        raise QueueError(f"{run} requires multi-distance pairs and two-stage interior repair")
    for group, names in (("prefixes", ("PREFIX",)), ("arms", ARMS)):
        ids = [f"{name}_{label}" for label in LABELS.values() for name in names]
        if ([a["id"] for a in plan[group]] != ids or plan["stages"]["main"][group] != ids):
            raise QueueError(f"{run} {group} must be {ids}")
        for entry in plan[group]:
            aid = entry["id"]
            name, label = aid.split("_")
            use_i, use_e = name in ("I", "ALL"), name in ("E", "ALL")
            identity = dict(arm=name, label=label, dataset=f"{label}-CD-256",
                            run=f"{run}_{aid}_seed42_strict", needs_bank=use_i,
                            ictpd_mode=mode if use_i else "off", ecsr_mode=mode if use_e else "off",
                            ictpd_weight=0.008 if use_i else 0, ecsr_weight=0.025 if use_e else 0,
                            ictpd_student_start=10, ecsr_student_start=5)
            for k, want in identity.items():
                if entry.get(k) != want:
                    raise QueueError(f"{run} {aid}.{k} must be {want}")
    for dataset in LABELS:
        asset = plan["bank_assets"][dataset]
        if not asset.get("path") or not asset.get("sha256"):
            raise QueueError(f"missing frozen train bank for {dataset}")
    g = plan["gates"]
    if (g["performance"] != dict(reference_arm="B", f1_gain_pp_min=0.5, iou_delta_positive=True,
                                 tail20_delta_pp_min=-0.30) or not g["six_metrics_all_positive"] or not g["per_dataset"]):
        raise QueueError(f"invalid {run} performance or six-metric gates")
    for module in ("ictpd", "ecsr"):
        c = g["module_contribution"][module]
        if not c.get("require_single_gain_positive") or not c.get("require_combined_gain_positive"):
            raise QueueError(f"{run} module contribution requires single and combined gains")
    diag = plan["diagnostics"]
    if (diag["split"], diag["reference_arm"], diag["reference_kind"], diag["subset_images"],
        diag["subset_seed"], tuple(diag["kinds"])) != ("val", "B", "same_as_candidate", 256, 42, DIAG_KINDS):
        raise QueueError(f"{run} requires five val diagnostics with matching B checkpoints")
    if diag["all_reference_arm"] != "E" or diag["previous_kind"] != PREVIOUS_KIND:
        raise QueueError(f"{run} requires same-kind E references for ALL and previous fixed checkpoints")
    if tuple(diag["val_error_fields"]) != ERROR_FIELDS:
        raise QueueError(f"{run} requires the full validation error partitions")
    if diag["grad_epochs"] != [10, 20, 30, 59] or diag["grad_steps"] != ["first", "middle", "last"]:
        raise QueueError(f"{run} requires first/middle/last gradient probes at epochs 10, 20, 30 and 59")
    return plan


def stage_arms(plan, stage, require_approved=True):
    if stage == "raw" and plan["run"] == "Run10":
        if require_approved and not all(plan["stages"][s]["approved"] is True for s in ("main", "raw")):
            raise QueueError("Run10 raw requires approved main and raw stages")
        return [plan["raw"]]
    if stage != "main" and not (stage == "extension" and plan["run"] == "Run10"):
        raise QueueError(f"unknown {plan['run']} stage {stage}")
    if require_approved and plan["stages"][stage]["approved"] is not True:
        raise QueueError(f"{plan['run']} {stage} is not approved")
    return [arm for arm in plan["arms"] if arm["id"] in plan["stages"][stage]["arms"]]


def train_cmd(plan, arm, root, output, ckpt, data, torchrun, resume):
    version = plan["protocol"]["impl_version"]
    if version == 10:
        entries = [entry for stage in ("main", "extension") for group in ("prefixes", "arms")
                   for entry in plan[group] if entry["id"] in plan["stages"][stage][group]]
        entries.append(plan["raw"])
    else:
        entries = plan["prefixes"] + plan["arms"]
    index = [a["id"] for a in entries].index(arm["id"])
    port = str(int(os.environ.get("MASTER_PORT", 29908 + (version - 8) * 10)) + index)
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
        args.append(f"--run{version}-prefix")
    if version == 10:
        args.extend(("--architecture", plan["protocol"]["architecture"]))
        if arm["arm"] == "RAW":
            args.append("--run10-raw")
    if arm["needs_bank"]:
        ds = arm["dataset"]
        args.extend(("--ictpd-bank", str(resolve_bank_path(plan, ds, ckpt)),
                     "--ictpd-bank-sha", plan["bank_assets"][ds]["sha256"]))
    return args


def diagnostic_cmd(arm, baseline, kind, root, output, ckpt, data, python, *, i_ref=None, e_ref=None, version=8):
    def subpath(a):
        return Path("v1_tier") / a["run"] / a["dataset"]
    run_dir, ref_dir = subpath(arm), subpath(baseline)
    # The exact best filename only exists after training. Resolve it at launch.
    filename = ("*_best_F1=*.pth" if kind == "best" else
                "last.pth" if kind == "last" else f"diagnostic_{kind}.pth")
    args = [python, str(root / f"tools/diagnose_v{version}.py"),
            "--checkpoint", str(ckpt / run_dir / filename),
            "--reference-checkpoint", str(ckpt / ref_dir / filename),
            "--config", str(output / run_dir / "config.json"),
            "--reference-config", str(output / ref_dir / "config.json"),
            "--dataset", arm["label"], "--run", arm["run"], "--split", "val",
            "--output", str(output / run_dir / f"diagnostics_val_{kind}.json"),
            "--device", "cuda:0", "--data-root", str(data), "--output-root", str(output),
            "--project-root", str(root), "--batch-size", "8", "--workers", "4",
            "--seed", "42", "--num-images", "256"]
    if arm["arm"] == "ALL":
        if version == 10:
            i_dir = subpath(i_ref)
            args.extend(("--i-reference-checkpoint", str(ckpt / i_dir / filename),
                         "--i-reference-config", str(output / i_dir / "config.json")))
        e_dir = subpath(e_ref)
        args.extend(("--e-reference-checkpoint", str(ckpt / e_dir / filename),
                     "--e-reference-config", str(output / e_dir / "config.json")))
    if kind in PREVIOUS_KIND:
        previous = ckpt / run_dir / f"diagnostic_{PREVIOUS_KIND[kind]}.pth"
        args.extend(("--previous-checkpoint", str(previous)))
    return args


def build_tasks(plan, plan_path, stage, project_root, output_root, seed=None, require_approved=True,
                ckpt_root=None, data_root=None, python_exe="python", torchrun_exe="torchrun", resume="none"):
    arms = stage_arms(plan, stage, require_approved)
    version = plan["protocol"]["impl_version"]
    if seed not in (None, 42) or resume not in ("none", "auto"):
        raise QueueError(f"{plan['run']} requires seed 42 and RESUME=none or auto")
    root, output = Path(project_root), Path(output_root)
    ckpt = Path(ckpt_root or "/share_datasets/yqwang/checkpoints/TIER-CD")
    data = Path(data_root or "/share_datasets/CD")
    log_dir = output / f"v1_tier/{plan['run']}_logs"
    tasks = []

    def add(tid, kind, entry, cmd, log, deps, **extra):
        tasks.append(dict(id=tid, kind=kind, arm_id=entry.get("id"), run=entry.get("run"),
                          arm=entry.get("arm"), dataset=entry.get("dataset"), seed=42,
                          cmd=cmd, log=str(log_dir / log), status="pending", depends_on=deps, **extra))

    prefixes = [a for a in plan["prefixes"] if a["id"] in plan["stages"][stage].get("prefixes", ())]
    for a in [*prefixes, *arms]:
        name, label = a["arm"], a["label"]
        deps = [] if name in ("PREFIX", "RAW") else [f"train:PREFIX_{label}"]
        if name in ("I", "E", "ALL"):
            deps.append(f"train:B_{label}")
        if name == "ALL" and version < 10:
            deps.append(f"train:E_{label}")
        train_id = f"train:{a['id']}"
        cmd = train_cmd(plan, a, root, output, ckpt, data, torchrun_exe, resume)
        add(train_id, "prefix" if name == "PREFIX" else "train", a, cmd, f"{a['run']}_train.log", deps)
        if name in ("PREFIX", "RAW"):
            continue
        refs = {v["arm"]: v for v in arms if v["label"] == label}
        diag_deps = [train_id] + [d for d in deps if not d.startswith("train:PREFIX_")]
        if name == "ALL" and version == 10:
            diag_deps.extend((f"train:I_{label}", f"train:E_{label}"))
        for kind in DIAG_KINDS:
            cmd = diagnostic_cmd(a, refs["B"], kind, root, output, ckpt, data, python_exe,
                                 i_ref=refs["I"], e_ref=refs["E"], version=version)
            add(f"diagnose:{a['id']}:{kind}", "diagnose", a, cmd, f"{a['run']}_diagnose_{kind}.log",
                diag_deps, diag_kind=kind)
    report = output / f"v1_tier/{plan['run']}_{stage}_report.json"
    cmd = [python_exe, str(root / f"tools/summarize_v{version}_val.py"), "--plan", str(plan_path),
           "--output-root", str(output), "--stage", stage, "--report", str(report), "--emit-stage"]
    add(f"summarize:{stage}", "summarize", {}, cmd, f"{stage}_summarize.log", [t["id"] for t in tasks])
    return tasks


def resolve_command(task):
    cmd = list(task["cmd"])
    if task.get("diag_kind") == "best":
        for side in ("", "reference-", "i-reference-", "e-reference-"):
            if f"--{side}config" not in cmd:
                continue
            summary_path = Path(cmd[cmd.index(f"--{side}config") + 1]).with_name("summary.json")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            slot = cmd.index(f"--{side}checkpoint") + 1
            cmd[slot] = str(Path(cmd[slot]).with_name(Path(summary["best_checkpoint"]).name))
    return cmd


def dependency_ready(task, reference, args):
    """Only the training branches can share a reference that is still training."""
    if reference["status"] == "completed":
        return True
    if (task["kind"] != "train" or reference["status"] != "running"
            or reference["arm"] not in ("B", "E")):
        return False
    relative = Path("v1_tier") / reference["run"] / reference["dataset"]
    if reference["arm"] == "B" and not (args.ckpt_root / relative / "first_batch.pth").is_file():
        return False
    # Both Run10 losses start at epoch 5. Earlier I/ALL also compare warm-up rows.
    last = 5 if task["arm"] == "E" or reference["run"].startswith("Run10_") else 9
    path = args.output_root / relative / "train_log.csv"
    if not path.is_file():
        return False
    with path.open(newline="") as fh:
        return any(row["epoch"] == str(last) for row in csv.DictReader(fh))


def run_queue(args, state_path, tasks, *, run="Run8", schema=SCHEMA):
    env = build_env(args.plan, args.output_root, args.ckpt_root, args.data_root, args.project_root,
                    args.python, args.torchrun, args.stage, args.gpu)
    env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    previous = {} if args.only else _load_state(state_path) or {}
    if previous and (previous.get("schema") != schema or previous.get("gpu") != args.gpu
                     or previous.get("stage", "main") != args.stage):
        raise QueueError(f"use the original {run} state and physical GPU")
    saved = {t["id"]: t for t in previous.get("tasks", [])}
    for task in tasks:
        prev = saved.get(task["id"])
        if prev and (prev["status"] == "completed" or (prev["status"] == "failed" and not args.reset_failed)):
            task.update(prev)
    marker = args.project_root / ".commit"
    commit = os.getenv("TIERCD_GIT_COMMIT") or (marker.read_text().strip() if marker.is_file() else None)
    if commit:
        env["TIERCD_GIT_COMMIT"] = commit
    state = dict(schema=schema, plan=str(args.plan), stage=args.stage, gpu=args.gpu,
                 git_commit=commit, min_free_mib=args.min_free_mib, resume=args.resume,
                 created_utc=previous.get("created_utc", _utc_now()), max_parallel=args.max_parallel,
                 poll_seconds=args.poll_seconds, pid=os.getpid(), status="running", tasks=tasks)

    def save():
        if not args.only:
            _save_state(state_path, state)

    by_id = {t["id"]: t for t in tasks}
    running = {}
    waiting_since = None

    def finish(task, code, error=None):
        task.update(returncode=code, status="completed" if code == 0 else "failed",
                    finished_utc=_utc_now())
        if error:
            task["error"] = error
        print(f"[{run}] {task['status']} {task['id']} {error or ''}", flush=True)
        save()

    save()
    # Admit one new process per poll so that its CUDA allocation is visible
    # before choosing the next task. Keep training ahead of diagnostics.
    priority = {"prefix": 0, "train": 1, "diagnose": 2, "summarize": 3}
    ordered = sorted(tasks, key=lambda t: priority[t["kind"]])
    while True:
        for tid, proc in list(running.items()):
            code = proc.poll()
            if code is not None:
                del running[tid]
                finish(by_id[tid], code)
        ready = []
        for task in ordered:
            if task["status"] != "pending":
                continue
            refs = [by_id[d] for d in task["depends_on"] if d in by_id]
            failed = next((r for r in refs if r["status"] == "failed"), None)
            if failed:
                finish(task, 125, f"dependency failed: {failed['id']}")
            elif all(dependency_ready(task, ref, args) for ref in refs):
                ready.append(task)
        if not running and not ready:
            break
        if ready and len(running) < args.max_parallel:
            task = ready[0]
            try:
                free = gpu_free_mib(args.gpu) if task["kind"] != "summarize" else None
                if free is not None and free < args.min_free_mib:
                    if waiting_since is None:
                        waiting_since = time.monotonic()
                        print(f"[{run}] WAIT GPU{args.gpu} free={free} MiB for {task['id']}", flush=True)
                    if args.max_wait_seconds and time.monotonic() - waiting_since >= args.max_wait_seconds:
                        raise QueueError(f"GPU{args.gpu} free memory timeout for {task['id']}")
                else:
                    waiting_since = None
                    cmd = resolve_command(task)
                    with _write_log_header(Path(task["log"]), cmd) as log:
                        proc = subprocess.Popen(cmd, cwd=args.project_root, env=env,
                                                stdout=log, stderr=subprocess.STDOUT)
                    running[task["id"]] = proc
                    task.update(started_utc=_utc_now(), status="running", cmd=cmd,
                                git_commit=commit, pid=proc.pid, free_before_mib=free)
                    print(f"[{run}] START {task['id']} pid={proc.pid} active={len(running)} "
                          f"free={free} MiB -> {task['log']}", flush=True)
                    save()
            except (OSError, KeyError, ValueError, QueueError) as exc:
                waiting_since = None
                finish(task, 125, str(exc))
        if running or ready:
            time.sleep(args.poll_seconds)
    ok = all(t["status"] == "completed" for t in tasks)
    state["status"] = "completed" if ok else "failed"
    save()
    return 0 if ok else 5


def build_parser(plan_path=PLAN, description=__doc__, *, stages=("main",)):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--plan", type=Path, default=plan_path)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    p.add_argument("--ckpt-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/TIER-CD"))
    p.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--torchrun", default="torchrun")
    p.add_argument("--stage", default="main", choices=stages)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=42, choices=[42])
    p.add_argument("--max-parallel", type=int, default=8, choices=range(1, 9))
    p.add_argument("--min-free-mib", type=int, default=4608)
    p.add_argument("--poll-seconds", type=float, default=15)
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
    return queue_main(build_parser().parse_args(argv), "Run8", SCHEMA, load_plan)


def queue_main(args, run, schema, plan_loader, prepare=None):
    args.plan = args.plan.resolve()
    args.project_root = args.project_root.resolve()
    args.output_root = args.output_root.resolve()
    state_name = run if args.stage == "main" else f"{run}_{args.stage}"
    state_path = args.state or args.output_root / f"v1_tier/{state_name}_queue_state.json"
    try:
        if args.status:
            state = _load_state(state_path)
            if not state:
                print(f"[{run}] no queue state: {state_path}")
                return 3
            print(json.dumps(dict(status=state["status"], gpu=state["gpu"],
                                  max_parallel=state["max_parallel"], min_free_mib=state["min_free_mib"], resume=state["resume"],
                                  git_commit=state["git_commit"],
                                  tasks={t["id"]: t["status"] for t in state["tasks"]}), indent=2))
            return 0
        if args.min_free_mib < 0 or args.poll_seconds <= 0 or args.max_wait_seconds < 0:
            raise QueueError("invalid GPU memory threshold or wait interval")
        plan = plan_loader(args.plan)
        gpu_policy_check(args.gpu, plan["gpu"], os.getenv("CUDA_VISIBLE_DEVICES"))
        if args.check_assets:
            for ds in plan["datasets"]:
                if run == "Run10":
                    for split in ("train", "val"):
                        path = args.data_root / ds / "list" / f"{split}.txt"
                        if not path.is_file():
                            raise QueueError(f"missing {split} list: {path}")
                        print(f"[{run}] {ds} {path}")
                    continue
                bank = resolve_bank_path(plan, ds, args.ckpt_root)
                if not bank or not bank.is_file():
                    raise QueueError(f"missing frozen bank: {bank}")
                print(f"[{run}] {ds} {bank}")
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
            threshold = "auto" if run == "Run10" and not args.min_free_mib else args.min_free_mib
            print(f"[{run}] dry-run: {len(tasks)} tasks on GPU{args.gpu}, max_parallel={args.max_parallel}, "
                  f"min_free_mib={threshold}, resume={args.resume}, "
                  f"impl={plan['impl_version']}, approved={plan['stages'][args.stage]['approved']}")
            return 0
        if os.environ.get("APPROVED") != "1":
            raise QueueError("set APPROVED=1 to execute the approved plan")
        # Linux training host. Hold the same physical-GPU lock as the Run5/6 queues.
        import fcntl
        with open(f"/tmp/tiercd_v1_gpu{args.gpu}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.reset_failed_only:
                state = _load_state(state_path)
                if (not state or state["schema"] != schema or state["gpu"] != args.gpu
                        or state.get("stage", "main") != args.stage):
                    raise QueueError(f"no matching {run} state")
                for t in state["tasks"]:
                    if t["status"] == "failed":
                        t["status"] = "pending"
                        for key in ("error", "returncode", "started_utc", "finished_utc"):
                            t.pop(key, None)
                state["status"] = "pending"
                _save_state(state_path, state)
                return 0
            if prepare is not None:
                prepare(args, plan)
            return run_queue(args, state_path, tasks, run=run, schema=schema)
    except (OSError, KeyError, ValueError, QueueError) as exc:
        print(f"[{run}] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
