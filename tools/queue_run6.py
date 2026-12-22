#!/usr/bin/env python3
"""Run6 queue controller (schema: run6-queue-1, tool version 2.0).

For every plan arm in the selected stage the queue runs:

    train:<arm_id> -> diagnose:<arm_id>:best|last|epoch_010|epoch_030|epoch_059

and finally ``summarize_v6_val.py`` for the stage.  Tasks may run in parallel
on the selected physical GPU (``--max-parallel``), limited by free GPU memory
(``--min-free-mib`` before the first GPU task, ``--per-task-mib`` for each
additional concurrent task).  A failed task never stops independent arms; the
controller records the failure, continues, and exits 5 when any task failed.
The plan stage must have ``approved: true`` unless ``--dry-run`` is used.

If a stage arm needs a prototype bank whose ``bank_assets[dataset].sha256`` is
null in the plan, the queue prepends a ``prepare:bank:<dataset>`` task that
builds the train-only K=16 bank with ``tools/build_ictpd_bank.py`` on the
selected GPU and freezes its sha256 into the plan JSON before dependent arms
start.  Plan arms for I/E/ALL also wait for the dataset's B arm training to
finish so the shared B reference checkpoint exists for diagnostics.

GPU policy: ``--gpu`` must equal plan ``gpu`` (physical GPU index, 0 or above)
and ``CUDA_VISIBLE_DEVICES``, when set, must equal it too.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCHEMA = "run6-queue-1"
PLAN_SCHEMA = "run6-plan-1"
TOOL = "tools/queue_run6.py"
VERSION = "2.0"
DIAG_KINDS = ("best", "last", "epoch_010", "epoch_030", "epoch_059")
TASK_KINDS = ("bank", "train", "diagnose", "summarize")
GPU_KINDS = ("bank", "train", "diagnose")
KIND_PRIORITY = {"bank": 0, "train": 1, "diagnose": 2}
TERMINAL = ("completed", "failed")
ARM_ORDER = {"B": 0, "I": 1, "E": 2, "ALL": 3}


class QueueError(Exception):
    pass


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_plan(plan_path: Path) -> Dict[str, Any]:
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise QueueError(f"plan file missing: {plan_path}") from exc
    except json.JSONDecodeError as exc:
        raise QueueError(f"invalid plan JSON: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise QueueError(f"plan schema must be {PLAN_SCHEMA!r}, got {plan.get('schema')!r}")
    gpu = plan.get("gpu")
    if not _is_int(gpu) or gpu < 0:
        raise QueueError(f"plan gpu must be a non-negative integer, got {gpu!r}")
    if not isinstance(plan.get("arms"), list) or not plan["arms"]:
        raise QueueError("plan arms must be a non-empty list")
    if not isinstance(plan.get("stages"), dict) or not plan["stages"]:
        raise QueueError("plan stages must be a non-empty object")
    arm_ids = set()
    for a in plan["arms"]:
        if not isinstance(a, dict) or not a.get("id") or not a.get("arm") or not a.get("dataset") or not a.get("label"):
            raise QueueError("each plan arm needs id, arm, dataset, label")
        if a["id"] in arm_ids:
            raise QueueError(f"duplicate arm id {a['id']!r}")
        arm_ids.add(a["id"])
    return plan


def stage_arms(plan: Dict[str, Any], stage: str, require_approved: bool = True) -> List[Dict[str, Any]]:
    stages = plan["stages"]
    if stage not in stages:
        raise QueueError(f"stage {stage!r} not found in plan")
    entry = stages[stage]
    if not isinstance(entry, dict):
        raise QueueError(f"stage {stage!r} must be an object")
    if require_approved and entry.get("approved") is not True:
        raise QueueError(
            f"plan stage {stage!r} is not approved (approved={entry.get('approved')!r}); "
            "review Run6_plan.json first (or use --dry-run)"
        )
    ids = entry.get("arms")
    if not isinstance(ids, list) or not ids:
        raise QueueError(f"plan stage {stage!r} has no arms")
    arm_by_id = {a["id"]: a for a in plan["arms"]}
    out: List[Dict[str, Any]] = []
    seen = set()
    for aid in ids:
        if not isinstance(aid, str) or aid not in arm_by_id:
            raise QueueError(f"stage {stage!r} references unknown arm id {aid!r}")
        if aid in seen:
            raise QueueError(f"stage {stage!r} lists arm {aid!r} twice")
        seen.add(aid)
        out.append(arm_by_id[aid])
    requires = entry.get("requires") or []
    if not isinstance(requires, list):
        raise QueueError(f"stage {stage!r} requires must be a list")
    for req in requires:
        if req not in stages:
            raise QueueError(f"stage {stage!r} requires unknown stage {req!r}")
        if require_approved and (stages[req] or {}).get("approved") is not True:
            raise QueueError(f"stage {stage!r} requires approved stage {req!r}")
    ds_order = {str(ds): i for i, ds in enumerate(plan.get("datasets") or [])}
    out.sort(key=lambda a: (
        ds_order.get(str(a.get("dataset")), len(ds_order)),
        ARM_ORDER.get(str(a.get("arm")), len(ARM_ORDER)),
        str(a.get("id")),
    ))
    return out


def resolve_bank_path(plan: Dict[str, Any], dataset: str, ckpt_root: Optional[Path]) -> Optional[Path]:
    entry = (plan.get("bank_assets") or {}).get(dataset)
    if not isinstance(entry, dict):
        return None
    rel_path = str(entry.get("path") or "").strip()
    if not rel_path:
        return None
    if str(entry.get("root") or "") == "CKPT_ROOT":
        if ckpt_root is None:
            return None
        return Path(ckpt_root) / rel_path.lstrip("/")
    return Path(rel_path)


def update_plan_bank_sha(plan_path: Path, dataset: str, sha256: str) -> Dict[str, Any]:
    """Freeze the built bank's sha256 into the plan JSON on disk (atomic)."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    banks = plan.get("bank_assets")
    if not isinstance(banks, dict) or not isinstance(banks.get(dataset), dict):
        raise QueueError(f"plan bank_assets[{dataset!r}] is missing")
    banks[dataset]["sha256"] = sha256
    tmp = plan_path.with_name(plan_path.name + ".tmp")
    tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(plan_path)
    return plan


def build_tasks(
    plan: Dict[str, Any], plan_path: Path, stage: str, project_root: Path,
    output_root: Path, seed: Optional[int] = None, require_approved: bool = True,
    ckpt_root: Optional[Path] = None, data_root: Optional[Path] = None,
    python_exe: str = "python",
) -> List[Dict[str, Any]]:
    arms = stage_arms(plan, stage, require_approved=require_approved)
    plan_seed = int(plan.get("seed", 42))
    log_dir = output_root / "v1_tier" / "Run6_logs"
    tasks: List[Dict[str, Any]] = []
    task_by_id: Dict[str, Dict[str, Any]] = {}

    # 1) Missing train-only prototype banks become explicit GPU tasks.  Only
    #    fixtures that provide ckpt_root/data_root get these tasks.
    bank_task_by_dataset: Dict[str, str] = {}
    if ckpt_root is not None and data_root is not None:
        needed_datasets: List[str] = []
        for arm in arms:
            ds = str(arm["dataset"])
            if arm.get("needs_bank") and ds not in needed_datasets:
                needed_datasets.append(ds)
        for ds in needed_datasets:
            entry = (plan.get("bank_assets") or {}).get(ds)
            if isinstance(entry, dict) and not entry.get("sha256"):
                bank_path = resolve_bank_path(plan, ds, ckpt_root)
                if bank_path is None:
                    raise QueueError(f"cannot resolve bank path for dataset {ds!r}")
                label = str((plan.get("dataset_labels") or {}).get(ds, ds))
                tid = f"prepare:bank:{ds}"
                task = {
                    "id": tid, "kind": "bank", "arm_id": None, "arm": None,
                    "label": label, "dataset": ds, "seed": plan_seed, "run": None,
                    "cmd": [
                        str(python_exe), str(project_root / "tools" / "build_ictpd_bank.py"),
                        "--dataset", ds, "--data-root", str(data_root),
                        "--output", str(bank_path), "--device", "cuda:0",
                    ],
                    "log": str(log_dir / f"prepare_bank_{label}.log"),
                    "status": "pending", "depends_on": [], "bank_path": str(bank_path),
                }
                tasks.append(task)
                task_by_id[tid] = task
                bank_task_by_dataset[ds] = tid

    # 2) Arm tasks in canonical B -> I -> E -> ALL order per dataset.
    arm_by_id = {str(a["id"]): a for a in plan["arms"]}
    stage_arm_ids = {str(a["id"]) for a in arms}
    b_train_by_dataset: Dict[str, str] = {}
    for arm in arms:
        if str(arm.get("arm")) == "B":
            b_train_by_dataset[str(arm["dataset"])] = f"train:{arm['id']}"

    for arm in arms:
        arm_id = arm["id"]
        arm_name = arm["arm"]
        label = arm["label"]
        dataset = arm["dataset"]
        run_seed = int(seed if seed is not None else arm.get("seed", plan_seed))
        run = str(arm.get("run") or f"Run6_{arm_name}_{label}_seed{run_seed}_strict")
        train_deps: List[str] = []
        if arm.get("needs_bank") and dataset in bank_task_by_dataset:
            train_deps.append(bank_task_by_dataset[dataset])
        train_task = {
            "id": f"train:{arm_id}", "kind": "train", "arm_id": arm_id, "arm": arm_name,
            "label": label, "dataset": dataset, "seed": run_seed, "run": run,
            "cmd": ["bash", str(project_root / "train_scripts" / "v1_tier" / "Run6" / "train_one.sh"), arm_id, str(run_seed)],
            "log": str(log_dir / f"{run}_train.log"), "status": "pending",
            "depends_on": train_deps,
        }
        tasks.append(train_task)
        task_by_id[train_task["id"]] = train_task
        diag_deps = [train_task["id"]]
        b_train_id = b_train_by_dataset.get(str(dataset))
        if str(arm_name) != "B" and b_train_id and b_train_id in task_by_id:
            diag_deps.append(b_train_id)
        for kind in DIAG_KINDS:
            diag_cmd = [
                "bash", str(project_root / "train_scripts" / "v1_tier" / "Run6" / "diagnose_one.sh"),
                arm_id, kind, str(run_seed),
            ]
            diag_task = {
                "id": f"diagnose:{arm_id}:{kind}", "kind": "diagnose", "arm_id": arm_id, "arm": arm_name,
                "label": label, "dataset": dataset, "seed": run_seed, "run": run, "diag_kind": kind,
                "cmd": diag_cmd, "log": str(log_dir / f"{run}_diagnose_{kind}.log"),
                "status": "pending", "depends_on": list(diag_deps),
            }
            tasks.append(diag_task)
            task_by_id[diag_task["id"]] = diag_task

    report_path = output_root / "v1_tier" / f"Run6_{stage}_report.json"
    summarize_cmd = [
        str(python_exe), str(project_root / "tools" / "summarize_v6_val.py"),
        "--plan", str(plan_path), "--output-root", str(output_root),
        "--stage", stage, "--report", str(report_path), "--emit-stage",
    ]
    summarize_deps = [t["id"] for t in tasks]
    tasks.append({
        "id": f"summarize:{stage}", "kind": "summarize", "arm_id": None, "arm": None,
        "label": None, "dataset": None, "seed": plan_seed, "run": None,
        "cmd": summarize_cmd, "log": str(log_dir / f"{stage}_summarize.log"),
        "status": "pending", "report": str(report_path),
        "depends_on": summarize_deps,
    })
    return tasks


def gpu_policy_check(gpu: int, plan_gpu: int, cuda_env: Optional[str]) -> None:
    if not _is_int(gpu) or gpu < 0:
        raise QueueError(f"invalid --gpu: {gpu!r}")
    if int(gpu) != int(plan_gpu):
        raise QueueError(f"--gpu={gpu} does not match plan gpu={plan_gpu}")
    if cuda_env is not None and str(cuda_env).strip() != str(int(gpu)):
        raise QueueError(
            f"CUDA_VISIBLE_DEVICES must be {str(int(gpu))!r} for physical GPU {int(gpu)}, got {cuda_env!r}"
        )


def gpu_free_mib(gpu: int, runner=subprocess.run) -> int:
    cmd = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(int(gpu))]
    proc = runner(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise QueueError(f"nvidia-smi failed: {proc.stderr.strip() or proc.stdout.strip()}")
    text = (proc.stdout or "").strip().splitlines()
    if not text:
        raise QueueError("nvidia-smi returned no GPU memory line")
    try:
        return int(float(text[0].strip()))
    except ValueError as exc:
        raise QueueError(f"cannot parse nvidia-smi output {text[0]!r}") from exc


def wait_gpu_free(
    min_free_mib: int, poll_seconds: float, gpu: int = 0, runner=subprocess.run,
    max_wait_seconds: float = 0.0, sleeper=time.sleep,
) -> int:
    """Wait until physical GPU ``gpu`` has >= ``min_free_mib`` free memory."""
    if not _is_int(gpu) or gpu < 0:
        raise QueueError(f"invalid GPU index {gpu!r}")
    if min_free_mib < 0:
        raise QueueError("min_free_mib must be >= 0")
    waited = 0.0
    while True:
        free = gpu_free_mib(int(gpu), runner=runner)
        if free >= min_free_mib:
            return free
        if max_wait_seconds and waited >= max_wait_seconds:
            raise QueueError(f"GPU{gpu} free memory {free} MiB < {min_free_mib} MiB after {waited:.0f}s")
        sleeper(poll_seconds)
        waited += float(poll_seconds)


def _load_state(state_path: Path) -> Optional[Dict[str, Any]]:
    if not state_path.is_file():
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise QueueError(f"invalid queue state {state_path}: {exc}") from exc


def _save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_utc"] = _utc_now()
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def build_env(plan_path: Path, output_root: Path, ckpt_root: Path, data_root: Path,
              project_root: Path, python_exe: str, torchrun_exe: str, stage: str,
              gpu: int = 0) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({
        "PROJECT_ROOT": str(project_root),
        "OUTPUT_ROOT": str(output_root),
        "CKPT_ROOT": str(ckpt_root),
        "DATA_ROOT": str(data_root),
        "VERSION": "v1_tier",
        "PLAN": str(plan_path),
        "PY": python_exe,
        "TORCHRUN": torchrun_exe,
        "GPU": str(int(gpu)),
        "CUDA_VISIBLE_DEVICES": str(int(gpu)),
        "STAGE": stage,
        "APPROVED": "1",
        "PYTHONPATH": str(project_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
    })
    return env


def _write_log_header(log_path: Path, cmd: Sequence[str]) -> Any:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("a", encoding="utf-8")
    fh.write(f"\n===== {_utc_now()} {' '.join(str(x) for x in cmd)} =====\n")
    fh.flush()
    return fh


def cmd_run(args) -> int:
    if not args.plan or not args.output_root:
        raise QueueError("--plan and --output-root are required for running the queue (or --dry-run)")
    plan_path = Path(args.plan).resolve()
    project_root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parent.parent
    output_root = Path(args.output_root)
    ckpt_root = Path(args.ckpt_root)
    data_root = Path(args.data_root)
    plan = load_plan(plan_path)
    gpu = int(args.gpu)
    gpu_policy_check(gpu, int(plan.get("gpu", 0)), os.environ.get("CUDA_VISIBLE_DEVICES"))
    max_parallel = int(args.max_parallel)
    if max_parallel < 1:
        raise QueueError("--max-parallel must be >= 1")
    if int(args.min_free_mib) < 0 or int(args.per_task_mib) < 0:
        raise QueueError("--min-free-mib and --per-task-mib must be >= 0")
    tasks = build_tasks(
        plan, plan_path, args.stage, project_root, output_root, seed=args.seed,
        require_approved=not bool(args.dry_run), ckpt_root=ckpt_root,
        data_root=data_root, python_exe=args.python,
    )
    state_path = Path(args.state) if args.state else output_root / "v1_tier" / "Run6_queue_state.json"
    if args.dry_run:
        for t in tasks:
            print(json.dumps({
                "id": t["id"], "kind": t["kind"], "arm_id": t["arm_id"],
                "depends_on": t.get("depends_on", []), "log": t["log"], "cmd": t["cmd"],
            }, ensure_ascii=False))
        print(f"[queue_run6] dry-run: {len(tasks)} tasks stage={args.stage} gpu={gpu} plan={plan_path}")
        return 0

    prev_state = _load_state(state_path)
    prev_tasks = {t["id"]: t for t in (prev_state or {}).get("tasks", []) if isinstance(t, dict)}
    if args.reset_failed:
        for t in prev_tasks.values():
            if t.get("status") == "failed":
                t["status"] = "pending"; t["returncode"] = None; t["finished_utc"] = None
    for t in tasks:
        prev = prev_tasks.get(t["id"])
        if prev and prev.get("cmd") == t["cmd"] and prev.get("status") in ("completed", "failed"):
            if prev.get("status") == "failed" and (args.retry_failed or args.reset_failed):
                continue  # pending; will be retried with its parents
            t["status"] = prev["status"]
            t["returncode"] = prev.get("returncode")
            t["started_utc"] = prev.get("started_utc")
            t["finished_utc"] = prev.get("finished_utc")
            if prev.get("error"):
                t["error"] = prev["error"]

    gpu_started = bool((prev_state or {}).get("gpu_started", False)) or any(
        t["status"] == "completed" and t["kind"] in GPU_KINDS for t in tasks
    )
    state = {
        "schema": SCHEMA, "tool": TOOL, "tool_version": VERSION,
        "plan": str(plan_path), "plan_sha256": _sha256(plan_path),
        "stage": args.stage, "gpu": gpu, "max_parallel": max_parallel,
        "min_free_mib": int(args.min_free_mib), "per_task_mib": int(args.per_task_mib),
        "created_utc": (prev_state or {}).get("created_utc", _utc_now()),
        "updated_utc": _utc_now(), "pid": os.getpid(), "status": "running",
        "gpu_started": gpu_started, "tasks": tasks,
    }
    _save_state(state_path, state)
    env = build_env(
        plan_path, output_root, ckpt_root, data_root, project_root,
        args.python, args.torchrun, args.stage, gpu=gpu,
    )
    task_by_id = {t["id"]: t for t in tasks}
    task_index = {t["id"]: i for i, t in enumerate(tasks)}
    any_failed = any(t["status"] == "failed" for t in tasks)
    running: Dict[str, Dict[str, Any]] = {}
    initial_wait_started = time.monotonic()
    last_wait_print = 0.0

    def _save() -> None:
        _save_state(state_path, state)

    def _launch_gpu_task(t: Dict[str, Any]) -> None:
        nonlocal gpu_started
        log_path = Path(t["log"])
        fh = _write_log_header(log_path, t["cmd"])
        t["status"] = "running"
        t["started_utc"] = _utc_now()
        t.pop("error", None)
        proc = subprocess.Popen(
            [str(x) for x in t["cmd"]], cwd=str(project_root), env=env,
            stdout=fh, stderr=subprocess.STDOUT,
        )
        running[t["id"]] = {"proc": proc, "fh": fh, "task": t}
        gpu_started = True
        state["gpu_started"] = True
        _save()
        print(f"[queue_run6] START {t['id']} (pid {proc.pid}): {' '.join(str(x) for x in t['cmd'])}")
        sys.stdout.flush()

    while True:
        progressed = False

        # 1) Poll running GPU tasks.
        for tid in list(running):
            info = running[tid]
            proc = info["proc"]; t = info["task"]
            rc = proc.poll()
            if rc is None:
                continue
            info["fh"].close()
            running.pop(tid)
            t["returncode"] = int(rc)
            t["finished_utc"] = _utc_now()
            if rc == 0:
                if t["kind"] == "bank":
                    try:
                        sha = _sha256(Path(t["bank_path"]))
                        update_plan_bank_sha(plan_path, t["dataset"], sha)
                        state["plan_sha256"] = _sha256(plan_path)
                        print(f"[queue_run6] bank frozen: dataset={t['dataset']} sha256={sha}")
                    except Exception as exc:  # noqa: BLE001 - record explicit queue failure
                        t["status"] = "failed"; t["error"] = f"bank post-process failed: {exc}"
                        any_failed = True
                        print(f"[queue_run6] FAILED {t['id']} bank post-process: {exc}", file=sys.stderr)
                if t.get("status") != "failed":
                    t["status"] = "completed"
                    print(f"[queue_run6] DONE {t['id']} (exit 0)")
            else:
                t["status"] = "failed"
                any_failed = True
                print(f"[queue_run6] FAILED {t['id']} (exit {rc}), log {t['log']}", file=sys.stderr)
            _save()
            progressed = True

        # 2) Propagate failed dependencies instead of running doomed children.
        for t in tasks:
            if t["status"] != "pending":
                continue
            bad = [d for d in t.get("depends_on", []) if task_by_id.get(d, {}).get("status") == "failed"]
            if bad:
                t["status"] = "failed"; t["returncode"] = 125
                t["error"] = f"dependency failed: {bad[0]}"
                t["finished_utc"] = _utc_now()
                any_failed = True
                _save()
                print(f"[queue_run6] FAILED {t['id']} (dependency {bad[0]} failed)", file=sys.stderr)
                progressed = True

        # 3) Launch the CPU-only summarize task once every other task is terminal.
        pending_summaries = [t for t in tasks if t["kind"] == "summarize" and t["status"] == "pending"]
        for st in pending_summaries:
            others = [t for t in tasks if t is not st]
            if not all(t["status"] in TERMINAL for t in others):
                continue
            log_path = Path(st["log"])
            with log_path.open("a", encoding="utf-8") as log_fh:
                log_fh.write(f"\n===== {_utc_now()} {' '.join(str(x) for x in st['cmd'])} =====\n")
                log_fh.flush()
                st["status"] = "running"; st["started_utc"] = _utc_now()
                _save()
                print(f"[queue_run6] START {st['id']}")
                proc = subprocess.run(
                    [str(x) for x in st["cmd"]], cwd=str(project_root), env=env,
                    stdout=log_fh, stderr=subprocess.STDOUT,
                )
            st["returncode"] = int(proc.returncode); st["finished_utc"] = _utc_now()
            if proc.returncode == 0:
                st["status"] = "completed"; print(f"[queue_run6] DONE {st['id']} (exit 0)")
            else:
                st["status"] = "failed"; any_failed = True
                print(f"[queue_run6] FAILED {st['id']} (exit {proc.returncode}), log {st['log']}", file=sys.stderr)
            _save()
            progressed = True

        # 4) Launch ready GPU tasks.  At most one launch per loop pass, followed
        #    by a short grace sleep so nvidia-smi reflects the new allocation.
        while True:
            pending_gpu = [t for t in tasks if t["status"] == "pending" and t["kind"] in GPU_KINDS]
            ready = [
                t for t in pending_gpu
                if all(task_by_id.get(d, {}).get("status") == "completed" for d in t.get("depends_on", []))
            ]
            if not ready or len(running) >= max_parallel:
                break
            need = int(args.min_free_mib) if not gpu_started else int(args.per_task_mib)
            try:
                free = gpu_free_mib(gpu)
            except QueueError:
                raise
            if free < need:
                now = time.monotonic()
                if now - last_wait_print >= 60.0 or last_wait_print == 0.0:
                    print(f"[queue_run6] waiting for GPU{gpu}: free={free} MiB < {need} MiB "
                          f"(gpu_started={gpu_started}, running={len(running)}/{max_parallel})")
                    sys.stdout.flush()
                    last_wait_print = now
                if not gpu_started and float(args.max_wait_seconds) > 0 and \
                        (now - initial_wait_started) >= float(args.max_wait_seconds):
                    for t in pending_gpu:
                        t["status"] = "failed"; t["returncode"] = 125
                        t["error"] = f"GPU{gpu} free memory wait exceeded {args.max_wait_seconds}s"
                        t["finished_utc"] = _utc_now(); any_failed = True
                    _save()
                    print(f"[queue_run6] FAILED waiting for GPU{gpu} free memory timeout", file=sys.stderr)
                break
            ready.sort(key=lambda t: (KIND_PRIORITY.get(t["kind"], 9), task_index[t["id"]]))
            t = ready[0]
            _launch_gpu_task(t)
            progressed = True
            if float(args.launch_grace_seconds) > 0:
                time.sleep(float(args.launch_grace_seconds))
            # Re-query memory and reconsider launching another task.

        if not running and all(t["status"] in TERMINAL for t in tasks):
            break

        if not progressed:
            # Idle: distinguish waiting for GPU memory from a stalled dependency graph.
            pending = [t for t in tasks if t["status"] not in TERMINAL]
            if not running and pending:
                # Are any non-summarize tasks ready (blocked only by memory)?
                any_ready = any(
                    t["kind"] in GPU_KINDS and all(
                        task_by_id.get(d, {}).get("status") == "completed" for d in t.get("depends_on", [])
                    )
                    for t in pending
                )
                if not any_ready and not any(t["kind"] == "summarize" for t in pending):
                    for t in pending:
                        t["status"] = "failed"; t["returncode"] = 125
                        t["error"] = "unresolvable dependency in queue"
                        t["finished_utc"] = _utc_now(); any_failed = True
                    _save()
                    print("[queue_run6] FAILED pending tasks due to unresolvable dependency", file=sys.stderr)
                    continue
            time.sleep(5.0 if running else float(args.poll_seconds))

    state["status"] = "failed" if any_failed else "completed"
    _save()
    return 5 if any_failed else 0


def cmd_status(args) -> int:
    if not args.state and not args.output_root:
        raise QueueError("--status requires --state (or --output-root to locate the default state file)")
    state_path = Path(args.state) if args.state else Path(args.output_root) / "v1_tier" / "Run6_queue_state.json"
    state = _load_state(state_path)
    if state is None:
        print(f"[queue_run6] no state file: {state_path}")
        return 3
    counts: Dict[str, int] = {}
    for t in state.get("tasks", []):
        counts[t.get("status", "?")] = counts.get(t.get("status", "?"), 0) + 1
    print(json.dumps({
        "state": str(state_path), "status": state.get("status"), "stage": state.get("stage"),
        "gpu": state.get("gpu"), "counts": counts,
        "tasks": {t["id"]: {"status": t.get("status"), "returncode": t.get("returncode"), "log": t.get("log")} for t in state.get("tasks", [])},
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_reset_failed(args) -> int:
    if not args.state and not args.output_root:
        raise QueueError("--reset-failed-only requires --state (or --output-root to locate the default state file)")
    state_path = Path(args.state) if args.state else Path(args.output_root) / "v1_tier" / "Run6_queue_state.json"
    state = _load_state(state_path)
    if state is None:
        raise QueueError(f"no state file: {state_path}")
    changed = 0
    for t in state.get("tasks", []):
        if t.get("status") == "failed":
            t["status"] = "pending"; changed += 1
    state["status"] = "pending"
    _save_state(state_path, state)
    print(f"[queue_run6] reset {changed} failed task(s) to pending")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run6 queue controller (GPU-selectable, parallel, auto bank build)")
    p.add_argument("--plan", default="", help="Run6_plan.json (required unless --status/--reset-failed-only with --state)")
    p.add_argument("--output-root", default="", help="output root (required for run/dry-run unless --state is given for status/reset)")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--project-root", default="")
    p.add_argument("--python", default="/home/yqwang/miniforge3/envs/tiercd/bin/python")
    p.add_argument("--torchrun", default="/home/yqwang/miniforge3/envs/tiercd/bin/torchrun")
    p.add_argument("--stage", default="main")
    p.add_argument("--gpu", type=int, default=0, help="physical GPU index; must match plan gpu")
    p.add_argument("--seed", type=int, default=None, help="override plan seed for all arms (debug only)")
    p.add_argument("--state", default="", help="queue state JSON path")
    p.add_argument("--min-free-mib", type=int, default=20000,
                   help="free memory required on the GPU before the first GPU task starts")
    p.add_argument("--per-task-mib", type=int, default=10000,
                   help="free memory required for each additional parallel GPU task")
    p.add_argument("--max-parallel", type=int, default=3, help="maximum concurrent GPU tasks (train/diagnose/bank)")
    p.add_argument("--launch-grace-seconds", type=float, default=15.0,
                   help="sleep after launching a GPU task so nvidia-smi reflects its allocation")
    p.add_argument("--poll-seconds", type=float, default=60.0)
    p.add_argument("--max-wait-seconds", type=float, default=0.0,
                   help="0 = wait forever for the initial GPU free-memory gap")
    p.add_argument("--retry-failed", action="store_true", help="retry previously failed tasks in this invocation")
    p.add_argument("--reset-failed", action="store_true",
                   help="when running, reset previously failed tasks to pending before processing (state is reloaded)")
    p.add_argument("--dry-run", action="store_true", help="validate plan and print tasks without running")
    p.add_argument("--status", action="store_true", help="print queue state and exit")
    p.add_argument("--reset-failed-only", action="store_true", help="reset failed tasks in state and exit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.status:
            return cmd_status(args)
        if args.reset_failed_only:
            return cmd_reset_failed(args)
        return cmd_run(args)
    except QueueError as exc:
        print(f"[queue_run6] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
