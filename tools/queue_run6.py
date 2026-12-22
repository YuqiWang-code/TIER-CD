#!/usr/bin/env python3
"""Run6 GPU1-only queue controller (schema: run6-queue-1).

For every plan arm in the selected stage the queue runs, in order:

    train:<arm_id> -> diagnose:<arm_id>:best
                   -> diagnose:<arm_id>:last
                   -> diagnose:<arm_id>:epoch_010
                   -> diagnose:<arm_id>:epoch_030
                   -> diagnose:<arm_id>:epoch_059

and finally ``summarize_v6_val.py`` for the stage.  A failed task never stops
independent arms; the controller records the failure, continues, and exits 5
when any task failed.  The plan stage must have ``approved: true`` unless
``--dry-run`` is used.

Only physical GPU 1 is allowed (plan gpu=1, --gpu 1, CUDA_VISIBLE_DEVICES=1).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCHEMA = "run6-queue-1"
PLAN_SCHEMA = "run6-plan-1"
TOOL = "tools/queue_run6.py"
VERSION = "1.0"
DIAG_KINDS = ("best", "last", "epoch_010", "epoch_030", "epoch_059")
TASK_KINDS = ("train", "diagnose", "summarize")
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


def load_plan(plan_path: Path) -> Dict[str, Any]:
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise QueueError(f"plan file missing: {plan_path}") from exc
    except json.JSONDecodeError as exc:
        raise QueueError(f"invalid plan JSON: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise QueueError(f"plan schema must be {PLAN_SCHEMA!r}, got {plan.get('schema')!r}")
    if plan.get("gpu") != 1:
        raise QueueError(f"plan gpu must be 1 (Run6 GPU1-only), got {plan.get('gpu')!r}")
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


def build_tasks(
    plan: Dict[str, Any], plan_path: Path, stage: str, project_root: Path,
    output_root: Path, seed: Optional[int] = None, require_approved: bool = True,
) -> List[Dict[str, Any]]:
    arms = stage_arms(plan, stage, require_approved=require_approved)
    plan_seed = int(plan.get("seed", 42))
    tasks: List[Dict[str, Any]] = []
    for arm in arms:
        arm_id = arm["id"]
        arm_name = arm["arm"]
        label = arm["label"]
        dataset = arm["dataset"]
        run_seed = int(seed if seed is not None else arm.get("seed", plan_seed))
        run = str(arm.get("run") or f"Run6_{arm_name}_{label}_seed{run_seed}_strict")
        log_dir = output_root / "v1_tier" / "Run6_logs"
        train_cmd = ["bash", str(project_root / "train_scripts" / "v1_tier" / "Run6" / "train_one.sh"), arm_id, str(run_seed)]
        tasks.append({
            "id": f"train:{arm_id}", "kind": "train", "arm_id": arm_id, "arm": arm_name,
            "label": label, "dataset": dataset, "seed": run_seed, "run": run,
            "cmd": train_cmd, "log": str(log_dir / f"{run}_train.log"), "status": "pending",
        })
        for kind in DIAG_KINDS:
            diag_cmd = [
                "bash", str(project_root / "train_scripts" / "v1_tier" / "Run6" / "diagnose_one.sh"),
                arm_id, kind, str(run_seed),
            ]
            tasks.append({
                "id": f"diagnose:{arm_id}:{kind}", "kind": "diagnose", "arm_id": arm_id, "arm": arm_name,
                "label": label, "dataset": dataset, "seed": run_seed, "run": run, "diag_kind": kind,
                "cmd": diag_cmd, "log": str(log_dir / f"{run}_diagnose_{kind}.log"), "status": "pending",
            })
    report_path = output_root / "v1_tier" / f"Run6_{stage}_report.json"
    summarize_cmd = [
        "python", str(project_root / "tools" / "summarize_v6_val.py"),
        "--plan", str(plan_path), "--output-root", str(output_root),
        "--stage", stage, "--report", str(report_path), "--emit-stage",
    ]
    tasks.append({
        "id": f"summarize:{stage}", "kind": "summarize", "arm_id": None, "arm": None,
        "label": None, "dataset": None, "seed": plan_seed, "run": None,
        "cmd": summarize_cmd, "log": str(output_root / "v1_tier" / "Run6_logs" / f"{stage}_summarize.log"),
        "status": "pending", "report": str(report_path),
    })
    return tasks


def gpu_policy_check(gpu: int, plan_gpu: int, cuda_env: Optional[str]) -> None:
    if int(gpu) != 1 or int(plan_gpu) != 1:
        raise QueueError(f"Run6 is GPU1-only: --gpu={gpu}, plan gpu={plan_gpu}")
    if cuda_env is not None and str(cuda_env).strip() != "1":
        raise QueueError(f"CUDA_VISIBLE_DEVICES must be '1' for Run6, got {cuda_env!r}")


def wait_gpu_free(
    min_free_mib: int, poll_seconds: float, gpu: int = 1, runner=subprocess.run,
    max_wait_seconds: float = 0.0, sleeper=time.sleep,
) -> int:
    """Wait until physical GPU ``gpu`` has >= ``min_free_mib`` free memory."""
    if int(gpu) != 1:
        raise QueueError("wait_gpu_free only supports physical GPU 1")
    if min_free_mib < 0:
        raise QueueError("min_free_mib must be >= 0")
    waited = 0.0
    while True:
        cmd = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(int(gpu))]
        proc = runner(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise QueueError(f"nvidia-smi failed: {proc.stderr.strip() or proc.stdout.strip()}")
        text = (proc.stdout or "").strip().splitlines()
        if not text:
            raise QueueError("nvidia-smi returned no GPU memory line")
        try:
            free = int(float(text[0].strip()))
        except ValueError as exc:
            raise QueueError(f"cannot parse nvidia-smi output {text[0]!r}") from exc
        if free >= min_free_mib:
            return free
        if max_wait_seconds and waited >= max_wait_seconds:
            raise QueueError(f"GPU1 free memory {free} MiB < {min_free_mib} MiB after {waited:.0f}s")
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
              project_root: Path, python_exe: str, torchrun_exe: str, stage: str) -> Dict[str, str]:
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
        "GPU": "1",
        "CUDA_VISIBLE_DEVICES": "1",
        "STAGE": stage,
        "APPROVED": "1",
        "PYTHONPATH": str(project_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
    })
    return env


def cmd_run(args) -> int:
    if not args.plan or not args.output_root:
        raise QueueError("--plan and --output-root are required for running the queue (or --dry-run)")
    plan_path = Path(args.plan).resolve()
    project_root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parent.parent
    output_root = Path(args.output_root)
    ckpt_root = Path(args.ckpt_root)
    data_root = Path(args.data_root)
    plan = load_plan(plan_path)
    gpu_policy_check(int(args.gpu), int(plan.get("gpu", 0)), os.environ.get("CUDA_VISIBLE_DEVICES"))
    tasks = build_tasks(
        plan, plan_path, args.stage, project_root, output_root, seed=args.seed,
        require_approved=not bool(args.dry_run),
    )
    state_path = Path(args.state) if args.state else output_root / "v1_tier" / "Run6_queue_state.json"
    if args.dry_run:
        for t in tasks:
            print(json.dumps({
                "id": t["id"], "kind": t["kind"], "arm_id": t["arm_id"], "log": t["log"],
                "cmd": t["cmd"],
            }, ensure_ascii=False))
        print(f"[queue_run6] dry-run: {len(tasks)} tasks stage={args.stage} plan={plan_path}")
        return 0

    state = _load_state(state_path)
    if state is not None and args.reset_failed:
        for t in state.get("tasks", []):
            if t.get("status") == "failed":
                t["status"] = "pending"
                t["returncode"] = None
                t["finished_utc"] = None
    if state is not None:
        old = {t["id"]: t for t in state.get("tasks", [])}
        for t in tasks:
            prev = old.get(t["id"])
            if prev and prev.get("cmd") == t["cmd"]:
                if prev.get("status") in ("completed", "failed"):
                    t["status"] = prev["status"]
                    t["returncode"] = prev.get("returncode")
                    t["started_utc"] = prev.get("started_utc")
                    t["finished_utc"] = prev.get("finished_utc")
        # Newly added tasks stay pending; running/pending tasks from a crashed
        # controller are reset to pending so they are re-queued.
    state = {
        "schema": SCHEMA, "tool": TOOL, "tool_version": VERSION,
        "plan": str(plan_path), "plan_sha256": _sha256(plan_path),
        "stage": args.stage, "gpu": 1, "created_utc": (state or {}).get("created_utc", _utc_now()),
        "updated_utc": _utc_now(), "pid": os.getpid(), "status": "running",
        "tasks": tasks,
    }
    _save_state(state_path, state)
    env = build_env(
        plan_path, output_root, ckpt_root, data_root, project_root,
        args.python, args.torchrun, args.stage,
    )
    any_failed = False
    for t in tasks:
        if t["status"] == "completed":
            continue
        if t["status"] == "failed" and not args.retry_failed:
            any_failed = True
            continue
        if t["kind"] in ("train", "diagnose"):
            try:
                free = wait_gpu_free(int(args.min_free_mib), float(args.poll_seconds), gpu=1,
                                     max_wait_seconds=float(args.max_wait_seconds))
            except QueueError as exc:
                t["status"] = "failed"; t["returncode"] = 125; t["error"] = str(exc)
                t["finished_utc"] = _utc_now(); any_failed = True
                _save_state(state_path, state)
                print(f"[queue_run6] {t['id']} FAILED to wait for GPU1: {exc}", file=sys.stderr)
                continue
            print(f"[queue_run6] GPU1 free {free} MiB >= {args.min_free_mib} MiB")
        log_path = Path(t["log"]); log_path.parent.mkdir(parents=True, exist_ok=True)
        t["status"] = "running"; t["started_utc"] = _utc_now()
        _save_state(state_path, state)
        print(f"[queue_run6] START {t['id']}: {' '.join(t['cmd'])}")
        with log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(f"\n===== {_utc_now()} {' '.join(t['cmd'])} =====\n")
            log_fh.flush()
            proc = subprocess.run(t["cmd"], cwd=str(project_root), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
        t["returncode"] = int(proc.returncode)
        t["finished_utc"] = _utc_now()
        if proc.returncode == 0:
            t["status"] = "completed"
            print(f"[queue_run6] DONE {t['id']}")
        else:
            t["status"] = "failed"; any_failed = True
            print(f"[queue_run6] FAILED {t['id']} (exit {proc.returncode}), log {log_path}", file=sys.stderr)
        _save_state(state_path, state)
    state["status"] = "failed" if any_failed else "completed"
    _save_state(state_path, state)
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
        "counts": counts,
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
    p = argparse.ArgumentParser(description="Run6 GPU1-only queue controller")
    p.add_argument("--plan", default="", help="Run6_plan.json (required unless --status/--reset-failed-only with --state)")
    p.add_argument("--output-root", default="", help="output root (required for run/dry-run unless --state is given for status/reset)")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--project-root", default="")
    p.add_argument("--python", default="/home/yqwang/miniforge3/envs/tiercd/bin/python")
    p.add_argument("--torchrun", default="/home/yqwang/miniforge3/envs/tiercd/bin/torchrun")
    p.add_argument("--stage", default="main")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=None, help="override plan seed for all arms (debug only)")
    p.add_argument("--state", default="", help="queue state JSON path")
    p.add_argument("--min-free-mib", type=int, default=12000)
    p.add_argument("--poll-seconds", type=float, default=60.0)
    p.add_argument("--max-wait-seconds", type=float, default=0.0, help="0 = wait forever for GPU1 memory")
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
