#!/usr/bin/env python3
"""Run5 GPU1-only parallel queue controller (train -> diagnose best/last -> summarize).

The controller reads the pre-registered Run5 plan, requires the selected stage to
be approved, and runs each arm of that stage in plan order.  Independent tasks
at the same dependency level (all trains first, then all diagnoses, then the
summary) may run concurrently up to ``--max-parallel`` (default 4), each with
its own torchrun master port (29701 + arm index):

    train_one.sh <arm> <seed>
    diagnose_one.sh <arm> <seed>
    summarize.sh   (once all arms finish)

Every task's stdout/stderr is appended to a per-task log under
``<output_root>/v1_tier/Run5_queue_logs``; state is written atomically to
``<output_root>/v1_tier/Run5_queue_state.json`` after every transition so an
interrupted run can be inspected or continued with ``run`` / repaired with
``reset-failed``.

GPU1-only policy: the process refuses to run unless ``GPU`` is unset or 1 and
``CUDA_VISIBLE_DEVICES`` is unset or 1, forces both to 1 for children, and waits
until physical GPU 1 has at least ``--min-free-mib`` MiB free before launching
train/diagnose tasks (unless ``--no-memory-wait``).

Subcommands:
    run             create/reuse state and run pending tasks
    status          print state summary and task table
    reset-failed    reset failed tasks to pending (done tasks stay untouched)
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

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
STATE_SCHEMA = "run5-queue-1"
PLAN_SCHEMA = "run5-plan-1"
RUNS_SCRIPTS = Path("train_scripts") / "v1_tier" / "Run5"
DEFAULT_OUTPUT_ROOT = "/home/yqwang/outputs/TIER-CD"
DEFAULT_PLAN = "docs/experiments/v1_tier/Run5_plan.json"
DEFAULT_MIN_FREE_MIB = 12000
DEFAULT_MAX_PARALLEL = 4
MASTER_PORT_BASE = 29701


class QueueError(RuntimeError):
    pass


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_paths(output_root: Path, version: str = "v1_tier"):
    tier = output_root / version
    return {
        "tier": tier,
        "state": tier / "Run5_queue_state.json",
        "log_dir": tier / "Run5_queue_logs",
        "report": tier / "Run5_screen_report.json",
    }


def _safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def load_plan(plan_path: Path) -> Dict[str, Any]:
    if not plan_path.is_file():
        raise QueueError(f"plan not found: {plan_path}")
    try:
        with open(plan_path, encoding="utf-8") as fh:
            plan = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        raise QueueError(f"cannot parse plan {plan_path}: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise QueueError(f"plan schema must be {PLAN_SCHEMA!r}: {plan_path}")
    if plan.get("gpu") != 1:
        raise QueueError(f"plan gpu must be 1 (GPU1-only): got {plan.get('gpu')!r}")
    return plan


def stage_arms(
    plan: Dict[str, Any], stage: str, require_approved: bool = True
) -> List[Dict[str, Any]]:
    entry = (plan.get("stages") or {}).get(stage)
    if not isinstance(entry, dict):
        raise QueueError(f"plan stage missing: {stage!r}")
    if require_approved and entry.get("approved") is not True:
        raise QueueError(
            f"plan stage {stage!r} is not approved (approved={entry.get('approved')!r}); "
            "review Run5_plan.json first"
        )
    arms = entry.get("arms") or []
    if not isinstance(arms, list):
        raise QueueError(f"plan stage {stage!r} arms must be a list")
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(arms):
        if not isinstance(item, dict):
            raise QueueError(f"stage {stage!r} arm #{idx} must be an object")
        arm = str(item.get("arm") or "").strip()
        if not arm:
            raise QueueError(f"stage {stage!r} arm #{idx} has empty arm name")
        run = str(item.get("run") or "").strip()
        out.append({"arm": arm, "run": run, "raw": item})
    if not out:
        raise QueueError(f"plan stage {stage!r} has no arms")
    return out


def gpu_policy_check() -> None:
    gpu = os.environ.get("GPU", "1")
    if gpu != "1":
        raise QueueError(f"Run5 queue only runs on GPU 1 (GPU={gpu!r})")
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd != "1":
        raise QueueError(
            f"Run5 queue only runs on GPU 1 (CUDA_VISIBLE_DEVICES={cvd!r})"
        )


def query_gpu_free_mib() -> float:
    """Return physical GPU1 free memory in MiB."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi", "-i", "1",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except Exception as exc:  # noqa: BLE001
        raise QueueError(f"cannot query GPU1 memory via nvidia-smi: {exc}") from exc
    if out.returncode != 0:
        raise QueueError(
            "nvidia-smi GPU1 memory query failed: "
            + (out.stderr or out.stdout or "").strip()
        )
    try:
        return float(out.stdout.strip().splitlines()[0].strip())
    except (ValueError, IndexError) as exc:
        raise QueueError(f"cannot parse nvidia-smi GPU1 memory: {out.stdout!r}") from exc


def wait_gpu_free(min_free_mib: int, poll_seconds: float) -> None:
    """Wait until physical GPU 1 has at least min_free_mib free (no busy spin)."""
    while True:
        free = query_gpu_free_mib()
        if free >= float(min_free_mib):
            print(f"[queue5] GPU1 free={free:.0f} MiB >= {min_free_mib} MiB", flush=True)
            return
        print(
            f"[queue5] GPU1 free={free:.0f} MiB < {min_free_mib} MiB; waiting {poll_seconds:.0f}s",
            flush=True,
        )
        time.sleep(max(1.0, float(poll_seconds)))


def task_ready(task: Dict[str, Any], tasks: Sequence[Dict[str, Any]]) -> bool:
    """Whether a pending task's prerequisites are satisfied."""
    if task.get("status") != "pending":
        return False
    kind = task.get("kind")
    if kind == "summarize":
        return all(
            other is task or other.get("status") in ("done", "failed")
            for other in tasks
        )
    if kind == "diagnose":
        for other in tasks:
            if other.get("kind") == "train" and other.get("arm") == task.get("arm"):
                return other.get("status") == "done"
        return True
    return True


def build_tasks(
    plan: Dict[str, Any], stage: str, seed: int, require_approved: bool = True
) -> List[Dict[str, Any]]:
    script_dir = RUNS_SCRIPTS.as_posix()
    tasks: List[Dict[str, Any]] = []
    for arm_index, item in enumerate(stage_arms(plan, stage, require_approved=require_approved)):
        arm = item["arm"]
        raw = item.get("raw") or {}
        arm_seed = int(raw.get("seed", seed))
        run = item["run"] or f"Run5_{arm}_sysu_seed{arm_seed}_strict"
        tasks.append({
            "id": f"train:{arm}",
            "kind": "train",
            "arm": arm,
            "run": run,
            "cmd": ["bash", f"{script_dir}/train_one.sh", arm, str(arm_seed)],
            "master_port": MASTER_PORT_BASE + arm_index,
            "status": "pending",
            "attempts": 0,
            "rc": None,
            "started_utc": None,
            "finished_utc": None,
            "log": None,
        })
        tasks.append({
            "id": f"diagnose:{arm}",
            "kind": "diagnose",
            "arm": arm,
            "run": run,
            "cmd": ["bash", f"{script_dir}/diagnose_one.sh", arm, str(arm_seed)],
            "status": "pending",
            "attempts": 0,
            "rc": None,
            "started_utc": None,
            "finished_utc": None,
            "log": None,
        })
    tasks.append({
        "id": "summarize",
        "kind": "summarize",
        "arm": None,
        "run": None,
        "cmd": ["bash", f"{script_dir}/summarize.sh"],
        "status": "pending",
        "attempts": 0,
        "rc": None,
        "started_utc": None,
        "finished_utc": None,
        "log": None,
    })
    return tasks


def save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state["updated_utc"] = utc_now()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    tmp.replace(state_path)


def load_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.is_file():
        raise QueueError(f"state file not found: {state_path}")
    try:
        with open(state_path, encoding="utf-8") as fh:
            state = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        raise QueueError(f"cannot parse state {state_path}: {exc}") from exc
    if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
        raise QueueError(f"invalid state schema in {state_path}")
    return state


def _init_or_resume_state(
    plan: Dict[str, Any], plan_path: Path, output_root: Path, stage: str,
    seed: int, state_path: Path,
) -> Dict[str, Any]:
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    fresh_tasks = build_tasks(plan, stage, seed)
    if state_path.is_file():
        state = load_state(state_path)
        if state.get("stage") != stage or int(state.get("seed", -1)) != int(seed):
            raise QueueError(
                f"state {state_path} belongs to stage={state.get('stage')!r} seed={state.get('seed')!r}; "
                f"requested stage={stage!r} seed={seed!r}"
            )
        if state.get("plan_sha256") != plan_sha:
            raise QueueError(
                f"state {state_path} was created with a different plan sha256; "
                "remove it or use a new --state path"
            )
        # Tasks left 'running' by an interrupted controller are retried; failed
        # tasks stay failed until reset-failed.
        for t in state.get("tasks", []):
            if t.get("status") == "running":
                t["status"] = "pending"
        return state
    state = {
        "schema": STATE_SCHEMA,
        "plan": str(plan_path),
        "plan_sha256": plan_sha,
        "stage": stage,
        "seed": int(seed),
        "output_root": str(output_root),
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
        "tasks": fresh_tasks,
    }
    save_state(state_path, state)
    return state


def _summarize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for t in state.get("tasks", []):
        st = str(t.get("status"))
        counts[st] = counts.get(st, 0) + 1
    return counts


def print_status(state: Dict[str, Any]) -> None:
    counts = _summarize_state(state)
    print(
        f"[queue5] schema={state.get('schema')} stage={state.get('stage')} seed={state.get('seed')} "
        f"plan_sha256={str(state.get('plan_sha256'))[:12]} counts={counts}"
    )
    for t in state.get("tasks", []):
        print(
            f"{t.get('id'):<24} {str(t.get('status')):<8} attempts={t.get('attempts')} "
            f"rc={t.get('rc')} started={t.get('started_utc')} finished={t.get('finished_utc')} "
            f"log={t.get('log')}"
        )


def cmd_run(args) -> int:
    plan_path = Path(args.plan)
    plan = load_plan(plan_path)
    if int(getattr(args, "gpu", 1)) != 1:
        raise QueueError(f"Run5 queue only runs on GPU 1 (--gpu={getattr(args, 'gpu', None)!r})")
    gpu_policy_check()
    max_parallel = int(getattr(args, "max_parallel", DEFAULT_MAX_PARALLEL))
    if max_parallel < 1:
        raise QueueError(f"--max-parallel must be >= 1 (got {max_parallel})")
    stages = plan.get("stages") or {}
    stage_entry = stages.get(args.stage)
    if not isinstance(stage_entry, dict):
        raise QueueError(f"plan stage missing: {args.stage!r}")
    approved = stage_entry.get("approved") is True
    if args.dry_run:
        # Preview only: no state/log file is written and approval is not required.
        preview = build_tasks(plan, args.stage, args.seed, require_approved=False)
        print(
            f"[queue5] dry-run stage={args.stage} seed={args.seed} "
            f"approved={approved} plan={plan_path} project_root="
            f"{args.project_root or REPO_ROOT}"
        )
        print(f"[queue5] dry-run max_parallel={max_parallel} (preview only)")
        print(
            f"[queue5] output_root={args.output_root} "
            f"state={args.state or default_paths(Path(args.output_root))['state']} "
            f"log_dir={args.log_dir or default_paths(Path(args.output_root))['log_dir']}"
        )
        print(f"[queue5] plan_approved={approved} (dry-run preview only)")
        for t in preview:
            print(f"{t['id']:<24} pending cmd={' '.join(t['cmd'])}")
        print("[queue5] dry-run: no tasks launched")
        return 0
    if not approved:
        raise QueueError(
            f"plan stage {args.stage!r} is not approved "
            f"(approved={stage_entry.get('approved')!r}); review Run5_plan.json first"
        )
    for req in stage_entry.get("requires", []) or []:
        req_entry = stages.get(req)
        if not isinstance(req_entry, dict) or req_entry.get("approved") is not True:
            raise QueueError(
                f"plan stage {args.stage!r} requires approved stage {req!r} "
                f"(approved={None if not isinstance(req_entry, dict) else req_entry.get('approved')!r})"
            )
    output_root = Path(args.output_root)
    state_path = Path(args.state) if args.state else default_paths(output_root)["state"]
    log_dir = Path(args.log_dir) if args.log_dir else default_paths(output_root)["log_dir"]
    project_root = Path(args.project_root).resolve() if args.project_root else REPO_ROOT
    state = _init_or_resume_state(plan, plan_path, output_root, args.stage, args.seed, state_path)

    env = dict(os.environ)
    env["GPU"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["PROJECT_ROOT"] = str(project_root)
    env["OUTPUT_ROOT"] = str(output_root)
    env["VERSION"] = str(args.version or plan.get("version") or "v1_tier")
    env["PLAN"] = str(plan_path)
    if args.ckpt_root:
        env["CKPT_ROOT"] = str(args.ckpt_root)
    if args.data_root:
        env["DATA_ROOT"] = str(args.data_root)
    if args.python:
        env["PY"] = str(args.python)
    if args.torchrun:
        env["TORCHRUN"] = str(args.torchrun)
    env["PYTHONPATH"] = (
        str(project_root)
        if not env.get("PYTHONPATH")
        else str(project_root) + os.pathsep + env["PYTHONPATH"]
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    any_failed = any(t.get("status") == "failed" for t in state["tasks"])
    running: Dict[str, Dict[str, Any]] = {}

    def _mark_train_failure(task: Dict[str, Any]) -> None:
        # Its diagnose task cannot run without a completed train task.
        for other in state["tasks"]:
            if (other.get("kind") == "diagnose"
                    and other.get("arm") == task.get("arm")
                    and other.get("status") == "pending"):
                other["status"] = "failed"
                other["rc"] = None
                other["started_utc"] = None
                other["finished_utc"] = None
                other["log"] = task.get("log")

    print(
        f"[queue5] run stage={args.stage} seed={args.seed} max_parallel={max_parallel}",
        flush=True,
    )
    try:
        while True:
            # Launch ready tasks up to the concurrency limit.
            for task in state["tasks"]:
                if len(running) >= max_parallel:
                    break
                if not task_ready(task, state["tasks"]):
                    continue
                if task.get("kind") in ("train", "diagnose") and not args.no_memory_wait:
                    if running:
                        free = query_gpu_free_mib()
                        if free < float(args.min_free_mib):
                            print(
                                f"[queue5] GPU1 free={free:.0f} MiB < {args.min_free_mib} MiB; "
                                f"delaying {task['id']} until a running task finishes",
                                flush=True,
                            )
                            break
                    else:
                        wait_gpu_free(int(args.min_free_mib), float(args.memory_poll_seconds))
                task_env = dict(env)
                task_env["STAGE"] = args.stage
                if task.get("master_port") is not None:
                    task_env["MASTER_PORT"] = str(task["master_port"])
                if task.get("kind") in ("train", "diagnose"):
                    task_env["APPROVED"] = "1"
                log_path = log_dir / (_safe_name(str(task["id"])) + ".log")
                task["status"] = "running"
                task["attempts"] = int(task.get("attempts") or 0) + 1
                task["started_utc"] = utc_now()
                task["finished_utc"] = None
                task["log"] = str(log_path)
                task["rc"] = None
                save_state(state_path, state)
                print(
                    f"[queue5] start {task['id']} cmd={' '.join(task['cmd'])} log={log_path}",
                    flush=True,
                )
                logf = open(log_path, "ab")
                try:
                    header = (
                        f"\n[queue5 {utc_now()}] task={task['id']} "
                        f"attempt={task['attempts']} cmd={' '.join(task['cmd'])}\n"
                    )
                    logf.write(header.encode("utf-8"))
                    logf.flush()
                    proc = subprocess.Popen(
                        task["cmd"], cwd=str(project_root), env=task_env,
                        stdout=logf, stderr=subprocess.STDOUT,
                    )
                except Exception as exc:  # noqa: BLE001
                    logf.write((f"[queue5] launch exception: {exc}\n").encode("utf-8"))
                    logf.close()
                    task["rc"] = 127
                    task["finished_utc"] = utc_now()
                    task["status"] = "failed"
                    any_failed = True
                    if task.get("kind") == "train":
                        _mark_train_failure(task)
                    save_state(state_path, state)
                    print(
                        f"[queue5] FAILED {task['id']} rc=127; see {log_path}",
                        file=sys.stderr, flush=True,
                    )
                    continue
                running[task["id"]] = {"proc": proc, "logf": logf}

            if running:
                for tid, handle in list(running.items()):
                    rc = handle["proc"].poll()
                    if rc is None:
                        continue
                    handle["logf"].close()
                    task = next(t for t in state["tasks"] if t.get("id") == tid)
                    task["rc"] = int(rc)
                    task["finished_utc"] = utc_now()
                    log_path = task.get("log")
                    if int(rc) == 0:
                        task["status"] = "done"
                        print(f"[queue5] done  {tid} rc=0", flush=True)
                    else:
                        task["status"] = "failed"
                        any_failed = True
                        if task.get("kind") == "train":
                            _mark_train_failure(task)
                        print(
                            f"[queue5] FAILED {tid} rc={rc}; see {log_path}",
                            file=sys.stderr, flush=True,
                        )
                    save_state(state_path, state)
                    del running[tid]
                if running:
                    time.sleep(1.0)
                continue

            pending_left = [t for t in state["tasks"] if t.get("status") == "pending"]
            if not pending_left:
                break
            if not any(task_ready(t, state["tasks"]) for t in pending_left):
                print(
                    f"[queue5] no runnable pending task left ({len(pending_left)} pending)",
                    file=sys.stderr, flush=True,
                )
                break
    finally:
        for handle in running.values():
            try:
                handle["logf"].close()
            except Exception:  # noqa: BLE001
                pass

    counts = _summarize_state(state)
    all_done = counts.get("done", 0) == len(state["tasks"])
    print(f"[queue5] summary counts={counts} all_done={all_done}", flush=True)
    if any_failed:
        return 5
    return 0 if all_done else 1


def cmd_status(args) -> int:
    output_root = Path(args.output_root)
    state_path = Path(args.state) if args.state else default_paths(output_root)["state"]
    state = load_state(state_path)
    print_status(state)
    return 0


def cmd_reset_failed(args) -> int:
    output_root = Path(args.output_root)
    state_path = Path(args.state) if args.state else default_paths(output_root)["state"]
    state = load_state(state_path)
    n = 0
    for t in state.get("tasks", []):
        if t.get("status") == "failed":
            t["status"] = "pending"
            t["rc"] = None
            t["started_utc"] = None
            t["finished_utc"] = None
            n += 1
    save_state(state_path, state)
    print(f"[queue5] reset {n} failed task(s) to pending in {state_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Run5 GPU1-only parallel queue controller (train -> diagnose best/last -> "
            "summarize), with per-arm torchrun ports."
        )
    )
    p.add_argument("command", choices=("run", "status", "reset-failed"))
    p.add_argument("--plan", default=DEFAULT_PLAN)
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--state", default="")
    p.add_argument("--log-dir", default="")
    p.add_argument("--project-root", default="")
    p.add_argument("--stage", default="screen")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--ckpt-root", default="")
    p.add_argument("--data-root", default="")
    p.add_argument("--python", default="")
    p.add_argument("--torchrun", default="")
    p.add_argument("--version", default="")
    p.add_argument("--min-free-mib", type=int, default=DEFAULT_MIN_FREE_MIB)
    p.add_argument("--memory-poll-seconds", type=float, default=20.0)
    p.add_argument("--max-parallel", type=int, default=DEFAULT_MAX_PARALLEL)
    p.add_argument("--no-memory-wait", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "status":
        return cmd_status(args)
    return cmd_reset_failed(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except QueueError as exc:
        print(f"[queue_run5] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
