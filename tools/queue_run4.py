#!/usr/bin/env python3
"""GPU1-only sequential queue controller for TIER-CD Run4.

Subcommands
-----------
  run           validate the frozen Run4 plan, create/reuse the state file and run
                train -> diagnose(best) -> diagnose(last) per arm -> summarize, all
                on physical GPU 1 only (never GPU 0; waits while GPU 1 is busy).
  status        print task counts and the task table from a state file.
  reset-failed  reset failed tasks to pending (attempts=0, error=None, ...), keeping
                finished (done) tasks untouched.

The tool is stdlib-only. It is normally launched through
train_scripts/v1_tier/Run4/queue_gpu1.sh, which takes an exclusive flock on the
GPU1 lock and checks plan approval before detaching into the background.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import signal
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STATE_SCHEMA = "run4-queue-1"
DIAG_SCHEMA = "run4-diagnostics-1"

KNOWN_ARMS = (
    "B",
    "A",
    "I4",
    "E4_POINT",
    "E4",
    "I4_SIGN",
    "I4_NOINTERV",
    "E4_PAIR",
    "A_E4",
    "I4_E4",
)

DEFAULT_PYTHON = "/home/yqwang/miniforge3/envs/tiercd/bin/python"
DEFAULT_TORCHRUN = "/home/yqwang/miniforge3/envs/tiercd/bin/torchrun"
DEFAULT_DATA_ROOT = "/share_datasets/CD"
DEFAULT_OUTPUT_ROOT = "/home/yqwang/outputs/TIER-CD"
DEFAULT_CKPT_ROOT = "/share_datasets/yqwang/checkpoints/TIER-CD"


class QueueError(Exception):
    """Configuration / environment / controller error with a process exit code."""

    def __init__(self, message: str, exit_code: int = 4):
        super().__init__(message)
        self.exit_code = exit_code


class StopRequested(Exception):
    """Raised when SIGINT/SIGTERM asks the controller to stop."""


class TaskPreflightError(Exception):
    """Task cannot be launched / resolved; marked failed without launching."""


# Set by signal handlers; checked in wait loops.
_STOP: Dict[str, Any] = {"requested": False, "signal": None}


def _signal_handler(signum: int, _frame: Any) -> None:
    _STOP["requested"] = True
    _STOP["signal"] = signum


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def qlog(message: str) -> None:
    print(f"[{utc_now()}] [queue] {message}", flush=True)


def pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) on Windows calls TerminateProcess; query the handle instead.
        try:
            import ctypes
            from ctypes import wintypes

            process_query_limited_information = 0x1000
            still_active = 259
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(
                process_query_limited_information, False, int(pid)
            )
            if not handle:
                # ERROR_ACCESS_DENIED (5) means the process exists.
                return ctypes.get_last_error() == 5
            try:
                code = wintypes.DWORD(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == still_active
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_json_file(path: Path, what: str) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise QueueError(f"{what} not found: {path}", 2)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        raise QueueError(f"invalid JSON in {what} {path}: {exc}", 2) from exc
    if not isinstance(data, dict):
        raise QueueError(f"{what} must be a JSON object: {path}", 2)
    return data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Context:
    plan_path: Path
    plan_sha: str
    stage: str
    dataset: str
    version: str
    dataset_dir: str
    project_root: Path
    output_root: Path
    ckpt_root: Path
    data_root: Path
    state_path: Path
    log_dir: Path
    python: str
    torchrun: str
    summarize_report: Path
    arms: List[Dict[str, Any]]
    max_attempts: int
    min_free_mib: int
    poll_seconds: float
    retry_delay_seconds: float
    base_master_port: int

    def run_dir(self, run: str) -> Path:
        return self.output_root / self.version / run / self.dataset_dir

    def ckpt_dir(self, run: str) -> Path:
        return self.ckpt_root / self.version / run / self.dataset_dir

    def arm_seed(self, task: Dict[str, Any]) -> int:
        for arm in self.arms:
            if arm["arm"] == task.get("arm"):
                return int(arm["seed"])
        raise TaskPreflightError(f"unknown arm in task: {task.get('arm')!r}")

    def arm_index(self, arm: str) -> int:
        for idx, item in enumerate(self.arms):
            if item["arm"] == arm:
                return idx
        raise TaskPreflightError(f"unknown arm: {arm!r}")


# ---------------------------------------------------------------------------
# Plan / state / task construction
# ---------------------------------------------------------------------------

def parse_plan(plan_path: Path, stage: str, require_approved: bool) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    plan_path = Path(plan_path)
    if not plan_path.is_file():
        raise QueueError(f"plan not found: {plan_path}", 2)
    raw = plan_path.read_bytes()
    plan_sha = hashlib.sha256(raw).hexdigest()
    try:
        plan = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise QueueError(f"invalid plan JSON: {plan_path}: {exc}", 2) from exc
    if not isinstance(plan, dict):
        raise QueueError(f"plan must be a JSON object: {plan_path}", 2)

    gpu = plan.get("gpu")
    if isinstance(gpu, bool) or gpu != 1:
        raise QueueError(
            f"plan gpu={gpu!r} != 1; Run4 training/queue MUST only use GPU 1 ({plan_path})",
            2,
        )

    dataset = plan.get("dataset", "SYSU")
    if dataset != "SYSU":
        raise QueueError(f"Run4 queue supports only dataset SYSU (plan dataset={dataset!r})", 2)
    version = plan.get("version", "v1_tier")
    if version != "v1_tier":
        raise QueueError(f"Run4 queue expects plan version 'v1_tier' (got {version!r})", 2)
    dataset_dir = plan.get("dataset_dir") or "SYSU-CD-256"
    if not isinstance(dataset_dir, str) or "/" in dataset_dir or "\\" in dataset_dir:
        raise QueueError(f"invalid plan dataset_dir: {dataset_dir!r}", 2)

    stages = plan.get("stages")
    if not isinstance(stages, dict):
        raise QueueError(f"plan has no 'stages' object: {plan_path}", 2)
    entry = stages.get(stage)
    if not isinstance(entry, dict):
        raise QueueError(f"plan stage missing: {stage!r} (have {sorted(stages)})", 2)
    if entry.get("approved") is not True:
        if require_approved:
            raise QueueError(
                f"plan stage '{stage}' is not approved (approved={entry.get('approved')!r}); "
                "refusing to run (set approved=true only after plan approval)",
                2,
            )
        print(f"[queue] WARNING: plan stage '{stage}' is not approved (dry-run only)", file=sys.stderr)

    arms_raw = entry.get("arms")
    if not isinstance(arms_raw, list) or not arms_raw:
        raise QueueError(f"plan stage '{stage}' has no arms", 2)

    plan_seed = plan.get("seed", 42)
    arms: List[Dict[str, Any]] = []
    seen = set()
    for item in arms_raw:
        if isinstance(item, str):
            arm = item
            seed = plan_seed
            run = None
        elif isinstance(item, dict):
            arm = item.get("arm")
            seed = item.get("seed", plan_seed)
            run = item.get("run")
        else:
            raise QueueError(f"invalid arm entry in plan stage '{stage}': {item!r}", 2)
        if not isinstance(arm, str) or not arm:
            raise QueueError(f"invalid arm name in plan stage '{stage}': {item!r}", 2)
        if arm not in KNOWN_ARMS:
            raise QueueError(
                f"unknown Run4 arm in plan stage '{stage}': {arm!r} (known: {' '.join(KNOWN_ARMS)})",
                2,
            )
        if arm in seen:
            raise QueueError(f"duplicate arm in plan stage '{stage}': {arm}", 2)
        seen.add(arm)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise QueueError(f"invalid seed for arm {arm}: {seed!r}", 2)
        expected_run = f"Run4_{arm}_sysu_seed{seed}_strict"
        if run is None:
            run = expected_run
        elif run != expected_run:
            raise QueueError(
                f"plan run for arm {arm} is {run!r}, expected {expected_run!r} "
                "(must match train_one.sh run naming)",
                2,
            )
        arms.append({"arm": arm, "seed": seed, "run": run})

    meta = {
        "stage": stage,
        "dataset": dataset,
        "version": version,
        "dataset_dir": dataset_dir,
        "arms": arms,
    }
    return plan, plan_sha, meta


def build_tasks(ctx: Context) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for arm in ctx.arms:
        name = arm["arm"]
        run = arm["run"]
        tasks.append(
            {
                "id": f"train:{name}",
                "kind": "train",
                "arm": name,
                "run": run,
                "status": "pending",
                "attempts": 0,
                "pid": None,
                "started_utc": None,
                "finished_utc": None,
                "exit_code": None,
                "log": str(ctx.log_dir / f"train_{name}.log"),
                "error": None,
                "retry_at": 0,
            }
        )
        for kind in ("best", "last"):
            tasks.append(
                {
                    "id": f"diagnose:{name}:{kind}",
                    "kind": "diagnose",
                    "arm": name,
                    "run": run,
                    "diag_kind": kind,
                    "checkpoint": None,
                    "status": "pending",
                    "attempts": 0,
                    "pid": None,
                    "started_utc": None,
                    "finished_utc": None,
                    "exit_code": None,
                    "log": str(ctx.log_dir / f"diagnose_{name}_{kind}.log"),
                    "error": None,
                    "retry_at": 0,
                }
            )
    tasks.append(
        {
            "id": f"summarize:{ctx.stage}",
            "kind": "summarize",
            "arm": None,
            "run": None,
            "status": "pending",
            "attempts": 0,
            "pid": None,
            "started_utc": None,
            "finished_utc": None,
            "exit_code": None,
            "log": str(ctx.log_dir / f"summarize_{ctx.stage}.log"),
            "error": None,
            "retry_at": 0,
        }
    )
    expected = 3 * len(ctx.arms) + 1
    if len(tasks) != expected:
        raise QueueError(f"internal error: task count {len(tasks)} != {expected}", 4)
    return tasks


def new_state(ctx: Context, tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    now = utc_now()
    return {
        "schema": STATE_SCHEMA,
        "created_utc": now,
        "updated_utc": now,
        "stage": ctx.stage,
        "gpu": 1,
        "plan_sha256": ctx.plan_sha,
        "plan": str(ctx.plan_path),
        "dataset": ctx.dataset,
        "version": ctx.version,
        "dataset_dir": ctx.dataset_dir,
        "project_root": str(ctx.project_root),
        "output_root": str(ctx.output_root),
        "ckpt_root": str(ctx.ckpt_root),
        "data_root": str(ctx.data_root),
        "log_dir": str(ctx.log_dir),
        "python": ctx.python,
        "torchrun": ctx.torchrun,
        "summarize_report": str(ctx.summarize_report),
        "status": "initialized",
        "controller_pid": None,
        "controller_argv": [],
        "started_utc": None,
        "finished_utc": None,
        "max_attempts": ctx.max_attempts,
        "min_free_mib": ctx.min_free_mib,
        "poll_seconds": ctx.poll_seconds,
        "retry_delay_seconds": ctx.retry_delay_seconds,
        "base_master_port": ctx.base_master_port,
        "tasks": tasks,
    }


def validate_existing_state(
    state: Dict[str, Any],
    ctx: Context,
    expected_tasks: List[Dict[str, Any]],
) -> None:
    if state.get("schema") != STATE_SCHEMA:
        raise QueueError(
            f"unsupported state schema {state.get('schema')!r} (expected {STATE_SCHEMA!r}); "
            "refusing to reuse state",
            2,
        )
    gpu = state.get("gpu")
    if isinstance(gpu, bool) or gpu != 1:
        raise QueueError(f"state gpu={gpu!r} != 1; refusing to use state", 2)
    if state.get("stage") != ctx.stage:
        raise QueueError(
            f"state stage {state.get('stage')!r} != requested stage {ctx.stage!r}; refusing to reuse state",
            2,
        )
    if state.get("plan_sha256") != ctx.plan_sha:
        raise QueueError(
            "state plan_sha256 differs from current plan (plan frozen): "
            f"state={state.get('plan_sha256')!r} current={ctx.plan_sha!r}; refusing to run. "
            f"Move/remove {ctx.state_path} to start a fresh state.",
            2,
        )
    tasks = state.get("tasks")
    if not isinstance(tasks, list):
        raise QueueError(f"state has no task list: {ctx.state_path}", 2)
    state_ids = [t.get("id") for t in tasks if isinstance(t, dict)]
    expected_ids = [t["id"] for t in expected_tasks]
    if state_ids != expected_ids:
        raise QueueError(
            "state task list does not match the plan stage arms: "
            f"state={state_ids} expected={expected_ids}; refusing to mix states",
            2,
        )
    for task, template in zip(tasks, expected_tasks):
        for key in ("kind", "arm", "run"):
            if task.get(key) != template.get(key):
                raise QueueError(
                    f"state task {task.get('id')} field {key}={task.get(key)!r} != {template.get(key)!r}",
                    2,
                )
        if template.get("diag_kind") is not None and task.get("diag_kind") != template.get("diag_kind"):
            raise QueueError(f"state task {task.get('id')} diag_kind mismatch", 2)
        for key, default in (
            ("status", "pending"),
            ("attempts", 0),
            ("pid", None),
            ("started_utc", None),
            ("finished_utc", None),
            ("exit_code", None),
            ("log", template["log"]),
            ("error", None),
            ("retry_at", 0),
        ):
            task.setdefault(key, default)
        if template.get("kind") == "diagnose":
            task.setdefault("checkpoint", None)


# ---------------------------------------------------------------------------
# GPU1-only wait
# ---------------------------------------------------------------------------

def query_gpu_memory() -> Tuple[float, float, float]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError as exc:
        raise QueueError("nvidia-smi not found; cannot verify GPU1 memory before launch", 4) from exc
    except subprocess.TimeoutExpired as exc:
        raise QueueError("nvidia-smi timed out while querying GPU memory", 4) from exc
    if res.returncode != 0:
        raise QueueError(
            f"nvidia-smi failed rc={res.returncode}: {res.stderr.strip() or res.stdout.strip()}",
            4,
        )
    gpus: Dict[int, Tuple[float, float]] = {}
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            used = float(parts[1])
            total = float(parts[2])
        except ValueError:
            continue
        gpus[idx] = (used, total)
    if 1 not in gpus:
        raise QueueError(f"GPU index 1 not found in nvidia-smi output: {res.stdout!r}", 4)
    used, total = gpus[1]
    return used, total, total - used


def interruptible_sleep(seconds: float) -> None:
    deadline = time.time() + max(0.0, seconds)
    while True:
        if _STOP["requested"]:
            raise StopRequested()
        remaining = deadline - time.time()
        if remaining <= 0:
            return
        time.sleep(min(1.0, remaining))


def wait_for_gpu1(state: Dict[str, Any], ctx: Context, task: Dict[str, Any]) -> None:
    while True:
        if _STOP["requested"]:
            raise StopRequested()
        used, total, free = query_gpu_memory()
        if free >= ctx.min_free_mib:
            if _STOP["requested"]:
                raise StopRequested()
            qlog(
                f"GPU1 free={free:.0f}/{total:.0f} MiB >= required={ctx.min_free_mib} MiB "
                f"(used={used:.0f} MiB); launching {task['id']}"
            )
            return
        qlog(
            f"GPU1 busy: used={used:.0f} MiB free={free:.0f}/{total:.0f} MiB < "
            f"required={ctx.min_free_mib} MiB; waiting {ctx.poll_seconds:g}s for {task['id']} "
            "(Run4 waits on GPU1 and never switches to GPU0)"
        )
        state["updated_utc"] = utc_now()
        atomic_write_json(ctx.state_path, state)
        interruptible_sleep(ctx.poll_seconds)


# ---------------------------------------------------------------------------
# Commands / environment
# ---------------------------------------------------------------------------

def base_child_env(ctx: Context) -> Dict[str, str]:
    env = os.environ.copy()
    env["GPU"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PROJECT_ROOT"] = str(ctx.project_root)
    env["DATA_ROOT"] = str(ctx.data_root)
    env["OUTPUT_ROOT"] = str(ctx.output_root)
    env["CKPT_ROOT"] = str(ctx.ckpt_root)
    env["PLAN"] = str(ctx.plan_path)
    env["PY"] = ctx.python
    env["TORCHRUN"] = ctx.torchrun
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ctx.project_root) + (os.pathsep + old_pp if old_pp else "")
    return env


def resolve_train_resume(ctx: Context, task: Dict[str, Any]) -> str:
    explicit = os.environ.get("RESUME", "").strip()
    if explicit:
        if explicit not in ("none", "auto"):
            raise TaskPreflightError(f"invalid RESUME env {explicit!r} (expected none|auto)")
        return explicit
    # Fresh attempt: RESUME=none. On queue auto-retry, resume if the failed attempt
    # left run artifacts; otherwise start clean.
    attempts_so_far = int(task.get("attempts") or 0)
    if attempts_so_far <= 0:
        return "none"
    run_dir = ctx.run_dir(task["run"])
    try:
        nonempty = run_dir.is_dir() and any(run_dir.iterdir())
    except OSError:
        nonempty = False
    return "auto" if nonempty else "none"


def resolve_checkpoint(out_dir: Path, ckpt_dir: Path, kind: str) -> Path:
    summary_path = out_dir / "summary.json"
    summary: Optional[Dict[str, Any]] = None
    if summary_path.is_file():
        try:
            with open(summary_path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                summary = loaded
        except Exception:
            summary = None

    def try_summary_key(key: str) -> Optional[Path]:
        if summary is None:
            return None
        value = summary.get(key)
        if not value:
            return None
        value = str(value)
        base = os.path.basename(value)
        candidates = [
            Path(value),
            ckpt_dir / value,
            ckpt_dir / base,
            out_dir / value,
            out_dir / base,
        ]
        for cand in candidates:
            try:
                if cand.is_file():
                    return cand.resolve()
            except OSError:
                continue
        return None

    if kind == "best":
        for key in ("best_checkpoint", "best_ckpt", "best"):
            found = try_summary_key(key)
            if found is not None:
                return found
        candidates = sorted(ckpt_dir.glob("*_best_F1=*.pth"))
        if not candidates:
            candidates = sorted(ckpt_dir.glob("*best*.pth"))
        if len(candidates) == 1:
            return candidates[0].resolve()
        if len(candidates) > 1:
            raise TaskPreflightError(
                f"ambiguous best checkpoint candidates under {ckpt_dir}: "
                f"{[str(c) for c in candidates]}"
            )
        raise TaskPreflightError(
            f"cannot locate best checkpoint under {ckpt_dir} (summary={summary_path})"
        )

    if kind == "last":
        for key in ("last_checkpoint", "last_ckpt", "last"):
            found = try_summary_key(key)
            if found is not None:
                return found
        direct = ckpt_dir / "last.pth"
        if direct.is_file():
            return direct.resolve()
        candidates = sorted(ckpt_dir.glob("*_last*.pth"))
        if not candidates:
            candidates = sorted(
                p for p in ckpt_dir.glob("*last*.pth") if "best" not in p.name.lower()
            )
        if len(candidates) == 1:
            return candidates[0].resolve()
        if len(candidates) > 1:
            raise TaskPreflightError(
                f"ambiguous last checkpoint candidates under {ckpt_dir}: "
                f"{[str(c) for c in candidates]}"
            )
        raise TaskPreflightError(
            f"cannot locate last checkpoint under {ckpt_dir} (summary={summary_path})"
        )

    raise TaskPreflightError(f"unknown checkpoint kind: {kind!r}")


def prepare_command(ctx: Context, task: Dict[str, Any]) -> Tuple[List[str], Dict[str, str], Optional[str]]:
    """Return (cmd, env, cwd_or_None). Raises TaskPreflightError on unresolvable inputs."""
    kind = task["kind"]
    env = base_child_env(ctx)
    cwd = str(ctx.project_root)

    if kind == "train":
        script = ctx.project_root / "train_scripts/v1_tier/Run4/train_one.sh"
        if not script.is_file():
            raise TaskPreflightError(f"missing train script: {script}")
        arm = str(task["arm"])
        run = str(task["run"])
        seed = ctx.arm_seed(task)
        arm_idx = ctx.arm_index(arm)
        master_port = ctx.base_master_port + arm_idx
        resume = resolve_train_resume(ctx, task)
        env["RESUME"] = resume
        env["MASTER_PORT"] = str(master_port)
        cmd = ["bash", str(script), arm, str(seed)]
        return cmd, env, cwd

    if kind == "diagnose":
        run = str(task["run"])
        diag_kind = str(task.get("diag_kind") or "")
        if diag_kind not in ("best", "last"):
            raise TaskPreflightError(f"invalid diag_kind: {diag_kind!r}")
        tool = ctx.project_root / "tools/diagnose_v4.py"
        if not tool.is_file():
            raise TaskPreflightError(f"missing tool: {tool}")
        run_dir = ctx.run_dir(run)
        ckpt_dir = ctx.ckpt_dir(run)
        config = run_dir / "config.json"
        if not config.is_file():
            raise TaskPreflightError(f"run config missing (training not complete?): {config}")
        ckpt = resolve_checkpoint(run_dir, ckpt_dir, diag_kind)
        task["checkpoint"] = str(ckpt)
        out = run_dir / f"diagnostics_val_{diag_kind}.json"
        cmd = [
            ctx.python,
            str(tool),
            "--checkpoint", str(ckpt),
            "--dataset", str(ctx.dataset),
            "--run", run,
            "--split", "val",
            "--output", str(out),
            "--device", "cuda:0",
            "--config", str(config),
            "--data-root", str(ctx.data_root),
            "--output-root", str(ctx.output_root),
            "--batch-size", "8",
            "--workers", "4",
        ]
        return cmd, env, cwd

    if kind == "summarize":
        tool = ctx.project_root / "tools/summarize_v4_val.py"
        if not tool.is_file():
            raise TaskPreflightError(f"missing tool: {tool}")
        cmd = [
            ctx.python,
            str(tool),
            "--plan", str(ctx.plan_path),
            "--output-root", str(ctx.output_root),
            "--stage", ctx.stage,
            "--report", str(ctx.summarize_report),
            "--emit-stage",
        ]
        return cmd, env, cwd

    raise TaskPreflightError(f"unknown task kind: {kind!r}")


def validate_task_outputs(ctx: Context, task: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    kind = task["kind"]
    if kind == "train":
        run_dir = ctx.run_dir(str(task["run"]))
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            return False, f"train output missing summary.json: {summary_path}"
        try:
            with open(summary_path, encoding="utf-8") as fh:
                summary = json.load(fh)
        except Exception as exc:
            return False, f"invalid summary.json {summary_path}: {exc}"
        if not isinstance(summary, dict):
            return False, f"summary.json is not an object: {summary_path}"
        if not summary.get("finished"):
            return False, f"summary.json has no 'finished' field (training incomplete): {summary_path}"
        return True, None

    if kind == "diagnose":
        run = str(task["run"])
        diag_kind = str(task.get("diag_kind") or "")
        out = ctx.run_dir(run) / f"diagnostics_val_{diag_kind}.json"
        if not out.is_file():
            return False, f"diagnose output missing: {out}"
        try:
            with open(out, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            return False, f"invalid diagnose JSON {out}: {exc}"
        if not isinstance(data, dict):
            return False, f"diagnose output is not an object: {out}"
        schema = data.get("schema")
        if schema != DIAG_SCHEMA:
            return False, f"diagnose output schema={schema!r}, expected {DIAG_SCHEMA!r} ({out})"
        return True, None

    if kind == "summarize":
        report = ctx.summarize_report
        if not report.is_file():
            return False, f"summarize report missing: {report}"
        try:
            if report.stat().st_size <= 0:
                return False, f"summarize report is empty: {report}"
        except OSError as exc:
            return False, f"cannot stat summarize report {report}: {exc}"
        return True, None

    return False, f"unknown task kind: {kind!r}"


# ---------------------------------------------------------------------------
# Process execution
# ---------------------------------------------------------------------------

def start_task_process(
    cmd: List[str],
    cwd: str,
    env: Dict[str, str],
    log_path: Path,
    header: str,
) -> Tuple[subprocess.Popen, int]:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as fh:
        fh.write((header + "\n").encode("utf-8", "replace"))
        fh.flush()
        out_offset = fh.tell()
        kwargs: Dict[str, Any] = {
            "cwd": cwd,
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": fh,
            "stderr": subprocess.STDOUT,
            "close_fds": True,
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kwargs)
    return proc, out_offset


def terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, OSError):
        pass
    deadline = time.time() + 15.0
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    if proc.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def wait_task_process(proc: subprocess.Popen) -> Tuple[int, bool]:
    interrupted = False
    try:
        while proc.poll() is None:
            if _STOP["requested"]:
                interrupted = True
                terminate_process(proc)
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        interrupted = True
        terminate_process(proc)
    rc = proc.poll()
    if rc is None:
        rc = proc.wait()
    return int(rc), interrupted


def read_log_tail(path: Path, offset: int, limit: int = 4000) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
        return data.decode("utf-8", "replace")[-limit:]
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# Controller run
# ---------------------------------------------------------------------------

def recover_stale_tasks(
    state: Dict[str, Any],
    ctx: Context,
    allow_retries: bool,
) -> None:
    for task in state["tasks"]:
        if task.get("status") != "running":
            continue
        old_pid = task.get("pid")
        if pid_alive(old_pid) and old_pid != os.getpid():
            qlog(
                f"previous child pid={old_pid} of task {task['id']} is still alive; "
                "waiting for it to exit before marking it stale"
            )
            while pid_alive(old_pid):
                if _STOP["requested"]:
                    raise StopRequested()
                time.sleep(2.0)
        old_attempts = int(task.get("attempts") or 0)
        message = (
            "stale_pid: previous controller exited while task was running "
            f"(pid={old_pid})"
        )
        task["error"] = message
        task["finished_utc"] = utc_now()
        task["retry_at"] = 0
        task["exit_code"] = None
        task["pid"] = None
        if allow_retries and old_attempts < ctx.max_attempts:
            task["status"] = "pending"
            task["retry_at"] = time.time()
            qlog(f"task {task['id']} was stale (attempts={old_attempts}); scheduled retry")
        else:
            task["status"] = "failed"
            qlog(f"task {task['id']} was stale (attempts={old_attempts}); marked failed")
        state["updated_utc"] = utc_now()
        atomic_write_json(ctx.state_path, state)


def find_task(state: Dict[str, Any], task_id: str) -> Optional[Dict[str, Any]]:
    for task in state["tasks"]:
        if task.get("id") == task_id:
            return task
    return None


def print_status(state: Dict[str, Any], state_path: Path) -> None:
    tasks = state.get("tasks") or []
    counts: Dict[str, int] = {"pending": 0, "running": 0, "done": 0, "failed": 0}
    for task in tasks:
        status = task.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
    print(f"state: {state_path}")
    print(
        f"schema: {state.get('schema')}  stage: {state.get('stage')}  "
        f"gpu: {state.get('gpu')}  status: {state.get('status')}"
    )
    print(
        f"plan_sha256: {state.get('plan_sha256')}  "
        f"controller_pid: {state.get('controller_pid')}"
    )
    print(
        f"created_utc: {state.get('created_utc')}  updated_utc: {state.get('updated_utc')}  "
        f"finished_utc: {state.get('finished_utc')}"
    )
    report = state.get("summarize_report")
    if report:
        print(f"summarize_report: {report}")
    print(
        "tasks: total={} pending={} running={} done={} failed={}".format(
            len(tasks),
            counts.get("pending", 0),
            counts.get("running", 0),
            counts.get("done", 0),
            counts.get("failed", 0),
        )
    )
    header = f"{'ID':<30} {'KIND':<10} {'ARM':<10} {'STATUS':<8} {'ATT':>3} {'PID':>8} {'EXIT':>5}  {'INFO'}"
    print(header)
    print("-" * len(header))
    for task in tasks:
        info_parts: List[str] = []
        if task.get("error"):
            info_parts.append(str(task["error"]))
        if task.get("finished_utc"):
            info_parts.append(f"finished={task['finished_utc']}")
        if task.get("retry_at"):
            try:
                delta = float(task["retry_at"]) - time.time()
                if delta > 0:
                    info_parts.append(f"retry_in={delta:.0f}s")
            except (TypeError, ValueError):
                pass
        if task.get("kind") == "diagnose" and task.get("checkpoint"):
            info_parts.append(f"ckpt={Path(str(task['checkpoint'])).name}")
        info = "; ".join(info_parts)
        print(
            f"{str(task.get('id', '')):<30} {str(task.get('kind', '')):<10} "
            f"{str(task.get('arm') or '-'):<10} {str(task.get('status', '')):<8} "
            f"{int(task.get('attempts') or 0):>3} "
            f"{str(task.get('pid') if task.get('pid') is not None else '-'):>8} "
            f"{str(task.get('exit_code') if task.get('exit_code') is not None else '-'):>5}  {info}"
        )


def reset_failed(state: Dict[str, Any], state_path: Path) -> int:
    if state.get("schema") != STATE_SCHEMA:
        raise QueueError(f"unsupported state schema: {state.get('schema')!r}", 2)
    reset_ids: List[str] = []
    for task in state.get("tasks") or []:
        if task.get("status") != "failed":
            continue
        task["status"] = "pending"
        task["attempts"] = 0
        task["pid"] = None
        task["started_utc"] = None
        task["finished_utc"] = None
        task["exit_code"] = None
        task["error"] = None
        task["retry_at"] = 0
        if task.get("kind") == "diagnose":
            task["checkpoint"] = None
        reset_ids.append(str(task.get("id")))
    state["updated_utc"] = utc_now()
    if reset_ids:
        state["status"] = "reset_failed"
        state["controller_pid"] = None
        state["finished_utc"] = None
        atomic_write_json(state_path, state)
        print(f"[reset-failed] reset {len(reset_ids)} failed task(s) to pending:")
        for task_id in reset_ids:
            print(f"  - {task_id}")
    else:
        print("[reset-failed] no failed tasks; state unchanged")
    # Print resulting counts only (table omitted when nothing reset).
    tasks = state.get("tasks") or []
    counts: Dict[str, int] = {"pending": 0, "running": 0, "done": 0, "failed": 0}
    for task in tasks:
        counts[task.get("status", "unknown")] = counts.get(task.get("status", "unknown"), 0) + 1
    print(
        "tasks: total={} pending={} running={} done={} failed={}".format(
            len(tasks),
            counts.get("pending", 0),
            counts.get("running", 0),
            counts.get("done", 0),
            counts.get("failed", 0),
        )
    )
    return 0


def dry_run_report(ctx: Context, tasks: List[Dict[str, Any]], plan: Dict[str, Any], approved: bool) -> None:
    print(f"plan: {ctx.plan_path}")
    print(f"plan_sha256: {ctx.plan_sha}")
    print(f"stage: {ctx.stage} (approved={approved})  gpu: 1  dataset: {ctx.dataset}")
    print(f"project_root: {ctx.project_root}")
    print(f"output_root: {ctx.output_root}")
    print(f"ckpt_root: {ctx.ckpt_root}")
    print(f"data_root: {ctx.data_root}")
    print(f"state: {ctx.state_path}")
    print(f"log_dir: {ctx.log_dir}")
    print(f"python: {ctx.python}")
    print(f"torchrun: {ctx.torchrun}")
    print(f"summarize_report: {ctx.summarize_report}")
    print(
        f"gpu1 wait: min_free_mib={ctx.min_free_mib} poll_seconds={ctx.poll_seconds:g}; "
        f"max_attempts={ctx.max_attempts} retry_delay_seconds={ctx.retry_delay_seconds:g}"
    )
    print(f"arms ({len(ctx.arms)}): " + " ".join(a["arm"] for a in ctx.arms))
    print(f"tasks ({len(tasks)}, expected {3 * len(ctx.arms) + 1}):")
    for task in tasks:
        extra = ""
        if task["kind"] == "train":
            arm_idx = ctx.arm_index(task["arm"])
            extra = f" master_port={ctx.base_master_port + arm_idx}"
        elif task["kind"] == "diagnose":
            extra = f" diag_kind={task.get('diag_kind')}"
        print(f"  - {task['id']}  kind={task['kind']}  log={task['log']}{extra}")
    print("dry-run: no state/log files written, nothing executed")


def run_controller(args: argparse.Namespace) -> int:
    if isinstance(args.gpu, bool) or args.gpu != 1:
        print(
            f"Run4 queue only uses GPU 1 (--gpu must be 1); refusing --gpu={args.gpu}",
            file=sys.stderr,
        )
        return 2
    incoming_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if incoming_cvd is not None and incoming_cvd != "1":
        print(
            "Run4 queue only uses GPU 1 (CUDA_VISIBLE_DEVICES=1); "
            f"refusing CUDA_VISIBLE_DEVICES={incoming_cvd}",
            file=sys.stderr,
        )
        return 2
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["GPU"] = "1"

    if isinstance(args.max_attempts, bool) or args.max_attempts < 1:
        print(f"--max-attempts must be >= 1 (got {args.max_attempts})", file=sys.stderr)
        return 2
    if args.min_free_mib < 0:
        print(f"--min-free-mib must be >= 0 (got {args.min_free_mib})", file=sys.stderr)
        return 2
    if args.poll_seconds <= 0:
        print(f"--poll-seconds must be > 0 (got {args.poll_seconds})", file=sys.stderr)
        return 2
    if args.retry_delay_seconds < 0:
        print(f"--retry-delay-seconds must be >= 0 (got {args.retry_delay_seconds})", file=sys.stderr)
        return 2

    explicit_resume = os.environ.get("RESUME", "").strip()
    if explicit_resume and explicit_resume not in ("none", "auto"):
        print(f"RESUME must be none or auto (got {explicit_resume!r})", file=sys.stderr)
        return 2

    plan_path = Path(args.plan).expanduser().resolve()
    project_root = Path(args.project_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    ckpt_root = Path(args.ckpt_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    state_path = Path(args.state).expanduser().resolve()
    log_dir = Path(args.log_dir).expanduser().resolve()

    if not project_root.is_dir():
        raise QueueError(f"project_root not found: {project_root}", 2)

    require_approved = not args.dry_run
    plan, plan_sha, meta = parse_plan(plan_path, args.stage, require_approved)
    approved = bool(((plan.get("stages") or {}).get(args.stage) or {}).get("approved") is True)

    ctx = Context(
        plan_path=plan_path,
        plan_sha=plan_sha,
        stage=meta["stage"],
        dataset=meta["dataset"],
        version=meta["version"],
        dataset_dir=meta["dataset_dir"],
        project_root=project_root,
        output_root=output_root,
        ckpt_root=ckpt_root,
        data_root=data_root,
        state_path=state_path,
        log_dir=log_dir,
        python=args.python,
        torchrun=args.torchrun,
        summarize_report=output_root / meta["version"] / f"Run4_{meta['stage']}_report.json",
        arms=meta["arms"],
        max_attempts=int(args.max_attempts),
        min_free_mib=int(args.min_free_mib),
        poll_seconds=float(args.poll_seconds),
        retry_delay_seconds=float(args.retry_delay_seconds),
        base_master_port=int(args.base_master_port),
    )
    expected_tasks = build_tasks(ctx)

    if args.dry_run:
        dry_run_report(ctx, expected_tasks, plan, approved)
        return 0

    # Preflight binaries (server env paths).
    if not os.path.isfile(ctx.python):
        raise QueueError(f"python interpreter not found: {ctx.python}", 4)
    if not os.path.isfile(ctx.torchrun):
        raise QueueError(f"torchrun not found: {ctx.torchrun}", 4)

    state_existed = state_path.is_file()
    if state_existed:
        state = load_json_file(state_path, "state")
        validate_existing_state(state, ctx, expected_tasks)
        if state.get("status") == "running":
            old_controller_pid = state.get("controller_pid")
            if (
                isinstance(old_controller_pid, int)
                and not isinstance(old_controller_pid, bool)
                and old_controller_pid != os.getpid()
                and pid_alive(old_controller_pid)
            ):
                raise QueueError(
                    f"another queue controller is running (pid={old_controller_pid}); "
                    "refusing duplicate controller",
                    3,
                )
    else:
        state = new_state(ctx, expected_tasks)

    allow_retries = not args.once
    state["status"] = "running"
    state["controller_pid"] = os.getpid()
    state["controller_argv"] = list(sys.argv)
    state["started_utc"] = state.get("started_utc") or utc_now()
    state["finished_utc"] = None
    state["updated_utc"] = utc_now()
    state["max_attempts"] = ctx.max_attempts
    state["min_free_mib"] = ctx.min_free_mib
    state["poll_seconds"] = ctx.poll_seconds
    state["retry_delay_seconds"] = ctx.retry_delay_seconds
    state["summarize_report"] = str(ctx.summarize_report)
    state["log_dir"] = str(ctx.log_dir)
    state["python"] = ctx.python
    state["torchrun"] = ctx.torchrun
    state["error"] = None

    log_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(state_path, state)
    qlog(
        f"controller started pid={os.getpid()} stage={ctx.stage} gpu=1 "
        f"plan_sha256={ctx.plan_sha} state={state_path} once={args.once}"
    )
    if state_existed:
        qlog("reusing existing state (plan sha matches)")

    try:
        recover_stale_tasks(state, ctx, allow_retries)
        for task in state["tasks"]:
            while True:
                if _STOP["requested"]:
                    raise StopRequested()
                status = task.get("status")
                if status == "done":
                    break
                if status == "failed":
                    break
                if status == "running":
                    raise QueueError(
                        f"task {task.get('id')} is unexpectedly still marked running", 4
                    )

                if task["kind"] == "diagnose":
                    dep = find_task(state, f"train:{task['arm']}")
                    dep_status = dep.get("status") if dep else "missing"
                    if dep_status != "done":
                        task["status"] = "failed"
                        task["error"] = (
                            f"dependency train:{task['arm']} is not done (status={dep_status})"
                        )
                        task["finished_utc"] = utc_now()
                        task["pid"] = None
                        task["retry_at"] = 0
                        state["updated_utc"] = utc_now()
                        atomic_write_json(ctx.state_path, state)
                        qlog(f"task {task['id']} FAILED: {task['error']}")
                        break

                retry_at = float(task.get("retry_at") or 0)
                if retry_at > time.time():
                    remaining = retry_at - time.time()
                    qlog(
                        f"waiting {remaining:.1f}s before retry of {task['id']} "
                        f"(attempts={task.get('attempts', 0)}/{ctx.max_attempts})"
                    )
                    interruptible_sleep(remaining)
                    continue

                if task["kind"] in ("train", "diagnose"):
                    wait_for_gpu1(state, ctx, task)

                try:
                    cmd, env, cwd = prepare_command(ctx, task)
                except TaskPreflightError as exc:
                    task["status"] = "failed"
                    task["error"] = f"preflight: {exc}"
                    task["finished_utc"] = utc_now()
                    task["pid"] = None
                    task["retry_at"] = 0
                    state["updated_utc"] = utc_now()
                    atomic_write_json(ctx.state_path, state)
                    qlog(f"task {task['id']} FAILED (preflight): {exc}")
                    break

                task["attempts"] = int(task.get("attempts") or 0) + 1
                task["status"] = "running"
                task["started_utc"] = utc_now()
                task["finished_utc"] = None
                task["exit_code"] = None
                task["error"] = None
                task["retry_at"] = 0
                state["updated_utc"] = utc_now()
                atomic_write_json(ctx.state_path, state)

                log_path = Path(str(task["log"]))
                cmd_line = " ".join(shlex.quote(part) for part in cmd)
                header = (
                    f"===== [queue] {utc_now()} task={task['id']} "
                    f"attempt={task['attempts']}/{ctx.max_attempts} cmd={cmd_line} ====="
                )
                qlog(
                    f"launch task={task['id']} attempt={task['attempts']}/{ctx.max_attempts} "
                    f"log={log_path} cmd={cmd_line}"
                )
                proc, out_offset = start_task_process(cmd, cwd, env, log_path, header)
                task["pid"] = proc.pid
                state["updated_utc"] = utc_now()
                atomic_write_json(ctx.state_path, state)

                rc, interrupted = wait_task_process(proc)
                task["pid"] = proc.pid
                task["exit_code"] = rc
                task["finished_utc"] = utc_now()
                if task["kind"] == "summarize":
                    task["stdout_tail"] = read_log_tail(log_path, out_offset)
                state["updated_utc"] = utc_now()
                atomic_write_json(ctx.state_path, state)

                if interrupted:
                    task["status"] = "failed"
                    task["error"] = "interrupted by signal (child terminated); use reset-failed to retry"
                    task["retry_at"] = 0
                    state["updated_utc"] = utc_now()
                    atomic_write_json(ctx.state_path, state)
                    qlog(f"task {task['id']} INTERRUPTED (rc={rc}); child terminated")
                    raise StopRequested()

                error: Optional[str] = None
                if rc != 0:
                    error = f"exit code {rc}"
                else:
                    ok, verr = validate_task_outputs(ctx, task)
                    if not ok:
                        error = verr

                if error is None:
                    task["status"] = "done"
                    task["error"] = None
                    task["retry_at"] = 0
                    state["updated_utc"] = utc_now()
                    atomic_write_json(ctx.state_path, state)
                    qlog(f"task {task['id']} done rc=0")
                    break

                task["error"] = error
                if allow_retries and int(task["attempts"]) < ctx.max_attempts:
                    task["status"] = "pending"
                    task["retry_at"] = time.time() + ctx.retry_delay_seconds
                    state["updated_utc"] = utc_now()
                    atomic_write_json(ctx.state_path, state)
                    qlog(
                        f"task {task['id']} attempt {task['attempts']}/{ctx.max_attempts} "
                        f"failed: {error}; retry in {ctx.retry_delay_seconds:g}s"
                    )
                else:
                    task["status"] = "failed"
                    task["retry_at"] = 0
                    state["updated_utc"] = utc_now()
                    atomic_write_json(ctx.state_path, state)
                    qlog(
                        f"task {task['id']} FAILED after {task['attempts']} attempt(s): {error}"
                    )
                    break

        # Loop finished without interruption.
        any_failed = any(t.get("status") == "failed" for t in state["tasks"])
        not_done = [t["id"] for t in state["tasks"] if t.get("status") != "done"]
        state["status"] = "finished_with_failures" if any_failed else "finished"
        state["finished_utc"] = utc_now()
        state["updated_utc"] = utc_now()
        atomic_write_json(ctx.state_path, state)
        done_n = sum(1 for t in state["tasks"] if t.get("status") == "done")
        failed_n = sum(1 for t in state["tasks"] if t.get("status") == "failed")
        qlog(
            f"queue finished status={state['status']} done={done_n} failed={failed_n} "
            f"total={len(state['tasks'])}"
        )
        if not_done:
            qlog("non-done tasks: " + ", ".join(not_done))
        if any_failed:
            qlog(
                "some tasks failed; inspect logs and use "
                f"'{sys.executable} {Path(__file__).name} reset-failed --state {state_path}' after fixing"
            )
            return 1
        return 0

    except StopRequested:
        state["status"] = "stopped"
        state["finished_utc"] = utc_now()
        state["updated_utc"] = utc_now()
        try:
            atomic_write_json(ctx.state_path, state)
        except Exception:
            pass
        qlog(
            f"controller stopped by signal (signum={_STOP.get('signal')}); state preserved at {ctx.state_path}"
        )
        return 130
    except QueueError as exc:
        state["status"] = "error"
        state["error"] = str(exc)
        state["finished_utc"] = utc_now()
        state["updated_utc"] = utc_now()
        try:
            atomic_write_json(ctx.state_path, state)
        except Exception:
            pass
        qlog(f"controller ERROR: {exc}")
        return exc.exit_code
    except KeyboardInterrupt:
        state["status"] = "stopped"
        state["finished_utc"] = utc_now()
        state["updated_utc"] = utc_now()
        try:
            atomic_write_json(ctx.state_path, state)
        except Exception:
            pass
        qlog("controller interrupted by KeyboardInterrupt; state preserved")
        return 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run4 GPU1-only sequential queue controller (train -> diagnose best/last -> summarize).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="create/reuse state and run pending Run4 tasks on GPU1")
    run_p.add_argument("--plan", required=True, help="Run4_plan.json (read-only, sha frozen in state)")
    run_p.add_argument("--project-root", required=True)
    run_p.add_argument("--output-root", required=True, help="parent tier output root (e.g. /home/yqwang/outputs/TIER-CD)")
    run_p.add_argument("--ckpt-root", required=True)
    run_p.add_argument("--data-root", required=True)
    run_p.add_argument("--stage", default="screen")
    run_p.add_argument("--gpu", type=int, default=1, help="must be 1 (GPU0/other GPUs are refused)")
    run_p.add_argument("--state", required=True, help="queue state JSON path")
    run_p.add_argument("--log-dir", required=True, help="per-task log directory")
    run_p.add_argument("--python", default=DEFAULT_PYTHON)
    run_p.add_argument("--torchrun", default=DEFAULT_TORCHRUN)
    run_p.add_argument("--min-free-mib", type=int, default=12000, help="required free memory on GPU1")
    run_p.add_argument("--poll-seconds", type=float, default=120.0, help="GPU1 busy wait poll interval")
    run_p.add_argument("--max-attempts", type=int, default=2, help="attempts per task including first")
    run_p.add_argument("--retry-delay-seconds", type=float, default=30.0)
    run_p.add_argument("--base-master-port", type=int, default=29701, help="first arm uses this port")
    run_p.add_argument("--once", action="store_true", help="single pass: no automatic retries")
    run_p.add_argument("--dry-run", action="store_true", help="validate plan and print tasks; no execution/state writes")

    status_p = sub.add_parser("status", help="print queue state summary and task table")
    status_p.add_argument("--state", required=True)

    reset_p = sub.add_parser("reset-failed", help="reset failed tasks to pending (keeps done tasks untouched)")
    reset_p.add_argument("--state", required=True)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            signal.signal(signal.SIGINT, _signal_handler)
            signal.signal(signal.SIGTERM, _signal_handler)
            return run_controller(args)

        if args.command == "status":
            state_path = Path(args.state).expanduser().resolve()
            state = load_json_file(state_path, "state")
            print_status(state, state_path)
            return 0

        if args.command == "reset-failed":
            state_path = Path(args.state).expanduser().resolve()
            state = load_json_file(state_path, "state")
            return reset_failed(state, state_path)

        parser.print_help()
        return 2
    except QueueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
