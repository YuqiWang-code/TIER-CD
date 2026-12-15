#!/usr/bin/env python3
"""GPU1-only queue controller for the TIER-CD Run3 screen (and Run2 diagnostics).

Contract highlights
-------------------
* Physical GPU1 only: the controller refuses ``--gpu != 1``, refuses to start
  when ``CUDA_VISIBLE_DEVICES`` is not exactly ``"1"``, never queries GPU0, and
  exports ``CUDA_VISIBLE_DEVICES=1`` to every child.
* Single controller: exclusive non-blocking flock on
  ``<queue-dir>/controller.lock``.
* Mutual exclusion with manual scripts: the controller holds a shared flock on
  ``$TIERCD_LOCK_DIR/gpu1.lock`` for its whole lifetime.  Regular scripts take
  the exclusive lock; queue children are allowed to skip it only because the
  controller exports ``QUEUE_ALLOW_CONCURRENT=1`` together with
  ``TIERCD_QUEUE_DIR`` and ``TIERCD_QUEUE_TASK`` (validated by
  ``train_scripts/v1_tier/Run3/common.sh``).
* Memory-aware scheduling: two consecutive nvidia-smi samples (>= sample
  seconds apart) must agree, and free_mib must cover
  ``reserve + running_headroom + 1.25 * expected peak`` of the new task(s).
* SIGTERM/SIGINT stop launching new tasks and wait for already running
  children; they never kill a training process.
* The pure scheduling helpers are unit-tested by ``--self-test`` (no GPU, no
  repo data needed; safe on Windows for local validation).

Tasks launched (in priority order)
----------------------------------
1. ``run2_diag``: finish Run2 screen diagnostics (B/I2/E2, best+last) and emit
   ``Run2_screen_report.json``.  Existing 692-byte style error stubs are moved
   (never deleted) under ``<out>/Run2_artifacts/quarantine/``.
2. ``run3_smoke``: ``bash train_scripts/v1_tier/Run3/smoke.sh``.
3. ``run3_peak``: ``python tools/smoke_run3.py --peak --output <queue-dir>/peak_probe.json``
   (after smoke); observed peaks feed ``peak_estimates.json``.
4. Screen arms registered in the approved Run3 screen stage (pre-registered
   order B, I3_ARCH, E3_WEIGHT, I3, E3 on SYSU seed42) via the Run3
   ``train_one.sh`` + ``diagnose_one.sh`` scripts (after smoke).
5. ``run3_screen_report``: emit ``Run3_screen_report.json`` after all screen arm
   tasks reached a terminal state (after smoke).

Exit codes: 0 controller finished all tasks (or stopped gracefully), 1 finished
with failures/skipped tasks or lock busy, 2 configuration/contract error.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows local validation
    fcntl = None  # type: ignore[assignment]


VERSION = "v1_tier"
ROUND = "Run3"
ROUND2 = "Run2"
PROTOCOL = "strict"

KNOWN_ARMS = (
    "B",
    "I3_ARCH",
    "I3",
    "I3_NOPRED",
    "I3_NOINTERV",
    "I3_MATCH",
    "E3_WEIGHT",
    "E3",
    "E3_NOCF",
    "E3_MATCH",
    "IE3",
)
SCREEN_ARM_ORDER = ("B", "I3_ARCH", "E3_WEIGHT", "I3", "E3")
RUN2_ARMS = ("B", "I2", "E2")
RUN2_SCREEN_ORDER = ("B", "I2", "E2")

DATASETS = {
    "SYSU": "SYSU-CD-256",
    "LEVIR": "LEVIR-CD-256",
    "WHU": "WHU-CD-256",
    "CDD": "CDD-CD-256",
}

_DS_ALIASES: Dict[str, str] = {}
for _key, _canon in DATASETS.items():
    for _alias in (
        _key,
        _canon,
        _canon.replace("-256", ""),
        _canon.replace("-CD-256", ""),
        _key + "-CD-256",
        _key + "-CD",
    ):
        _DS_ALIASES[re.sub(r"[^a-z0-9]+", "-", _alias.lower()).strip("-")] = _key

# Conservative default peak_reserved_mb estimates (MiB).
ARM_PEAK_DEFAULTS = {
    "B": 4096.0,
    "I3_ARCH": 4096.0,
    "E3_WEIGHT": 4096.0,
    "I3": 6144.0,
    "E3": 6144.0,
    "IE3": 6144.0,
    "I3_NOPRED": 6144.0,
    "I3_NOINTERV": 6144.0,
    "I3_MATCH": 6144.0,
    "E3_MATCH": 6144.0,
    "E3_NOCF": 6144.0,
}
KIND_PEAK_DEFAULTS = {
    "run2_diag": 4096.0,
    "smoke": 4096.0,
    "peak": 4096.0,
    "report": 512.0,
}
DEFAULT_PEAK_MIB_FALLBACK = 4096.0
MIN_RESERVE_MIB = 4096.0
RESERVE_FRACTION = 0.10
PEAK_HEADROOM_FACTOR = 1.25
TERMINAL_STATUSES = ("done", "failed", "skipped")
PEAK_RE = re.compile(r"peak_reserved_mb\s*=\s*([0-9]+(?:\.[0-9]+)?)")


class QueueError(Exception):
    """Configuration/contract error (non-retryable controller failure)."""


class LockBusyError(QueueError):
    """A required lock is held by another process."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def atomic_write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, str(path))
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def load_json_file(path: Path) -> Any:
    path = Path(path)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError as exc:
        raise QueueError(f"required JSON file not found: {path}") from exc
    except Exception as exc:  # noqa: BLE001
        raise QueueError(f"failed to parse JSON {path}: {exc}") from exc


def normalize_dataset(value: Any) -> str:
    if value is None:
        raise QueueError("dataset is missing")
    text = str(value).strip()
    if not text:
        raise QueueError("dataset is empty")
    alias = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    key = _DS_ALIASES.get(alias)
    if key is not None:
        return key
    up = text.upper()
    if up in DATASETS:
        return up
    raise QueueError(
        "unknown dataset %r (expected SYSU/CDD/LEVIR/WHU or canonical *-CD-256)" % (value,)
    )


def make_run_name(arm: str, ds_key: str, seed: int, round_name: str = ROUND) -> str:
    ds_key = normalize_dataset(ds_key)
    return "Run%s_%s_%s_seed%d_strict" % (
        round_name.replace("Run", ""),
        arm,
        ds_key.lower(),
        int(seed),
    )


def tier_and_summary_roots(output_root: Any) -> Tuple[Path, Path]:
    """Map queue --output-root to (tier_root, summarize --output-root).

    queue_gpu1.sh passes ``$OUTROOT/v1_tier``; summarize tools take
    ``$OUTROOT`` and append ``v1_tier`` themselves.
    """
    p = Path(str(output_root))
    if p.name == VERSION:
        return p, p.parent
    return p / VERSION, p


def unique_path(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for i in range(1, 100000):
        cand = path.with_name("%s.%d%s" % (stem, i, suffix))
        if not cand.exists():
            return cand
    raise QueueError("cannot find a unique quarantine path for %s" % path)


# ---------------------------------------------------------------------------
# GPU / process sampling helpers (GPU1 only; never query index 0)
# ---------------------------------------------------------------------------
def parse_nvidia_smi_mem(text: Any) -> Optional[Dict[str, float]]:
    if not isinstance(text, str):
        return None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) != 3:
        return None
    try:
        total, used, free = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None
    if total <= 0 or used < 0 or free < 0:
        return None
    return {"total": total, "used": used, "free": free}


def parse_compute_apps(text: Any) -> List[Dict[str, float]]:
    apps: List[Dict[str, float]] = []
    if not isinstance(text, str):
        return apps
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            used = float(parts[1])
        except (TypeError, ValueError):
            continue
        apps.append({"pid": pid, "used_mib": used})
    return apps


def parse_ps_tree(text: Any) -> Dict[int, List[int]]:
    children: Dict[int, List[int]] = {}
    if not isinstance(text, str):
        return children
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except (TypeError, ValueError):
            continue
        children.setdefault(ppid, []).append(pid)
    return children


def collect_descendants(root_pid: Any, children: Dict[int, List[int]]) -> set:
    try:
        root = int(root_pid)
    except (TypeError, ValueError):
        return set()
    seen = set()
    stack = [root]
    while stack:
        cur = stack.pop()
        for child in children.get(cur, []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


def compute_task_measured_mib(
    task_pid: Any,
    compute_apps: Optional[Sequence[Dict[str, Any]]],
    ps_tree: Optional[Dict[int, List[int]]],
) -> Optional[float]:
    """Sum GPU memory of compute-app PIDs in the task's process tree.

    Returns None when the task PID/tree has no visible compute app (measurement
    unknown) so the scheduler reserves the full expected peak for it.
    """
    if task_pid is None or compute_apps is None:
        return None
    try:
        root = int(task_pid)
    except (TypeError, ValueError):
        return None
    pids = {root} | collect_descendants(root, ps_tree or {})
    total = 0.0
    found = False
    for app in compute_apps:
        if not isinstance(app, dict):
            continue
        try:
            pid = int(app.get("pid"))
            used = float(app.get("used_mib"))
        except (TypeError, ValueError):
            continue
        if pid in pids:
            total += used
            found = True
    if not found:
        return None
    return total


def query_gpu_mem(gpu: int) -> Dict[str, float]:
    cmd = [
        "nvidia-smi",
        "-i",
        str(int(gpu)),
        "--query-gpu=memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except (OSError, subprocess.SubprocessError) as exc:
        raise QueueError("nvidia-smi memory query failed: %s" % exc) from exc
    if cp.returncode != 0:
        raise QueueError(
            "nvidia-smi memory query failed rc=%s: %s"
            % (cp.returncode, (cp.stderr or cp.stdout or "").strip())
        )
    mem = parse_nvidia_smi_mem(cp.stdout)
    if mem is None:
        raise QueueError("could not parse nvidia-smi memory output: %r" % (cp.stdout,))
    return mem


def query_compute_apps(gpu: int) -> List[Dict[str, float]]:
    cmd = [
        "nvidia-smi",
        "-i",
        str(int(gpu)),
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except (OSError, subprocess.SubprocessError) as exc:
        raise QueueError("nvidia-smi compute-apps query failed: %s" % exc) from exc
    if cp.returncode != 0:
        raise QueueError(
            "nvidia-smi compute-apps query failed rc=%s: %s"
            % (cp.returncode, (cp.stderr or cp.stdout or "").strip())
        )
    return parse_compute_apps(cp.stdout)


def read_ps_tree() -> Dict[int, List[int]]:
    try:
        cp = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise QueueError("ps process tree query failed: %s" % exc) from exc
    if cp.returncode != 0:
        raise QueueError("ps process tree query failed rc=%s" % cp.returncode)
    return parse_ps_tree(cp.stdout)


def verify_gpu_index(gpu: int) -> None:
    cmd = [
        "nvidia-smi",
        "-i",
        str(int(gpu)),
        "--query-gpu=index",
        "--format=csv,noheader",
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except (OSError, subprocess.SubprocessError) as exc:
        raise QueueError("nvidia-smi GPU index check failed: %s" % exc) from exc
    if cp.returncode != 0:
        raise QueueError(
            "GPU %d is not available (nvidia-smi -i %d failed): %s"
            % (gpu, gpu, (cp.stderr or cp.stdout or "").strip())
        )
    lines = [ln.strip() for ln in (cp.stdout or "").splitlines() if ln.strip()]
    if str(int(gpu)) not in lines:
        raise QueueError("GPU index %d not reported by nvidia-smi (%r)" % (gpu, cp.stdout))


# ---------------------------------------------------------------------------
# Pure scheduler core
# ---------------------------------------------------------------------------
def compute_reserve_mib(total_mib: float) -> int:
    total_mib = float(total_mib)
    return max(
        int(MIN_RESERVE_MIB),
        int(math.ceil(RESERVE_FRACTION * total_mib - 1e-9)),
    )


def requested_demand_mib(expected_mib: float) -> int:
    return int(math.ceil(PEAK_HEADROOM_FACTOR * float(expected_mib) - 1e-9))


def consistent_samples(s1: Dict[str, float], s2: Dict[str, float]) -> bool:
    try:
        total1 = float(s1["total"])
        total2 = float(s2["total"])
        free1 = float(s1["free"])
        free2 = float(s2["free"])
        used1 = float(s1["used"])
        used2 = float(s2["used"])
    except (KeyError, TypeError, ValueError):
        return False
    if abs(total1 - total2) > 1e-6:
        return False
    tol = max(512.0, math.ceil(0.05 * total1))
    return abs(free1 - free2) <= tol and abs(used1 - used2) <= tol


def decide_starts(
    ready_tasks: Sequence[Dict[str, Any]],
    running_tasks: Sequence[Dict[str, Any]],
    free_mib: float,
    total_mib: float,
    max_jobs: int,
    consistent: bool = True,
) -> List[str]:
    """Return task ids to launch in the given (priority) order.

    running headroom = expected if measured is unknown else max(0, expected - measured).
    budget = free - reserve - sum(running headroom); each new task needs
    ceil(1.25 * expected).  At most max_jobs - len(running) new tasks.
    """
    if not consistent:
        return []
    try:
        total_val = float(total_mib)
        free_val = float(free_mib)
    except (TypeError, ValueError):
        return []
    if total_val <= 0:
        return []
    reserve = compute_reserve_mib(total_val)
    running = list(running_tasks or [])
    used = 0.0
    for task in running:
        try:
            expected = float(task.get("expected_mib", DEFAULT_PEAK_MIB_FALLBACK))
        except (TypeError, ValueError):
            expected = DEFAULT_PEAK_MIB_FALLBACK
        measured = task.get("measured_mib")
        if measured is None:
            used += max(0.0, expected)
        else:
            try:
                measured_val = float(measured)
            except (TypeError, ValueError):
                used += max(0.0, expected)
            else:
                used += max(0.0, expected - measured_val)
    budget = free_val - reserve - used
    if budget <= 0:
        return []
    max_jobs_val = int(max_jobs)
    if max_jobs_val <= 0:
        return []
    count = len(running)
    starts: List[str] = []
    for task in ready_tasks or []:
        if count >= max_jobs_val:
            break
        try:
            expected = float(task.get("expected_mib", DEFAULT_PEAK_MIB_FALLBACK))
        except (TypeError, ValueError):
            expected = DEFAULT_PEAK_MIB_FALLBACK
        demand = requested_demand_mib(expected)
        if demand <= budget:
            starts.append(str(task.get("id")))
            budget -= demand
            count += 1
    return starts


def task_readiness(task: Dict[str, Any], states: Dict[str, Dict[str, Any]]) -> str:
    """Return 'ready', 'wait' or 'blocked' for a pending task."""
    deps = list(task.get("deps") or [])
    if not deps:
        return "ready"
    statuses: List[str] = []
    for dep in deps:
        ent = states.get(dep)
        statuses.append(ent.get("status", "pending") if isinstance(ent, dict) else "pending")
    if task.get("dep_mode", "ok") == "terminal":
        return "ready" if all(s in TERMINAL_STATUSES for s in statuses) else "wait"
    if any(s in ("failed", "skipped") for s in statuses):
        return "blocked"
    if all(s == "done" for s in statuses):
        return "ready"
    return "wait"


def select_ready_tasks(
    tasks: Sequence[Dict[str, Any]],
    states: Dict[str, Dict[str, Any]],
    now: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Pending tasks whose deps are satisfied and retry delay elapsed (priority order)."""
    if now is None:
        now = time.time()
    candidates: List[Tuple[float, int, Dict[str, Any]]] = []
    for idx, task in enumerate(tasks):
        ent = states.get(task["id"])
        if not isinstance(ent, dict) or ent.get("status") != "pending":
            continue
        if task_readiness(task, states) != "ready":
            continue
        try:
            next_retry = float(ent.get("next_retry") or 0.0)
        except (TypeError, ValueError):
            next_retry = 0.0
        if next_retry > float(now):
            continue
        if task.get("kind") in KNOWN_ARMS:
            attempts = int(ent.get("attempts") or 0)
            if attempts >= int(task.get("max_attempts") or 1):
                continue
        try:
            priority = float(task.get("priority", 0.0))
        except (TypeError, ValueError):
            priority = 0.0
        candidates.append((priority, idx, task))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in candidates]


# ---------------------------------------------------------------------------
# Peak estimate store
# ---------------------------------------------------------------------------
def default_peaks_store() -> Dict[str, Any]:
    defaults: Dict[str, float] = dict(KIND_PEAK_DEFAULTS)
    defaults.update(ARM_PEAK_DEFAULTS)
    return {
        "version": 1,
        "units": "MiB",
        "defaults": defaults,
        "observed": {},
        "updated_at": now_iso(),
        "note": "Conservative expected peak_reserved_mb; observed max is auto-updated from "
        "peak_probe.json and arm train logs/summary.json. expected=max(default, observed).",
    }


def load_or_init_peaks(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                defaults: Dict[str, float] = dict(KIND_PEAK_DEFAULTS)
                defaults.update(ARM_PEAK_DEFAULTS)
                file_defaults = data.get("defaults")
                if isinstance(file_defaults, dict):
                    for k, v in file_defaults.items():
                        try:
                            val = float(v)
                        except (TypeError, ValueError):
                            continue
                        if val > 0:
                            defaults[str(k)] = val
                observed: Dict[str, float] = {}
                raw_obs = data.get("observed")
                if isinstance(raw_obs, dict):
                    for k, v in raw_obs.items():
                        try:
                            val = float(v)
                        except (TypeError, ValueError):
                            continue
                        if val > 0 and math.isfinite(val):
                            observed[str(k)] = val
                store = {
                    "version": 1,
                    "units": "MiB",
                    "defaults": defaults,
                    "observed": observed,
                    "updated_at": data.get("updated_at") or now_iso(),
                }
                return store
            raise ValueError("peak store is not an object")
        except Exception:  # noqa: BLE001 - preserve corrupted evidence, re-init
            try:
                backup = unique_path(path.with_name(path.name + ".bad_" + timestamp()))
                os.replace(str(path), str(backup))
            except OSError:
                pass
    store = default_peaks_store()
    atomic_write_json(path, store)
    return store


def peak_expected_mib(peaks: Dict[str, Any], kind: str) -> int:
    defaults = peaks.get("defaults") if isinstance(peaks, dict) else None
    base = DEFAULT_PEAK_MIB_FALLBACK
    if isinstance(defaults, dict) and kind in defaults:
        try:
            val = float(defaults[kind])
        except (TypeError, ValueError):
            val = DEFAULT_PEAK_MIB_FALLBACK
        if val > 0:
            base = val
    observed = peaks.get("observed") if isinstance(peaks, dict) else None
    if isinstance(observed, dict) and kind in observed:
        try:
            obs = float(observed[kind])
        except (TypeError, ValueError):
            obs = 0.0
        if obs > 0 and math.isfinite(obs):
            base = max(base, obs)
    return int(math.ceil(base))


def record_observed_peak(peaks: Dict[str, Any], kind: str, value_mib: Any) -> bool:
    if value_mib is None:
        return False
    try:
        val = float(value_mib)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(val) or val <= 0:
        return False
    observed = peaks.setdefault("observed", {})
    if not isinstance(observed, dict):
        observed = {}
        peaks["observed"] = observed
    prev = observed.get(kind)
    try:
        prev_val = float(prev) if prev is not None else 0.0
    except (TypeError, ValueError):
        prev_val = 0.0
    if prev_val >= val:
        return False
    observed[kind] = round(val, 3)
    peaks["updated_at"] = now_iso()
    return True


def parse_peak_reserved_from_log(text: Any) -> Optional[float]:
    if not isinstance(text, str):
        return None
    vals = []
    for m in PEAK_RE.finditer(text):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            continue
    return max(vals) if vals else None


def parse_peak_reserved_from_summary(summary: Any) -> Optional[float]:
    if not isinstance(summary, dict):
        return None
    val = summary.get("peak_reserved_mb")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if val <= 0 or not math.isfinite(float(val)):
        return None
    return float(val)


def update_peaks_from_probe(peaks: Dict[str, Any], probe_path: Path) -> List[Tuple[str, float]]:
    probe_path = Path(probe_path)
    if not probe_path.is_file():
        return []
    data = load_json_file(probe_path)
    arms = data.get("arms") if isinstance(data, dict) else None
    if not isinstance(arms, dict):
        return []
    changes: List[Tuple[str, float]] = []
    for arm, info in arms.items():
        if arm not in KNOWN_ARMS or not isinstance(info, dict):
            continue
        val = info.get("peak_reserved_mb")
        if record_observed_peak(peaks, arm, val):
            changes.append((arm, float(val)))
    return changes


# ---------------------------------------------------------------------------
# Error-stub detection / quarantine (evidence is moved, never deleted)
# ---------------------------------------------------------------------------
def is_error_stub_file(path: Path) -> bool:
    """Heuristic for the small (<2 KiB) failure stubs emitted by diagnose tools."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError:
        return False
    if len(raw) == 0:
        return True
    if len(raw) >= 2048:
        return False
    text = raw.decode("utf-8", errors="replace")
    low = text.lower()
    try:
        data = json.loads(text)
    except Exception:
        return ("error" in low) or ("traceback" in low)
    if not isinstance(data, dict):
        return False
    if any(k in data for k in ("epochs", "main", "checkpoint")):
        return False
    if any(k in data for k in ("error", "errors", "traceback")):
        return True
    return "traceback" in low


def quarantine_invalid_diagnostic(
    path: Path,
    out_dir: Path,
    kind: str,
    round_name: str,
    log_fn: Any = None,
) -> Optional[Path]:
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        size = -1
    stub = is_error_stub_file(path)
    if stub:
        name = "diagnostics_val_%s_stub_%sB.json" % (kind, size)
    else:
        name = "diagnostics_val_%s_invalid_%s.json" % (kind, timestamp())
    dest = Path(out_dir) / ("%s_artifacts" % round_name) / "quarantine" / name
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest = unique_path(dest)
        os.replace(str(path), str(dest))
    except OSError as exc:
        if log_fn is not None:
            log_fn("quarantine move failed for %s: %s" % (path, exc), "WARN")
        return None
    if log_fn is not None:
        log_fn(
            "quarantined invalid %s diagnostics %s (%sB, stub=%s) -> %s"
            % (round_name, path.name, size, stub, dest)
        )
    return dest


# ---------------------------------------------------------------------------
# Plan loading / validation
# ---------------------------------------------------------------------------
def validate_screen_plan(
    plan: Any,
    round_name: str,
    allowed_arms: Sequence[str],
    plan_path: Any = None,
) -> List[Dict[str, Any]]:
    label = str(plan_path) if plan_path is not None else "plan"
    if not isinstance(plan, dict):
        raise QueueError("%s: plan must be a JSON object" % label)
    if plan.get("round") != round_name:
        raise QueueError(
            "%s: plan round=%r expected %r" % (label, plan.get("round"), round_name)
        )
    if plan.get("protocol") != PROTOCOL:
        raise QueueError(
            "%s: plan protocol=%r expected %r" % (label, plan.get("protocol"), PROTOCOL)
        )
    stages = plan.get("stages")
    if not isinstance(stages, dict):
        raise QueueError("%s: plan.stages missing or not an object" % label)
    screen = stages.get("screen")
    if not isinstance(screen, dict):
        raise QueueError("%s: plan.stages.screen missing or not an object" % label)
    if screen.get("approved") is not True:
        raise QueueError(
            "%s: screen stage is not approved (stages.screen.approved is not true); refusing"
            % label
        )
    runs = screen.get("runs")
    if not isinstance(runs, list) or not runs:
        raise QueueError("%s: screen stage has no registered runs; refusing" % label)
    entries: List[Dict[str, Any]] = []
    seen_runs = set()
    for idx, item in enumerate(runs):
        if not isinstance(item, dict):
            raise QueueError("%s: screen run #%d is not an object" % (label, idx))
        arm = item.get("arm")
        if not isinstance(arm, str) or arm not in allowed_arms:
            raise QueueError(
                "%s: screen run #%d has unknown arm %r (allowed: %s)"
                % (label, idx, arm, ", ".join(allowed_arms))
            )
        ds_key = normalize_dataset(item.get("dataset"))
        if isinstance(item.get("dataset"), str) and item.get("dataset").strip().upper() not in (
            ds_key,
            DATASETS[ds_key],
        ):
            # normalize_dataset already accepts aliases; only reject truly different values
            pass
        seed = item.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed <= 0:
            raise QueueError(
                "%s: screen run #%d (%s) has invalid seed %r" % (label, idx, arm, seed)
            )
        expected_run = make_run_name(arm, ds_key, seed, round_name)
        run = item.get("run") or expected_run
        if run != expected_run:
            raise QueueError(
                "%s: screen run #%d run=%r is not canonical (expected %r)"
                % (label, idx, run, expected_run)
            )
        if run in seen_runs:
            raise QueueError("%s: duplicate screen run %r" % (label, run))
        seen_runs.add(run)
        entries.append(
            {
                "run": run,
                "arm": arm,
                "dataset": ds_key,
                "dataset_key": ds_key,
                "canonical": DATASETS[ds_key],
                "seed": seed,
                "index": idx,
            }
        )
    return entries


def order_screen_entries(
    entries: Sequence[Dict[str, Any]],
    arm_order: Sequence[str] = SCREEN_ARM_ORDER,
) -> List[Dict[str, Any]]:
    def key(entry: Dict[str, Any]) -> Tuple[int, int]:
        arm = str(entry.get("arm"))
        if arm in arm_order:
            arm_pos = list(arm_order).index(arm)
        else:
            arm_pos = len(arm_order) + int(entry.get("index", 0))
        return arm_pos, int(entry.get("index", 0))

    return sorted(list(entries), key=key)


# ---------------------------------------------------------------------------
# Locks and process helpers
# ---------------------------------------------------------------------------
def acquire_controller_lock(queue_dir: Path) -> Any:
    if fcntl is None:
        raise QueueError("queue controller requires POSIX flock (fcntl); run on the Linux server")
    queue_dir = Path(queue_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    lock_path = queue_dir / "controller.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise LockBusyError(
            "another Run3 GPU1 queue controller already holds %s; refusing to start a second "
            "controller" % lock_path
        ) from exc
    try:
        fh.seek(0)
        fh.truncate()
        fh.write("%d\n%s\n" % (os.getpid(), now_iso()))
        fh.flush()
    except OSError:
        pass
    return fh


def gpu_lock_path() -> Path:
    lock_dir = os.environ.get("TIERCD_LOCK_DIR")
    base = Path(lock_dir) if lock_dir else (Path.home() / ".cache" / "tiercd-locks")
    return base / "gpu1.lock"


def acquire_gpu_shared_lock() -> Any:
    """Shared lock on gpu1.lock; conflicts with manual scripts' exclusive lock."""
    if fcntl is None:
        raise QueueError("queue controller requires POSIX flock (fcntl); run on the Linux server")
    path = gpu_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise LockBusyError(
            "GPU1 exclusive lock %s is held by a manual script; refusing to start the queue "
            "controller (retry after it exits)" % path
        ) from exc
    return fh


def pid_alive(pid: Any) -> bool:
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def sleep_interruptible(seconds: float, stop_flag: Dict[str, bool], chunk: float = 1.0) -> bool:
    end = time.time() + max(0.0, float(seconds))
    while time.time() < end:
        if stop_flag.get("value"):
            return True
        time.sleep(min(chunk, max(0.0, end - time.time())))
    return bool(stop_flag.get("value"))


def run_subprocess(
    cmd: Sequence[Any],
    cwd: Path,
    log: Any = None,
    env: Optional[Dict[str, str]] = None,
) -> int:
    argv = [str(x) for x in cmd]
    try:
        cp = subprocess.run(
            argv,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    except OSError as exc:
        if log is not None:
            log("subprocess failed to start: %s: %s" % (argv[0], exc), "ERROR")
        return 127
    if log is not None and cp.stdout:
        for line in cp.stdout.splitlines():
            log("  " + line)
    return int(cp.returncode)


def load_summarizer(path: Path, name: str) -> Any:
    path = Path(path)
    if not path.is_file():
        raise QueueError("summarizer module not found: %s" % path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise QueueError("could not load summarizer module: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Internal workers (launched as child processes by the controller)
# ---------------------------------------------------------------------------
def _worker_logger(task_label: str) -> Any:
    task_id = os.environ.get("TIERCD_QUEUE_TASK") or task_label

    def wlog(message: str, level: str = "INFO") -> None:
        prefix = "[worker %s task=%s]" % (task_label, task_id)
        if level and level != "INFO":
            prefix += "[%s]" % level
        print("%s %s" % (prefix, message), flush=True)

    return wlog


def _ensure_repo_on_path(repo_root: Path) -> None:
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def worker_run2_diag(args: Any, wlog: Any) -> int:
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent
    if not args.output_root or not args.plan:
        raise QueueError("worker run2_diag requires --output-root and --plan")
    tier_root, summary_root = tier_and_summary_roots(args.output_root)
    plan_path = Path(args.plan).resolve()
    run2_plan_path = plan_path.parent / "Run2_plan.json"
    report_dir = (
        Path(args.report_dir).resolve()
        if args.report_dir
        else (repo_root / "docs" / "experiments" / "v1_tier")
    )
    report_path = report_dir / "Run2_screen_report.json"
    run2_plan = load_json_file(run2_plan_path)
    entries = order_screen_entries(
        validate_screen_plan(run2_plan, ROUND2, RUN2_ARMS, run2_plan_path),
        RUN2_SCREEN_ORDER,
    )
    v2 = load_summarizer(repo_root / "tools" / "summarize_v2_val.py", "summarize_v2_val_queue")
    diagnose_py = repo_root / "tools" / "diagnose_v2.py"
    if not diagnose_py.is_file():
        raise QueueError("diagnose_v2.py not found: %s" % diagnose_py)
    _ensure_repo_on_path(repo_root)
    ckpt_root = Path(args.ckpt_root)
    all_valid = True
    for entry in entries:
        run = entry["run"]
        arm = entry["arm"]
        ds_key = entry["dataset"]
        seed = entry["seed"]
        canonical = entry["canonical"]
        v_entry = {"run": run, "arm": arm, "dataset": ds_key, "seed": seed}
        r = v2.validate_run(v_entry, str(summary_root))
        status = r.get("status")
        out_dir = Path(r.get("out_dir") or (tier_root / run / canonical))
        wlog("run %s: validate_run status=%s out_dir=%s" % (run, status, out_dir))
        if status != "complete":
            errs = "; ".join(str(e) for e in (r.get("errors") or [])[:8])
            wlog("run %s is not complete (%s); cannot diagnose: %s" % (run, status, errs), "ERROR")
            all_valid = False
            continue
        ckpt_dir = Path(r.get("ckpt_dir") or (ckpt_root / VERSION / run / canonical))
        targets = {
            "best": r.get("best_checkpoint"),
            "last": r.get("last_checkpoint") or str(ckpt_dir / "last.pth"),
        }
        for kind in ("best", "last"):
            res = v2.validate_diagnostics_file(r, kind)
            if res.get("status") == "ok":
                wlog("run %s diagnostics_val_%s.json valid; skip" % (run, kind))
                continue
            target = Path(res.get("path") or (out_dir / ("diagnostics_val_%s.json" % kind)))
            if target.is_file():
                quarantine_invalid_diagnostic(target, out_dir, kind, ROUND2, wlog)
            ckpt = targets.get(kind)
            if not ckpt or not Path(str(ckpt)).is_file():
                wlog(
                    "run %s: %s checkpoint missing (%s); cannot regenerate diagnostics"
                    % (run, kind, ckpt),
                    "ERROR",
                )
                all_valid = False
                continue
            pending = out_dir / ("diagnostics_val_%s.pending.%d.json" % (kind, os.getpid()))
            cmd = [
                sys.executable,
                str(diagnose_py),
                "--dataset",
                canonical,
                "--run",
                run,
                "--checkpoint",
                str(ckpt),
                "--split",
                "val",
                "--data-root",
                str(args.data_root),
                "--batch-size",
                "8",
                "--workers",
                "4",
                "--seed",
                "2026",
                "--output",
                str(pending),
            ]
            wlog("generate Run2 diagnostics: " + " ".join(cmd))
            rc = run_subprocess(cmd, cwd=repo_root, log=wlog)
            if rc != 0:
                wlog(
                    "diagnose_v2 failed rc=%s for %s %s" % (rc, run, kind),
                    "ERROR",
                )
                if pending.is_file():
                    try:
                        dest = unique_path(
                            out_dir
                            / ("%s_artifacts" % ROUND2)
                            / "quarantine"
                            / ("diagnostics_val_%s_failed_%s.json" % (kind, timestamp()))
                        )
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(str(pending), str(dest))
                        wlog("moved failed diagnostic output to %s" % dest)
                    except OSError:
                        pass
                all_valid = False
                continue
            if not pending.is_file():
                wlog(
                    "diagnose_v2 rc=0 but output missing: %s" % pending,
                    "ERROR",
                )
                all_valid = False
                continue
            os.replace(str(pending), str(target))
            res2 = v2.validate_diagnostics_file(r, kind)
            if res2.get("status") != "ok":
                errs = "; ".join(str(e) for e in (res2.get("errors") or [])[:8])
                wlog(
                    "generated diagnostics_val_%s.json for %s is invalid: %s"
                    % (kind, run, errs),
                    "ERROR",
                )
                quarantine_invalid_diagnostic(target, out_dir, kind, ROUND2, wlog)
                all_valid = False
            else:
                wlog("run %s diagnostics_val_%s.json valid" % (run, kind))
    if not all_valid:
        wlog("not all Run2 diagnostics are valid; report not emitted", "ERROR")
        return 1
    report_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(repo_root / "tools" / "summarize_v2_val.py"),
        "--stage",
        "screen",
        "--output-root",
        str(summary_root),
        "--plan",
        str(run2_plan_path),
        "--report",
        str(report_path),
    ]
    wlog("emit Run2 report: " + " ".join(cmd))
    rc = run_subprocess(cmd, cwd=repo_root, log=wlog)
    if rc != 0:
        wlog("summarize_v2_val --stage screen failed rc=%s" % rc, "ERROR")
        return rc if rc else 1
    if not report_path.is_file():
        wlog("summarize_v2_val rc=0 but report missing: %s" % report_path, "ERROR")
        return 1
    try:
        rep = load_json_file(report_path)
        verdict = rep.get("verdict") or rep.get("overall_verdict")
        wlog("Run2_screen_report.json emitted: verdict=%s" % verdict)
    except QueueError as exc:
        wlog("report parse warning: %s" % exc, "WARN")
    return 0


def worker_arm(args: Any, wlog: Any) -> int:
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent
    if not args.output_root or not args.plan:
        raise QueueError("worker arm requires --output-root and --plan")
    if not args.arm:
        raise QueueError("--arm is required for --internal-task arm")
    if args.seed is None:
        raise QueueError("--seed is required for --internal-task arm")
    arm = str(args.arm)
    if arm not in KNOWN_ARMS:
        raise QueueError("unknown arm %r" % arm)
    ds_key = normalize_dataset(args.dataset)
    seed = int(args.seed)
    tier_root, summary_root = tier_and_summary_roots(args.output_root)
    scripts_dir = repo_root / "train_scripts" / "v1_tier" / "Run3"
    plan_path = Path(args.plan).resolve()
    plan = load_json_file(plan_path)
    entries = validate_screen_plan(plan, ROUND, KNOWN_ARMS, plan_path)
    run_expected = make_run_name(arm, ds_key, seed, ROUND)
    matches = [e for e in entries if e["run"] == run_expected]
    if not matches:
        raise QueueError(
            "run %s is not registered in the approved Run3 screen stage; refusing" % run_expected
        )
    entry = matches[0]
    run = entry["run"]
    canonical = entry["canonical"]
    out_dir = tier_root / run / canonical
    ckpt_root = Path(args.ckpt_root)
    ckpt_dir = ckpt_root / VERSION / run / canonical
    v3 = load_summarizer(repo_root / "tools" / "summarize_v3_val.py", "summarize_v3_val_queue")
    _ensure_repo_on_path(repo_root)
    v_entry = {"run": run, "arm": arm, "dataset": ds_key, "seed": seed}

    def validate() -> Dict[str, Any]:
        return v3.validate_run(v_entry, str(summary_root))

    r = validate()
    best_ckpt = r.get("best_checkpoint")
    already_complete = (
        r.get("status") == "complete"
        and bool(best_ckpt)
        and Path(str(best_ckpt)).is_file()
        and Path(str(ckpt_dir / "last.pth")).is_file()
    )
    if already_complete:
        wlog(
            "run %s already complete (validate_run status=complete, best checkpoint %s exists); "
            "skipping training" % (run, best_ckpt)
        )
    else:
        resume_mode = "none"
        if out_dir.is_dir() and any(out_dir.iterdir()):
            last_path = ckpt_dir / "last.pth"
            if last_path.is_file() and (out_dir / "config.json").is_file() and (
                out_dir / "train_log.csv"
            ).is_file():
                resume_mode = "auto"
                wlog(
                    "run %s has interrupted but resumable state (last.pth+config.json+"
                    "train_log.csv); launching train_one.sh with RESUME=auto" % run
                )
            else:
                wlog(
                    "run %s output dir %s is non-empty but lacks resume-consistent state "
                    "(ckpt last.pth + config.json + train_log.csv); refusing to overwrite"
                    % (run, out_dir),
                    "ERROR",
                )
                return 3
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        env["GPUS"] = "1"
        env["RESUME"] = resume_mode
        cmd = ["bash", str(scripts_dir / "train_one.sh"), arm, ds_key, str(seed)]
        wlog("train: " + " ".join(cmd) + " (RESUME=%s)" % resume_mode)
        rc = run_subprocess(cmd, cwd=repo_root, log=wlog, env=env)
        if rc != 0:
            wlog("train_one.sh failed rc=%s for %s" % (rc, run), "ERROR")
            return rc if rc else 1
        r = validate()
        if r.get("status") != "complete":
            errs = "; ".join(str(e) for e in (r.get("errors") or [])[:10])
            wlog(
                "run %s is invalid after training: status=%s errors=%s"
                % (run, r.get("status"), errs),
                "ERROR",
            )
            return 1
        wlog(
            "run %s training complete: status=complete best_f1=%s best_epoch=%s"
            % (run, r.get("best_f1"), r.get("best_epoch"))
        )

    for kind in ("best", "last"):
        res = v3.validate_diagnostics_file(r, kind)
        if res.get("status") == "ok":
            wlog("run %s diagnostics_val_%s.json already valid; skip" % (run, kind))
            continue
        target = Path(res.get("path") or (out_dir / ("diagnostics_val_%s.json" % kind)))
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        env["GPUS"] = "1"
        if target.is_file():
            errs = "; ".join(str(e) for e in (res.get("errors") or [])[:4])
            env["DIAG_OVERWRITE"] = "1"
            wlog(
                "existing diagnostics_val_%s.json is invalid (%s); preserving as "
                ".prev_<ts> and regenerating" % (kind, errs)
            )
        pending_art = out_dir / ("diagnostics_val_%s.pending.json" % kind)
        if pending_art.exists():
            dest = unique_path(
                out_dir
                / ("%s_artifacts" % ROUND)
                / "quarantine"
                / ("diagnostics_val_%s.pending_stale_%s.json" % (kind, timestamp()))
            )
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(str(pending_art), str(dest))
                wlog("moved stale pending diagnostic artifact %s -> %s" % (pending_art, dest))
            except OSError as exc:
                wlog(
                    "could not move stale pending artifact %s: %s" % (pending_art, exc),
                    "ERROR",
                )
                return 3
        cmd = ["bash", str(scripts_dir / "diagnose_one.sh"), arm, ds_key, str(seed), kind]
        wlog("diagnose: " + " ".join(cmd))
        rc = run_subprocess(cmd, cwd=repo_root, log=wlog, env=env)
        if rc != 0:
            wlog("diagnose_one.sh failed rc=%s for %s %s" % (rc, run, kind), "ERROR")
            return rc if rc else 1
        res2 = v3.validate_diagnostics_file(r, kind)
        if res2.get("status") != "ok":
            errs = "; ".join(str(e) for e in (res2.get("errors") or [])[:8])
            wlog(
                "diagnostics_val_%s.json for %s is invalid after diagnose: %s"
                % (kind, run, errs),
                "ERROR",
            )
            return 1
        wlog("run %s diagnostics_val_%s.json valid" % (run, kind))
    return 0


def run_internal_worker(args: Any) -> int:
    if int(args.gpu) != 1:
        raise QueueError("GPU1-only policy: --gpu must be 1 (got %r)" % (args.gpu,))
    gpus_env = os.environ.get("GPUS")
    if gpus_env not in (None, "", "1"):
        raise QueueError("GPU1-only policy: GPUS must be unset or 1 (got %r)" % (gpus_env,))
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "1":
        raise QueueError(
            "GPU1-only policy: worker requires CUDA_VISIBLE_DEVICES=1 (got %r)" % (cvd,)
        )
    wlog = _worker_logger(str(args.internal_task))
    if args.internal_task == "run2_diag":
        return worker_run2_diag(args, wlog)
    if args.internal_task == "arm":
        return worker_arm(args, wlog)
    raise QueueError("unknown internal task %r" % (args.internal_task,))


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
def load_state_file(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {"version": 1, "round": ROUND, "tasks": {}}
    data = load_json_file(path)
    if not isinstance(data, dict):
        raise QueueError("state file is not a JSON object: %s" % path)
    if not isinstance(data.get("tasks"), dict):
        data["tasks"] = {}
    return data


def free_local_port() -> int:
    """Pick a currently free loopback TCP port for torchrun's TCPStore."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_controller(args: Any) -> int:
    if int(args.gpu) != 1:
        raise QueueError("GPU1-only policy: --gpu must be 1 (got %r)" % (args.gpu,))
    gpus_env = os.environ.get("GPUS")
    if gpus_env not in (None, "", "1"):
        raise QueueError("GPU1-only policy: GPUS must be unset or 1 (got %r)" % (gpus_env,))
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "1":
        raise QueueError(
            "GPU1-only policy: controller requires CUDA_VISIBLE_DEVICES=1 exactly "
            "(got %r); e.g. CUDA_VISIBLE_DEVICES=0 is refused" % (cvd,)
        )
    if not args.queue_dir:
        raise QueueError("--queue-dir is required")
    if not args.output_root:
        raise QueueError("--output-root is required")
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent
    queue_dir = Path(args.queue_dir).resolve()
    tier_root, summary_root = tier_and_summary_roots(args.output_root)
    plan_path = (
        Path(args.plan).resolve()
        if args.plan
        else (repo_root / "docs" / "experiments" / "v1_tier" / "Run3_plan.json")
    )
    report_dir = (
        Path(args.report_dir).resolve()
        if args.report_dir
        else (repo_root / "docs" / "experiments" / "v1_tier")
    )
    run2_plan_path = plan_path.parent / "Run2_plan.json"
    logs_dir = queue_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = queue_dir / "controller.log"
    ctrl_fh = acquire_controller_lock(queue_dir)
    gpu_fh = None
    try:

        def log(message: str, level: str = "INFO") -> None:
            line = "[%s] [%s] %s" % (now_iso(), level, message)
            print(line, flush=True)
            try:
                with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(line + "\n")
                    fh.flush()
            except OSError:
                pass

        log(
            "controller starting pid=%d gpu=1 queue_dir=%s tier_root=%s summary_root=%s "
            "plan=%s report_dir=%s max_jobs=%d poll=%ss sample=%ss max_attempts=%d"
            % (
                os.getpid(),
                queue_dir,
                tier_root,
                summary_root,
                plan_path,
                report_dir,
                int(args.max_jobs),
                args.poll_seconds,
                args.sample_seconds,
                int(args.max_attempts),
            )
        )
        verify_gpu_index(1)
        plan = load_json_file(plan_path)
        entries = order_screen_entries(
            validate_screen_plan(plan, ROUND, KNOWN_ARMS, plan_path), SCREEN_ARM_ORDER
        )
        run2_plan = load_json_file(run2_plan_path)
        run2_entries = order_screen_entries(
            validate_screen_plan(run2_plan, ROUND2, RUN2_ARMS, run2_plan_path),
            RUN2_SCREEN_ORDER,
        )
        log(
            "approved screen stages: Run3 runs=%s; Run2 runs=%s"
            % ([e["run"] for e in entries], [e["run"] for e in run2_entries])
        )
        gpu_fh = acquire_gpu_shared_lock()
        log("holding shared GPU1 lock %s for lifetime" % gpu_lock_path())
        state_path = queue_dir / "state.json"
        state = load_state_file(state_path)
        state["round"] = ROUND
        state["pid"] = os.getpid()
        state["status"] = "running"
        state["started_at"] = now_iso()
        state["updated_at"] = now_iso()
        peaks_path = queue_dir / "peak_estimates.json"
        peaks = load_or_init_peaks(peaks_path)

        tools_dir = repo_root / "tools"
        scripts_dir = repo_root / "train_scripts" / "v1_tier" / "Run3"
        self_py = str(Path(__file__).resolve())
        common_args = [
            "--queue-dir",
            str(queue_dir),
            "--output-root",
            str(tier_root),
            "--plan",
            str(plan_path),
            "--report-dir",
            str(report_dir),
            "--repo-root",
            str(repo_root),
            "--data-root",
            str(args.data_root),
            "--ckpt-root",
            str(args.ckpt_root),
            "--gpu",
            "1",
            "--max-attempts",
            str(args.max_attempts),
            "--retry-delay-seconds",
            str(args.retry_delay_seconds),
            "--poll-seconds",
            str(args.poll_seconds),
            "--sample-seconds",
            str(args.sample_seconds),
            "--max-jobs",
            str(args.max_jobs),
        ]

        specs: List[Dict[str, Any]] = []
        specs.append(
            {
                "id": "run2_diag",
                "kind": "run2_diag",
                "label": "Run2 screen diagnostics + report",
                "priority": 10,
                "deps": [],
                "dep_mode": "ok",
                "expected_kind": "run2_diag",
                "cmd": [sys.executable, self_py, "--internal-task", "run2_diag"] + common_args,
                "max_attempts": 1,
            }
        )
        specs.append(
            {
                "id": "run3_smoke",
                "kind": "smoke",
                "label": "Run3 smoke",
                "priority": 20,
                "deps": [],
                "dep_mode": "ok",
                "expected_kind": "smoke",
                "cmd": ["bash", str(scripts_dir / "smoke.sh")],
                "max_attempts": 1,
            }
        )
        specs.append(
            {
                "id": "run3_peak",
                "kind": "peak",
                "label": "Run3 peak probe",
                "priority": 30,
                "deps": ["run3_smoke"],
                "dep_mode": "ok",
                "expected_kind": "peak",
                "cmd": [
                    sys.executable,
                    str(tools_dir / "smoke_run3.py"),
                    "--peak",
                    "--output",
                    str(queue_dir / "peak_probe.json"),
                ],
                "max_attempts": 1,
            }
        )
        arm_tasks: List[Dict[str, Any]] = []
        seen_task_ids = set()
        for position, e in enumerate(entries):
            arm = e["arm"]
            ds_key = e["dataset"]
            seed = e["seed"]
            run = e["run"]
            canonical = e["canonical"]
            prio = 40 + (
                SCREEN_ARM_ORDER.index(arm)
                if arm in SCREEN_ARM_ORDER
                else len(SCREEN_ARM_ORDER) + position
            )
            tid = "run3_arm_%s_%s_seed%d" % (arm, ds_key.lower(), seed)
            if tid in seen_task_ids:
                raise QueueError("duplicate screen task id %s" % tid)
            seen_task_ids.add(tid)
            out_dir = tier_root / run / canonical
            cmd = [
                sys.executable,
                self_py,
                "--internal-task",
                "arm",
                "--arm",
                arm,
                "--dataset",
                ds_key,
                "--seed",
                str(seed),
            ] + common_args
            spec = {
                "id": tid,
                "kind": arm,
                "label": run,
                "priority": prio,
                "deps": ["run3_smoke"],
                "dep_mode": "ok",
                "expected_kind": arm,
                "arm": arm,
                "dataset": ds_key,
                "seed": seed,
                "run": run,
                "canonical": canonical,
                "out_dir": str(out_dir),
                "cmd": cmd,
                "max_attempts": max(1, int(args.max_attempts)),
            }
            specs.append(spec)
            arm_tasks.append(spec)
        specs.append(
            {
                "id": "run3_screen_report",
                "kind": "report",
                "label": "Run3 screen report",
                "priority": 100,
                "deps": [t["id"] for t in arm_tasks],
                "dep_mode": "terminal",
                "expected_kind": "report",
                "cmd": [
                    sys.executable,
                    str(tools_dir / "summarize_v3_val.py"),
                    "--stage",
                    "screen",
                    "--output-root",
                    str(summary_root),
                    "--plan",
                    str(plan_path),
                    "--report",
                    str(report_dir / "Run3_screen_report.json"),
                ],
                "max_attempts": 1,
            }
        )
        spec_by_id = {s["id"]: s for s in specs}
        tasks_state = state.setdefault("tasks", {})
        now0 = time.time()
        for spec in specs:
            tid = spec["id"]
            ent = tasks_state.get(tid)
            if not isinstance(ent, dict):
                ent = {}
                tasks_state[tid] = ent
            ent.setdefault("status", "pending")
            ent.setdefault("attempts", 0)
            ent.setdefault("pid", None)
            ent.setdefault("started_at", None)
            ent.setdefault("finished_at", None)
            ent.setdefault("exit_code", None)
            ent.setdefault("expected_mib", None)
            ent.setdefault("log", str(logs_dir / ("%s.log" % tid)))
            ent.setdefault("next_retry", 0.0)
            ent.setdefault("error", None)
            ent.setdefault("interrupted", False)
            ent["task_id"] = tid
            ent["kind"] = spec["kind"]
            ent["arm"] = spec.get("arm")
            ent["dataset"] = spec.get("dataset")
            ent["seed"] = spec.get("seed")
            ent["run"] = spec.get("run") or spec.get("label")
            ent["priority"] = spec["priority"]
            if ent["status"] == "running":
                pid = ent.get("pid")
                if pid and pid_alive(pid):
                    ent["reattached"] = True
                    log(
                        "reattaching running task %s pid=%s from a previous controller"
                        % (tid, pid)
                    )
                else:
                    ent["pid"] = None
                    ent["reattached"] = False
                    ent["interrupted"] = True
                    if spec["kind"] in KNOWN_ARMS and int(
                        ent.get("attempts") or 0
                    ) < int(spec.get("max_attempts") or 1):
                        ent["status"] = "pending"
                        ent["next_retry"] = now0
                        ent["error"] = "previous controller exited before task finished"
                        log(
                            "task %s was running under dead pid; scheduling auto-resume "
                            "(attempts used %s/%s)"
                            % (tid, ent.get("attempts"), spec.get("max_attempts")),
                            "WARN",
                        )
                    else:
                        ent["status"] = "failed"
                        ent["finished_at"] = now_iso()
                        ent["error"] = (
                            "previous controller exited before task finished; not retried"
                        )
                        log(
                            "task %s was running under dead pid; marked failed" % tid,
                            "ERROR",
                        )
            else:
                ent["reattached"] = False

        def save_state() -> None:
            state["updated_at"] = now_iso()
            atomic_write_json(state_path, state)

        save_state()
        jobs_path = queue_dir / "jobs.tsv"
        header = [
            "time",
            "event",
            "task_id",
            "kind",
            "arm",
            "dataset",
            "seed",
            "run",
            "attempt",
            "pid",
            "exit_code",
            "expected_mib",
            "note",
        ]

        def append_jobs(row: Dict[str, Any]) -> None:
            try:
                need_header = not jobs_path.exists() or jobs_path.stat().st_size == 0
                with open(jobs_path, "a", encoding="utf-8", newline="\n") as fh:
                    if need_header:
                        fh.write("\t".join(header) + "\n")
                    vals = []
                    for key in header:
                        val = row.get(key, "")
                        if val is None:
                            val = ""
                        vals.append(str(val).replace("\t", " ").replace("\n", " "))
                    fh.write("\t".join(vals) + "\n")
                    fh.flush()
            except OSError as exc:
                log("could not append jobs.tsv: %s" % exc, "WARN")

        def job_row(event: str, spec: Dict[str, Any], ent: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
            return {
                "time": now_iso(),
                "event": event,
                "task_id": spec["id"],
                "kind": spec["kind"],
                "arm": spec.get("arm") or "",
                "dataset": spec.get("dataset") or "",
                "seed": spec.get("seed") if spec.get("seed") is not None else "",
                "run": spec.get("run") or spec.get("label") or "",
                "attempt": ent.get("attempts", 0),
                "pid": ent.get("pid") if ent.get("pid") is not None else "",
                "exit_code": ent.get("exit_code") if ent.get("exit_code") is not None else "",
                "expected_mib": ent.get("expected_mib")
                if ent.get("expected_mib") is not None
                else "",
                "note": extra.get("note", ""),
            }

        def update_peaks_after_task(spec: Dict[str, Any], tid: str) -> None:
            kind = spec.get("expected_kind") or spec["kind"]
            changed: List[Tuple[str, float, str]] = []
            log_file = Path(
                tasks_state[tid].get("log") or (logs_dir / ("%s.log" % tid))
            )
            if log_file.is_file():
                try:
                    text = log_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    text = ""
                val = parse_peak_reserved_from_log(text)
                if val is not None and record_observed_peak(peaks, kind, val):
                    changed.append((kind, val, "log"))
            out_dir = spec.get("out_dir")
            if out_dir:
                summary_path = Path(out_dir) / "summary.json"
                if summary_path.is_file():
                    try:
                        summary = load_json_file(summary_path)
                    except QueueError:
                        summary = None
                    val = parse_peak_reserved_from_summary(summary)
                    if val is not None and record_observed_peak(peaks, kind, val):
                        changed.append((kind, val, "summary"))
            if spec["kind"] == "peak":
                try:
                    probe_changes = update_peaks_from_probe(
                        peaks, queue_dir / "peak_probe.json"
                    )
                except Exception as exc:  # noqa: BLE001
                    log("peak_probe parse warning: %s" % exc, "WARN")
                    probe_changes = []
                for arm_name, val in probe_changes:
                    changed.append((arm_name, val, "peak_probe"))
            if changed:
                atomic_write_json(peaks_path, peaks)
                for k, v, src in changed:
                    log(
                        "peak estimate observed: kind=%s peak_reserved_mb=%s source=%s"
                        % (k, v, src)
                    )

        running_procs: Dict[str, Any] = {}
        log_handles: Dict[str, Any] = {}

        def retry_or_fail(
            spec: Dict[str, Any],
            ent: Dict[str, Any],
            rc: Optional[int],
            reason: str,
        ) -> None:
            tid = spec["id"]
            attempts = int(ent.get("attempts") or 0)
            max_attempts = int(spec.get("max_attempts") or 1)
            retryable = (
                spec["kind"] in KNOWN_ARMS
                and rc not in (2, 3, 7)
                and attempts < max_attempts
            )
            if retryable:
                ent["status"] = "pending"
                ent["interrupted"] = True
                ent["next_retry"] = time.time() + float(args.retry_delay_seconds)
                ent["error"] = (
                    "attempt %d exited rc=%s (%s); auto-resume scheduled" % (attempts, rc, reason)
                )
                log(
                    "task %s attempt %d exited rc=%s (%s); scheduling auto-resume after %ss "
                    "(attempts %d/%d)"
                    % (
                        tid,
                        attempts,
                        rc,
                        reason,
                        args.retry_delay_seconds,
                        attempts,
                        max_attempts,
                    ),
                    "WARN",
                )
                append_jobs(job_row("retry", spec, ent, note=reason))
            else:
                ent["status"] = "failed"
                ent["error"] = "exit code %s (%s)" % (rc, reason)
                log("task %s failed rc=%s (%s)" % (tid, rc, reason), "ERROR")
                append_jobs(job_row("failed", spec, ent, note=reason))

        def finish_task(tid: str, rc: int) -> None:
            spec = spec_by_id[tid]
            ent = tasks_state[tid]
            fh = log_handles.pop(tid, None)
            if fh is not None:
                try:
                    fh.write("\n===== [%s] queue: task exited rc=%s =====\n" % (now_iso(), rc))
                    fh.flush()
                    fh.close()
                except OSError:
                    pass
            running_procs.pop(tid, None)
            ent["pid"] = None
            ent["reattached"] = False
            ent["exit_code"] = int(rc)
            ent["finished_at"] = now_iso()
            update_peaks_after_task(spec, tid)
            if rc == 0:
                ent["status"] = "done"
                ent["error"] = None
                log("task %s done" % tid)
                append_jobs(job_row("done", spec, ent))
            else:
                retry_or_fail(spec, ent, int(rc), "process exited rc=%s" % rc)
            save_state()

        def launch_task(spec: Dict[str, Any]) -> None:
            tid = spec["id"]
            ent = tasks_state[tid]
            ent["attempts"] = int(ent.get("attempts") or 0) + 1
            log_file = Path(ent.get("log") or (logs_dir / ("%s.log" % tid)))
            log_file.parent.mkdir(parents=True, exist_ok=True)
            try:
                logf = open(log_file, "a", encoding="utf-8", errors="replace")
            except OSError as exc:
                ent["status"] = "failed"
                ent["error"] = "cannot open log file %s: %s" % (log_file, exc)
                ent["finished_at"] = now_iso()
                log("task %s cannot open log %s: %s" % (tid, log_file, exc), "ERROR")
                append_jobs(job_row("failed", spec, ent, note="log open failed"))
                save_state()
                return
            logf.write(
                "\n===== [%s] queue attempt %d task=%s kind=%s =====\n"
                % (now_iso(), ent["attempts"], tid, spec["kind"])
            )
            logf.flush()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "1"
            env["GPUS"] = "1"
            env["QUEUE_ALLOW_CONCURRENT"] = "1"
            env["TIERCD_QUEUE_DIR"] = str(queue_dir)
            env["TIERCD_QUEUE_TASK"] = tid
            env["PYTHONUNBUFFERED"] = "1"
            # Concurrent arm workers must not share torchrun's default master port.
            env["PORT"] = str(free_local_port())
            expected = peak_expected_mib(peaks, spec.get("expected_kind") or spec["kind"])
            try:
                proc = subprocess.Popen(
                    [str(x) for x in spec["cmd"]],
                    cwd=str(repo_root),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception as exc:  # noqa: BLE001
                try:
                    logf.write("[queue] launch failed: %s\n" % exc)
                    logf.close()
                except OSError:
                    pass
                ent["status"] = "failed"
                ent["error"] = "launch failed: %s" % exc
                ent["finished_at"] = now_iso()
                log("task %s launch failed: %s" % (tid, exc), "ERROR")
                append_jobs(job_row("failed", spec, ent, note="launch failed"))
                save_state()
                return
            ent.update(
                {
                    "status": "running",
                    "pid": proc.pid,
                    "started_at": now_iso(),
                    "finished_at": None,
                    "exit_code": None,
                    "expected_mib": expected,
                    "reattached": False,
                    "interrupted": False,
                    "next_retry": 0.0,
                    "error": None,
                }
            )
            running_procs[tid] = proc
            log_handles[tid] = logf
            save_state()
            append_jobs(job_row("start", spec, ent))
            log(
                "launched task=%s attempt=%s pid=%s expected_mib=%s log=%s"
                % (tid, ent["attempts"], proc.pid, expected, log_file)
            )

        stop_flag = {"value": False}

        def handle_signal(signum: int, frame: Any) -> None:
            if not stop_flag["value"]:
                stop_flag["value"] = True
                log(
                    "signal %s received: not launching new tasks; waiting for running tasks "
                    "to finish (training processes are not killed)" % signum,
                    "WARN",
                )

        try:
            signal.signal(signal.SIGTERM, handle_signal)
            signal.signal(signal.SIGINT, handle_signal)
        except ValueError:
            pass
        log(
            "scheduled tasks: "
            + ", ".join("%s(p%s:%s)" % (s["id"], s["priority"], s["kind"]) for s in specs)
        )
        stop_logged = False
        while True:
            now = time.time()
            for tid, proc in list(running_procs.items()):
                rc = proc.poll()
                if rc is not None:
                    finish_task(tid, int(rc))
            for spec in specs:
                tid = spec["id"]
                ent = tasks_state[tid]
                if ent.get("status") == "running" and ent.get("reattached"):
                    pid = ent.get("pid")
                    if not (pid and pid_alive(pid)):
                        old_pid = pid
                        ent["pid"] = None
                        ent["reattached"] = False
                        update_peaks_after_task(spec, tid)
                        log(
                            "reattached task %s (pid=%s) is no longer running" % (tid, old_pid),
                            "WARN",
                        )
                        if spec["kind"] in KNOWN_ARMS and int(
                            ent.get("attempts") or 0
                        ) < int(spec.get("max_attempts") or 1):
                            ent["status"] = "pending"
                            ent["interrupted"] = True
                            ent["next_retry"] = time.time() + float(args.retry_delay_seconds)
                            ent["error"] = "reattached worker exited; auto-resume scheduled"
                            log(
                                "task %s auto-resume scheduled (attempts used %s/%s)"
                                % (tid, ent.get("attempts"), spec.get("max_attempts")),
                                "WARN",
                            )
                            append_jobs(
                                job_row("retry", spec, ent, note="reattached worker exited")
                            )
                        else:
                            ent["status"] = "failed"
                            ent["finished_at"] = now_iso()
                            ent["error"] = "reattached worker exited; not retried"
                            log("task %s failed (reattached worker exited)" % tid, "ERROR")
                            append_jobs(
                                job_row("failed", spec, ent, note="reattached worker exited")
                            )
                        save_state()
            for spec in specs:
                tid = spec["id"]
                ent = tasks_state[tid]
                if ent.get("status") == "pending":
                    if task_readiness(spec, tasks_state) == "blocked":
                        ent["status"] = "skipped"
                        ent["pid"] = None
                        ent["finished_at"] = now_iso()
                        ent["error"] = "dependency failed or skipped"
                        log("task %s skipped: dependency failed/skipped" % tid, "WARN")
                        append_jobs(
                            job_row("skipped", spec, ent, note="dependency failed/skipped")
                        )
                        save_state()
            if all(
                tasks_state[spec["id"]].get("status") in TERMINAL_STATUSES for spec in specs
            ):
                break
            running_ids = [
                spec["id"]
                for spec in specs
                if tasks_state[spec["id"]].get("status") == "running"
            ]
            if stop_flag["value"]:
                if not stop_logged:
                    log(
                        "stop requested: waiting for running tasks %s; pending tasks stay in "
                        "state.json" % (running_ids or "none"),
                        "WARN",
                    )
                    stop_logged = True
                if not running_ids:
                    break
                time.sleep(min(max(1.0, float(args.poll_seconds)), 5.0))
                continue
            ready_specs = select_ready_tasks(specs, tasks_state, time.time())
            if not ready_specs:
                sleep_for = float(args.poll_seconds)
                pending_retries = []
                for spec in specs:
                    ent = tasks_state[spec["id"]]
                    if ent.get("status") == "pending":
                        try:
                            nr = float(ent.get("next_retry") or 0.0)
                        except (TypeError, ValueError):
                            nr = 0.0
                        if nr > now:
                            pending_retries.append(nr)
                if pending_retries and not running_ids:
                    sleep_for = min(sleep_for, max(1.0, min(pending_retries) - now))
                sleep_interruptible(sleep_for, stop_flag)
                continue
            s1: Optional[Dict[str, float]] = None
            s2: Optional[Dict[str, float]] = None
            try:
                s1 = query_gpu_mem(1)
            except QueueError as exc:
                log(
                    "GPU1 memory query failed: %s; not starting tasks this cycle" % exc,
                    "WARN",
                )
            if s1 is not None:
                if sleep_interruptible(float(args.sample_seconds), stop_flag):
                    continue
                try:
                    s2 = query_gpu_mem(1)
                except QueueError as exc:
                    log(
                        "GPU1 memory query failed: %s; not starting tasks this cycle" % exc,
                        "WARN",
                    )
            if s2 is None or not consistent_samples(s1 or {}, s2):
                if s2 is not None:
                    log(
                        "GPU1 memory samples inconsistent (s1=%s s2=%s); not starting tasks "
                        "this cycle" % (s1, s2),
                        "WARN",
                    )
                sleep_interruptible(float(args.poll_seconds), stop_flag)
                continue
            if stop_flag["value"]:
                continue
            compute_apps: Optional[List[Dict[str, float]]] = None
            ps_tree: Dict[int, List[int]] = {}
            try:
                compute_apps = query_compute_apps(1)
                ps_tree = read_ps_tree()
            except (QueueError, OSError) as exc:
                log(
                    "could not query compute apps/process tree: %s; running usage treated as "
                    "unknown (full expected peak reserved)" % exc,
                    "WARN",
                )
                compute_apps = None
            running_infos: List[Dict[str, Any]] = []
            for spec in specs:
                tid = spec["id"]
                ent = tasks_state[tid]
                if ent.get("status") != "running":
                    continue
                expected = peak_expected_mib(peaks, spec.get("expected_kind") or spec["kind"])
                pid = ent.get("pid")
                measured = (
                    compute_task_measured_mib(pid, compute_apps, ps_tree)
                    if (pid and compute_apps is not None)
                    else None
                )
                running_infos.append(
                    {"id": tid, "expected_mib": expected, "measured_mib": measured}
                )
            ready_infos = [
                {
                    "id": spec["id"],
                    "expected_mib": peak_expected_mib(
                        peaks, spec.get("expected_kind") or spec["kind"]
                    ),
                }
                for spec in ready_specs
            ]
            starts = decide_starts(
                ready_infos,
                running_infos,
                s2["free"],
                s2["total"],
                int(args.max_jobs),
                consistent=True,
            )
            reserve = compute_reserve_mib(s2["total"])
            detail_running = (
                "; ".join(
                    "%s(exp=%s meas=%s)"
                    % (r["id"], r["expected_mib"], r["measured_mib"])
                    for r in running_infos
                )
                or "-"
            )
            detail_ready = ", ".join(
                "%s(exp=%s)" % (r["id"], r["expected_mib"]) for r in ready_infos
            )
            log(
                "schedule: free=%s used=%s total=%s reserve=%s max_jobs=%s running=[%s] "
                "candidates=[%s] -> starts=[%s]"
                % (
                    s2["free"],
                    s2["used"],
                    s2["total"],
                    reserve,
                    int(args.max_jobs),
                    detail_running,
                    detail_ready,
                    ", ".join(starts),
                )
            )
            for tid in starts:
                if stop_flag["value"]:
                    break
                launch_task(spec_by_id[tid])
            if all(
                tasks_state[spec["id"]].get("status") in TERMINAL_STATUSES for spec in specs
            ):
                break
            sleep_interruptible(float(args.poll_seconds), stop_flag)
        final_status = {
            spec["id"]: tasks_state[spec["id"]].get("status") for spec in specs
        }
        failed_ids = [
            tid for tid, st in final_status.items() if st in ("failed", "skipped")
        ]
        pending_ids = [
            tid for tid, st in final_status.items() if st not in TERMINAL_STATUSES
        ]
        state["pid"] = None
        state["finished_at"] = now_iso()
        if pending_ids and stop_flag["value"]:
            state["status"] = "stopped"
            log(
                "controller stopped before all tasks finished; pending tasks remain: %s"
                % pending_ids,
                "WARN",
            )
            rc_exit = 0 if not failed_ids else 1
        else:
            state["status"] = "finished" if not failed_ids else "finished_with_failures"
            if failed_ids:
                log(
                    "controller finished with failed/skipped tasks: %s" % failed_ids,
                    "ERROR",
                )
            else:
                log("controller finished: all tasks done")
            rc_exit = 0 if not failed_ids else 1
        log("final task states: %s" % final_status)
        save_state()
        return rc_exit
    except QueueError as exc:
        # log exists after lock; best-effort append
        try:
            with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write("[%s] [ERROR] controller refusing/fatal: %s\n" % (now_iso(), exc))
        except OSError:
            pass
        raise
    finally:
        for fh in (gpu_fh, ctrl_fh):
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Self-test (pure scheduler/quarantine core; no GPU, no repo data)
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    current = {"name": ""}

    def case(name: str, fn: Any) -> None:
        current["name"] = name
        fn()
        print("[self-test] PASS %s" % name, flush=True)

    def expect(cond: Any, message: str) -> None:
        if not cond:
            raise AssertionError(message)

    def raises_queue(fn: Any) -> None:
        try:
            fn()
        except QueueError:
            return
        raise AssertionError("expected QueueError")

    def test_env_and_parsing() -> None:
        expect(
            parse_nvidia_smi_mem("24576, 12000, 12576\n")
            == {"total": 24576.0, "used": 12000.0, "free": 12576.0},
            "parse valid memory",
        )
        expect(parse_nvidia_smi_mem("4096, 0, 4096, extra") is None, "reject extra field")
        expect(parse_nvidia_smi_mem("") is None, "reject empty")
        expect(parse_nvidia_smi_mem("a,b,c") is None, "reject non numeric")
        expect(parse_nvidia_smi_mem("0, 0, 0") is None, "reject zero total")
        apps = parse_compute_apps("123, 1000\n456, [N/A]\n789, 25.5\n")
        expect(
            apps == [{"pid": 123, "used_mib": 1000.0}, {"pid": 789, "used_mib": 25.5}],
            "parse compute apps: %r" % (apps,),
        )

    def test_dataset_and_roots() -> None:
        expect(normalize_dataset("SYSU") == "SYSU", "SYSU key")
        expect(normalize_dataset("sysu") == "SYSU", "sysu key")
        expect(normalize_dataset("SYSU-CD-256") == "SYSU", "canonical SYSU")
        expect(normalize_dataset("levir_cd_256") == "LEVIR", "levir alias")
        expect(normalize_dataset("CDD-CD") == "CDD", "CDD alias")
        expect(normalize_dataset("WHU") == "WHU", "WHU key")
        raises_queue(lambda: normalize_dataset("NOPE"))
        expect(normalize_dataset("WHU") == "WHU", "WHU key")
        expect(
            make_run_name("I3", "SYSU", 42) == "Run3_I3_sysu_seed42_strict",
            "Run3 run name",
        )
        expect(
            make_run_name("I2", "SYSU", 42, ROUND2) == "Run2_I2_sysu_seed42_strict",
            "Run2 run name",
        )
        tier, summary = tier_and_summary_roots("/home/out/TIER-CD/v1_tier")
        expect(tier == Path("/home/out/TIER-CD/v1_tier"), "tier root passthrough")
        expect(summary == Path("/home/out/TIER-CD"), "summary root parent")
        tier2, summary2 = tier_and_summary_roots("/home/out/TIER-CD")
        expect(tier2 == Path("/home/out/TIER-CD/v1_tier"), "tier root append")
        expect(summary2 == Path("/home/out/TIER-CD"), "summary root passthrough")

    def test_memory_math() -> None:
        expect(compute_reserve_mib(24576) == 4096, "reserve min at 24G")
        expect(compute_reserve_mib(49152) == 4916, "reserve 10%% at 48G")
        expect(compute_reserve_mib(81920) == 8192, "reserve 10%% at 80G")
        expect(requested_demand_mib(4096) == 5120, "demand B")
        expect(requested_demand_mib(6144) == 7680, "demand I3")
        expect(requested_demand_mib(8192) == 10240, "demand 8G")
        expect(requested_demand_mib(4097) == 5122, "demand ceil")

    def test_samples() -> None:
        s1 = {"total": 49152.0, "used": 10000.0, "free": 39152.0}
        s2 = {"total": 49152.0, "used": 10100.0, "free": 39052.0}
        expect(consistent_samples(s1, s2), "consistent within tolerance")
        s3 = {"total": 49152.0, "used": 13000.0, "free": 36152.0}
        expect(not consistent_samples(s1, s3), "inconsistent used/free")
        s4 = {"total": 49152.0, "used": 10000.0, "free": 39152.0}
        s5 = {"total": 24576.0, "used": 10000.0, "free": 14576.0}
        expect(not consistent_samples(s4, s5), "different total")

    def test_decide_starts() -> None:
        total = 49152.0
        b = {"id": "B", "expected_mib": 4096.0}
        i3 = {"id": "I3", "expected_mib": 6144.0}
        # reserve 4916; B demand 5120; I3 demand 7680; sum 17716
        expect(
            decide_starts([b, i3], [], 10035.0, total, 2) == [],
            "free just below reserve+B",
        )
        expect(
            decide_starts([b, i3], [], 10036.0, total, 2) == ["B"],
            "B fits at reserve+5120",
        )
        expect(
            decide_starts([b, i3], [], 17716.0, total, 2) == ["B", "I3"],
            "both fit at reserve+sum",
        )
        expect(
            decide_starts([b, i3], [], 17715.0, total, 2) == ["B"],
            "I3 not fit one below",
        )
        expect(
            decide_starts([b, i3], [], 50000.0, total, 1) == ["B"],
            "max_jobs=1 and priority order",
        )
        expect(
            decide_starts([i3, b], [], 50000.0, total, 1) == ["I3"],
            "priority order respected",
        )
        expect(
            decide_starts([b], [], 50000.0, total, 2, consistent=False) == [],
            "inconsistent samples refuse",
        )
        expect(decide_starts([b], [], 4900.0, total, 2) == [], "free below reserve")
        running_known = [{"id": "I3", "expected_mib": 6144.0, "measured_mib": 3000.0}]
        # headroom 3144; need 4916+3144+5120 = 13180
        expect(
            decide_starts([b], running_known, 13180.0, total, 2) == ["B"],
            "running measured headroom fits",
        )
        expect(
            decide_starts([b], running_known, 13179.0, total, 2) == [],
            "running measured headroom one below",
        )
        running_unknown = [{"id": "I3", "expected_mib": 6144.0, "measured_mib": None}]
        # headroom full 6144; need 4916+6144+5120 = 16180
        expect(
            decide_starts([b], running_unknown, 16180.0, total, 2) == ["B"],
            "running unknown reserves full peak",
        )
        expect(
            decide_starts([b], running_unknown, 16179.0, total, 2) == [],
            "running unknown one below",
        )
        expect(
            decide_starts([b], running_unknown, 50000.0, total, 1) == [],
            "max_jobs reached",
        )

    def test_pid_tree() -> None:
        ps_text = "10 1\n11 10\n12 10\n20 1\n13 11\n"
        tree = parse_ps_tree(ps_text)
        expect(tree.get(10) == [11, 12], "children of 10: %r" % (tree,))
        apps = [
            {"pid": 11, "used_mib": 1000.0},
            {"pid": 13, "used_mib": 500.0},
            {"pid": 20, "used_mib": 800.0},
        ]
        expect(
            compute_task_measured_mib(10, apps, tree) == 1500.0,
            "descendant sum",
        )
        expect(compute_task_measured_mib(99, apps, tree) is None, "unknown pid")
        expect(compute_task_measured_mib(10, [], tree) is None, "no apps")
        expect(compute_task_measured_mib(None, apps, tree) is None, "no pid")

    def test_plans() -> None:
        screen_runs = [
            {"arm": a, "dataset": "SYSU", "seed": 42, "run": make_run_name(a, "SYSU", 42)}
            for a in ("E3", "B", "I3_ARCH", "E3_WEIGHT", "I3")
        ]
        plan = {
            "round": "Run3",
            "protocol": "strict",
            "stages": {"screen": {"approved": True, "runs": screen_runs}},
        }
        entries = validate_screen_plan(plan, ROUND, KNOWN_ARMS)
        expect(len(entries) == 5, "5 entries")
        expect(
            [e["arm"] for e in order_screen_entries(entries)]
            == ["B", "I3_ARCH", "E3_WEIGHT", "I3", "E3"],
            "screen arm order",
        )
        expect(entries[0]["dataset"] == "SYSU", "dataset key")
        expect(entries[0]["canonical"] == "SYSU-CD-256", "canonical")
        bad = {
            "round": "Run3",
            "protocol": "strict",
            "stages": {"screen": {"approved": False, "runs": screen_runs}},
        }
        raises_queue(lambda: validate_screen_plan(bad, ROUND, KNOWN_ARMS))
        bad_round = {"round": "Run2", "protocol": "strict", "stages": plan["stages"]}
        raises_queue(lambda: validate_screen_plan(bad_round, ROUND, KNOWN_ARMS))
        bad_arm = {
            "round": "Run3",
            "protocol": "strict",
            "stages": {
                "screen": {
                    "approved": True,
                    "runs": [{"arm": "NOPE", "dataset": "SYSU", "seed": 42}],
                }
            },
        }
        raises_queue(lambda: validate_screen_plan(bad_arm, ROUND, KNOWN_ARMS))
        empty = {
            "round": "Run3",
            "protocol": "strict",
            "stages": {"screen": {"approved": True, "runs": []}},
        }
        raises_queue(lambda: validate_screen_plan(empty, ROUND, KNOWN_ARMS))
        bad_run = {
            "round": "Run3",
            "protocol": "strict",
            "stages": {
                "screen": {
                    "approved": True,
                    "runs": [
                        {
                            "arm": "B",
                            "dataset": "SYSU",
                            "seed": 42,
                            "run": "Run3_B_wrong_seed42_strict",
                        }
                    ],
                }
            },
        }
        raises_queue(lambda: validate_screen_plan(bad_run, ROUND, KNOWN_ARMS))
        run2 = {
            "round": "Run2",
            "protocol": "strict",
            "stages": {
                "screen": {
                    "approved": True,
                    "runs": [
                        {
                            "arm": a,
                            "dataset": "SYSU",
                            "seed": 42,
                            "run": make_run_name(a, "SYSU", 42, ROUND2),
                        }
                        for a in ("B", "I2", "E2")
                    ],
                }
            },
        }
        e2 = validate_screen_plan(run2, ROUND2, RUN2_ARMS)
        expect([e["arm"] for e in e2] == ["B", "I2", "E2"], "Run2 screen plan")

    def test_readiness_and_order() -> None:
        tasks = [
            {"id": "smoke", "kind": "smoke", "priority": 20, "deps": [], "max_attempts": 1},
            {"id": "peak", "kind": "peak", "priority": 30, "deps": ["smoke"], "max_attempts": 1},
            {"id": "arm", "kind": "B", "priority": 40, "deps": ["smoke"], "max_attempts": 3},
            {
                "id": "report",
                "kind": "report",
                "priority": 100,
                "deps": ["arm"],
                "dep_mode": "terminal",
                "max_attempts": 1,
            },
        ]
        states = {
            t["id"]: {"status": "pending", "attempts": 0, "next_retry": 0.0} for t in tasks
        }
        expect(task_readiness(tasks[0], states) == "ready", "no deps ready")
        expect(task_readiness(tasks[1], states) == "wait", "smoke pending -> wait")
        ready = select_ready_tasks(tasks, states, now=100.0)
        expect([t["id"] for t in ready] == ["smoke"], "only smoke ready")
        states["smoke"]["status"] = "done"
        ready = select_ready_tasks(tasks, states, now=100.0)
        expect([t["id"] for t in ready] == ["peak", "arm"], "peak before arm")
        expect(task_readiness(tasks[3], states) == "wait", "report waits for arm")
        states["arm"]["next_retry"] = 200.0
        ready = select_ready_tasks(tasks, states, now=100.0)
        expect([t["id"] for t in ready] == ["peak"], "retry delay respected")
        ready = select_ready_tasks(tasks, states, now=250.0)
        expect([t["id"] for t in ready] == ["peak", "arm"], "retry delay elapsed")
        states["arm"]["status"] = "failed"
        expect(task_readiness(tasks[1], states) == "ready", "peak unaffected")
        expect(task_readiness(tasks[3], states) == "ready", "terminal dep failed -> ready")
        states["arm"]["status"] = "skipped"
        expect(task_readiness(tasks[3], states) == "ready", "terminal dep skipped -> ready")
        states["arm"]["status"] = "done"
        expect(task_readiness(tasks[3], states) == "ready", "terminal dep done -> ready")
        states["smoke"]["status"] = "failed"
        states["arm"]["status"] = "pending"
        states["peak"]["status"] = "pending"
        expect(task_readiness(tasks[1], states) == "blocked", "failed dep -> blocked")
        expect(task_readiness(tasks[2], states) == "blocked", "failed dep -> blocked arm")
        states["smoke"]["status"] = "done"
        states["arm"]["status"] = "pending"
        states["arm"]["attempts"] = 3
        ready = select_ready_tasks(tasks, states, now=100.0)
        expect("arm" not in [t["id"] for t in ready], "max attempts guards pending arm")

    def test_peaks() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp)
            ppath = qdir / "peak_estimates.json"
            peaks = load_or_init_peaks(ppath)
            expect(ppath.is_file(), "peaks file created")
            expect(peak_expected_mib(peaks, "B") == 4096, "default B")
            expect(peak_expected_mib(peaks, "I3") == 6144, "default I3")
            expect(peak_expected_mib(peaks, "unknown") == 4096, "fallback")
            expect(record_observed_peak(peaks, "B", 7000.4), "record larger")
            expect(not record_observed_peak(peaks, "B", 6000.0), "ignore smaller")
            expect(peak_expected_mib(peaks, "B") == 7001, "expected observed ceil")
            expect(not record_observed_peak(peaks, "B", None), "ignore None")
            atomic_write_json(ppath, peaks)
            peaks2 = load_or_init_peaks(ppath)
            expect(peak_expected_mib(peaks2, "B") == 7001, "persist observed")
            probe = {
                "arms": {
                    "I3": {"peak_reserved_mb": 5000.0},
                    "E3": {"peak_reserved_mb": 6500.0},
                    "NOPE": {"peak_reserved_mb": 9999.0},
                }
            }
            probe_path = qdir / "peak_probe.json"
            atomic_write_json(probe_path, probe)
            changes = update_peaks_from_probe(peaks2, probe_path)
            expect(sorted(k for k, _ in changes) == ["E3", "I3"], "probe changes")
            expect(peak_expected_mib(peaks2, "E3") == 6500, "E3 observed raised")
            expect(peak_expected_mib(peaks2, "I3") == 6144, "I3 below default")
            expect(
                parse_peak_reserved_from_log(
                    "[mem] peak_alloc_mb=100 peak_reserved_mb=4500.5\n"
                    "[mem] peak_alloc_mb=100 peak_reserved_mb=4800\n"
                )
                == 4800.0,
                "log max",
            )
            expect(parse_peak_reserved_from_log("no markers") is None, "log none")
            expect(parse_peak_reserved_from_summary({"peak_reserved_mb": 4600.0}) == 4600.0, "summary")
            expect(parse_peak_reserved_from_summary({"peak_reserved_mb": True}) is None, "bool rejected")
            # corrupted store is preserved as .bad_* and re-initialized
            ppath.write_text("{not json", encoding="utf-8")
            peaks3 = load_or_init_peaks(ppath)
            expect(peak_expected_mib(peaks3, "B") == 4096, "reinit defaults")
            expect(any(p.name.startswith("peak_estimates.json.bad_") for p in qdir.iterdir()), "bad backup")

    def test_stub_quarantine() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "Run2_B_sysu_seed42_strict" / "SYSU-CD-256"
            out_dir.mkdir(parents=True)
            stub_obj = {
                "version": "run2-diagnostics-1",
                "round": "Run2",
                "run": "Run2_B_sysu_seed42_strict",
                "errors": ["RuntimeError: diagnostic failed"],
            }
            stub_text = json.dumps(stub_obj)
            stub_text += " " * max(0, 692 - len(stub_text))
            stub_path = out_dir / "diagnostics_val_best.json"
            stub_path.write_text(stub_text, encoding="utf-8")
            expect(stub_path.stat().st_size == 692, "stub size 692")
            expect(is_error_stub_file(stub_path), "stub detected")
            valid = {
                "version": "run2-diagnostics-1",
                "round": "Run2",
                "run": "Run2_B_sysu_seed42_strict",
                "epochs": {},
                "main": {},
                "checkpoint": {},
            }
            valid_path = out_dir / "diagnostics_val_last.json"
            valid_path.write_text(json.dumps(valid), encoding="utf-8")
            expect(not is_error_stub_file(valid_path), "valid diag not stub")
            big = out_dir / "big.json"
            big.write_text(json.dumps({"errors": ["x"]}) + " " * 3000, encoding="utf-8")
            expect(not is_error_stub_file(big), "big file not stub")
            bad_text = out_dir / "bad_text.json"
            bad_text.write_text("Traceback (most recent call last): error", encoding="utf-8")
            expect(is_error_stub_file(bad_text), "short traceback stub")
            moves: List[str] = []
            moved = quarantine_invalid_diagnostic(
                stub_path, out_dir, "best", "Run2", lambda m, level="INFO": moves.append(m)
            )
            expect(moved is not None, "quarantine moved")
            expect(
                moved.name == "diagnostics_val_best_stub_692B.json",
                "quarantine name: %s" % moved.name,
            )
            expect(
                moved.parent == out_dir / "Run2_artifacts" / "quarantine",
                "quarantine dir: %s" % moved.parent,
            )
            expect(not stub_path.exists(), "stub moved away")
            expect(moved.is_file(), "stub preserved")
            # second stub with the same name gets a unique suffix
            stub_path.write_text(stub_text, encoding="utf-8")
            moved2 = quarantine_invalid_diagnostic(stub_path, out_dir, "best", "Run2", None)
            expect(moved2 is not None, "second quarantine moved")
            expect(
                moved2.name == "diagnostics_val_best_stub_692B.1.json",
                "unique quarantine name: %s" % moved2.name,
            )

    def test_atomic_state() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "state.json"
            atomic_write_json(p, {"tasks": {"a": {"status": "pending"}}})
            data = load_json_file(p)
            expect(data["tasks"]["a"]["status"] == "pending", "atomic roundtrip")
            expect(not any(x.name.endswith(".tmp") for x in p.parent.iterdir()), "no tmp left")

    cases = [
        ("env_and_parsing", test_env_and_parsing),
        ("dataset_and_roots", test_dataset_and_roots),
        ("memory_math", test_memory_math),
        ("samples", test_samples),
        ("decide_starts", test_decide_starts),
        ("pid_tree", test_pid_tree),
        ("plans", test_plans),
        ("readiness_and_order", test_readiness_and_order),
        ("peaks", test_peaks),
        ("stub_quarantine", test_stub_quarantine),
        ("atomic_state", test_atomic_state),
    ]
    try:
        for name, fn in cases:
            case(name, fn)
    except Exception as exc:  # noqa: BLE001
        print("[self-test] FAILED %s: %s" % (current["name"], exc), flush=True)
        return 1
    print("[self-test] ALL %d CASES PASSED" % len(cases), flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TIER-CD Run3 GPU1-only queue controller (GPU1 only; never uses GPU0)."
    )
    p.add_argument("--queue-dir", default=None, help="queue state/log directory")
    p.add_argument("--output-root", default=None, help="$OUTROOT/v1_tier tier output root")
    p.add_argument("--plan", default=None, help="Run3_plan.json path")
    p.add_argument("--report-dir", default=None, help="report directory (default repo docs/experiments/v1_tier)")
    p.add_argument("--repo-root", default=None)
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--max-jobs", type=int, default=2)
    p.add_argument("--poll-seconds", type=float, default=60.0)
    p.add_argument("--sample-seconds", type=float, default=45.0)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--retry-delay-seconds", type=float, default=60.0)
    p.add_argument("--gpu", type=int, default=1, help="must be 1 (GPU1 only)")
    p.add_argument("--self-test", action="store_true", help="run pure scheduler unit tests")
    p.add_argument("--internal-task", choices=("run2_diag", "arm"), default=None)
    p.add_argument("--arm", default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--seed", type=int, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    try:
        if args.internal_task:
            return run_internal_worker(args)
        return run_controller(args)
    except LockBusyError as exc:
        print("[queue_gpu1] ERROR: %s" % exc, file=sys.stderr, flush=True)
        return 1
    except QueueError as exc:
        print("[queue_gpu1] ERROR: %s" % exc, file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
