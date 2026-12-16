#!/usr/bin/env python3
"""Local/GPU smoke checks for the Run4 (TIER-CD v1_tier) training stack.

This tool is read-only with respect to the repository.  It verifies:

1. Run4 shell scripts (LF-only, no BOM, no CR, bash -n) and ``tools/queue_run4.py`` syntax.
2. The pre-registered ``Run4_plan.json`` gate (schema, GPU 1 only, screen arms,
   schedule, asset hashes including the local stats asset).
3. ``models/train.py`` CLI validation for all ten Run4 arms plus negative checks.
4. Deployment-ready model graphs and parameter/FLOP complexity for the five screen arms.
5. On a GPU 1 host (``CUDA_VISIBLE_DEVICES=1``), a short real training smoke for the
   B, A, E4 and I4 arms using ``--limit-train 3 --limit-test 1``.

GPU 0 is never touched: ``--gpu`` must be 1, ``CUDA_VISIBLE_DEVICES`` must not contain
0, and auto device selection only selects CUDA when ``CUDA_VISIBLE_DEVICES=1`` is set.
The tool never modifies ``models/``, docs, plans, or existing training outputs.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_REL = Path("train_scripts") / "v1_tier" / "Run4"
PLAN_REL = Path("docs") / "experiments" / "v1_tier" / "Run4_plan.json"
LOCAL_STATS_REL = Path("docs") / "experiments" / "v1_tier" / "Run4_ictpd_v4_center_stats.json"

SCRIPT_NAMES = (
    "common.sh",
    "prepare_assets.sh",
    "train_one.sh",
    "diagnose_one.sh",
    "summarize.sh",
    "train_screen.sh",
    "queue_gpu1.sh",
)

PLAN_SCHEMA = "run4-plan-1"
REPORT_SCHEMA = "run4-smoke-1"
REPORT_VERSION = 1

DEFAULT_OUTPUT_ROOT = "/home/yqwang/outputs/TIER-CD"
DEFAULT_CKPT_ROOT = "/share_datasets/yqwang/checkpoints/TIER-CD"
DEFAULT_DATA_ROOT = "/share_datasets/CD"
DEFAULT_ENCODER_WEIGHTS = (
    "/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth"
)

ASSET_SUBDIR = Path("v1_tier") / "assets" / "SYSU-CD-256"
BANK_FILENAME = "ictpd_bank_k16.pth"
STATS_FILENAME = "ictpd_v4_center_stats.json"
BANK_PATH_IN_PLAN = (
    "/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth"
)
STATS_PATH_IN_PLAN = (
    "/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/"
    "SYSU-CD-256/ictpd_v4_center_stats.json"
)
BANK_SHA = "fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c"
STATS_SHA = "e30ba7af3857251f9a51f640e592bc2d7ebac723991a9e1ef887952290f5534a"

# Deployment graph expectations (params exact, FLOPs at 256x256 for two inputs).
BASE_DEPLOY_PARAMS = 2_894_018
ROUTER_DEPLOY_PARAMS = 2_902_276
BASE_DEPLOY_FLOPS_G = 1.062109184
ROUTER_DEPLOY_FLOPS_G = 1.066586112
FLOPS_TOL_G = 1.0e-3
PARAMS_M_TOL = 5.0e-7

SCREEN_ARMS = ("B", "A", "I4", "E4_POINT", "E4")
MODEL_ARMS = ("B", "A", "E4", "E4_POINT", "I4")
TRAIN_SMOKE_ARMS = ("B", "A", "E4", "I4")

EXPECTED_ARM_TABLE: dict[str, dict[str, Any]] = {
    "B": {"router": "off", "ictpd": "off", "ecsr": "off", "bank": False, "stats": False},
    "A": {"router": "v3", "ictpd": "off", "ecsr": "off", "bank": False, "stats": False},
    "I4": {"router": "v3", "ictpd": "v4_full", "ecsr": "off", "bank": True, "stats": True},
    "E4_POINT": {
        "router": "off", "ictpd": "off", "ecsr": "v4_point", "bank": False, "stats": False,
    },
    "E4": {"router": "off", "ictpd": "off", "ecsr": "v4_full", "bank": False, "stats": False},
    "I4_SIGN": {
        "router": "v3", "ictpd": "v4_sign", "ecsr": "off", "bank": False, "stats": False,
    },
    "I4_NOINTERV": {
        "router": "v3", "ictpd": "v4_no_interv", "ecsr": "off", "bank": True, "stats": True,
    },
    "E4_PAIR": {
        "router": "off", "ictpd": "off", "ecsr": "v4_pair", "bank": False, "stats": False,
    },
    "A_E4": {"router": "v3", "ictpd": "off", "ecsr": "v4_full", "bank": False, "stats": False},
    "I4_E4": {
        "router": "v3", "ictpd": "v4_full", "ecsr": "v4_full", "bank": True, "stats": True,
    },
}

EXPECTED_SCHEDULE = {
    "ictpd_teacher_start": 5,
    "ictpd_student_start": 6,
    "ecsr_student_start": 5,
    "ramp_epochs": 5,
    "decay_start": 30,
    "end": 60,
    "ictpd_weight": 0.1,
    "ecsr_weight": 0.05,
}

BOM = b"\xef\xbb\xbf"


class CheckSkip(Exception):
    """A check that is intentionally not applicable and must not count as a pass."""


def require(condition: Any, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def oneline(text: Any, limit: int = 2000) -> str:
    value = " ".join(str(text).split())
    if len(value) > limit:
        value = value[: limit - 3] + "..."
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset_paths(ckpt_root: Path) -> tuple[Path, Path]:
    base = Path(ckpt_root) / ASSET_SUBDIR
    return base / BANK_FILENAME, base / STATS_FILENAME


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Context / CLI / runtime device policy
# ---------------------------------------------------------------------------


@dataclass
class SmokeContext:
    project_root: Path
    output_root: Path
    ckpt_root: Path
    data_root: Path
    device: str = "cpu"
    gpu: int = 1
    min_free_mib: int = 12000
    skip_train: bool = False
    keep: bool = False
    smoke_dir: Path = field(default_factory=lambda: Path("."))
    plan_path: Path | None = None
    plan: dict[str, Any] | None = None
    plan_sha: str | None = None
    arm_table: dict[str, dict[str, Any]] | None = None
    gpu_preflight_ok: bool = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run4 smoke checks (Run4 scripts, plan gate, train CLI, models, GPU1 train smoke).",
        allow_abbrev=False,
    )
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ckpt-root", default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto",
        help="auto selects CUDA only when CUDA_VISIBLE_DEVICES is already set to 1.",
    )
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--min-free-mib", type=int, default=12000)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--keep", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _refuse(reason: str) -> None:
    print(f"[smoke_run4] refusing: {reason}", file=sys.stderr)
    raise SystemExit(2)


def validate_gpu_flag(gpu: int) -> None:
    if int(gpu) != 1:
        _refuse(
            f"--gpu {gpu}: Run4 training only uses physical GPU 1 "
            "(CUDA_VISIBLE_DEVICES=1); GPU 0 is forbidden"
        )


def validate_env_cvd(raw: str | None) -> None:
    if raw is None:
        return
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    if any(p == "0" for p in parts):
        _refuse(
            f"CUDA_VISIBLE_DEVICES={raw!r} exposes GPU 0; Run4 only allows GPU 1 "
            "(CUDA_VISIBLE_DEVICES=1)"
        )
    if parts and parts != ["1"]:
        _refuse(
            f"CUDA_VISIBLE_DEVICES={raw!r} is forbidden; Run4 only allows physical GPU 1 "
            "(CUDA_VISIBLE_DEVICES=1)"
        )


def configure_device(requested: str) -> str:
    """Turn the requested device into 'cuda' or 'cpu' without ever exposing GPU 0."""
    validate_env_cvd(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if requested == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    if requested == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        return "cuda"
    # auto: never probe the host GPU unless GPU 1 was explicitly selected.
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or raw.strip() == "":
        return "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    try:
        import torch

        available = bool(torch.cuda.is_available())
    except Exception:
        available = False
    if available:
        return "cuda"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return "cpu"


# ---------------------------------------------------------------------------
# External tools (bash, nvidia-smi)
# ---------------------------------------------------------------------------


def _bash_candidates() -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def add(value: str | None) -> None:
        if value and value not in seen:
            seen.add(value)
            found.append(value)

    override = os.environ.get("SMOKE_BASH")
    if override is not None:
        add(override)
        return found
    # Prefer Git Bash on Windows ahead of WSL's System32 bash.exe.
    add(r"C:\Program Files\Git\bin\bash.exe")
    add(r"C:\Program Files\Git\usr\bin\bash.exe")
    add(r"C:\Program Files (x86)\Git\bin\bash.exe")
    add(r"C:\Program Files (x86)\Git\usr\bin\bash.exe")
    add(shutil.which("bash"))
    add("/bin/bash")
    add("/usr/bin/bash")
    return found


def find_bash() -> str | None:
    for candidate in _bash_candidates():
        try:
            proc = subprocess.run(
                [candidate, "-c", "echo bash-ok"],
                capture_output=True, text=True, timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout.strip() == "bash-ok":
            return candidate
    return None


def find_nvidia_smi() -> str | None:
    override = os.environ.get("SMOKE_NVIDIA_SMI")
    if override is not None:
        return override if override and Path(override).is_file() else None
    candidates: list[str] = []
    path_hit = shutil.which("nvidia-smi")
    if path_hit:
        candidates.append(path_hit)
    candidates.extend(["nvidia-smi", "/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"])
    for candidate in candidates:
        if os.path.isabs(candidate):
            if Path(candidate).is_file():
                return candidate
        else:
            hit = shutil.which(candidate)
            if hit:
                return hit
    return None


def parse_nvidia_smi(text: str) -> dict[int, tuple[float, float]]:
    """Parse ``index, memory.used, memory.total`` CSV rows into {index: (used, total)}."""
    rows: dict[int, tuple[float, float]] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise ValueError(f"nvidia-smi line {lineno}: expected 3 fields, got {line!r}")
        try:
            index = int(parts[0])
            used = float(parts[1])
            total = float(parts[2])
        except ValueError as exc:
            raise ValueError(f"nvidia-smi line {lineno}: invalid number in {line!r}") from exc
        rows[index] = (used, total)
    return rows


# ---------------------------------------------------------------------------
# Static script / artifact checks
# ---------------------------------------------------------------------------


def script_lf_bom_problems(scripts_dir: Path, names: tuple[str, ...] = SCRIPT_NAMES) -> list[str]:
    problems: list[str] = []
    scripts_dir = Path(scripts_dir)
    for name in names:
        path = scripts_dir / name
        if not path.is_file():
            problems.append(f"{name}: missing")
            continue
        raw = path.read_bytes()
        if raw.startswith(BOM):
            problems.append(f"{name}: UTF-8 BOM")
        if b"\r" in raw:
            problems.append(f"{name}: CR/CRLF bytes (must be LF-only)")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            problems.append(f"{name}: invalid UTF-8 ({exc})")
            continue
        if not text.startswith("#!/usr/bin/env bash"):
            problems.append(f"{name}: missing #!/usr/bin/env bash shebang")
        if "set -euo pipefail" not in text:
            problems.append(f"{name}: missing set -euo pipefail")
    return problems


def queue_tool_problems(path: Path) -> list[str]:
    if not path.is_file():
        return [f"queue_run4.py: missing at {path}"]
    problems: list[str] = []
    raw = path.read_bytes()
    if raw.startswith(BOM):
        problems.append("queue_run4.py: UTF-8 BOM")
    if b"\r" in raw:
        problems.append("queue_run4.py: CR/CRLF bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return problems + [f"queue_run4.py: invalid UTF-8 ({exc})"]
    try:
        compile(text, str(path), "exec")
    except SyntaxError as exc:
        problems.append(f"queue_run4.py: syntax error ({exc})")
    return problems


def readme_problems(path: Path) -> list[str]:
    if not path.is_file():
        return [f"README.md: missing at {path}"]
    problems: list[str] = []
    raw = path.read_bytes()
    if raw.startswith(BOM):
        problems.append("README.md: UTF-8 BOM")
    if b"\r" in raw:
        problems.append("README.md: CR/CRLF bytes (must be LF-only)")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        problems.append(f"README.md: invalid UTF-8 ({exc})")
    return problems


def check_scripts(ctx: SmokeContext, require: Callable[[Any, str], None]) -> str:
    scripts_dir = ctx.project_root / SCRIPTS_REL
    problems = script_lf_bom_problems(scripts_dir)
    require(not problems, "Run4 scripts invalid: " + "; ".join(problems))

    tool_problems = queue_tool_problems(ctx.project_root / "tools" / "queue_run4.py")
    require(not tool_problems, "; ".join(tool_problems))

    doc_problems = readme_problems(scripts_dir / "README.md")
    require(not doc_problems, "; ".join(doc_problems))

    bash = find_bash()
    if bash is None:
        bash_note = "bash unavailable (bash -n skipped)"
    else:
        for name in SCRIPT_NAMES:
            proc = subprocess.run(
                [bash, "-n", str(scripts_dir / name)],
                capture_output=True, text=True, timeout=60,
            )
            require(
                proc.returncode == 0,
                f"bash -n {name} failed rc={proc.returncode}: "
                f"{(proc.stderr or proc.stdout).strip()}",
            )
        bash_note = f"bash -n ok ({bash})"
    return (
        f"{len(SCRIPT_NAMES)} scripts LF/no BOM/no lone CR ok; "
        f"queue_run4.py compiles; README LF ok; {bash_note}"
    )


# ---------------------------------------------------------------------------
# Plan gate / arm table
# ---------------------------------------------------------------------------


def check_plan_gate(ctx: SmokeContext, require: Callable[[Any, str], None]) -> str:
    plan_path = ctx.plan_path or (ctx.project_root / PLAN_REL)
    require(plan_path.is_file(), f"plan missing: {plan_path}")
    raw = plan_path.read_bytes()
    ctx.plan_sha = hashlib.sha256(raw).hexdigest()
    try:
        plan = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        require(False, f"plan is not valid UTF-8 JSON: {exc}")
    require(isinstance(plan, dict), "plan root must be a JSON object")
    ctx.plan = plan

    require(plan.get("schema") == PLAN_SCHEMA, f"plan schema {plan.get('schema')!r} != {PLAN_SCHEMA!r}")
    require(plan.get("version") == "v1_tier", f"plan version {plan.get('version')!r} != 'v1_tier'")
    require(plan.get("dataset") == "SYSU", f"plan dataset {plan.get('dataset')!r} != 'SYSU'")
    require(plan.get("dataset_dir") == "SYSU-CD-256", f"plan dataset_dir {plan.get('dataset_dir')!r} != 'SYSU-CD-256'")
    require(plan.get("seed") == 42, f"plan seed {plan.get('seed')!r} != 42")
    require(plan.get("gpu") == 1, f"plan gpu {plan.get('gpu')!r} != 1 (Run4 is GPU 1 only)")
    require(plan.get("impl_version") == "run4-router-1", f"plan impl_version {plan.get('impl_version')!r} != 'run4-router-1'")
    require(plan.get("impl_version_num") == 4, f"plan impl_version_num {plan.get('impl_version_num')!r} != 4")
    require(plan.get("train_protocol") == "strict", f"plan train_protocol {plan.get('train_protocol')!r} != 'strict'")
    require(plan.get("eval_split") == "val", f"plan eval_split {plan.get('eval_split')!r} != 'val'")
    require(plan.get("epochs") == 200, f"plan epochs {plan.get('epochs')!r} != 200")
    require(plan.get("batch_size") == 16, f"plan batch_size {plan.get('batch_size')!r} != 16")

    # Schedule
    schedule = plan.get("schedule")
    require(isinstance(schedule, dict), "plan schedule missing/not object")
    for key, want in EXPECTED_SCHEDULE.items():
        require(key in schedule, f"plan schedule.{key} missing")
        got = schedule[key]
        if isinstance(want, float):
            require(
                isinstance(got, (int, float)) and abs(float(got) - want) <= 1e-12,
                f"plan schedule.{key}={got!r} != {want!r}",
            )
        else:
            require(got == want, f"plan schedule.{key}={got!r} != {want!r}")

    # Assets
    assets = plan.get("assets")
    require(isinstance(assets, dict), "plan assets missing/not object")
    bank = assets.get("ictpd_bank")
    stats = assets.get("ictpd_v4_center_stats")
    require(isinstance(bank, dict), "plan assets.ictpd_bank missing")
    require(isinstance(stats, dict), "plan assets.ictpd_v4_center_stats missing")
    require(bank.get("sha256") == BANK_SHA, f"plan bank sha {bank.get('sha256')!r} != {BANK_SHA}")
    require(stats.get("sha256") == STATS_SHA, f"plan stats sha {stats.get('sha256')!r} != {STATS_SHA}")
    require(bank.get("path") == BANK_PATH_IN_PLAN, f"plan bank path {bank.get('path')!r} != {BANK_PATH_IN_PLAN!r}")
    require(stats.get("path") == STATS_PATH_IN_PLAN, f"plan stats path {stats.get('path')!r} != {STATS_PATH_IN_PLAN!r}")

    # Local stats asset must exist and match the golden SHA.
    local_rel = stats.get("local_path")
    require(isinstance(local_rel, str) and local_rel, "plan stats local_path missing")
    local_stats = ctx.project_root / local_rel
    require(local_stats.is_file(), f"local stats asset missing: {local_stats}")
    local_sha = sha256_file(local_stats)
    require(local_sha == STATS_SHA, f"local stats sha {local_sha} != {STATS_SHA} ({local_stats})")

    # If the server-side assets are present here, verify their hashes too.
    for label, path_str, want_sha in (
        ("bank", BANK_PATH_IN_PLAN, BANK_SHA),
        ("stats", STATS_PATH_IN_PLAN, STATS_SHA),
    ):
        server_path = Path(path_str)
        if server_path.exists():
            require(server_path.is_file(), f"{label} asset is not a regular file: {server_path}")
            got_sha = sha256_file(server_path)
            require(got_sha == want_sha, f"{label} asset sha {got_sha} != {want_sha} ({server_path})")

    # Screen stage gate: approved, exact pre-registered arm order and flags.
    stages = plan.get("stages")
    require(isinstance(stages, dict), "plan stages missing/not object")
    screen = stages.get("screen")
    require(isinstance(screen, dict), "plan stages.screen missing/not object")
    require(screen.get("approved") is True, "plan stages.screen.approved must be true")
    arms = screen.get("arms")
    require(isinstance(arms, list) and arms, "plan stages.screen.arms must be a non-empty list")
    arm_names: list[str] = []
    for idx, entry in enumerate(arms):
        require(isinstance(entry, dict), f"plan stages.screen.arms[{idx}] is not an object")
        arm = entry.get("arm")
        require(isinstance(arm, str) and arm in EXPECTED_ARM_TABLE, f"plan screen arm {arm!r} not pre-registered")
        cfg = EXPECTED_ARM_TABLE[arm]
        require(
            entry.get("run") == f"Run4_{arm}_sysu_seed42_strict",
            f"plan screen arm {arm} run {entry.get('run')!r} != Run4_{arm}_sysu_seed42_strict",
        )
        require(entry.get("router_mode") == cfg["router"], f"plan screen arm {arm} router_mode {entry.get('router_mode')!r} != {cfg['router']!r}")
        require(entry.get("ictpd_mode") == cfg["ictpd"], f"plan screen arm {arm} ictpd_mode {entry.get('ictpd_mode')!r} != {cfg['ictpd']!r}")
        require(entry.get("ecsr_mode") == cfg["ecsr"], f"plan screen arm {arm} ecsr_mode {entry.get('ecsr_mode')!r} != {cfg['ecsr']!r}")
        arm_names.append(arm)
    require(
        tuple(arm_names) == SCREEN_ARMS,
        f"plan screen arms {tuple(arm_names)} != pre-registered {SCREEN_ARMS}",
    )
    for stage_name, stage in stages.items():
        if stage_name == "screen":
            continue
        if isinstance(stage, dict):
            require(
                stage.get("approved") is not True,
                f"plan stages.{stage_name}.approved must be false for screen smoke",
            )

    return (
        f"plan schema={PLAN_SCHEMA} gpu=1 screen approved; arms={list(arm_names)}; "
        f"bank sha and local stats sha verified (plan_sha256={ctx.plan_sha})"
    )


def load_arm_table(common_path: Path) -> dict[str, dict[str, Any]]:
    """Parse ``arm_config`` case branches from common.sh into the expected arm table shape."""
    common_path = Path(common_path)
    if not common_path.is_file():
        raise ValueError(f"common.sh missing: {common_path}")
    text = common_path.read_text(encoding="utf-8")
    func = re.search(r"arm_config\s*\(\)\s*\{(.*?)\n\}", text, re.S)
    if not func:
        raise ValueError(f"{common_path}: arm_config() not found")
    body = func.group(1)
    case = re.search(r"case\s+[\"']?\$arm[\"']?\s+in\s+(.*?)\n\s*esac\b", body, re.S)
    if not case:
        raise ValueError(f"{common_path}: arm_config case block not found")
    case_body = case.group(1)
    branches = list(re.finditer(r"^[ \t]*([A-Za-z0-9_]+)\)[ \t]*$", case_body, re.M))
    if not branches:
        raise ValueError(f"{common_path}: no arm branches found")
    table: dict[str, dict[str, Any]] = {}
    for idx, branch in enumerate(branches):
        arm = branch.group(1)
        if arm == "*":
            continue
        end = branches[idx + 1].start() if idx + 1 < len(branches) else len(case_body)
        segment = case_body[branch.end():end]
        parsed: dict[str, str] = {}
        for assign in re.finditer(
            r"\b(ROUTER|ICTPD|ECSR|NEED_BANK|NEED_STATS)=(\"[^\"]*\"|'[^']*'|[^\s;]+)",
            segment,
        ):
            parsed[assign.group(1)] = assign.group(2).strip().strip('"').strip("'")
        missing = [key for key in ("ROUTER", "ICTPD", "ECSR", "NEED_BANK", "NEED_STATS") if key not in parsed]
        if missing:
            raise ValueError(f"{common_path}: arm_config branch {arm!r} missing {missing}")
        if arm in table:
            raise ValueError(f"{common_path}: duplicate arm_config branch {arm!r}")
        table[arm] = {
            "router": parsed["ROUTER"],
            "ictpd": parsed["ICTPD"],
            "ecsr": parsed["ECSR"],
            "bank": parsed["NEED_BANK"] == "1",
            "stats": parsed["NEED_STATS"] == "1",
        }
    return table


# ---------------------------------------------------------------------------
# train.py CLI
# ---------------------------------------------------------------------------


def train_argv(
    ctx: SmokeContext,
    arm: str,
    cfg: dict[str, Any] | None = None,
    *,
    smoke: bool = False,
    output_root: Path | None = None,
    ckpt_root: Path | None = None,
) -> list[str]:
    """Build the models/train.py command line (no interpreter) for an arm."""
    cfg = cfg or EXPECTED_ARM_TABLE[arm]
    run_name = f"Smoke_Run4_{arm}" if smoke else f"Run4_{arm}_sysu_seed42_strict"
    epochs = "1" if smoke else "200"
    batch_size = "2" if smoke else "16"
    workers = "0" if smoke else "8"
    eval_workers = "0" if smoke else "4"
    eval_batch = "2" if smoke else "8"
    istart = "6" if cfg["ictpd"].startswith("v4_") else "5"
    out_root = Path(output_root) if output_root is not None else ctx.output_root
    run_ckpt_root = Path(ckpt_root) if ckpt_root is not None else ctx.ckpt_root

    argv = [
        "models/train.py",
        "--dataset", "SYSU",
        "--version", "v1_tier",
        "--run", run_name,
        "--seed", "42",
        "--protocol", "strict",
        "--tfm-mode", "diff_mean",
        "--batch-size", batch_size,
        "--epochs", epochs,
        "--aug", "basic",
        "--loss-type", "hinge",
        "--lovasz-weight", "2.0",
        "--warmup-epochs", "5",
        "--clip-grad", "1.0",
        "--workers", workers,
        "--eval-workers", eval_workers,
        "--eval-batch-size", eval_batch,
        "--lr-backbone", "1e-4",
        "--lr-head", "3e-4",
        "--weight-decay", "5e-4",
        "--min-lr", "1e-6",
        "--eval-every", "1",
        "--resume", "none",
        "--impl-version", "4",
        "--router-mode", cfg["router"],
        "--ictpd-mode", cfg["ictpd"],
        "--ecsr-mode", cfg["ecsr"],
        "--innovation-policy", "pulse",
        "--innovation-start", "5",
        "--innovation-ramp", "5",
        "--innovation-decay-start", "30",
        "--innovation-end", "60",
        "--ictpd-weight", "0.10",
        "--ecsr-weight", "0.05",
        "--ecsr-student-start", "5",
        "--ictpd-student-start", istart,
    ]
    if smoke:
        argv += ["--limit-train", "3", "--limit-test", "1"]
    else:
        argv += ["--master-port", "29701"]
    argv += [
        "--data-root", str(ctx.data_root),
        "--output-root", str(out_root),
        "--ckpt-root", str(run_ckpt_root),
    ]
    bank_path, stats_path = asset_paths(ctx.ckpt_root)
    if cfg["bank"]:
        argv += ["--ictpd-bank", str(bank_path), "--ictpd-bank-sha", BANK_SHA]
    if cfg["stats"]:
        argv += ["--ictpd-v4-stats", str(stats_path), "--ictpd-v4-stats-sha", STATS_SHA]
    return argv


def override_flag(argv: list[str], flag: str, value: str | None) -> list[str]:
    """Replace, add, or remove (value=None) a ``--flag value`` pair."""
    out: list[str] = []
    found = False
    i = 0
    while i < len(argv):
        if argv[i] == flag:
            found = True
            i += 2
            if value is not None:
                out.extend([flag, str(value)])
        else:
            out.append(argv[i])
            i += 1
    if not found and value is not None:
        out.extend([flag, str(value)])
    return out


def override_flags(argv: list[str], changes: dict[str, str | None]) -> list[str]:
    out = list(argv)
    for flag, value in changes.items():
        out = override_flag(out, flag, value)
    return out


def _import_train(project_root: Path) -> Any:
    root = str(Path(project_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    import importlib

    return importlib.import_module("models.train")


def _parse_validate(
    train: Any, argv: list[str], require: Callable[[Any, str], None], label: str
) -> argparse.Namespace:
    old_argv = sys.argv
    sys.argv = list(argv)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                ns = train.parse_args()
                train.validate_v1(ns)
            except SystemExit as exc:
                require(
                    False,
                    f"{label}: expected valid CLI but got SystemExit({exc.code}): "
                    f"{oneline(out.getvalue())[-500:]}",
                )
    finally:
        sys.argv = old_argv
    return ns


def _expect_rejected(
    train: Any, argv: list[str], require: Callable[[Any, str], None], label: str
) -> None:
    old_argv = sys.argv
    sys.argv = list(argv)
    out = io.StringIO()
    rejected = False
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                ns = train.parse_args()
                train.validate_v1(ns)
            except SystemExit:
                rejected = True
    finally:
        sys.argv = old_argv
    require(rejected, f"{label}: expected models/train.py to reject the CLI, but it was accepted")


def check_cli_args(ctx: SmokeContext, require: Callable[[Any, str], None]) -> str:
    common = ctx.project_root / SCRIPTS_REL / "common.sh"
    table = load_arm_table(common)
    require(
        table == EXPECTED_ARM_TABLE,
        f"common.sh arm_config table differs from pre-registered Run4 arms: {table}",
    )
    ctx.arm_table = table
    train = _import_train(ctx.project_root)

    for arm, cfg in EXPECTED_ARM_TABLE.items():
        argv = train_argv(ctx, arm, cfg)
        ns = _parse_validate(train, argv, require, f"arm {arm}")
        require(ns.dataset == "SYSU", f"{arm}: dataset {ns.dataset!r} != 'SYSU'")
        require(ns.version == "v1_tier", f"{arm}: version {ns.version!r} != 'v1_tier'")
        require(ns.protocol == "strict", f"{arm}: protocol {ns.protocol!r} != 'strict'")
        require(ns.tfm_mode == "diff_mean", f"{arm}: tfm_mode {ns.tfm_mode!r} != 'diff_mean'")
        require(ns.seed == 42, f"{arm}: seed {ns.seed} != 42")
        require(ns.epochs == 200 and ns.batch_size == 16, f"{arm}: recipe epochs/batch changed")
        require(ns.impl_version_num == 4, f"{arm}: impl_version_num {ns.impl_version_num} != 4")
        require(ns.router_mode == cfg["router"], f"{arm}: router_mode {ns.router_mode!r} != {cfg['router']!r}")
        require(ns.ictpd_mode == cfg["ictpd"], f"{arm}: ictpd_mode {ns.ictpd_mode!r} != {cfg['ictpd']!r}")
        require(ns.ecsr_mode == cfg["ecsr"], f"{arm}: ecsr_mode {ns.ecsr_mode!r} != {cfg['ecsr']!r}")
        require(ns.innovation_policy == "pulse", f"{arm}: innovation_policy {ns.innovation_policy!r} != 'pulse'")
        require(
            ns.innovation_start == 5 and ns.innovation_ramp == 5
            and ns.innovation_decay_start == 30 and ns.innovation_end == 60,
            f"{arm}: pulse schedule mismatch",
        )
        require(
            abs(ns.ictpd_weight - 0.10) <= 1e-12 and abs(ns.ecsr_weight - 0.05) <= 1e-12,
            f"{arm}: innovation weights {ns.ictpd_weight}/{ns.ecsr_weight} != 0.10/0.05",
        )
        require(ns.ecsr_student_start == 5, f"{arm}: ecsr_student_start {ns.ecsr_student_start} != 5")
        want_istart = 6 if cfg["ictpd"].startswith("v4_") else 5
        require(ns.ictpd_student_start == want_istart, f"{arm}: ictpd_student_start {ns.ictpd_student_start} != {want_istart}")
        require(bool(ns.ictpd_bank) == cfg["bank"], f"{arm}: --ictpd-bank presence {bool(ns.ictpd_bank)} != {cfg['bank']}")
        require(bool(ns.ictpd_v4_stats) == cfg["stats"], f"{arm}: --ictpd-v4-stats presence {bool(ns.ictpd_v4_stats)} != {cfg['stats']}")
        if cfg["bank"]:
            require(ns.ictpd_bank_sha == BANK_SHA, f"{arm}: bank sha {ns.ictpd_bank_sha!r} != {BANK_SHA}")
        if cfg["stats"]:
            require(ns.ictpd_v4_stats_sha == STATS_SHA, f"{arm}: stats sha {ns.ictpd_v4_stats_sha!r} != {STATS_SHA}")

    # The short GPU1 train-smoke command must validate against the same parser, without --smoke.
    for arm in TRAIN_SMOKE_ARMS:
        cfg = EXPECTED_ARM_TABLE[arm]
        tmp = ctx.smoke_dir / "_cli_check"
        smoke_argv = train_argv(
            ctx, arm, cfg, smoke=True, output_root=tmp / "out", ckpt_root=tmp / "ckpt",
        )
        require("--smoke" not in smoke_argv, f"{arm}: smoke argv must not contain --smoke")
        ns = _parse_validate(train, smoke_argv, require, f"train smoke arm {arm}")
        require(ns.run == f"Smoke_Run4_{arm}", f"{arm}: smoke run name {ns.run!r}")
        require(ns.epochs == 1 and ns.batch_size == 2, f"{arm}: smoke epochs/batch {ns.epochs}/{ns.batch_size}")
        require(ns.limit_train == 3 and ns.limit_test == 1, f"{arm}: smoke limits {ns.limit_train}/{ns.limit_test}")
        require(ns.workers == 0 and ns.eval_workers == 0 and ns.eval_batch_size == 2, f"{arm}: smoke loader args")
        require(ns.resume == "none", f"{arm}: smoke resume {ns.resume!r}")

    i4 = train_argv(ctx, "I4", EXPECTED_ARM_TABLE["I4"])
    b_arm = train_argv(ctx, "B", EXPECTED_ARM_TABLE["B"])
    negatives: list[tuple[str, list[str]]] = [
        ("legacy policy", override_flag(i4, "--innovation-policy", "legacy")),
        ("I4 student start 5", override_flag(i4, "--ictpd-student-start", "5")),
        ("I4 ictpd weight 0.20", override_flag(i4, "--ictpd-weight", "0.20")),
        ("I4 ecsr weight 0.10", override_flag(i4, "--ecsr-weight", "0.10")),
        (
            "I4 missing bank",
            override_flags(i4, {"--ictpd-bank": None, "--ictpd-bank-sha": None}),
        ),
        (
            "I4 missing v4 stats",
            override_flags(i4, {"--ictpd-v4-stats": None, "--ictpd-v4-stats-sha": None}),
        ),
        (
            "router v3 with concat tfm",
            override_flags(b_arm, {"--router-mode": "v3", "--tfm-mode": "concat"}),
        ),
        ("non-smoke epochs 201", override_flag(b_arm, "--epochs", "201")),
        ("lovasz-weight 1.0", override_flag(b_arm, "--lovasz-weight", "1.0")),
        ("unknown --smoke flag", list(i4) + ["--smoke"]),
    ]
    for label, argv in negatives:
        _expect_rejected(train, argv, require, label)

    return (
        f"validated {len(EXPECTED_ARM_TABLE)} arms + {len(TRAIN_SMOKE_ARMS)} smoke CLIs + "
        f"{len(negatives)} negative cases against models/train.py (impl-version 4)"
    )


# ---------------------------------------------------------------------------
# GPU1 preflight / model complexity
# ---------------------------------------------------------------------------


def check_gpu1_preflight(ctx: SmokeContext, require: Callable[[Any, str], None]) -> str:
    if ctx.device != "cuda":
        raise CheckSkip("device=cpu; GPU1 preflight not applicable")
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "1",
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} != '1'",
    )
    smi = find_nvidia_smi()
    require(
        smi is not None,
        "nvidia-smi not found; GPU1 preflight cannot verify free memory "
        "(run on the server GPU1 host or use --device cpu --skip-train)",
    )
    proc = subprocess.run(
        [smi, "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    require(
        proc.returncode == 0,
        f"nvidia-smi failed rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()}",
    )
    try:
        rows = parse_nvidia_smi(proc.stdout)
    except ValueError as exc:
        require(False, str(exc))
    require(1 in rows, f"GPU 1 not listed by nvidia-smi (visible rows: {sorted(rows)})")
    used, total = rows[1]
    require(total > 0, f"GPU1 reported invalid total memory {total}")
    free = total - used
    require(
        free >= ctx.min_free_mib,
        f"GPU1 has {free:.0f} MiB free ({used:.0f}/{total:.0f} used) < --min-free-mib "
        f"{ctx.min_free_mib}; free GPU1 or rerun later (never switch to GPU 0)",
    )
    try:
        import torch
    except Exception as exc:
        require(False, f"torch import failed: {type(exc).__name__}: {exc}")
    require(torch.cuda.is_available(), "torch.cuda.is_available() is False with CUDA_VISIBLE_DEVICES=1")
    count = int(torch.cuda.device_count())
    require(count >= 1, f"torch sees no visible CUDA device (count={count})")
    try:
        name = torch.cuda.get_device_name(0)
    except Exception as exc:
        name = f"unknown ({exc})"
    ctx.gpu_preflight_ok = True
    return (
        f"GPU1 free {free:.0f}/{total:.0f} MiB >= {ctx.min_free_mib}; "
        f"CUDA_VISIBLE_DEVICES=1; torch cuda device={name}"
    )


def _args_dict_for_arm(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": "SYSU",
        "version": "v1_tier",
        "protocol": "strict",
        "seed": 42,
        "tfm_mode": "diff_mean",
        "deep_supervision": False,
        "joint_encode": False,
        "ictpd_mode": cfg["ictpd"],
        "ecsr_mode": cfg["ecsr"],
        "router_mode": cfg["router"],
        "impl_version_num": 4,
    }


def check_model_complexity(ctx: SmokeContext, require: Callable[[Any, str], None]) -> str:
    if ctx.device == "cuda":
        if not ctx.gpu_preflight_ok:
            raise CheckSkip("GPU1 preflight did not pass; model/complexity check skipped on GPU")
    else:
        require(ctx.device == "cpu", f"unexpected device {ctx.device!r}")

    try:
        import torch
    except Exception as exc:
        require(False, f"torch import failed: {type(exc).__name__}: {exc}")

    root = str(ctx.project_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from models.build import build_deploy_model, build_model
        from models.complexity import model_complexity
        from models.model import deploy_state_dict
    except Exception as exc:
        require(False, f"models import failed from {root}: {type(exc).__name__}: {exc}")

    dev = torch.device("cuda" if ctx.device == "cuda" else "cpu")
    if dev.type == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but torch.cuda.is_available() is False")

    pieces: list[str] = []
    for arm in MODEL_ARMS:
        cfg = EXPECTED_ARM_TABLE[arm]
        args_dict = _args_dict_for_arm(cfg)
        try:
            torch.manual_seed(11)
            full = build_model(args_dict, encoder_weights=None, pretrained=False)
            deploy = build_deploy_model(args_dict)
        except Exception as exc:
            require(False, f"{arm}: model build failed: {type(exc).__name__}: {exc}")

        # Parameter counts (deployment graph).
        want_params = ROUTER_DEPLOY_PARAMS if cfg["router"] == "v3" else BASE_DEPLOY_PARAMS
        got_params = int(sum(p.numel() for p in deploy.parameters()))
        require(
            got_params == want_params,
            f"{arm}: deploy params {got_params} ({got_params / 1e6:.6f}M) != "
            f"{want_params} ({want_params / 1e6:.6f}M)",
        )

        # Deployment key structure: routers only with router_mode=v3; no training heads.
        dep_sd = deploy.state_dict()
        router_keys = [k for k in dep_sd if k.startswith("routers.")]
        require(
            (len(router_keys) > 0) == (cfg["router"] == "v3"),
            f"{arm}: deploy router keys={len(router_keys)} but router_mode={cfg['router']!r}",
        )
        for bad_prefix in ("ictpd.", "ecsr.", "aux2.", "aux3."):
            offenders = [k for k in dep_sd if k.startswith(bad_prefix)]
            require(
                not offenders,
                f"{arm}: deploy state contains training-only {bad_prefix} keys: {offenders[:3]}",
            )

        # deploy_state_dict(full) must equal the deployment model state exactly.
        full_sd = full.state_dict()
        filtered = deploy_state_dict(full_sd)
        require(
            set(filtered) == set(dep_sd),
            f"{arm}: deploy_state_dict(full) keys differ from deploy model: "
            f"extra={sorted(set(filtered) - set(dep_sd))[:3]} "
            f"missing={sorted(set(dep_sd) - set(filtered))[:3]}",
        )
        try:
            deploy.load_state_dict(filtered, strict=True)
        except Exception as exc:
            require(False, f"{arm}: strict load of filtered state into deploy model failed: {exc}")

        # Eval-mode logits must agree between full training graph and deploy graph.
        full.eval()
        deploy.eval()
        gen = torch.Generator(device="cpu").manual_seed(13)
        t1 = torch.randn(1, 3, 64, 64, generator=gen)
        t2 = torch.randn(1, 3, 64, 64, generator=gen)
        if dev.type == "cuda":
            full = full.to(dev)
            deploy = deploy.to(dev)
            t1 = t1.to(dev)
            t2 = t2.to(dev)
        with torch.no_grad():
            try:
                out_full = full(t1, t2)
                out_deploy = deploy(t1, t2)
            except Exception as exc:
                require(False, f"{arm}: inference forward failed: {type(exc).__name__}: {exc}")
        require(
            torch.is_tensor(out_full) and torch.is_tensor(out_deploy),
            f"{arm}: eval forward must return logits tensors, got {type(out_full).__name__}/{type(out_deploy).__name__}",
        )
        require(
            tuple(out_full.shape) == tuple(out_deploy.shape),
            f"{arm}: eval logits shape {tuple(out_full.shape)} != {tuple(out_deploy.shape)}",
        )
        require(out_full.shape[0] == 1, f"{arm}: unexpected eval logits batch shape {tuple(out_full.shape)}")
        max_diff = float((out_full - out_deploy).abs().max().item())
        require(
            max_diff <= 1.0e-6,
            f"{arm}: full vs deploy eval logits differ by {max_diff:.3e} (> 1e-6)",
        )

        # Complexity at 256x256 with two inputs.
        try:
            info = model_complexity(
                full, input_size=256, device=dev, verbose=False, deploy_model=deploy,
            )
        except Exception as exc:
            require(False, f"{arm}: model_complexity failed: {type(exc).__name__}: {exc}")
        deploy_m = float(info.get("deploy_params_m"))
        require(
            abs(deploy_m - want_params / 1e6) <= PARAMS_M_TOL,
            f"{arm}: complexity deploy_params_m {deploy_m:.9f} != {want_params / 1e6:.6f}",
        )
        require(
            int(info.get("deploy_params", -1)) == want_params,
            f"{arm}: complexity deploy_params {info.get('deploy_params')} != {want_params}",
        )
        expected_flops = ROUTER_DEPLOY_FLOPS_G if cfg["router"] == "v3" else BASE_DEPLOY_FLOPS_G
        got_flops = info.get("flops_g")
        if got_flops is None:
            err = str(info.get("flops_error", ""))
            lowered = err.lower()
            require(
                "fvcore" in lowered or "no module named" in lowered,
                f"{arm}: FLOPs unavailable for a non-fvcore reason: {err}",
            )
            flops_note = "flops=skipped (fvcore missing)"
        else:
            flops = float(got_flops)
            require(
                abs(flops - expected_flops) <= FLOPS_TOL_G,
                f"{arm}: deploy FLOPs {flops:.6f}G != expected {expected_flops:.6f}G "
                f"(tol {FLOPS_TOL_G}G)",
            )
            flops_note = f"flops={flops:.6f}G"
        pieces.append(f"{arm}: {want_params / 1e6:.6f}M {flops_note}")

    return f"{ctx.device} model graphs OK; " + "; ".join(pieces)


# ---------------------------------------------------------------------------
# Real GPU1 training smoke
# ---------------------------------------------------------------------------


def dataset_layout_problems(data_root: Path) -> list[str]:
    dataset_dir = Path(data_root) / "SYSU-CD-256"
    if not dataset_dir.is_dir():
        return [f"dataset dir missing: {dataset_dir}"]
    patch_layout = (
        (dataset_dir / "A").is_dir()
        and (dataset_dir / "B").is_dir()
        and (dataset_dir / "label").is_dir()
        and (dataset_dir / "list").is_dir()
    )
    split_layout = (dataset_dir / "train" / "T1").is_dir() and (dataset_dir / "val" / "T1").is_dir()
    if patch_layout:
        problems: list[str] = []
        for split in ("train", "val"):
            list_path = dataset_dir / "list" / f"{split}.txt"
            if not list_path.is_file():
                problems.append(f"missing {list_path}")
            elif list_path.stat().st_size == 0:
                problems.append(f"empty {list_path}")
        return problems
    if split_layout:
        return []
    return [
        f"{dataset_dir} has neither patch layout (A,B,label,list/) nor split layout (train/T1,val/T1)"
    ]


def expected_innovation(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "ictpd_mode": cfg["ictpd"],
        "ecsr_mode": cfg["ecsr"],
        "router_mode": cfg["router"],
        "policy": "pulse",
        "start": 5,
        "ramp": 5,
        "decay_start": 30,
        "end": 60,
        "ecsr_student_start": 5,
        "ictpd_student_start": 6 if cfg["ictpd"].startswith("v4_") else 5,
        "ictpd_weight": 0.1,
        "ecsr_weight": 0.05,
    }


def _check_innov_block(
    block: Any, prefix: str, cfg: dict[str, Any], require: Callable[[Any, str], None],
    *, impl_version: bool,
) -> None:
    require(isinstance(block, dict), f"{prefix} missing/not an object")
    expected = expected_innovation(cfg)
    for key, want in expected.items():
        require(key in block, f"{prefix}.{key} missing")
        got = block[key]
        if isinstance(want, float):
            require(
                isinstance(got, (int, float)) and abs(float(got) - want) <= 1e-12,
                f"{prefix}.{key}={got!r} != {want!r}",
            )
        else:
            require(got == want, f"{prefix}.{key}={got!r} != {want!r}")
    if impl_version:
        require(
            block.get("impl_version") == "run4-router-1",
            f"{prefix}.impl_version={block.get('impl_version')!r} != 'run4-router-1'",
        )


def verify_train_smoke_outputs(
    arm: str,
    cfg: dict[str, Any],
    run_dir: Path,
    require: Callable[[Any, str], None],
) -> str:
    run_dir = Path(run_dir)
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary.json"
    innov_path = run_dir / "innovation_stats.jsonl"
    require(config_path.is_file(), f"{arm}: missing config.json at {config_path}")
    require(summary_path.is_file(), f"{arm}: missing summary.json at {summary_path}")
    require(innov_path.is_file(), f"{arm}: missing innovation_stats.jsonl at {innov_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        require(False, f"{arm}: invalid JSON output: {exc}")
    require(isinstance(config, dict), f"{arm}: config.json root is not an object")
    require(isinstance(summary, dict), f"{arm}: summary.json root is not an object")

    # config.json
    require(config.get("dataset") == "SYSU-CD-256", f"{arm}: config.dataset {config.get('dataset')!r} != 'SYSU-CD-256'")
    require(config.get("version") == "v1_tier", f"{arm}: config.version {config.get('version')!r} != 'v1_tier'")
    require(config.get("run") == f"Smoke_Run4_{arm}", f"{arm}: config.run {config.get('run')!r}")
    require(config.get("protocol") == "strict", f"{arm}: config.protocol {config.get('protocol')!r} != 'strict'")
    require(config.get("eval_split") == "val", f"{arm}: config.eval_split {config.get('eval_split')!r} != 'val'")
    require(config.get("seed") == 42, f"{arm}: config.seed {config.get('seed')!r} != 42")
    require(config.get("epochs") == 1, f"{arm}: config.epochs {config.get('epochs')!r} != 1")
    require(config.get("batch_size") == 2, f"{arm}: config.batch_size {config.get('batch_size')!r} != 2")
    require(config.get("limit_train") == 3, f"{arm}: config.limit_train {config.get('limit_train')!r} != 3")
    require(config.get("limit_test") == 1, f"{arm}: config.limit_test {config.get('limit_test')!r} != 1")
    require(config.get("workers") == 0 and config.get("eval_workers") == 0, f"{arm}: config worker counts")
    require(config.get("impl_version") == "run4-router-1", f"{arm}: config.impl_version {config.get('impl_version')!r}")
    require(config.get("impl_version_num") == 4, f"{arm}: config.impl_version_num {config.get('impl_version_num')!r}")
    require(config.get("router_mode") == cfg["router"], f"{arm}: config.router_mode {config.get('router_mode')!r}")
    require(config.get("ictpd_mode") == cfg["ictpd"], f"{arm}: config.ictpd_mode {config.get('ictpd_mode')!r}")
    require(config.get("ecsr_mode") == cfg["ecsr"], f"{arm}: config.ecsr_mode {config.get('ecsr_mode')!r}")
    require(
        config.get("ictpd_bank_sha") == (BANK_SHA if cfg["bank"] else ""),
        f"{arm}: config.ictpd_bank_sha {config.get('ictpd_bank_sha')!r} mismatch",
    )
    require(
        config.get("ictpd_v4_stats_sha") == (STATS_SHA if cfg["stats"] else ""),
        f"{arm}: config.ictpd_v4_stats_sha {config.get('ictpd_v4_stats_sha')!r} mismatch",
    )
    _check_innov_block(config.get("innovation"), "config.innovation", cfg, require, impl_version=True)

    if cfg["bank"]:
        bank_info = config.get("ictpd_bank")
        require(isinstance(bank_info, dict), f"{arm}: config.ictpd_bank missing/not object")
        require(bank_info.get("sha256") == BANK_SHA, f"{arm}: config.ictpd_bank.sha256 {bank_info.get('sha256')!r} != {BANK_SHA}")
    else:
        require(config.get("ictpd_bank") is None, f"{arm}: config.ictpd_bank should be null")
    if cfg["stats"]:
        stats_info = config.get("ictpd_v4_center_stats")
        require(isinstance(stats_info, dict), f"{arm}: config.ictpd_v4_center_stats missing/not object")
        require(
            stats_info.get("sha256") == STATS_SHA,
            f"{arm}: config.ictpd_v4_center_stats.sha256 {stats_info.get('sha256')!r} != {STATS_SHA}",
        )
    else:
        require(config.get("ictpd_v4_center_stats") is None, f"{arm}: config.ictpd_v4_center_stats should be null")

    # summary.json
    require(
        isinstance(summary.get("finished"), str) and bool(summary.get("finished", "").strip()),
        f"{arm}: summary.finished missing/empty",
    )
    require(summary.get("protocol") == "strict", f"{arm}: summary.protocol {summary.get('protocol')!r} != 'strict'")
    require(summary.get("eval_split") == "val", f"{arm}: summary.eval_split {summary.get('eval_split')!r} != 'val'")
    require(summary.get("run") == f"Smoke_Run4_{arm}", f"{arm}: summary.run {summary.get('run')!r}")
    require(summary.get("dataset") == "SYSU-CD-256", f"{arm}: summary.dataset {summary.get('dataset')!r}")
    require(summary.get("seed") == 42, f"{arm}: summary.seed {summary.get('seed')!r}")
    require(summary.get("epochs") == 1, f"{arm}: summary.epochs {summary.get('epochs')!r} != 1")
    require(summary.get("impl_version") == "run4-router-1", f"{arm}: summary.impl_version {summary.get('impl_version')!r}")
    require(summary.get("router_mode") == cfg["router"], f"{arm}: summary.router_mode {summary.get('router_mode')!r}")
    _check_innov_block(summary.get("innovation"), "summary.innovation", cfg, require, impl_version=False)

    want_params_m = (ROUTER_DEPLOY_PARAMS if cfg["router"] == "v3" else BASE_DEPLOY_PARAMS) / 1e6
    got_params_m = summary.get("params_m")
    require(
        isinstance(got_params_m, (int, float)) and abs(float(got_params_m) - want_params_m) <= PARAMS_M_TOL,
        f"{arm}: summary.params_m={got_params_m!r} != {want_params_m:.6f}M",
    )
    want_flops_g = ROUTER_DEPLOY_FLOPS_G if cfg["router"] == "v3" else BASE_DEPLOY_FLOPS_G
    got_flops_g = summary.get("flops_g")
    require(
        isinstance(got_flops_g, (int, float)) and abs(float(got_flops_g) - want_flops_g) <= FLOPS_TOL_G,
        f"{arm}: summary.flops_g={got_flops_g!r} != {want_flops_g:.6f}G",
    )
    if cfg["bank"]:
        bank_info = summary.get("ictpd_bank")
        require(isinstance(bank_info, dict), f"{arm}: summary.ictpd_bank missing/not object")
        require(bank_info.get("sha256") == BANK_SHA, f"{arm}: summary.ictpd_bank.sha256 mismatch")
    else:
        require(summary.get("ictpd_bank") is None, f"{arm}: summary.ictpd_bank should be null")
    if cfg["stats"]:
        stats_info = summary.get("ictpd_v4_center_stats")
        require(isinstance(stats_info, dict), f"{arm}: summary.ictpd_v4_center_stats missing/not object")
        require(stats_info.get("sha256") == STATS_SHA, f"{arm}: summary.ictpd_v4_center_stats.sha256 mismatch")
    else:
        require(summary.get("ictpd_v4_center_stats") is None, f"{arm}: summary.ictpd_v4_center_stats should be null")

    # innovation_stats.jsonl
    raw_lines = [ln for ln in innov_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    require(len(raw_lines) >= 1, f"{arm}: innovation_stats.jsonl is empty")
    try:
        entry = json.loads(raw_lines[0])
    except json.JSONDecodeError as exc:
        require(False, f"{arm}: innovation_stats.jsonl invalid JSON: {exc}")
    require(isinstance(entry, dict), f"{arm}: innovation_stats.jsonl first line is not an object")
    for key in (
        "epoch", "innovation_policy", "innovation_ramp", "i_weight_eff", "e_weight_eff",
        "main_loss", "total_loss",
    ):
        require(key in entry, f"{arm}: innovation_stats.jsonl missing key {key!r}")
    require(entry.get("innovation_policy") == "pulse", f"{arm}: innovation_policy {entry.get('innovation_policy')!r} != 'pulse'")
    require(entry.get("epoch") == 0, f"{arm}: first innovation_stats epoch {entry.get('epoch')!r} != 0")
    if cfg["ictpd"].startswith("v4_"):
        require(
            any(k.startswith("i4_") for k in entry),
            f"{arm}: innovation_stats.jsonl missing i4_* fields for ictpd_mode={cfg['ictpd']}",
        )
    if cfg["ecsr"].startswith("v4_"):
        require(
            any(k.startswith("e4_") for k in entry),
            f"{arm}: innovation_stats.jsonl missing e4_* fields for ecsr_mode={cfg['ecsr']}",
        )

    return (
        f"params={float(got_params_m):.6f}M flops={float(got_flops_g):.6f}G "
        f"epoch={entry.get('epoch')} total_loss={float(entry.get('total_loss', 0.0)):.4f}"
    )


def _subprocess_env(ctx: SmokeContext) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env["GPU"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "1" if ctx.device == "cuda" else ""
    env["PYTHONUNBUFFERED"] = "1"
    root = str(ctx.project_root.resolve())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root if not existing else root + os.pathsep + existing
    return env


def _log_tail(path: Path, max_lines: int = 12, max_chars: int = 900) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(log unreadable)"
    text = " | ".join(line.strip() for line in lines[-max_lines:] if line.strip())
    if len(text) > max_chars:
        text = "..." + text[-max_chars:]
    return text or "(empty log)"


def check_train_smoke(ctx: SmokeContext, require: Callable[[Any, str], None]) -> str:
    if ctx.skip_train:
        raise CheckSkip("--skip-train requested; real train smoke skipped")
    if ctx.device != "cuda":
        raise CheckSkip(
            "device=cpu: the real train smoke requires GPU 1 on the server "
            "(CUDA_VISIBLE_DEVICES=1); pass --skip-train on CPU hosts"
        )
    if not ctx.gpu_preflight_ok:
        raise CheckSkip("GPU1 preflight did not pass; real train smoke skipped")

    dataset_problems = dataset_layout_problems(ctx.data_root)
    require(
        not dataset_problems,
        "dataset not ready for smoke train: "
        + "; ".join(dataset_problems)
        + f" (expected under --data-root {ctx.data_root}); "
        "run on the server or pass --skip-train",
    )
    bank_path, stats_path = asset_paths(ctx.ckpt_root)
    require(
        bank_path.is_file(),
        f"ICTPD bank missing: {bank_path}; run train_scripts/v1_tier/Run4/prepare_assets.sh "
        "on the server (or pass --skip-train)",
    )
    bank_sha = sha256_file(bank_path)
    require(bank_sha == BANK_SHA, f"ICTPD bank sha {bank_sha} != {BANK_SHA} ({bank_path})")
    require(
        stats_path.is_file(),
        f"ICTPD v4 stats missing: {stats_path}; run train_scripts/v1_tier/Run4/prepare_assets.sh "
        "on the server (or pass --skip-train)",
    )
    stats_sha = sha256_file(stats_path)
    require(stats_sha == STATS_SHA, f"ICTPD v4 stats sha {stats_sha} != {STATS_SHA} ({stats_path})")
    weights = Path(DEFAULT_ENCODER_WEIGHTS)
    require(
        weights.is_file(),
        f"default encoder weights missing: {weights}; smoke train needs the server weights "
        "(pass --skip-train on hosts without them)",
    )

    details: list[str] = []
    for arm in TRAIN_SMOKE_ARMS:
        cfg = EXPECTED_ARM_TABLE[arm]
        tmp_root = ctx.smoke_dir / f"tmp_train_{arm}"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        out_root = tmp_root / "outputs"
        ckpt_root = tmp_root / "ckpts"
        out_root.mkdir(parents=True, exist_ok=True)
        ckpt_root.mkdir(parents=True, exist_ok=True)
        run_dir = out_root / "v1_tier" / f"Smoke_Run4_{arm}" / "SYSU-CD-256"
        log_path = ctx.smoke_dir / f"train_smoke_{arm}.log"
        argv = train_argv(
            ctx, arm, cfg, smoke=True, output_root=out_root, ckpt_root=ckpt_root,
        )
        cmd = [sys.executable, *argv]
        print(f"[smoke_run4] train_smoke {arm}: starting ({' '.join(cmd)})", flush=True)
        with open(log_path, "w", encoding="utf-8") as log_fh:
            log_fh.write("$ " + " ".join(cmd) + "\n")
            log_fh.flush()
            proc = subprocess.run(
                cmd,
                cwd=str(ctx.project_root),
                env=_subprocess_env(ctx),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            require(
                False,
                f"{arm}: train smoke exited rc={proc.returncode}; log={log_path}; "
                f"tail: {_log_tail(log_path)}",
            )
        detail = verify_train_smoke_outputs(arm, cfg, run_dir, require)
        if not ctx.keep:
            shutil.rmtree(tmp_root, ignore_errors=True)
        details.append(f"{arm}: rc=0 {detail}")

    return f"{len(TRAIN_SMOKE_ARMS)} GPU1 arms (limit-train=3, limit-test=1); " + "; ".join(details)


# ---------------------------------------------------------------------------
# Check runner / report
# ---------------------------------------------------------------------------


def environment_info(ctx: SmokeContext) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "project_root": str(ctx.project_root),
        "device": ctx.device,
        "gpu_flag": ctx.gpu,
        "min_free_mib": ctx.min_free_mib,
        "skip_train": ctx.skip_train,
        "keep": ctx.keep,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_version"] = torch.version.cuda
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda_device_count"] = int(torch.cuda.device_count())
        if info["torch_cuda_available"]:
            info["gpu_names"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception as exc:
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info


def collect_checks(ctx: SmokeContext) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def run(name: str, fn: Callable[[SmokeContext, Callable[[Any, str], None]], str], required: bool) -> None:
        started = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                details = fn(ctx, require)
            status = "passed"
        except CheckSkip as exc:
            status = "skipped"
            details = str(exc)
        except AssertionError as exc:
            status = "failed"
            details = str(exc) or "assertion failed"
        except Exception as exc:
            status = "failed"
            tb = traceback.format_exc().strip().splitlines()
            details = f"{type(exc).__name__}: {exc} | " + " | ".join(tb[-3:])
        elapsed = round(time.time() - started, 3)
        detail_text = oneline(details)
        entry = {
            "name": name,
            "status": status,
            "required": bool(required),
            "seconds": elapsed,
            "details": detail_text,
        }
        checks.append(entry)
        print(f"[smoke_run4] {status:7s} {name} ({elapsed:.1f}s): {detail_text}", flush=True)

    run("scripts", check_scripts, True)
    run("plan_gate", check_plan_gate, True)
    run("train_cli", check_cli_args, True)
    run("gpu1_preflight", check_gpu1_preflight, ctx.device == "cuda")
    run("model_complexity", check_model_complexity, True)
    run("train_smoke", check_train_smoke, not ctx.skip_train)
    return checks


def summarize_checks(checks: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    for check in checks:
        counts[check["status"]] = counts.get(check["status"], 0) + 1
    required_not_passed = [
        check for check in checks if check["required"] and check["status"] != "passed"
    ]
    return {
        "total": len(checks),
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "failed_required": sum(
            1 for check in checks if check["required"] and check["status"] == "failed"
        ),
        "skipped_required": sum(
            1 for check in checks if check["required"] and check["status"] == "skipped"
        ),
        "required": sum(1 for check in checks if check["required"]),
        "required_not_passed": len(required_not_passed),
        "all_required_passed": not required_not_passed,
        "seconds": round(elapsed, 3),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_gpu_flag(args.gpu)
    if args.min_free_mib < 0:
        _refuse(f"--min-free-mib {args.min_free_mib} must be >= 0")
    device = configure_device(args.device)

    project_root = Path(args.project_root).resolve()
    output_root = Path(args.output_root).resolve()
    ckpt_root = Path(args.ckpt_root)
    data_root = Path(args.data_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    smoke_dir = output_root / "_smoke" / "v1_tier" / f"Run4_{timestamp}"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    ctx = SmokeContext(
        project_root=project_root,
        output_root=output_root,
        ckpt_root=ckpt_root,
        data_root=data_root,
        device=device,
        gpu=args.gpu,
        min_free_mib=args.min_free_mib,
        skip_train=bool(args.skip_train),
        keep=bool(args.keep),
        smoke_dir=smoke_dir,
        plan_path=project_root / PLAN_REL,
    )

    started = time.time()
    checks = collect_checks(ctx)
    elapsed = time.time() - started
    summary = summarize_checks(checks, elapsed)

    report = {
        "schema": REPORT_SCHEMA,
        "version": REPORT_VERSION,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "out_dir": str(smoke_dir),
        "plan_sha256": ctx.plan_sha,
        "device": ctx.device,
        "gpu_flag": ctx.gpu,
        "min_free_mib": ctx.min_free_mib,
        "skip_train": ctx.skip_train,
        "keep": ctx.keep,
        "env": environment_info(ctx),
        "checks": checks,
        "summary": summary,
    }
    report_path = smoke_dir / "smoke_report.json"
    _write_json_atomic(report_path, report)
    print(
        f"[smoke_run4] summary: passed={summary['passed']} failed={summary['failed']} "
        f"skipped={summary['skipped']} all_required_passed={summary['all_required_passed']} "
        f"report={report_path}",
        flush=True,
    )
    return 0 if summary["all_required_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
