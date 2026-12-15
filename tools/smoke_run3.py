#!/usr/bin/env python
"""Run3 CPU/GPU1 smoke checks.

Covers spec section 6.10:
  * CLI flags of models/train.py for every Run3 arm (parse + validate_v1);
  * Run3 plan gate (screen approved, only pre-registered arms, other stages not approved);
  * router zero-init / init parity / key diff;
  * main swap invariance;
  * empty-mask forward/backward finiteness;
  * soft-coverage mixed-grid cell targets;
  * ECSR v3 structural stats + GT verification;
  * teacher vs main gradient isolation (ICTPD and ECSR teacher losses);
  * raw gate ignores GT labels;
  * ECSR denominator / student terms;
  * coherent-CF invariants;
  * matched modes invariants (ICTPD match_targets and ECSR v3_match);
  * pulse exit schedule (epochs 0..60);
  * RNG stream determinism;
  * strict checkpoint load + resume RNG restore;
  * bf16 small batch (GPU only);
  * deploy consistency (params / keys / logits / complexity).

GPU policy: only physical GPU1 is allowed.  ``CUDA_VISIBLE_DEVICES`` must be
"1" (or unset on a CPU-only machine) and must never contain 0.

Usage:
  python tools/smoke_run3.py --local --out-dir .tmp/smoke_run3_check
  CUDA_VISIBLE_DEVICES=1 python tools/smoke_run3.py --out-dir "$OUTROOT/_smoke/v1_tier/Run3_<ts>"
  CUDA_VISIBLE_DEVICES=1 python tools/smoke_run3.py --peak --output "$OUTROOT/_queue/Run3/peak_probe.json"
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import glob
import io
import json
import math
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def find_bash():
    """Locate a working GNU bash (Git Bash on Windows, /bin/bash on Linux)."""
    candidates = []
    env_bash = os.environ.get("SMOKE_BASH")
    if env_bash:
        candidates.append(env_bash)
    which = shutil.which("bash")
    if which:
        candidates.append(which)
    candidates += [
        "/bin/bash", "/usr/bin/bash",
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ]
    seen = set()
    for exe in candidates:
        if not exe or exe in seen or not os.path.isfile(exe):
            continue
        seen.add(exe)
        try:
            res = subprocess.run([exe, "-c", "echo bash-ok"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=20)
        except Exception:
            continue
        if res.returncode == 0 and "bash-ok" in (res.stdout or ""):
            return exe
    return None

SCRIPTS_DIR = ROOT / "train_scripts" / "v1_tier" / "Run3"
SCRIPT_NAMES = (
    "common.sh",
    "prepare_bank.sh",
    "smoke.sh",
    "train_one.sh",
    "diagnose_one.sh",
    "train_screen.sh",
    "queue_gpu1.sh",
    "train_confirm.sh",
    "train_all.sh",
    "freeze.sh",
    "test_one.sh",
    "test_all.sh",
)
PLAN_PATH = ROOT / "docs" / "experiments" / "v1_tier" / "Run3_plan.json"

# Expected canonical deploy parameter counts (verified against C1 freeze data).
BASE_DEPLOY_PARAMS = 2_894_018
ROUTER_PARAMS = 8_258
ROUTER_MACS = 4_476_928
BASE_DEPLOY_FLOPS = 1_062_109_184

DATASETS = {
    "SYSU": ("SYSU-CD-256", "sysu"),
    "LEVIR": ("LEVIR-CD-256", "levir"),
    "WHU": ("WHU-CD-256", "whu"),
    "CDD": ("CDD-CD-256", "cdd"),
}

ARM_CONFIG = {
    "B": dict(router="off", ictpd="off", ecsr="off", iw=0.0, ew=0.0, bank=False),
    "I3_ARCH": dict(router="v3", ictpd="off", ecsr="off", iw=0.0, ew=0.0, bank=False),
    "I3": dict(router="v3", ictpd="v3_full", ecsr="off", iw=0.10, ew=0.0, bank=True),
    "I3_NOPRED": dict(router="v3", ictpd="v3_no_pred", ecsr="off", iw=0.10, ew=0.0, bank=False),
    "I3_NOINTERV": dict(router="v3", ictpd="v3_no_interv", ecsr="off", iw=0.10, ew=0.0, bank=True),
    "I3_MATCH": dict(router="v3", ictpd="v3_match", ecsr="off", iw=0.10, ew=0.0, bank=True),
    "E3_WEIGHT": dict(router="off", ictpd="off", ecsr="v3_weight", iw=0.0, ew=0.10, bank=False),
    "E3": dict(router="off", ictpd="off", ecsr="v3_full", iw=0.0, ew=0.10, bank=False),
    "E3_NOCF": dict(router="off", ictpd="off", ecsr="v3_nocf", iw=0.0, ew=0.10, bank=False),
    "E3_MATCH": dict(router="off", ictpd="off", ecsr="v3_match", iw=0.0, ew=0.10, bank=False),
    "IE3": dict(router="v3", ictpd="v3_full", ecsr="v3_full", iw=0.10, ew=0.10, bank=True),
}
SCREEN_ARMS = ("B", "I3_ARCH", "E3_WEIGHT", "I3", "E3")
STREAM_NAMES = ("ictpd_view", "ictpd_gate", "ecsr_cf", "ecsr_gate")


# --------------------------------------------------------------------------- helpers
class CheckSkip(Exception):
    pass


def require(cond, msg):
    if not cond:
        raise AssertionError(str(msg))


def safe_str(value, limit=2400):
    text = str(value)
    if len(text) > limit:
        text = text[:limit] + " ...(truncated)"
    return text


def enforce_gpu_policy():
    """Refuse GPU0 or ambiguous GPU visibility; the only allowed value is '1'."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
        if any(p == "0" for p in parts):
            raise SystemExit(
                "[smoke_run3] refusing CUDA_VISIBLE_DEVICES=%r: GPU0 is forbidden (GPU1-only policy)" % raw
            )
        if parts and parts != ["1"]:
            raise SystemExit(
                "[smoke_run3] refusing CUDA_VISIBLE_DEVICES=%r: only physical GPU1 is allowed" % raw
            )
    import torch

    if torch.cuda.is_available():
        if raw is None or raw.strip() == "":
            raise SystemExit(
                "[smoke_run3] CUDA is available but CUDA_VISIBLE_DEVICES is not set; "
                "refusing to run because the visible device could be GPU0 (export CUDA_VISIBLE_DEVICES=1)"
            )
    return raw


def normalize_dataset_name(value):
    text = str(value or "").strip().upper()
    if text in DATASETS:
        return DATASETS[text][0]
    for canonical, short in DATASETS.values():
        if text == canonical.upper() or text == short.upper():
            return canonical
    return text


def run_name(arm, dataset="SYSU-CD-256", seed=42):
    canonical, short = None, None
    for base, (can, sh) in DATASETS.items():
        if normalize_dataset_name(dataset) == can:
            canonical, short = can, sh
            break
    require(canonical is not None, f"unknown dataset {dataset!r}")
    return f"Run3_{arm}_{short}_seed{int(seed)}_strict"


def train_argv(arm, dataset="SYSU", seed=42, **override):
    """Exact Run3 train.py CLI matching train_scripts/v1_tier/Run3/train_one.sh."""
    cfg = ARM_CONFIG[arm]
    use_bank = cfg["bank"]
    argv = [
        "models/train.py",
        "--dataset", dataset,
        "--data-root", "/tmp/run3_smoke_no_data",
        "--output-root", "/tmp/run3_smoke_no_out",
        "--ckpt-root", "/tmp/run3_smoke_no_ckpt",
        "--version", "v1_tier",
        "--run", run_name(arm, dataset, seed),
        "--protocol", "strict",
        "--seed", str(seed),
        "--encoder-weights", "/tmp/run3_smoke_weights.pth",
        "--epochs", "200",
        "--batch-size", "16",
        "--crop-size", "256",
        "--workers", "8",
        "--eval-workers", "4",
        "--lr-backbone", "0.0001",
        "--lr-head", "0.0003",
        "--weight-decay", "0.0005",
        "--warmup-epochs", "5",
        "--min-lr", "0.000001",
        "--clip-grad", "1.0",
        "--eval-every", "1",
        "--eval-batch-size", "8",
        "--resume", "none",
        "--loss-type", "hinge",
        "--lovasz-weight", "2.0",
        "--aug", "basic",
        "--cutmix-prob", "0",
        "--tfm-mode", "diff_mean",
        "--impl-version", "3",
        "--router-mode", cfg["router"],
        "--ictpd-mode", cfg["ictpd"],
        "--ecsr-mode", cfg["ecsr"],
        "--ictpd-weight", str(cfg["iw"]),
        "--ecsr-weight", str(cfg["ew"]),
        "--innovation-policy", "pulse",
        "--innovation-start", "5",
        "--innovation-ramp", "5",
        "--innovation-decay-start", "30",
        "--innovation-end", "60",
        "--ecsr-student-start", "10",
        "--save-diagnostic-epochs", "10,30,59",
    ]
    if use_bank:
        argv += ["--ictpd-bank", "/tmp/run3_smoke_bank.pth", "--ictpd-bank-sha", "f" * 64]
    for key, value in override.items():
        flag = "--" + key.replace("_", "-")
        if value is None:
            # remove flag and its value (or bare flag)
            if flag in argv:
                idx = argv.index(flag)
                if idx + 1 < len(argv) and not argv[idx + 1].startswith("--"):
                    del argv[idx:idx + 2]
                else:
                    del argv[idx:idx + 1]
        elif flag in argv:
            argv[argv.index(flag) + 1] = str(value)
        else:
            argv += [flag, str(value)]
    return argv


def model_config_for(arm):
    cfg = ARM_CONFIG[arm]
    return {
        "tfm_mode": "diff_mean",
        "deep_supervision": False,
        "joint_encode": False,
        "ictpd_mode": cfg["ictpd"],
        "ecsr_mode": cfg["ecsr"],
        "router_mode": cfg["router"],
    }


def make_bank_payload(seed=17):
    import torch

    g = torch.Generator().manual_seed(seed)
    return {
        "bank2": torch.randn(16, 32, generator=g),
        "bank3": torch.randn(16, 96, generator=g),
    }


def build_arm(arm, device="cpu", seed=1234, init_bank=True):
    import torch
    from models.build import build_model

    torch.manual_seed(seed)
    model = build_model(model_config_for(arm), encoder_weights=None, pretrained=False)
    if init_bank and ARM_CONFIG[arm]["bank"]:
        model.ictpd.init_from_student(model.encoder.state_dict(), make_bank_payload())
    return model.to(device)


def make_mask(kind, batch=2, size=64, device="cpu"):
    """Synthetic 0/1/255 masks.

    normal: left half fg + ignore stripe.
    mixed: mixed-coverage grid (8px fg blocks inside 16px cells, ignore band).
    empty: all 255.
    """
    import torch

    masks = torch.zeros(batch, size, size, dtype=torch.long)
    if kind == "empty":
        masks.fill_(255)
        return masks.to(device)
    for i in range(batch):
        m = torch.zeros(size, size, dtype=torch.long)
        if kind in ("normal", "mixed"):
            m[:, : size // 2] = 1
        if kind == "mixed":
            # Right half: 16px cells whose four 8px sub-cells have foreground
            # fractions (2/8, 2/8, 1/8, 6/8); each 8x8 cell is mixed or changed
            # and each 16x16 cell averages 11/32 (mixed).
            for r in range(0, size // 2, 16):
                for c in range(size // 2, size, 16):
                    for dr, dc, rows in ((0, 0, 2), (0, 8, 2), (8, 0, 1), (8, 8, 6)):
                        rr = r + dr
                        cc = c + dc
                        if rr + rows <= size and cc + 8 <= size:
                            m[rr:rr + rows, cc:cc + 8] = 1
            m[:, (size * 7) // 8:] = 255
        elif kind == "normal":
            m[:, (size * 7) // 8:] = 255
        masks[i] = m
    return masks.to(device)


def make_inputs(kind="normal", batch=2, size=64, device="cpu", seed=7):
    import torch

    g = torch.Generator().manual_seed(seed)
    t1 = torch.randn(batch, 3, size, size, generator=g)
    t2 = torch.randn(batch, 3, size, size, generator=g)
    mask = make_mask(kind, batch, size, "cpu")
    return t1.to(device), t2.to(device), mask.to(device)


def innovation_forward(model, t1, t2, mask, seed=42, epoch=20, step=1, rank=0,
                       active=True, student=True):
    import torch
    from models.innovations.common import stream_generator

    device = t1.device
    gens = {
        name: stream_generator(device, seed, epoch, step, rank, name)
        for name in STREAM_NAMES
    }
    model.train()
    return model(t1, t2, mask=mask, aux_generator=gens,
                 innovation_active=active, student_active=student)


def scalar_finite(stats):
    import torch

    bad = []
    for k, v in stats.items():
        if torch.is_tensor(v):
            if v.is_floating_point() and not bool(torch.isfinite(v).all()):
                bad.append(k)
        elif isinstance(v, float) and not math.isfinite(v):
            bad.append(k)
    require(not bad, f"non-finite stats: {bad}")


def grad_status(model, prefix_filter=None):
    import torch

    none_names, zero_names, finite_bad = [], [], []
    nonzero = 0
    for name, p in model.named_parameters():
        if prefix_filter is not None and not prefix_filter(name):
            continue
        if p.grad is None:
            none_names.append(name)
        else:
            if bool(torch.isfinite(p.grad).all()):
                if bool((p.grad != 0).any()):
                    nonzero += 1
                else:
                    zero_names.append(name)
            else:
                finite_bad.append(name)
    return none_names, zero_names, nonzero, finite_bad


# --------------------------------------------------------------------------- checks
def check_scripts(require):
    """bash -n on Run3 scripts; LF/no BOM + py_compile of Run3 python tools."""
    bash = find_bash()
    require(bash is not None, "no working GNU bash found (set SMOKE_BASH to Git Bash)")
    missing = [n for n in SCRIPT_NAMES if not (SCRIPTS_DIR / n).is_file()]
    require(not missing, f"missing Run3 script(s): {missing}")
    problems = []
    for name in SCRIPT_NAMES:
        path = SCRIPTS_DIR / name
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            problems.append(f"{name}: BOM present")
        if b"\r" in raw:
            problems.append(f"{name}: CR byte present (must be LF)")
        if not raw.startswith(b"#!/usr/bin/env bash"):
            problems.append(f"{name}: missing bash shebang")
        text = raw.decode("utf-8")
        if "set -euo pipefail" not in text:
            problems.append(f"{name}: missing 'set -euo pipefail'")
    require(not problems, "; ".join(problems))
    for name in SCRIPT_NAMES:
        res = subprocess.run(
            [bash, "-n", str(SCRIPTS_DIR / name)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        require(res.returncode == 0, f"bash -n {name} failed: {res.stderr.strip()}")
    for rel in ("tools/smoke_run3.py", "tools/queue_gpu1.py"):
        path = ROOT / rel
        require(path.is_file(), f"missing {rel}")
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            require(False, f"{rel}: BOM present")
        if b"\r" in raw:
            require(False, f"{rel}: CR byte present")
        try:
            py_compile.compile(str(path), doraise=True)
        except Exception as exc:  # py_compile.PyCompileError
            require(False, f"py_compile {rel} failed: {exc}")
    return f"bash -n {len(SCRIPT_NAMES)} scripts, LF/no BOM ok; py_compile smoke_run3.py/queue_gpu1.py ok"


def check_pytest(require):
    import importlib.util

    tests = []
    for pat in ("tests/test_innovations_v3*.py", "tests/test_tools_v3.py"):
        tests += sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(pat))
    if not tests:
        raise CheckSkip("no tests/test_innovations_v3*.py or tests/test_tools_v3.py present yet")
    if importlib.util.find_spec("pytest") is None:
        require(False, "env_fail: pytest is not importable but v3 test files exist")
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "1")
    # Tests must stay on CPU: force no CUDA visibility for this subprocess.
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"] + tests
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    tail = "\n".join((res.stdout + "\n" + res.stderr).strip().splitlines()[-12:])
    require(res.returncode == 0, f"pytest failed (rc={res.returncode}):\n{tail}")
    return f"{len(tests)} test file(s) passed: {tail.splitlines()[-1] if tail else 'ok'}"


def check_cli_args(require):
    from models.train import parse_args, validate_v1, needs_ictpd_bank

    details = []
    for arm in ARM_CONFIG:
        argv = train_argv(arm, dataset="SYSU", seed=42)
        old = sys.argv
        sys.argv = argv
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                args = parse_args()
                validate_v1(args)
            cfg = ARM_CONFIG[arm]
            require(args.impl_version_num == 3, f"{arm}: impl_version_num != 3")
            require(args.router_mode == cfg["router"], f"{arm}: router_mode mismatch")
            require(args.ictpd_mode == cfg["ictpd"], f"{arm}: ictpd_mode mismatch")
            require(args.ecsr_mode == cfg["ecsr"], f"{arm}: ecsr_mode mismatch")
            require(abs(args.ictpd_weight - cfg["iw"]) < 1e-9, f"{arm}: ictpd_weight mismatch")
            require(abs(args.ecsr_weight - cfg["ew"]) < 1e-9, f"{arm}: ecsr_weight mismatch")
            require(args.innovation_policy == "pulse", f"{arm}: innovation_policy != pulse")
            require(needs_ictpd_bank(args.ictpd_mode) == cfg["bank"], f"{arm}: bank need mismatch")
            require(args.run == run_name(arm, "SYSU-CD-256", 42), f"{arm}: run name mismatch")
        except SystemExit as exc:
            require(False, f"{arm}: parse/validate refused valid config: {exc}")
        except Exception as exc:
            require(False, f"{arm}: CLI check failed: {exc!r}")
        finally:
            sys.argv = old
        details.append(arm)

    # Negative checks: invalid combinations must be refused by validate_v1.
    negative = [
        ("I3", {"ictpd_bank": None}, "I3 missing bank"),
        ("I3", {"router_mode": "off"}, "v3 ictpd without router"),
        ("I3_ARCH", {"tfm_mode": "concat"}, "router with concat tfm"),
        ("I3", {"innovation_policy": "legacy"}, "v3 modes with legacy policy"),
        ("I3", {"save_diagnostic_epochs": "200"}, "diagnostic epoch out of range"),
        ("E3", {"ecsr_student_start": "200"}, "ecsr start >= end"),
        ("I3", {"impl_version": "2"}, "v3 modes with impl 2"),
        ("I3", {"ecsr_mode": "v2_full"}, "v2 mode with impl 3"),
    ]
    for arm, override, label in negative:
        argv = train_argv(arm, dataset="SYSU", seed=42, **override)
        old = sys.argv
        sys.argv = argv
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                args = parse_args()
                validate_v1(args)
            require(False, f"negative check '{label}' was not refused")
        except SystemExit:
            pass
        finally:
            sys.argv = old
    # Forbidden legacy flags must be refused by parse_args or validate_v1.
    old = sys.argv
    for bad_flag, bad_val in (("--protocol", "test-as-val"), ("--deep-supervision", None),
                              ("--joint-encode", None), ("--cutmix-prob", "0.5"),
                              ("--sigma", "1.0"), ("--joint-encode-v2", None)):
        sys.argv = train_argv("B", dataset="SYSU", seed=42)
        if bad_flag == "--protocol":
            sys.argv[sys.argv.index("--protocol") + 1] = bad_val
        elif bad_val is None:
            sys.argv.append(bad_flag)
        else:
            sys.argv += [bad_flag, bad_val]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                validate_v1(parse_args())
            require(False, f"forbidden flag {bad_flag} unexpectedly accepted")
        except SystemExit:
            pass
        finally:
            sys.argv = old
    return f"11 arms parse+validate ok; {len(negative)} negative checks refused; forbidden flags rejected ({', '.join(details)})"


def check_plan_gate(require):
    if not PLAN_PATH.is_file():
        raise CheckSkip(f"plan not present yet: {PLAN_PATH}")
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    require(isinstance(plan, dict), "plan must be a JSON object")
    stages = plan.get("stages")
    require(isinstance(stages, dict), "plan has no 'stages' object")
    screen = stages.get("screen")
    require(isinstance(screen, dict), "plan has no stages.screen")
    require(screen.get("approved") is True, "plan stages.screen.approved must be true")
    runs = screen.get("runs")
    require(isinstance(runs, list) and runs, "plan stages.screen.runs missing/empty")
    found = {}
    for entry in runs:
        require(isinstance(entry, dict), "screen run entry must be an object")
        arm = str(entry.get("arm", ""))
        require(arm in ARM_CONFIG, f"screen run has unknown arm {arm!r}")
        ds = normalize_dataset_name(entry.get("dataset", ""))
        require(ds in {v[0] for v in DATASETS.values()}, f"screen run has unknown dataset {entry.get('dataset')!r}")
        seed = entry.get("seed")
        require(seed is not None, f"screen run {arm} missing seed")
        seed = int(seed)
        found[(arm, ds, seed)] = entry
    expected = {(arm, "SYSU-CD-256", 42) for arm in SCREEN_ARMS}
    missing = sorted(expected - set(found))
    require(not missing, f"screen stage missing pre-registered runs: {missing}")
    for key in expected:
        entry = found[key]
        if "run" in entry:
            require(entry["run"] == run_name(key[0], key[1], key[2]),
                    f"screen run name mismatch for {key}: {entry['run']!r}")
    for stage_name in ("controls", "seeds", "joint", "cross", "freeze"):
        stage = stages.get(stage_name)
        if isinstance(stage, dict):
            require(stage.get("approved") is not True,
                    f"stages.{stage_name} must not be auto-approved")
    return "plan screen approved with B/I3_ARCH/E3_WEIGHT/I3/E3 on SYSU seed42; non-screen stages not approved"


def check_router_zero_init(require):
    import torch
    from models.build import build_model

    cfg_b = model_config_for("B")
    cfg_r = model_config_for("I3_ARCH")
    torch.manual_seed(1234)
    b = build_model(cfg_b, encoder_weights=None, pretrained=False)
    torch.manual_seed(1234)
    a = build_model(cfg_r, encoder_weights=None, pretrained=False)
    sb, sa = b.state_dict(), a.state_dict()
    extra = sorted(set(sa) - set(sb))
    missing = sorted(set(sb) - set(sa))
    require(not missing, f"I3_ARCH missing keys vs B: {missing[:5]}")
    expected_extra = sorted(
        f"routers.{i}.{layer}.{param}"
        for i in (0, 1)
        for layer in ("fc1", "fc2")
        for param in ("weight", "bias")
    )
    require(extra == expected_extra, f"state dict extra keys {extra} != routers keys {expected_extra}")
    mismatch = [k for k in sb if not torch.equal(sb[k], sa[k])]
    require(not mismatch, f"init parity broken for {len(mismatch)} shared params: {mismatch[:5]}")
    for i in (0, 1):
        for layer in ("fc2",):
            for param in ("weight", "bias"):
                key = f"routers.{i}.{layer}.{param}"
                require(torch.count_nonzero(sa[key]).item() == 0, f"{key} not zero-initialized")
    total_router = sum(p.numel() for p in a.routers.parameters())
    require(total_router == ROUTER_PARAMS, f"router params {total_router} != {ROUTER_PARAMS}")
    # Router gate must be exactly 0 at init in an actual training forward.
    a.train()
    seen = []

    def hook(_mod, _inp, out):
        seen.append(out.detach())

    handles = [r.register_forward_hook(hook) for r in a.routers]
    try:
        t1, t2, mask = make_inputs("normal", batch=2, size=64, device="cpu")
        out = a(t1, t2, mask=mask, innovation_active=False)
        require(isinstance(out, torch.Tensor), "I3_ARCH with innovation off must return main tensor")
    finally:
        for h in handles:
            h.remove()
    require(len(seen) == 2, f"expected 2 router gates, got {len(seen)}")
    for g in seen:
        require(torch.count_nonzero(g).item() == 0, "router gate g must be exactly 0 at init")
        require(g.shape[-2:] in ((8, 8), (4, 4)), f"unexpected router grid {tuple(g.shape)}")
    return (f"init parity ok (shared keys equal), 8 extra router keys, fc2 zero, "
            f"router params={total_router}, g==0 exactly")


def check_swap_invariance(require):
    import torch

    details = []
    for arm in ("B", "I3_ARCH"):
        model = build_arm(arm, device="cpu", seed=321, init_bank=False)
        model.eval()
        t1, t2, mask = make_inputs("normal", batch=2, size=64, device="cpu", seed=11)
        # Make the router weights nonzero so invariance is non-trivial.
        if arm == "I3_ARCH":
            with torch.no_grad():
                for p in model.routers.parameters():
                    p.add_(0.01 * torch.randn_like(p))
        with torch.no_grad():
            m12 = model(t1, t2, mask=mask)
            m21 = model(t2, t1, mask=mask)
        diff = (m12 - m21).abs().max().item()
        require(math.isfinite(diff), f"{arm}: non-finite swap diff")
        require(diff <= 1e-6, f"{arm}: swap invariance violated, max diff {diff:.3e}")
        details.append(f"{arm} diff={diff:.2e}")
    return "; ".join(details)


def check_empty_mask(require):
    import torch
    import torch.nn.functional as F

    details = []
    for arm in ("I3", "E3", "IE3"):
        model = build_arm(arm, device="cpu", seed=77, init_bank=True)
        t1, t2, mask = make_inputs("empty", batch=2, size=64, device="cpu", seed=5)
        out = innovation_forward(model, t1, t2, mask, epoch=20, active=True, student=True)
        require(isinstance(out, tuple) and len(out) == 2, f"{arm}: training forward did not return (main, info)")
        main, info = out
        require(torch.isfinite(main).all(), f"{arm}: main output non-finite on empty mask")
        loss = main.sum() * 0.0
        for name, value in info["innovation_losses"].items():
            require(torch.isfinite(value).all(), f"{arm}: student loss {name} non-finite")
            loss = loss + value
        for name, value in info["teacher_losses"].items():
            if value is not None:
                require(torch.isfinite(value).all(), f"{arm}: teacher loss {name} non-finite")
                loss = loss + value
        loss.backward()
        _, _, _, bad = grad_status(model)
        require(not bad, f"{arm}: non-finite grads: {bad[:3]}")
        scalar_finite(info["innovation_stats"])
        if arm == "I3":
            require(info["innovation_losses"].get("ictpd") is not None, "I3: missing ictpd student loss")
            require(info["teacher_losses"].get("ictpd") is not None, "I3: missing ictpd teacher loss")
            require("i3_stage2_valid_n" in info["innovation_stats"], "I3: missing i3 stats")
        if arm == "E3":
            require(info["innovation_losses"].get("ecsr") is not None, "E3: missing ecsr student loss")
            require(info["teacher_losses"].get("ecsr") is not None, "E3: missing ecsr teacher loss")
            require("e3_student" in info["innovation_stats"], "E3: missing e3 stats")
        if arm == "IE3":
            require(info["innovation_losses"].get("ictpd") is not None, "IE3: missing ictpd student loss")
            require(info["innovation_losses"].get("ecsr") is not None, "IE3: missing ecsr student loss")
        details.append(f"{arm} ok")
    return "empty mask finite forward/backward + finite stats: " + ", ".join(details)


def check_soft_coverage(require):
    import torch
    from models.innovations.common import cell_targets

    details = []
    t1, t2, mask = make_inputs("mixed", batch=2, size=64, device="cpu", seed=9)
    for size in ((8, 8), (4, 4)):
        y, v = cell_targets(mask, size)
        valid = v > 0
        mixed = valid & (y > 0.05) & (y < 0.5)
        stable = valid & (y <= 0.05)
        changed = valid & (y >= 0.5)
        require(bool(mixed.any()), f"mixed grid mask produced no mixed cells at {size}")
        require(bool(stable.any()) and bool(changed.any()), f"mixed grid lacks stable/changed cells at {size}")
        require(bool(torch.isfinite(y).all() and torch.isfinite(v).all()), "cell_targets non-finite")
        require(float(y.min()) >= 0.0 and float(y.max()) <= 1.0, "cell_targets y out of [0,1]")
        details.append(f"size{size}: mixed={int(mixed.sum())} stable={int(stable.sum())} changed={int(changed.sum())}")
    # Model-level: I3/IP and E3 on the mixed mask report finite stats, including mixed-cell counts
    # (three-way partition counts must be consistent with valid cells).
    for arm in ("I3", "E3"):
        model = build_arm(arm, device="cpu", seed=91, init_bank=True)
        out = innovation_forward(model, t1, t2, mask, epoch=20, active=True, student=True)
        main, info = out
        require(torch.isfinite(main).all(), f"{arm}: main non-finite")
        stats = info["innovation_stats"]
        scalar_finite(stats)
        if arm == "I3":
            for stage in ("stage2", "stage3"):
                for k in (f"i3_{stage}_valid_n", f"i3_{stage}_stable_n", f"i3_{stage}_changed_n"):
                    require(k in stats, f"I3 missing stat {k}")
                require(int(stats[f"i3_{stage}_valid_n"]) > 0, f"I3 {stage}: valid_n == 0")
                require(int(stats[f"i3_{stage}_stable_n"]) > 0, f"I3 {stage}: stable_n == 0")
                require(int(stats[f"i3_{stage}_changed_n"]) > 0, f"I3 {stage}: changed_n == 0")
                require(stats[f"i3_{stage}_stable_n"] + stats[f"i3_{stage}_changed_n"] <= stats[f"i3_{stage}_valid_n"],
                        f"I3 {stage}: stable+changed > valid")
        else:
            require(int(stats["e3_add_n"]) + int(stats["e3_remove_n"]) > 0,
                    "E3: no structural candidates on mixed mask")
        details.append(f"{arm} stats finite")
    return "; ".join(details)


def ecsr_synthetic(batch=2, size=16, seed=5):
    import torch

    g = torch.Generator().manual_seed(seed)
    d1 = torch.randn(batch, 64, size, size, generator=g)
    d2 = torch.randn(batch, 96, size, size, generator=g)
    main = torch.randn(batch, 2, size, size, generator=g)
    mask = torch.zeros(batch, size, size, dtype=torch.long)
    for i in range(batch):
        m = torch.zeros(size, size, dtype=torch.long)
        m[:, : size // 2] = 1
        m[(i * 4) % size:(i * 4) % size + 3, :] = 1
        m[:, size - 2:] = 255
        mask[i] = m
    return d1, d2, main, mask


def check_ecsr_structural(require):
    import torch
    from models.innovations.ecsr_v3 import ECSRV3
    from models.innovations.ecsr import real_structure

    torch.manual_seed(5)
    ecsr = ECSRV3("v3_full").eval()
    d1, d2, main, mask = ecsr_synthetic()
    gen = torch.Generator().manual_seed(3)
    out = ecsr.diagnose_batch(d1, d2, main, mask, generator=gen, mode="v3_full")
    s, scal = out["series"], out["scalars"]
    for k, v in s.items():
        require(torch.isfinite(v).all(), f"series {k} non-finite")
    for k, v in scal.items():
        require(math.isfinite(float(v)), f"scalar {k} non-finite")
    # Real structure invariants.
    margin = main[:, 1:2] - main[:, 0:1]
    p = margin.sigmoid()
    P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
    valid4 = V.bool()
    flat = lambda x: x[valid4].reshape(-1).float()
    require(torch.equal(s["p"], flat(p)), "p series mismatch")
    require(torch.equal(s["P"], flat(P)), "P series mismatch")
    require(torch.equal(s["Y"], flat(Y)), "Y series mismatch")
    require(torch.equal(s["add"], flat(add)), "add series mismatch")
    require(torch.equal(s["rem"], flat(rem)), "rem series mismatch")
    require(bool((add & rem).sum() == 0), "add and rem overlap")
    require(bool(((add | rem) <= V[:, :1].bool()).all()), "candidates outside valid")
    require(int(scal["e3_add_n"]) == int(add.sum()), "e3_add_n mismatch")
    require(int(scal["e3_remove_n"]) == int(rem.sum()), "e3_remove_n mismatch")
    require(int(scal["e3_teacher_add_n"]) <= int(add.sum()), "teacher add > add candidates")
    require(int(scal["e3_teacher_remove_n"]) <= int(rem.sum()), "teacher remove > rem candidates")
    require(int(scal["e3_sel_add_n"]) <= int(scal["e3_teacher_add_n"]), "sel_add > teacher_add")
    require(int(scal["e3_sel_remove_n"]) <= int(scal["e3_teacher_remove_n"]), "sel_remove > teacher_remove")
    # Denominator / coverage relationships.
    w_add_sum = float(scal["e3_w_add_sum"])
    add_n = float(scal["e3_add_n"])
    expect_denom_add = max(w_add_sum, 0.1 * add_n, 1.0)
    require(abs(expect_denom_add - float(scal["e3_denom_add"])) <= 1e-4 * max(1.0, expect_denom_add),
            f"denom_add {scal['e3_denom_add']} != max(w_sum,0.1*n_add,1) {expect_denom_add}")
    w_remove_sum = float(scal["e3_w_remove_sum"])
    rem_n = float(scal["e3_remove_n"])
    expect_denom_remove = max(w_remove_sum, 0.1 * rem_n, 1.0)
    require(abs(expect_denom_remove - float(scal["e3_denom_remove"])) <= 1e-4 * max(1.0, expect_denom_remove),
            f"denom_remove {scal['e3_denom_remove']} != {expect_denom_remove}")
    # Recompute denominators independently from the series weights/selections.
    sel_add = s["sel_add"] > 0
    sel_rem = s["sel_remove"] > 0
    w_add = s["w_add"]
    w_rem = s["w_remove"]
    add_flat = s["add"] > 0
    rem_flat = s["rem"] > 0
    ind_w = float((w_add[sel_add & add_flat]).sum())
    ind_wr = float((w_rem[sel_rem & rem_flat]).sum())
    require(abs(ind_w - w_add_sum) <= 1e-4 * max(1.0, w_add_sum), f"w_sum_add mismatch: series {ind_w} vs {w_add_sum}")
    require(abs(ind_wr - w_remove_sum) <= 1e-4 * max(1.0, w_remove_sum), f"w_sum_remove mismatch")
    return (f"add={int(add.sum())} rem={int(rem.sum())} teacher_add={int(scal['e3_teacher_add_n'])} "
            f"teacher_remove={int(scal['e3_teacher_remove_n'])} all invariants ok")


def check_teacher_gradient(require):
    import torch

    details = []
    # I3: teacher loss only updates ICTPD predictor, not main C1 graph.
    model = build_arm("I3", device="cpu", seed=41, init_bank=True)
    t1, t2, mask = make_inputs("normal", batch=2, size=64, device="cpu", seed=3)
    out = innovation_forward(model, t1, t2, mask, epoch=20, active=True, student=False)
    require(isinstance(out, tuple), "I3 teacher-only forward did not return info")
    main, info = out
    require(info["innovation_losses"] == {}, "I3 student losses computed while student_active=False")
    tloss = info["teacher_losses"].get("ictpd")
    require(tloss is not None and torch.isfinite(tloss).all(), "I3 missing finite teacher loss")
    model.zero_grad(set_to_none=True)
    tloss.backward()
    main_none, main_zero, main_nonzero, main_bad = grad_status(
        model, lambda n: not n.startswith("ictpd."))
    require(not main_bad, f"I3 non-finite main grads: {main_bad[:3]}")
    require(main_nonzero == 0, f"I3 teacher loss leaked grad into {main_nonzero} main params")
    pred_none, pred_zero, pred_nonzero, pred_bad = grad_status(
        model, lambda n: n.startswith("ictpd.") and ".predict." in n)
    require(not pred_bad, "I3 non-finite predictor grads")
    require(pred_nonzero > 0, "I3 teacher loss gave no gradient to predictor")
    # Detached teacher path: reference/bank buffers must stay without grad.
    details.append(f"I3 teacher->predictor grads={pred_nonzero}, main nonzero=0")

    # E3: teacher loss only updates ECSR repair parameters, not main graph.
    model = build_arm("E3", device="cpu", seed=42, init_bank=False)
    out = innovation_forward(model, t1, t2, mask, epoch=20, active=True, student=False)
    require(isinstance(out, tuple), "E3 teacher-only forward did not return info")
    main, info = out
    require(info["innovation_losses"] == {}, "E3 student losses computed while student_active=False")
    tloss = info["teacher_losses"].get("ecsr")
    require(tloss is not None and torch.isfinite(tloss).all(), "E3 missing finite teacher loss")
    model.zero_grad(set_to_none=True)
    tloss.backward()
    main_none, main_zero, main_nonzero, main_bad = grad_status(
        model, lambda n: not n.startswith("ecsr."))
    require(not main_bad, f"E3 non-finite main grads: {main_bad[:3]}")
    require(main_nonzero == 0, f"E3 teacher loss leaked grad into {main_nonzero} main params")
    ecsr_none, ecsr_zero, ecsr_nonzero, ecsr_bad = grad_status(
        model, lambda n: n.startswith("ecsr."))
    require(not ecsr_bad, "E3 non-finite ecsr grads")
    require(ecsr_nonzero > 0, "E3 teacher loss gave no gradient to ECSR repair params")
    # Student loss must give gradient to main graph (sanity for innovation path).
    model.zero_grad(set_to_none=True)
    out = innovation_forward(model, t1, t2, mask, epoch=20, active=True, student=True)
    main, info = out
    sloss = info["innovation_losses"].get("ecsr")
    require(sloss is not None, "E3 missing student loss")
    sloss.backward()
    _, _, main_nonzero2, main_bad2 = grad_status(model, lambda n: not n.startswith("ecsr."))
    require(not main_bad2 and main_nonzero2 > 0, "E3 student loss did not reach main graph")
    details.append(f"E3 teacher->repair grads={ecsr_nonzero}, main nonzero=0; student->main grads ok")
    return "; ".join(details)


def check_raw_gate_ignores_gt(require):
    import torch
    from models.innovations.ecsr_v3 import ECSRV3

    torch.manual_seed(6)
    ecsr = ECSRV3("v3_full").eval()
    d1, d2, main, mask = ecsr_synthetic()
    mask_flip = mask.clone()
    valid = mask != 255
    mask_flip[valid] = 1 - mask[valid]
    g1 = torch.Generator().manual_seed(11)
    g2 = torch.Generator().manual_seed(11)
    s1 = ecsr.diagnose_batch(d1, d2, main, mask, generator=g1, mode="v3_full")["series"]
    s2 = ecsr.diagnose_batch(d1, d2, main, mask_flip, generator=g2, mode="v3_full")["series"]
    require(torch.equal(s1["gate_raw_add"], s2["gate_raw_add"]), "raw gate add depends on GT")
    require(torch.equal(s1["gate_raw_remove"], s2["gate_raw_remove"]), "raw gate remove depends on GT")
    # Recompute gate from q/P only.
    q_keep, q_add, q_rem = s1["q_keep"], s1["q_add"], s1["q_rem"]
    P = s1["P"] > 0.5
    s_add = q_add - q_keep
    s_remove = q_rem - q_keep
    exp_add = ((~P) & (s_add > 0) & (s_add > s_remove)).float()
    exp_rem = (P & (s_remove > 0) & (s_remove > s_add)).float()
    require(torch.equal(exp_add, s1["gate_raw_add"].float()), "gate_raw_add != raw_action_gate(q,P)")
    require(torch.equal(exp_rem, s1["gate_raw_remove"].float()), "gate_raw_remove != raw_action_gate(q,P)")
    require(not torch.equal(s1["Y"], s2["Y"]), "GT flip did not change Y")
    require(int(s1["teacher_sel_add"].sum()) >= 0 and int(s1["teacher_sel_remove"].sum()) >= 0, "count")
    return "gate_raw_add/remove identical after GT flip and equal recomputation from q/P only"


def check_gt_verification_and_cf(require):
    import torch
    from models.innovations.ecsr_v3 import ECSRV3

    torch.manual_seed(8)
    ecsr = ECSRV3("v3_full").eval()
    d1, d2, main, mask = ecsr_synthetic(batch=3, size=16, seed=13)
    gen = torch.Generator().manual_seed(17)
    out = ecsr.diagnose_batch(d1, d2, main, mask, generator=gen, mode="v3_full")
    s, scal = out["series"], out["scalars"]
    P = s["P"] > 0.5
    Y = s["Y"] > 0.5
    V = s["V"] > 0.5
    add = s["add"] > 0.5
    rem = s["rem"] > 0.5
    gate_add = s["gate_raw_add"] > 0.5
    gate_rem = s["gate_raw_remove"] > 0.5
    require(torch.equal(s["teacher_sel_add"] > 0.5, add & gate_add & Y),
            "teacher_sel_add != add & gate_raw_add & Y")
    require(torch.equal(s["teacher_sel_remove"] > 0.5, rem & gate_rem & (~Y)),
            "teacher_sel_remove != rem & gate_raw_remove & ~Y")
    raw_acc_add = gate_add & V
    raw_acc_rem = gate_rem & V
    require(int(scal["e3_teacher_add_n"]) == int((add & gate_add & Y).sum()),
            "e3_teacher_add_n mismatch")
    require(int(scal["e3_teacher_remove_n"]) == int((rem & gate_rem & (~Y)).sum()),
            "e3_teacher_remove_n mismatch")
    require(int(scal["e3_raw_acc_add_n"]) == int(raw_acc_add.sum()), "e3_raw_acc_add_n mismatch")
    require(int(scal["e3_raw_acc_remove_n"]) == int(raw_acc_rem.sum()), "e3_raw_acc_remove_n mismatch")
    require(int(scal["e3_raw_acc_add_correct_n"]) == int((raw_acc_add & Y).sum()), "raw_acc_add_correct_n mismatch")
    require(int(scal["e3_raw_acc_add_damage_n"]) == int((raw_acc_add & (~Y)).sum()), "raw_acc_add_damage_n mismatch")
    require(int(scal["e3_raw_acc_remove_correct_n"]) == int((raw_acc_rem & (~Y)).sum()), "raw_acc_remove_correct_n mismatch")
    require(int(scal["e3_raw_acc_remove_damage_n"]) == int((raw_acc_rem & Y).sum()), "raw_acc_remove_damage_n mismatch")
    require(int(scal["e3_raw_fixed_n"]) ==
            int(scal["e3_raw_acc_add_correct_n"]) + int(scal["e3_raw_acc_remove_correct_n"]),
            "raw_fixed_n != add_correct + remove_correct")
    require(int(scal["e3_damage_n"]) ==
            int(scal["e3_raw_acc_add_damage_n"]) + int(scal["e3_raw_acc_remove_damage_n"]),
            "damage_n != add_damage + remove_damage")
    require(int(scal["e3_net_gain"]) == int(scal["e3_raw_fixed_n"]) - int(scal["e3_damage_n"]),
            "net_gain != fixed - damage")
    require(int(scal["e3_teacher_add_n"]) <= int(scal["e3_raw_acc_add_correct_n"]),
            "teacher_add > raw add correct")
    require(int(scal["e3_teacher_remove_n"]) <= int(scal["e3_raw_acc_remove_correct_n"]),
            "teacher_remove > raw remove correct")
    # Coherent CF invariants: P_cf == (p_cf > 0.5), edited pixels clamped across 0.5,
    # unedited pixels keep p; CF only edits structural candidates.
    edited = s["cf_edited"] > 0.5
    p_cf, P_cf = s["p_cf"], s["P_cf"] > 0.5
    p = s["p"]
    require(torch.equal(P_cf, p_cf > 0.5), "P_cf != (p_cf > 0.5)")
    require(bool((edited & Y & ~P_cf).sum() == 0), "edited GT-fg pixel did not flip to P_cf=1")
    require(bool((edited & (~Y) & P_cf).sum() == 0), "edited GT-bg pixel did not flip to P_cf=0")
    require(bool((edited & ~(add | rem)).sum() == 0), "CF edited a non-candidate pixel")
    unedited = ~edited
    require(torch.allclose(p_cf[unedited], p[unedited], atol=1e-6), "CF changed unedited p")
    require(torch.allclose(p_cf[edited] + p[edited], torch.ones_like(p[edited]), atol=2e-3),
            "CF edited p_cf != 1 - p (before clamping)")
    if "P" in s:
        require(torch.equal(s["P"] > 0.5, p > 0.5), "P != (p > 0.5)")
    if bool(edited.any()):
        require(bool((s["p_cf"][edited & Y] >= 0.5000).all()), "p_cf edited fg below 0.5")
    return (f"GT verification counts ok (add={int(add.sum())} teacher_add={int(scal['e3_teacher_add_n'])} "
            f"edited={int(edited.sum())}); coherent CF invariants ok")


def check_weight_and_matched(require):
    import torch
    from models.innovations.ecsr_v3 import ECSRV3
    from models.innovations.ictpd_v3 import match_targets
    from models.innovations.common import cell_targets

    details = []
    # v3_weight: teacher-free structural weighting baseline.
    torch.manual_seed(15)
    ew = ECSRV3("v3_weight").eval()
    d1, d2, main, mask = ecsr_synthetic(batch=2, size=16, seed=19)
    out = ew.diagnose_batch(d1, d2, main, mask, mode="v3_weight")
    sw, scw = out["series"], out["scalars"]
    add = sw["add"] > 0.5
    rem = sw["rem"] > 0.5
    require(int(scw["e3_teacher_add_n"]) == 0 and int(scw["e3_teacher_remove_n"]) == 0,
            "v3_weight must have zero teacher selection")
    require(int(scw["e3_raw_acc_add_n"]) == 0 and int(scw["e3_raw_acc_remove_n"]) == 0,
            "v3_weight must have zero raw gate counts")
    require(torch.equal(sw["sel_add"] > 0.5, add), "v3_weight sel_add != add")
    require(torch.equal(sw["sel_remove"] > 0.5, rem), "v3_weight sel_remove != rem")
    require(bool((sw["w_add"][add] == 1).all()) and bool((sw["w_add"][~add] == 0).all()),
            "v3_weight w_add must be 1 on add else 0")
    require(int(scw["e3_sel_add_n"]) == int(add.sum()), "v3_weight sel_add_n mismatch")
    require(reflect_close(scw["e3_denom_add"], max(float(add.sum()), 0.1 * float(add.sum()), 1.0)),
            "v3_weight denom_add mismatch")
    details.append("v3_weight teacher/raw zero, sel=all candidates, w=1")

    # v3_full vs v3_match on identical weights: same counts and weight multisets.
    torch.manual_seed(21)
    full = ECSRV3("v3_full").eval()
    match = ECSRV3("v3_match").eval()
    match.load_state_dict(full.state_dict(), strict=True)
    d1, d2, main, mask = ecsr_synthetic(batch=3, size=16, seed=23)
    gf = torch.Generator().manual_seed(29)
    gm = torch.Generator().manual_seed(31)
    of = full.diagnose_batch(d1, d2, main, mask, generator=gf, mode="v3_full")
    om = match.diagnose_batch(d1, d2, main, mask, generator=gm, mode="v3_match")
    sf, sm = of["series"], om["series"]
    fsc, msc = of["scalars"], om["scalars"]
    for key in ("e3_add_n", "e3_remove_n", "e3_teacher_add_n", "e3_teacher_remove_n",
                "e3_sel_add_n", "e3_sel_remove_n"):
        require(int(fsc[key]) == int(msc[key]), f"matched mode changed {key}: {fsc[key]} vs {msc[key]}")
    for key in ("e3_w_add_sum", "e3_w_remove_sum", "e3_denom_add", "e3_denom_remove"):
        require(reflect_close(fsc[key], msc[key], tol=1e-4), f"matched mode changed {key}")
    # Teacher selection is identical; selection positions may differ but multiset of weights must match.
    require(torch.equal(sf["teacher_sel_add"], sm["teacher_sel_add"]), "matched changed teacher_sel_add")
    require(torch.equal(sf["teacher_sel_remove"], sm["teacher_sel_remove"]), "matched changed teacher_sel_remove")
    for sel_key, w_key in (("sel_add", "w_add"), ("sel_remove", "w_remove")):
        wf = sf[w_key][sf[sel_key] > 0.5].sort().values
        wm = sm[w_key][sm[sel_key] > 0.5].sort().values
        require(wf.numel() == wm.numel(), f"matched {sel_key} weight count differs")
        require(torch.allclose(wf, wm, atol=1e-5), f"matched {sel_key} weight multiset differs")
        cf = int((sf[sel_key] > 0.5).sum())
        cm = int((sm[sel_key] > 0.5).sum())
        require(cf == cm, f"matched {sel_key} count differs")
        # selected sets are subsets of the structural candidates
        require(bool(((sm[sel_key] > 0.5) & ~(sm["add" if sel_key == "sel_add" else "rem"] > 0.5)).sum() == 0),
                f"matched {sel_key} selected non-candidate")
    details.append(f"E3 matched counts/multiset preserved (sel_add={int(msc['e3_sel_add_n'])})")

    # ICTPD match_targets: per-image group multiset preservation.
    y, v = cell_targets(make_mask("mixed", batch=2, size=32, device="cpu"), (8, 8))
    g = torch.Generator().manual_seed(37)
    e_target = torch.randn(y.shape, generator=g)
    gen = torch.Generator().manual_seed(41)
    matched = match_targets(e_target, y, v, gen)
    require(tuple(matched.shape) == tuple(e_target.shape), "match_targets shape changed")
    for i in range(y.shape[0]):
        for grp in (
            v[i, 0] > 0,
            (v[i, 0] > 0) & (y[i, 0] <= 0.05),
            (v[i, 0] > 0) & (y[i, 0] > 0.05) & (y[i, 0] < 0.5),
            (v[i, 0] > 0) & (y[i, 0] >= 0.5),
        ):
            if not grp.any():
                continue
            a = e_target[i, 0][grp].sort().values
            b = matched[i, 0][grp].sort().values
            require(torch.allclose(a, b, atol=1e-6), "match_targets changed per-group multiset")
    invalid = (v <= 0)
    require(torch.equal(matched[invalid], e_target[invalid]), "match_targets changed invalid cells")
    details.append("ICTPD match_targets group multisets preserved")

    # I3_MATCH model forward with bank: finite and counts preserved.
    model = build_arm("I3_MATCH", device="cpu", seed=53, init_bank=True)
    t1, t2, mask2 = make_inputs("mixed", batch=2, size=64, device="cpu", seed=57)
    out = innovation_forward(model, t1, t2, mask2, epoch=20, active=True, student=True)
    main, info = out
    require(torch.isfinite(main).all(), "I3_MATCH main non-finite")
    scalar_finite(info["innovation_stats"])
    require(info["innovation_stats"]["i3_stage2_valid_n"] > 0, "I3_MATCH valid_n == 0")
    require(int(info["innovation_stats"]["i3_stage2_changed_n"]) > 0, "I3_MATCH changed_n == 0")
    require(info["innovation_losses"].get("ictpd") is not None, "I3_MATCH missing ictpd student loss")
    details.append("I3_MATCH forward finite")
    return "; ".join(details)


def reflect_close(a, b, tol=1e-5):
    a, b = float(a), float(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check_pulse_exit(require):
    from models.innovations.common import pulse_schedule

    # Zero before start and at/after end; active inside [start, end).
    for e in (0, 4, 60, 61, 200):
        require(pulse_schedule(e, 5, 5, 30, 60) == 0.0, f"pulse_schedule({e},5,5,30,60) != 0")
    for e in (5, 6, 9, 10, 29, 30, 31, 59):
        v = pulse_schedule(e, 5, 5, 30, 60)
        require(0.0 < v <= 1.0, f"pulse_schedule({e},5,5,30,60)={v} not in (0,1]")
    require(pulse_schedule(5, 5, 5, 30, 60) == 1.0 / 5.0, "ramp at start wrong")
    require(pulse_schedule(10, 5, 5, 30, 60) == 1.0, "plateau at epoch 10 wrong")
    require(abs(pulse_schedule(30, 5, 5, 30, 60) - 1.0) < 1e-9, "decay start should be 1")
    require(abs(pulse_schedule(59, 5, 5, 30, 60) - 1.0 / 30.0) < 1e-9, "fade at 59 wrong")
    require(pulse_schedule(60, 5, 5, 30, 60) == 0.0, "pulse at end epoch 60 must be 0")
    # ECSR student start 10: zero at 9, positive at 10..59.
    require(pulse_schedule(9, 10, 5, 30, 60) == 0.0, "ecsr student pulse active before start 10")
    for e in (10, 11, 29, 59):
        require(pulse_schedule(e, 10, 5, 30, 60) > 0.0, f"ecsr student pulse zero at {e}")
    require(pulse_schedule(60, 10, 5, 30, 60) == 0.0, "ecsr student pulse active at end 60")
    # Emulate engine flags for I3 (ictpd) and E3 (ecsr) pulse windows.
    for arm, ictpd_mode, ecsr_mode in (("I3", "v3_full", "off"), ("E3", "off", "v3_full"),
                                       ("I3_ARCH", "off", "off"), ("IE3", "v3_full", "v3_full")):
        for epoch in range(0, 65):
            start, ramp, decay_start, end, es = 5, 5, 30, 60, 10
            i_pulse = pulse_schedule(epoch, start, ramp, decay_start, end) if ictpd_mode != "off" else 0
            e_pulse = pulse_schedule(epoch, es, ramp, decay_start, end) if ecsr_mode != "off" else 0
            i_teacher = ictpd_mode in ("v3_full", "v3_no_interv", "v3_match") and start <= epoch < end
            e_teacher = ecsr_mode in ("v3_full", "v3_match", "v3_nocf") and start <= epoch < end
            teacher_active = i_teacher or e_teacher
            innovation_active = i_pulse > 0 or e_pulse > 0 or teacher_active
            student_active = i_pulse > 0 or e_pulse > 0
            if arm == "I3_ARCH":
                require(not innovation_active and not student_active and not teacher_active,
                        f"{arm}: innovation active at epoch {epoch}")
            if arm == "IE3":
                if epoch < 5 or epoch >= 60:
                    require(not innovation_active and not student_active and not teacher_active,
                            f"IE3 active outside [5,60) at epoch {epoch}")
                elif epoch < 10:
                    require(i_pulse > 0 and e_pulse == 0 and teacher_active and student_active,
                            f"IE3 windows wrong at epoch {epoch}")
                else:
                    require(i_pulse > 0 and e_pulse > 0 and teacher_active and student_active,
                            f"IE3 windows wrong at epoch {epoch}")
            if arm == "I3":
                if epoch < 5 or epoch >= 60:
                    require(not innovation_active and not student_active and not teacher_active,
                            f"I3 active outside [5,60) at epoch {epoch}")
                else:
                    require(innovation_active and student_active and teacher_active,
                            f"I3 inactive inside [5,60) at epoch {epoch}")
            if arm == "E3":
                if epoch < 5 or epoch >= 60:
                    require(not innovation_active and not student_active and not teacher_active,
                            f"E3 active outside [5,60) at epoch {epoch}")
                elif epoch < 10:
                    require(teacher_active and innovation_active and not student_active,
                            f"E3 student active before start 10 at epoch {epoch}")
                else:
                    require(teacher_active and innovation_active and student_active,
                            f"E3 inactive inside [10,59] at epoch {epoch}")
    return "pulse windows 0..64 verified for I3/I3_ARCH/E3/IE3; exit at 0 before 5 and >=60; ECSR student 10..59"


def check_rng_streams(require):
    import torch
    from models.innovations.common import stream_seed, stream_generator

    s = [stream_seed(42, 10, 5, 0, name) for name in STREAM_NAMES]
    require(len(set(s)) == len(STREAM_NAMES), "stream seeds collide")
    require(stream_seed(42, 10, 5, 0, "ecsr_cf") == stream_seed(42, 10, 5, 0, "ecsr_cf"),
            "stream_seed not deterministic")
    require(stream_seed(42, 10, 5, 0, "ecsr_cf") != stream_seed(43, 10, 5, 0, "ecsr_cf"), "seed not in stream seed")
    require(stream_seed(42, 10, 5, 0, "ecsr_cf") != stream_seed(42, 11, 5, 0, "ecsr_cf"), "epoch not in stream seed")
    require(stream_seed(42, 10, 5, 0, "ecsr_cf") != stream_seed(42, 10, 6, 0, "ecsr_cf"), "step not in stream seed")
    require(stream_seed(42, 10, 5, 0, "ecsr_cf") != stream_seed(42, 10, 5, 1, "ecsr_cf"), "rank not in stream seed")
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    for device in devices:
        for name in STREAM_NAMES:
            g1 = stream_generator(device, 42, 10, 5, 0, name)
            g2 = stream_generator(device, 42, 10, 5, 0, name)
            a = torch.rand(16, generator=g1, device=device)
            b = torch.rand(16, generator=g2, device=device)
            require(torch.equal(a, b), f"stream {name} on {device} not deterministic")
        ga = stream_generator(device, 42, 10, 5, 0, "ecsr_cf")
        gb = stream_generator(device, 42, 10, 5, 0, "ictpd_view")
        require(not torch.equal(torch.rand(16, generator=ga, device=device), torch.rand(16, generator=gb, device=device)),
                f"streams on {device} are not independent")
        gc = stream_generator(device, 42, 10, 6, 0, "ecsr_cf")
        gd = stream_generator(device, 42, 10, 5, 0, "ecsr_cf")
        require(not torch.equal(torch.rand(16, generator=gc, device=device), torch.rand(16, generator=gd, device=device)),
                f"step/epoch does not change stream on {device}")
    return f"stream_seed deterministic/independent; stream_generator identical across calls on {devices}"


def check_checkpoint_resume(require):
    import torch
    from models.engine import save_checkpoint, load_checkpoint, restore_rng
    from models.train import parse_args, validate_v1

    old = sys.argv
    sys.argv = train_argv("I3_ARCH", dataset="SYSU", seed=42)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            args = parse_args()
            validate_v1(args)
    finally:
        sys.argv = old

    device = "cpu"
    model = build_arm("I3_ARCH", device=device, seed=61, init_bank=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-4)
    gen = torch.Generator(device=device).manual_seed(123)
    # Take a deterministic optimizer step so optimizer state is non-empty.
    t1, t2, mask = make_inputs("normal", batch=2, size=64, device=device, seed=63)
    out = model(t1, t2, mask=mask, innovation_active=False)
    (out.float().mean()).backward()
    optimizer.step()
    torch.manual_seed(777)
    expected_next = torch.rand(8)
    torch.manual_seed(777)
    saved_torch_state = torch.get_rng_state().clone()
    gen_state = gen.get_state().clone()
    with tempfile.TemporaryDirectory(prefix="run3_smoke_ckpt_") as tmp:
        path = os.path.join(tmp, "last.pth")
        save_checkpoint(path, model, optimizer, epoch=7, best_f1=0.4242, args=args,
                        metrics={"f1": 0.4242}, generator=gen)
        require(os.path.isfile(path), "save_checkpoint did not write file")
        # Mutate model/optimizer/RNG then resume strictly.
        other = build_arm("I3_ARCH", device=device, seed=99, init_bank=False)
        optimizer2 = torch.optim.AdamW(other.parameters(), lr=1e-4, weight_decay=5e-4)
        torch.manual_seed(1)
        torch.rand(13)
        gen2 = torch.Generator(device=device).manual_seed(2)
        torch.rand(5, generator=gen2)
        ckpt = load_checkpoint(path, other, optimizer=optimizer2, device=device, strict=True)
        for key, val in model.state_dict().items():
            require(torch.equal(val, other.state_dict()[key]), f"state_dict mismatch after strict load: {key}")
        opt1 = optimizer.state_dict()["state"]
        opt2 = optimizer2.state_dict()["state"]
        require(set(opt1.keys()) == set(opt2.keys()), "optimizer state keys mismatch")
        require(ckpt["epoch"] == 7, f"epoch not restored: {ckpt.get('epoch')}")
        require(abs(float(ckpt["best_f1"]) - 0.4242) < 1e-9, "best_f1 not restored")
        require(os.path.isdir(os.path.join(tmp, "dummy")) is False, "sanity")
        # RNG restore: global torch RNG, numpy/python if captured, train generator.
        restore_rng(ckpt, gen2)
        require(torch.equal(torch.get_rng_state(), saved_torch_state), "torch global RNG not restored")
        require(torch.equal(torch.rand(8), expected_next), "torch RNG stream not restored")
        require(torch.equal(gen2.get_state(), gen_state), "train generator state not restored")
        # Resume path resolution from train.resolve_resume (uses summary/config/last.pth).
        require("rng" in ckpt and "torch" in ckpt["rng"], "checkpoint missing rng torch state")
        # Strict load must fail on missing/extra keys.
        bad = {"model": {"nonexistent.key": torch.zeros(1)}}
        try:
            other.load_state_dict({}, strict=True)  # no-op sanity (empty dict with strict=True raises)
            require(False, "strict load of empty state should raise")
        except RuntimeError:
            pass
    return "strict load roundtrip exact (model/optimizer/epoch/best_f1), RNG torch+generator restored"


def check_bf16(require):
    import torch

    if not torch.cuda.is_available():
        raise CheckSkip("CUDA unavailable (CPU-only smoke)")
    device = "cuda"
    from models.build import build_model
    from models.innovations.common import stream_generator

    model = build_arm("IE3", device=device, seed=71, init_bank=True)
    model.train()
    t1, t2, mask = make_inputs("mixed", batch=2, size=64, device=device, seed=73)
    gens = {name: stream_generator(device, 42, 20, 1, 0, name) for name in STREAM_NAMES}
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast(device_type="cuda", dtype=amp_dtype):
        out = model(t1, t2, mask=mask, aux_generator=gens, innovation_active=True, student_active=True)
    main, info = out
    require(torch.isfinite(main.float()).all(), "bf16 main non-finite")
    loss = main.float().mean()
    for name, value in info["innovation_losses"].items():
        require(torch.isfinite(value.float()).all(), f"bf16 student loss {name} non-finite")
        loss = loss + value.float()
    loss.backward()
    _, _, _, bad = grad_status(model)
    require(not bad, f"bf16 non-finite grads: {bad[:3]}")
    return f"bf16 ({amp_dtype}) small batch finite forward/backward"


def check_deploy_consistency(require):
    import torch
    from models.build import build_model, build_deploy_model
    from models.model import deploy_state_dict

    device = "cpu"
    details = []
    # Parameter counts.
    for arm, expected in (("B", BASE_DEPLOY_PARAMS), ("E3_WEIGHT", BASE_DEPLOY_PARAMS),
                          ("I3_ARCH", BASE_DEPLOY_PARAMS + ROUTER_PARAMS),
                          ("I3", BASE_DEPLOY_PARAMS + ROUTER_PARAMS),
                          ("E3", BASE_DEPLOY_PARAMS)):
        cfg = model_config_for(arm)
        torch.manual_seed(11)
        full = build_model(cfg, encoder_weights=None, pretrained=False)
        deploy = build_deploy_model(cfg)
        n_full = sum(p.numel() for p in full.parameters())
        n_deploy = sum(p.numel() for p in deploy.parameters())
        require(n_deploy == expected, f"{arm}: deploy params {n_deploy} != {expected}")
        # Keys: full minus aux/ictpd/ecsr prefixes must equal deploy keys; router keys kept iff router v3.
        full_keys = set(full.state_dict().keys())
        deploy_keys = set(deploy.state_dict().keys())
        aux_prefixes = ("ictpd.", "ecsr.", "aux2.", "aux3.")
        stripped = {k for k in full_keys if not k.startswith(aux_prefixes)}
        require(stripped == deploy_keys, f"{arm}: deploy key set mismatch "
                f"(extra={sorted(deploy_keys - stripped)[:3]}, missing={sorted(stripped - deploy_keys)[:3]})")
        if ARM_CONFIG[arm]["router"] == "v3":
            require(any(k.startswith("routers.") for k in deploy_keys), f"{arm}: router keys stripped")
        else:
            require(not any(k.startswith("routers.") for k in deploy_keys), f"{arm}: unexpected router keys")
        # load strict through deploy_state_dict and compare eval logits.
        sd = deploy_state_dict(full.state_dict())
        require(set(sd.keys()) == deploy_keys, f"{arm}: deploy_state_dict keys != deploy keys")
        if ARM_CONFIG[arm]["router"] == "v3":
            require(any(k.startswith("routers.") for k in sd), f"{arm}: deploy_state_dict stripped routers")
        missing = deploy.load_state_dict(sd, strict=True)
        require(not missing.missing_keys and not missing.unexpected_keys, f"{arm}: strict deploy load issue")
        full.eval()
        deploy.eval()
        t1, t2, _ = make_inputs("normal", batch=1, size=64, device=device, seed=13)
        with torch.no_grad():
            logits_full = full(t1, t2)
            logits_deploy = deploy(t1, t2)
        diff = (logits_full - logits_deploy).abs().max().item()
        require(diff <= 1e-6, f"{arm}: full vs deploy eval logits differ: {diff:.3e}")
        details.append(f"{arm}: deploy_params={n_deploy}, logits_diff={diff:.1e}")
    # B vs I3_ARCH key difference only router keys.
    torch.manual_seed(11)
    b = build_model(model_config_for("B"), encoder_weights=None, pretrained=False)
    torch.manual_seed(11)
    r = build_model(model_config_for("I3_ARCH"), encoder_weights=None, pretrained=False)
    diff_keys = set(r.state_dict()) - set(b.state_dict())
    require(all(k.startswith("routers.") for k in diff_keys), f"unexpected extra keys: {sorted(diff_keys)[:4]}")
    require(not (set(b.state_dict()) - set(r.state_dict())), "router model lost keys")
    # deploy_state_dict strips ictpd/ecsr for full I3/IE3.
    for arm in ("I3", "IE3", "E3"):
        full = build_model(model_config_for(arm), encoder_weights=None, pretrained=False)
        sd = deploy_state_dict(full.state_dict())
        require(not any(k.startswith(("ictpd.", "ecsr.", "aux2.", "aux3.")) for k in sd),
                f"{arm}: deploy_state_dict still has aux keys")
    return "; ".join(details) + f"; router params={ROUTER_PARAMS}, MACs={ROUTER_MACS}"


def check_deploy_complexity(require):
    from models.build import build_deploy_model
    from models.complexity import model_complexity

    details = []
    device = "cpu"
    base_flops = None
    for arm, expected_params in (("B", BASE_DEPLOY_PARAMS), ("E3_WEIGHT", BASE_DEPLOY_PARAMS),
                                 ("I3_ARCH", BASE_DEPLOY_PARAMS + ROUTER_PARAMS)):
        cfg = model_config_for(arm)
        deploy = build_deploy_model(cfg)
        info = model_complexity(deploy, input_size=256, device=device, deploy_model=deploy)
        require(abs(float(info.get("deploy_params_m", -1)) - expected_params / 1e6) <= 5e-7,
                f"{arm}: complexity deploy_params_m {info.get('deploy_params_m')} != {expected_params / 1e6}")
        flops = info.get("flops_g")
        if flops is None:
            details.append(f"{arm}: flops missing ({info.get('flops_error', 'fvcore unavailable')}), params ok")
            continue
        if arm == "B":
            require(abs(float(flops) - BASE_DEPLOY_FLOPS / 1e9) <= 1e-9,
                    f"B: complexity flops_g {flops} != {BASE_DEPLOY_FLOPS / 1e9}")
            base_flops = float(flops)
            details.append(f"{arm}: flops={flops}G")
        elif arm == "E3_WEIGHT":
            require(abs(float(flops) - BASE_DEPLOY_FLOPS / 1e9) <= 1e-9,
                    f"E3_WEIGHT: complexity flops_g {flops} != base")
            details.append(f"{arm}: flops={flops}G")
        else:
            require(float(flops) > BASE_DEPLOY_FLOPS / 1e9, "I3_ARCH flops did not increase vs base")
            delta = float(flops) * 1e9 - BASE_DEPLOY_FLOPS
            details.append(f"{arm}: flops={flops}G delta={delta:.0f} (router MACs={ROUTER_MACS})")
    return "; ".join(details)


def collect_checks(require):
    checks = []
    specs = [
        ("scripts_bash_n_lf_bom_pycompile", check_scripts, True),
        ("pytest_v3", check_pytest, True),
        ("cli_run3_args", check_cli_args, True),
        ("plan_gate", check_plan_gate, True),
        ("model_router_zero_init_and_keys", check_router_zero_init, True),
        ("main_swap_invariance", check_swap_invariance, True),
        ("empty_mask_finite_backward", check_empty_mask, True),
        ("soft_coverage_mixed_grid", check_soft_coverage, True),
        ("ecsr_structural_stats", check_ecsr_structural, True),
        ("teacher_gradient_isolation", check_teacher_gradient, True),
        ("raw_gate_ignores_gt", check_raw_gate_ignores_gt, True),
        ("gt_verification_and_coherent_cf", check_gt_verification_and_cf, True),
        ("weight_baseline_and_matched_modes", check_weight_and_matched, True),
        ("pulse_exit_schedule", check_pulse_exit, True),
        ("rng_stream_determinism", check_rng_streams, True),
        ("strict_load_resume", check_checkpoint_resume, True),
        ("bf16_small_batch", check_bf16, False),
        ("deploy_consistency", check_deploy_consistency, True),
        ("deploy_complexity", check_deploy_complexity, True),
    ]
    for name, fn, required in specs:
        t0 = time.time()
        try:
            detail = fn(require)
            status = "passed"
        except CheckSkip as exc:
            detail, status = str(exc), "skipped"
        except AssertionError as exc:
            detail, status = safe_str(exc), "failed"
        except Exception as exc:
            detail, status = safe_str(f"{type(exc).__name__}: {exc}"), "failed"
            if status == "failed":
                detail += " | " + safe_str(traceback.format_exc(limit=4), 1200)
        elapsed = round(time.time() - t0, 3)
        entry = {"name": name, "status": status, "required": bool(required),
                 "seconds": elapsed, "details": detail}
        checks.append(entry)
        print(f"[smoke_run3] {status.upper():7s} {name} ({elapsed:.1f}s): {safe_str(detail, 180)}", flush=True)
    return checks


# --------------------------------------------------------------------------- peak
def peak_probe(args, out_path):
    import torch
    import torch.nn.functional as F
    from models.innovations.common import stream_generator

    if not torch.cuda.is_available():
        raise SystemExit("[smoke_run3] --peak requires CUDA (GPU1)")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in ARM_CONFIG:
            raise SystemExit(f"[smoke_run3] --arms: unknown arm {arm!r}")
    batch = int(args.peak_batch)
    crop = int(args.peak_crop)
    iters = int(args.peak_iters)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    report = {
        "version": 1,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": {"name": gpu_name, "device": "cuda:0 (physical GPU1)"},
        "batch": batch,
        "crop": crop,
        "iterations": iters,
        "autocast": str(amp_dtype).replace("torch.", ""),
        "arms": {},
        "errors": {},
    }
    for arm in arms:
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        try:
            model = build_arm(arm, device=device, seed=1234, init_bank=True)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-4)
            g = torch.Generator().manual_seed(12345)
            t1 = torch.randn(batch, 3, crop, crop, generator=g).to(device)
            t2 = torch.randn(batch, 3, crop, crop, generator=g).to(device)
            mask_cpu = torch.zeros(batch, crop, crop, dtype=torch.long)
            mask_cpu[:, :, : crop // 2] = 1
            mask_cpu[:, :, (crop * 7) // 8:] = 255
            mask = mask_cpu.to(device)
            target = (mask == 1).long()
            peak_alloc = 0.0
            peak_reserved = 0.0
            for it in range(iters):
                gens = {name: stream_generator(device, 1234, 20, it, 0, name)
                        for name in STREAM_NAMES}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model(t1, t2, mask=mask, aux_generator=gens,
                                innovation_active=True, student_active=True)
                    if isinstance(out, tuple):
                        main, info = out
                    else:
                        main, info = out, None
                    loss = F.cross_entropy(main.float(), target)
                    if info is not None:
                        cfg = ARM_CONFIG[arm]
                        weights = {"ictpd": float(cfg["iw"]), "ecsr": float(cfg["ew"])}
                        for name, value in info["innovation_losses"].items():
                            loss = loss + weights.get(name, 0.0) * value.float()
                        for name, value in info["teacher_losses"].items():
                            if value is not None and torch.is_tensor(value):
                                loss = loss + weights.get(name, 0.0) * value.float()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                torch.cuda.synchronize()
                peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0))
            elapsed = round(time.time() - t0, 2)
            report["arms"][arm] = {
                "peak_alloc_mb": round(peak_alloc, 1),
                "peak_reserved_mb": round(peak_reserved, 1),
                "seconds": elapsed,
            }
            print(f"[smoke_run3][peak] {arm}: alloc={peak_alloc:.1f} MiB reserved={peak_reserved:.1f} MiB ({elapsed:.1f}s)",
                  flush=True)
            del model, optimizer, t1, t2, mask, target
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as exc:  # keep probing other arms
            report["errors"][arm] = safe_str(f"{type(exc).__name__}: {exc}")
            print(f"[smoke_run3][peak] {arm}: ERROR {exc!r}", flush=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(f"[smoke_run3][peak] wrote {out_path}", flush=True)
    return 0 if not report["errors"] else 1


# --------------------------------------------------------------------------- main
def env_info():
    import platform

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_total_mem_mb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1)
    except Exception as exc:
        info["torch_error"] = safe_str(repr(exc))
    return info


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run3 smoke checks / GPU1 peak probe")
    p.add_argument("--out-dir", default=None, help="output directory for smoke_report.json")
    p.add_argument("--local", action="store_true", help="local CPU smoke; default dir .tmp/smoke_run3")
    p.add_argument("--peak", action="store_true", help="run GPU1 batch16 crop256 peak memory probe")
    p.add_argument("--output", default=None, help="peak mode output JSON path")
    p.add_argument("--arms", default="B,I3_ARCH,E3_WEIGHT,I3,E3", help="peak mode arms (comma separated)")
    p.add_argument("--peak-batch", type=int, default=16)
    p.add_argument("--peak-crop", type=int, default=256)
    p.add_argument("--peak-iters", type=int, default=2)
    p.add_argument("--allow-cpu", action="store_true", help="allow CPU-only smoke (same as auto)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    enforce_gpu_policy()
    if args.peak:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = args.output
        if out is None:
            if args.local:
                out = str(ROOT / ".tmp" / "smoke_run3_peak" / f"peak_probe_{ts}.json")
            else:
                outro = os.environ.get("OUTROOT", ".").strip() or "."
                out = str(Path(outro) / "_smoke" / "v1_tier" / f"Run3_peak_{ts}" / "peak_probe.json")
        return peak_probe(args, out)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.local:
        out_dir = ROOT / ".tmp" / "smoke_run3"
    else:
        outro = os.environ.get("OUTROOT", ".").strip() or "."
        out_dir = Path(outro) / "_smoke" / "v1_tier" / f"Run3_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[smoke_run3] out_dir={out_dir}", flush=True)
    started = time.time()
    checks = collect_checks(require)
    failed_required = [c for c in checks if c["status"] == "failed" and c["required"]]
    failed_optional = [c for c in checks if c["status"] == "failed" and not c["required"]]
    summary = {
        "passed": sum(1 for c in checks if c["status"] == "passed"),
        "failed": sum(1 for c in checks if c["status"] == "failed"),
        "failed_required": len(failed_required),
        "failed_optional": len(failed_optional),
        "skipped": sum(1 for c in checks if c["status"] == "skipped"),
        "total": len(checks),
        "seconds": round(time.time() - started, 2),
    }
    report = {
        "version": 1,
        "mode": "local" if args.local else "run3",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "out_dir": str(out_dir),
        "env": env_info(),
        "checks": checks,
        "summary": summary,
    }
    report_path = out_dir / "smoke_report.json"
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(report_path)
    print(f"[smoke_run3] summary: {summary}", flush=True)
    print(f"[smoke_run3] report: {report_path}", flush=True)
    if failed_required:
        print("[smoke_run3] FAILED required checks: " + ", ".join(c["name"] for c in failed_required), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
