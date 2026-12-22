#!/usr/bin/env python3
"""Run6 CPU/GPU preflight smoke checks (no dataset training).

Checks (all must pass unless noted):
  1. Run6 plan schema / GPU1 policy / 8 arms / fixed protocol consistency.
  2. Run6 scripts + Run6 tools exist; train CLI exposes --impl-version / --evidence-start.
  3. TIERBaseline builds every Run6 arm config:
       - deployment parameter count is the C1 count (2,894,018) for every arm,
       - eval forward returns finite tensor logits,
       - train forward + backward runs with the v6 innovation path and produces finite
         losses/gradients (uses a deterministic synthetic prototype bank for ICTPD v6),
       - deploy_state_dict contains no aux/ictpd/ecsr keys.
  4. Frozen bank assets: if present, sha256 must match plan; missing/null-sha assets are
     warnings (never failures) unless --strict-assets is passed.
  5. v6 diagnosis/summarize/queue tool modules import.

Never trains on the real dataset, never touches the test split.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from models.model import (  # noqa: E402
    AUX_PREFIXES,
    ECSR_MODES,
    ICTPD_MODES,
    ROUTER_MODES,
    TIERBaseline,
    deploy_state_dict,
)

PLAN_SCHEMA = "run6-plan-1"
EXPECTED_BASE_PARAMS = 2_894_018
REQUIRED_SCRIPTS = (
    "common.sh", "prepare_assets.sh", "train_one.sh", "train_screen.sh",
    "diagnose_one.sh", "summarize.sh", "queue_gpu1.sh", "README.md",
)
REQUIRED_TOOLS = (
    "tools/diagnose_v6.py", "tools/summarize_v6_val.py",
    "tools/queue_run6.py", "tools/smoke_run6.py",
)
DEFAULT_PLAN = "docs/experiments/v1_tier/Run6_plan.json"
EXPECTED_ARM_IDS = {
    "ALL_LEVIR", "E_LEVIR", "I_LEVIR", "B_LEVIR",
    "ALL_SYSU", "E_SYSU", "I_SYSU", "B_SYSU",
}
EXPECTED_WEIGHTS = {"B": (0.0, 0.0), "E": (0.0, 0.025), "I": (0.025, 0.0), "ALL": (0.025, 0.025)}


class SmokeError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_plan(project_root: Path, plan_path: str) -> Dict[str, Any]:
    p = Path(plan_path)
    if not p.is_absolute():
        p = project_root / p
    if not p.is_file():
        raise SmokeError(f"plan missing: {p}")
    try:
        plan = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SmokeError(f"plan is not valid JSON: {exc}") from exc
    if plan.get("schema") != PLAN_SCHEMA:
        raise SmokeError(f"plan schema {plan.get('schema')!r} != {PLAN_SCHEMA!r}")
    gpu = plan.get("gpu")
    if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0:
        raise SmokeError(f"plan gpu must be a non-negative integer, got {gpu!r}")
    if plan.get("version") != "v1_tier":
        raise SmokeError(f"plan version {plan.get('version')!r} != 'v1_tier'")
    if plan.get("run") != "Run6":
        raise SmokeError(f"plan run {plan.get('run')!r} != 'Run6'")
    if int(plan.get("seed", -1)) != 42:
        raise SmokeError("plan seed must be 42")
    arms = plan.get("arms")
    if not isinstance(arms, list) or not arms:
        raise SmokeError("plan has no arms")
    ids = {a.get("id") for a in arms if isinstance(a, dict)}
    if ids != EXPECTED_ARM_IDS:
        raise SmokeError(f"plan arm ids {sorted(ids)} != expected {sorted(EXPECTED_ARM_IDS)}")
    proto = plan.get("protocol") or {}
    expected = {
        "impl_version": 6, "protocol": "strict", "seed": 42, "batch_size": 16,
        "epochs": 200, "crop_size": 256, "tfm_mode": "diff_mean", "aug": "basic",
        "loss_type": "hinge", "lovasz_weight": 2.0, "router_mode": "off",
        "innovation_policy": "pulse", "innovation_start": 5, "innovation_ramp": 5,
        "innovation_decay_start": 30, "innovation_end": 60, "evidence_start": 10,
        "ictpd_max_weight": 0.025, "ecsr_max_weight": 0.025,
        "ictpd_student_start": 10, "ecsr_student_start": 5,
    }
    for key, want in expected.items():
        if key not in proto:
            raise SmokeError(f"plan protocol missing {key!r}")
        got = proto[key]
        if isinstance(want, float):
            if abs(float(got) - want) > 1e-12:
                raise SmokeError(f"plan protocol {key}={got!r} != {want!r}")
        elif isinstance(want, str):
            if str(got) != str(want):
                raise SmokeError(f"plan protocol {key}={got!r} != {want!r}")
        elif int(got) != int(want):
            raise SmokeError(f"plan protocol {key}={got!r} != {want!r}")
    stages = plan.get("stages") or {}
    main = stages.get("main")
    if not isinstance(main, dict) or set(main.get("arms") or []) != EXPECTED_ARM_IDS:
        raise SmokeError("plan stages.main must list all 8 Run6 arms")
    if not isinstance(main.get("approved"), bool):
        raise SmokeError("plan stages.main.approved must be a boolean")
    return plan


def collect_arms(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in plan.get("arms") or []:
        arm_id = str(item.get("id") or "")
        if not arm_id or arm_id in seen:
            raise SmokeError(f"invalid/duplicate plan arm id {arm_id!r}")
        seen.add(arm_id)
        out.append(item)
    if len(out) != 8:
        raise SmokeError(f"expected 8 Run6 arms, got {len(out)}")
    return out


def validate_arm_modes(arms: List[Dict[str, Any]]) -> None:
    for item in arms:
        arm_id = item["id"]
        arm = str(item.get("arm") or "")
        ictpd = str(item.get("ictpd_mode") or "off")
        ecsr = str(item.get("ecsr_mode") or "off")
        router = str(item.get("router_mode") or "off")
        if arm not in EXPECTED_WEIGHTS:
            raise SmokeError(f"arm {arm_id}: unexpected arm letter {arm!r}")
        if ictpd not in ICTPD_MODES:
            raise SmokeError(f"arm {arm_id}: unknown ictpd_mode {ictpd!r}")
        if ecsr not in ECSR_MODES:
            raise SmokeError(f"arm {arm_id}: unknown ecsr_mode {ecsr!r}")
        if router not in ROUTER_MODES or router != "off":
            raise SmokeError(f"arm {arm_id}: Run6 requires router_mode=off")
        if ictpd not in ("off", "v6_full"):
            raise SmokeError(f"arm {arm_id}: Run6 supports ictpd_mode off/v6_full, got {ictpd!r}")
        if ecsr not in ("off", "v6_full"):
            raise SmokeError(f"arm {arm_id}: Run6 supports ecsr_mode off/v6_full, got {ecsr!r}")
        want_i, want_e = EXPECTED_WEIGHTS[arm]
        got_i = float(item.get("ictpd_weight", -1.0))
        got_e = float(item.get("ecsr_weight", -1.0))
        if abs(got_i - want_i) > 1e-12 or abs(got_e - want_e) > 1e-12:
            raise SmokeError(f"arm {arm_id}: weights ({got_i},{got_e}) != ({want_i},{want_e})")
        if (want_i > 0) != (ictpd == "v6_full"):
            raise SmokeError(f"arm {arm_id}: ictpd weight/mode mismatch")
        if (want_e > 0) != (ecsr == "v6_full"):
            raise SmokeError(f"arm {arm_id}: ecsr weight/mode mismatch")
        if int(item.get("ictpd_student_start", -1)) != 10 or int(item.get("ecsr_student_start", -1)) != 5:
            raise SmokeError(f"arm {arm_id}: student starts must be ictpd=10, ecsr=5")
        if bool(item.get("needs_bank")) != (ictpd == "v6_full"):
            raise SmokeError(f"arm {arm_id}: needs_bank must equal (ictpd_mode == v6_full)")


def _synthetic_bank(seed: int = 1234) -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "bank2": torch.randn(16, 32, generator=gen),
        "bank3": torch.randn(16, 96, generator=gen),
        "meta": {"synthetic_smoke": True},
    }


def build_arm_model(item: Dict[str, Any], seed: int = 0) -> TIERBaseline:
    torch.manual_seed(seed)
    ictpd = str(item.get("ictpd_mode") or "off")
    ecsr = str(item.get("ecsr_mode") or "off")
    model = TIERBaseline(
        encoder_weights=None, pretrained=False, tfm_mode="diff_mean",
        ictpd_mode=ictpd, ecsr_mode=ecsr, router_mode="off",
        num_classes=2, deep_supervision=False, joint_encode=False,
    )
    if ictpd == "v6_full":
        model.ictpd.load_bank(_synthetic_bank())
        # Smoke runs one training forward without a preceding epoch-5..9 teacher
        # accumulation.  Seed an active synthetic previous-epoch reference so the
        # I6 student loss is actually exercised (a zero/inactive reference would
        # make the student term trivially zero and hide regressions).
        with torch.no_grad():
            model.ictpd.q50.zero_()
            model.ictpd.q90.fill_(0.5)
            model.ictpd.ref_valid.fill_(1.0)
            model.ictpd.ref_epoch.fill_(0)
            model.ictpd.begin_epoch(0)
    return model


def deploy_param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for name, p in model.named_parameters() if not name.startswith(AUX_PREFIXES))


def check_arm_forward(item: Dict[str, Any], device: torch.device, size: int = 64, batch: int = 2) -> Dict[str, Any]:
    arm_id = item["id"]
    ictpd = str(item.get("ictpd_mode") or "off")
    ecsr = str(item.get("ecsr_mode") or "off")
    model = build_arm_model(item, seed=42)
    model.to(device)
    n_params = deploy_param_count(model)
    if n_params != EXPECTED_BASE_PARAMS:
        raise SmokeError(f"arm {arm_id}: deploy params {n_params} != {EXPECTED_BASE_PARAMS}")
    train_params = sum(p.numel() for p in model.parameters())
    if ictpd == "v6_full" and train_params <= EXPECTED_BASE_PARAMS:
        raise SmokeError(f"arm {arm_id}: ICTPD v6 teacher adds no training parameters ({train_params})")
    deploy_keys = [k for k in deploy_state_dict(model.state_dict()) if k.startswith(("ictpd.", "ecsr.", "aux2.", "aux3."))]
    if deploy_keys:
        raise SmokeError(f"arm {arm_id}: deploy_state_dict leaked training keys: {deploy_keys[:3]}")

    gen = torch.Generator().manual_seed(7)
    t1 = torch.randn(batch, 3, size, size, generator=gen).to(device)
    t2 = torch.randn(batch, 3, size, size, generator=gen).to(device)
    mask = torch.randint(0, 2, (batch, size, size), generator=gen, dtype=torch.long).to(device)
    mask[:, :2, :2] = 255

    model.eval()
    with torch.no_grad():
        out = model(t1, t2)
    if not isinstance(out, torch.Tensor) or out.shape != (batch, 2, size, size):
        raise SmokeError(f"arm {arm_id}: eval forward returned {type(out)} shape={getattr(out, 'shape', None)}")
    if not torch.isfinite(out).all():
        raise SmokeError(f"arm {arm_id}: eval forward produced non-finite logits")

    model.train()
    model.zero_grad(set_to_none=True)
    dev = device.type
    gens = {}
    for idx, name in enumerate(("ictpd_view", "ictpd_gate", "ecsr_cf", "ecsr_gate", "ecsr_sel", "ecsr_rand", "ecsr_shuffle")):
        g = torch.Generator(device=dev)
        g.manual_seed(1000 + idx)
        gens[name] = g
    out = model(
        t1, t2, mask=mask, aux_generator=gens,
        innovation_active=True, student_active=True, evidence_active=True,
    )
    if ictpd == "off" and ecsr == "off":
        if not isinstance(out, torch.Tensor) or out.shape != (batch, 2, size, size):
            raise SmokeError(f"arm {arm_id}: baseline train forward shape invalid: {getattr(out, 'shape', None)}")
        if not torch.isfinite(out).all():
            raise SmokeError(f"arm {arm_id}: baseline train forward non-finite")
        return {
            "arm_id": arm_id, "arm": item["arm"], "dataset": item["dataset"],
            "deploy_params": n_params, "train_params": train_params,
            "loss_keys": [], "teacher_keys": [], "stat_count": 0,
        }
    if not isinstance(out, tuple) or len(out) != 2:
        raise SmokeError(f"arm {arm_id}: train forward expected (main, aux_dict), got {type(out)}")
    main, aux = out
    losses = aux.get("innovation_losses", {}) if isinstance(aux, dict) else {}
    teacher_losses = aux.get("teacher_losses", {}) if isinstance(aux, dict) else {}
    stats = aux.get("innovation_stats", {}) if isinstance(aux, dict) else {}
    want_i, want_e = EXPECTED_WEIGHTS[item["arm"]]
    total = main.sum() * 0.0
    if "ecsr" in losses and losses["ecsr"] is not None:
        total = total + want_e * losses["ecsr"]
    if "ictpd" in losses and losses["ictpd"] is not None:
        if ictpd == "v6_full" and not losses["ictpd"].requires_grad:
            raise SmokeError(f"arm {arm_id}: I6 student loss does not require grad")
        total = total + want_i * losses["ictpd"]
    elif ictpd == "v6_full":
        raise SmokeError(f"arm {arm_id}: ictpd_mode=v6_full but no I6 student loss returned")
    for key in ("ictpd", "ecsr"):
        if key in teacher_losses and teacher_losses[key] is not None:
            total = total + teacher_losses[key]
    if not torch.isfinite(total):
        raise SmokeError(f"arm {arm_id}: training auxiliary total is non-finite")
    if not losses and not teacher_losses:
        raise SmokeError(f"arm {arm_id}: no innovation/teacher losses returned for active modes")
    ictpd_student_shared_grad = None
    if ictpd == "v6_full":
        # Prove the I6 student term can train the shared backbone/decoder/head by
        # itself (the teacher loss only reaches ICTPD's own predictor because all
        # teacher inputs are detached).
        model.zero_grad(set_to_none=True)
        losses["ictpd"].backward(retain_graph=True)
        shared_grads = []
        for name, param in model.named_parameters():
            if not param.requires_grad or name.startswith(AUX_PREFIXES):
                continue
            if param.grad is not None:
                if not torch.isfinite(param.grad).all():
                    raise SmokeError(f"arm {arm_id}: non-finite I6 student shared grad at {name}")
                shared_grads.append(float(param.grad.detach().abs().sum().item()))
        if not shared_grads or not any(g > 0.0 for g in shared_grads):
            raise SmokeError(
                f"arm {arm_id}: I6 student loss produced no gradient on shared model parameters"
            )
        ictpd_student_shared_grad = float(sum(shared_grads))
        model.zero_grad(set_to_none=True)
    total.backward()
    grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    if not grad_ok:
        raise SmokeError(f"arm {arm_id}: no finite gradient after backward")
    loss_tensors = [
        v for v in list(losses.values()) + list(teacher_losses.values())
        if torch.is_tensor(v) and v.numel() == 1
    ]
    if not all(torch.isfinite(v).all() for v in loss_tensors):
        raise SmokeError(f"arm {arm_id}: non-finite innovation loss")
    return {
        "arm_id": arm_id, "arm": item["arm"], "dataset": item["dataset"],
        "deploy_params": n_params, "train_params": train_params,
        "loss_keys": sorted(losses.keys()), "teacher_keys": sorted(teacher_losses.keys()),
        "stat_count": len(stats),
        "ictpd_student_shared_grad": ictpd_student_shared_grad,
    }


def check_assets(plan: Dict[str, Any], project_root: Path, ckpt_root: Path, strict_assets: bool) -> Dict[str, Any]:
    assets = plan.get("bank_assets") or {}
    reports: Dict[str, Any] = {}
    for dataset, entry in assets.items():
        if not isinstance(entry, dict):
            continue
        rel = entry.get("path")
        want = entry.get("sha256")
        p = Path(str(rel))
        if not p.is_absolute():
            root = str(entry.get("root") or "")
            if root == "CKPT_ROOT":
                p = ckpt_root / p
            elif root == "PROJECT_ROOT":
                p = project_root / p
            else:
                p = project_root / p
        status: Dict[str, Any] = {"path": str(p), "expected_sha": want, "present": p.is_file(), "verified": False}
        if p.is_file():
            got = sha256_file(p)
            if want and got != want:
                raise SmokeError(f"bank sha256 mismatch for {dataset}: {p} got={got} expected={want}")
            if not want:
                status["warning"] = "plan sha256 is null; bank hash not frozen in plan yet"
            else:
                status["verified"] = True
        else:
            if want:
                status["warning"] = "missing frozen bank asset (required before I/ALL training)"
                if strict_assets:
                    raise SmokeError(f"frozen bank asset missing for {dataset}: {p}")
            else:
                status["warning"] = "bank asset not built yet (sha256 null)"
        reports[dataset] = status
    return reports


def run_smoke(args) -> Dict[str, Any]:
    project_root = Path(args.project_root).resolve() if args.project_root else REPO_ROOT
    plan = load_plan(project_root, args.plan)
    arms = collect_arms(plan)
    validate_arm_modes(arms)

    missing: List[str] = []
    for rel in REQUIRED_TOOLS:
        if not (project_root / rel).is_file():
            missing.append(rel)
    for rel in REQUIRED_SCRIPTS:
        if not (project_root / "train_scripts" / "v1_tier" / "Run6" / rel).is_file():
            missing.append(f"train_scripts/v1_tier/Run6/{rel}")
    if missing:
        raise SmokeError("missing Run6 files: " + ", ".join(missing))

    proc = subprocess.run(
        [sys.executable, str(project_root / "models" / "train.py"), "--help"],
        capture_output=True, text=True, cwd=str(project_root), check=False,
    )
    if proc.returncode != 0 or "--impl-version" not in proc.stdout or "--evidence-start" not in proc.stdout:
        raise SmokeError("models/train.py --help failed or lacks --impl-version/--evidence-start")

    ckpt_root = Path(args.ckpt_root or "/share_datasets/yqwang/checkpoints/TIER-CD")
    bank_reports = check_assets(plan, project_root, ckpt_root, strict_assets=bool(args.strict_assets))

    plan_gpu = int(plan["gpu"])
    gpu = plan_gpu if args.gpu is None else int(args.gpu)
    if args.device == "auto":
        device = torch.device("cuda:0") if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") is not None else torch.device("cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        if gpu != plan_gpu:
            raise SmokeError(f"--gpu {gpu} does not match plan gpu {plan_gpu}")
        if os.environ.get("GPU", str(plan_gpu)) != str(plan_gpu):
            raise SmokeError(f"Run6 GPU smoke requires GPU={plan_gpu}")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != str(plan_gpu):
            raise SmokeError(f"Run6 GPU smoke requires CUDA_VISIBLE_DEVICES={plan_gpu}")

    arm_reports = [check_arm_forward(item, device) for item in arms]

    for name in ("diagnose_v6", "summarize_v6_val", "queue_run6"):
        importlib.import_module(name)

    return {
        "schema": "run6-smoke-1",
        "plan": str(args.plan),
        "device": str(device),
        "strict_assets": bool(args.strict_assets),
        "bank_assets": bank_reports,
        "arms_checked": arm_reports,
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run6 smoke checks (plan/scripts/models/CPU or plan-GPU synthetic train step).")
    p.add_argument("--project-root", default="")
    p.add_argument("--ckpt-root", default="")
    p.add_argument("--plan", default=DEFAULT_PLAN)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--gpu", type=int, default=None, help="physical GPU index for CUDA smoke (default: plan gpu)")
    p.add_argument("--strict-assets", action="store_true", help="missing frozen bank asset is a failure")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_smoke(args)
    except SmokeError as exc:
        print(f"[smoke_run6] FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[smoke_run6] PASSED ({len(report['arms_checked'])} arm configs, device={report['device']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
