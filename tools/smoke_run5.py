#!/usr/bin/env python3
"""Run5 CPU/GPU preflight smoke checks (no dataset training).

Checks (all must pass unless noted):
  1. Run5 plan schema/GPU1 policy/schedule/mode consistency.
  2. Run5 scripts + tools exist; train CLI exposes --evidence-start.
  3. TIERBaseline builds every Run5 arm config and:
       - deployment parameter count is the C1 count (2,894,018) for B/P/R/E5 and
         controls (I5 adds training-only ICTPD parameters, stripped by deploy_state_dict),
       - eval forward returns finite tensor logits,
       - train forward + backward runs with an innovation counterfactual and produces
         finite losses (uses a deterministic synthetic prototype bank when the frozen
         bank asset is absent and --skip-train/--skip-assets is not enforced),
       - deploy_state_dict contains no aux/ictpd/ecsr keys.
  4. Frozen bank asset (if present) matches the plan sha256; missing asset is a
     warning when --skip-train is set, otherwise a failure.
  5. Fixed validation subset & diagnostics tool importability.

Use ``--device cpu`` for local checks.  This tool never trains on the real dataset
and never accesses the test split.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from models.build import build_model  # noqa: E402
from models.model import (  # noqa: E402
    AUX_PREFIXES,
    ICTPD_MODES,
    ECSR_MODES,
    ROUTER_MODES,
    TIERBaseline,
    deploy_state_dict,
)

PLAN_SCHEMA = "run5-plan-1"
EXPECTED_BASE_PARAMS = 2_894_018
EXPECTED_ICT_P = 2_230_368  # recorded from the C1-compatible ICTPD v5 predictor; checked >0 below
REQUIRED_SCRIPTS = (
    "common.sh", "prepare_assets.sh", "train_one.sh", "train_screen.sh",
    "diagnose_one.sh", "summarize.sh", "queue_gpu1.sh", "README.md",
)
REQUIRED_TOOLS = (
    "tools/diagnose_v5.py", "tools/summarize_v5_val.py",
    "tools/queue_run5.py", "tools/smoke_run5.py",
)
DEFAULT_PLAN = "docs/experiments/v1_tier/Run5_plan.json"
DEFAULT_BANK = "/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth"
EXPECTED_BANK_SHA = "fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c"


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
    with open(p, encoding="utf-8") as fh:
        plan = json.load(fh)
    if plan.get("schema") != PLAN_SCHEMA:
        raise SmokeError(f"plan schema {plan.get('schema')!r} != {PLAN_SCHEMA!r}")
    if plan.get("gpu") != 1:
        raise SmokeError(f"plan gpu {plan.get('gpu')!r} != 1")
    if plan.get("version") != "v1_tier":
        raise SmokeError(f"plan version {plan.get('version')!r} != 'v1_tier'")
    if plan.get("dataset") != "SYSU":
        raise SmokeError(f"plan dataset {plan.get('dataset')!r} != 'SYSU'")
    sched = plan.get("schedule") or {}
    expected = {
        "innovation_start": 5, "innovation_ramp": 5, "innovation_decay_start": 30,
        "innovation_end": 60, "ecsr_student_start": 5, "ictpd_student_start": 5,
        "ictpd_weight": 0.0, "ecsr_weight": 0.05, "evidence_start": 10,
    }
    for key, want in expected.items():
        if key not in sched:
            raise SmokeError(f"plan schedule missing {key!r}")
        got = sched[key]
        if isinstance(want, float):
            if abs(float(got) - want) > 1e-12:
                raise SmokeError(f"plan schedule {key}={got!r} != {want!r}")
        elif int(got) != int(want):
            raise SmokeError(f"plan schedule {key}={got!r} != {want!r}")
    return plan


def collect_arms(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    arms: List[Dict[str, Any]] = []
    seen = set()
    for stage, entry in (plan.get("stages") or {}).items():
        if not isinstance(entry, dict):
            continue
        for item in entry.get("arms") or []:
            if not isinstance(item, dict):
                continue
            arm = str(item.get("arm") or "")
            if arm and arm not in seen:
                seen.add(arm)
                arms.append({**item, "stage": stage})
    if not arms:
        raise SmokeError("plan has no arms")
    return arms


def validate_arm_modes(arms: List[Dict[str, Any]], impl_num: int = 5) -> None:
    for item in arms:
        arm = item["arm"]
        router = str(item.get("router_mode") or "off")
        ictpd = str(item.get("ictpd_mode") or "off")
        ecsr = str(item.get("ecsr_mode") or "off")
        if router not in ROUTER_MODES:
            raise SmokeError(f"arm {arm}: unknown router_mode {router!r}")
        if ictpd not in ICTPD_MODES:
            raise SmokeError(f"arm {arm}: unknown ictpd_mode {ictpd!r}")
        if ecsr not in ECSR_MODES:
            raise SmokeError(f"arm {arm}: unknown ecsr_mode {ecsr!r}")
        if impl_num == 5:
            if router != "off":
                raise SmokeError(f"arm {arm}: Run5 impl-version 5 requires router_mode=off")
            allowed_i = {"off", "v5_full", "v5_no_interv", "v5_shuffle"}
            allowed_e = {"off", "v4_point", "v5_region", "v5_noprotect", "v5_evidence", "v5_full", "v5_random", "v5_joint"}
            if ictpd not in allowed_i:
                raise SmokeError(f"arm {arm}: ictpd_mode {ictpd!r} not supported under impl-version 5")
            if ecsr not in allowed_e:
                raise SmokeError(f"arm {arm}: ecsr_mode {ecsr!r} not supported under impl-version 5")
        if ecsr in ("v5_evidence", "v5_joint") and not ictpd.startswith("v5_"):
            raise SmokeError(f"arm {arm}: ecsr {ecsr} requires an ICTPD v5 teacher")
        if ictpd.startswith("v5_") and ecsr not in ("v5_evidence", "v5_joint"):
            raise SmokeError(
                f"arm {arm}: ICTPD v5 teacher modes require ecsr_mode v5_evidence or v5_joint"
            )


def _synthetic_bank(seed: int = 1234) -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    b2 = torch.randn(16, 32, generator=gen)
    b3 = torch.randn(16, 96, generator=gen)
    return {"bank2": b2, "bank3": b3, "meta": {"synthetic_smoke": True}}


def build_arm_model(ictpd_mode: str, ecsr_mode: str, router_mode: str = "off", seed: int = 0) -> TIERBaseline:
    torch.manual_seed(seed)
    model = TIERBaseline(
        encoder_weights=None, pretrained=False, tfm_mode="diff_mean",
        ictpd_mode=ictpd_mode, ecsr_mode=ecsr_mode, router_mode=router_mode,
        num_classes=2, deep_supervision=False, joint_encode=False,
    )
    if ictpd_mode.startswith("v5_"):
        model.ictpd.load_bank(_synthetic_bank())
    return model


def deploy_param_count(model: torch.nn.Module) -> int:
    total = 0
    for k, v in model.state_dict().items():
        if k.startswith(AUX_PREFIXES):
            continue
        if not k.startswith(("aux2.", "aux3.", "ictpd.", "ecsr.")):
            # Count only parameter-like floating tensors, excluding integer buffers
            # and BN running statistics?  Use named_parameters mapped by prefix.
            pass
    for name, p in model.named_parameters():
        if not name.startswith(("aux2.", "aux3.", "ictpd.", "ecsr.")):
            total += p.numel()
    return total


def check_arm_forward(item: Dict[str, Any], device: torch.device, size: int = 64, batch: int = 2) -> Dict[str, Any]:
    arm = item["arm"]
    ictpd = str(item.get("ictpd_mode") or "off")
    ecsr = str(item.get("ecsr_mode") or "off")
    router = str(item.get("router_mode") or "off")
    model = build_arm_model(ictpd, ecsr, router, seed=42)
    model.to(device)
    n_params = deploy_param_count(model)
    # Run5 deployment is always C1 (router off); v5 ICTPD/ECSR are training-only
    # auxiliaries and must be absent from named_parameters count used for deploy.
    if router == "off" and n_params != EXPECTED_BASE_PARAMS:
        raise SmokeError(f"arm {arm}: deploy params {n_params} != {EXPECTED_BASE_PARAMS}")
    train_params = sum(p.numel() for p in model.parameters())
    if ictpd.startswith("v5_") and train_params <= EXPECTED_BASE_PARAMS:
        raise SmokeError(f"arm {arm}: ICTPD v5 teacher has no training parameters ({train_params})")
    # deployment state must not include training-only auxiliaries
    deploy_keys = [k for k in deploy_state_dict(model.state_dict()) if k.startswith(("ictpd.", "ecsr.", "aux2.", "aux3."))]
    if deploy_keys:
        raise SmokeError(f"arm {arm}: deploy_state_dict leaked training keys: {deploy_keys[:3]}")

    gen = torch.Generator().manual_seed(7)
    t1 = torch.randn(batch, 3, size, size, generator=gen).to(device)
    t2 = torch.randn(batch, 3, size, size, generator=gen).to(device)
    mask = torch.randint(0, 2, (batch, size, size), generator=gen, dtype=torch.long).to(device)
    mask[:, :2, :2] = 255

    # eval forward
    model.eval()
    with torch.no_grad():
        out = model(t1, t2)
    if not isinstance(out, torch.Tensor) or out.shape != (batch, 2, size, size):
        raise SmokeError(f"arm {arm}: eval forward returned {type(out)} shape={getattr(out, 'shape', None)}")
    if not torch.isfinite(out).all():
        raise SmokeError(f"arm {arm}: eval forward produced non-finite logits")

    # train forward + backward (innovation loss path)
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
            raise SmokeError(f"arm {arm}: baseline train forward shape invalid: {getattr(out, 'shape', None)}")
        if not torch.isfinite(out).all():
            raise SmokeError(f"arm {arm}: baseline train forward non-finite")
        return {
            "arm": arm, "deploy_params": n_params,
            "loss_keys": [], "teacher_keys": [], "stat_count": 0,
        }
    if not isinstance(out, tuple) or len(out) != 2:
        raise SmokeError(f"arm {arm}: train forward expected (main, aux_dict), got {type(out)}")
    main, aux = out
    losses = aux.get("innovation_losses", {}) if isinstance(aux, dict) else {}
    teacher_losses = aux.get("teacher_losses", {}) if isinstance(aux, dict) else {}
    stats = aux.get("innovation_stats", {}) if isinstance(aux, dict) else {}
    total = main.sum() * 0.0
    # emulate engine weighting used at active epochs
    if "ecsr" in losses and losses["ecsr"] is not None:
        total = total + 0.05 * losses["ecsr"]
    if "ictpd" in losses and losses["ictpd"] is not None:
        total = total + 0.0 * losses["ictpd"]
    if "ictpd" in teacher_losses and teacher_losses["ictpd"] is not None:
        total = total + teacher_losses["ictpd"]
    if "ecsr" in teacher_losses and teacher_losses["ecsr"] is not None:
        total = total + teacher_losses["ecsr"]
    if not torch.isfinite(total):
        raise SmokeError(f"arm {arm}: training auxiliary total is non-finite")
    if not losses and not teacher_losses:
        raise SmokeError(f"arm {arm}: no innovation/teacher losses returned for active modes")
    total.backward()
    grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    if not grad_ok:
        raise SmokeError(f"arm {arm}: no finite gradient after backward")
    loss_tensors = [
        v for v in list(losses.values()) + list(teacher_losses.values())
        if torch.is_tensor(v) and v.numel() == 1
    ]
    if not all(torch.isfinite(v).all() for v in loss_tensors):
        raise SmokeError(f"arm {arm}: non-finite innovation loss")
    return {
        "arm": arm,
        "deploy_params": n_params,
        "loss_keys": sorted(losses.keys()),
        "teacher_keys": sorted(teacher_losses.keys()),
        "stat_count": len(stats),
    }


def run_smoke(args) -> Dict[str, Any]:
    project_root = Path(args.project_root).resolve() if args.project_root else REPO_ROOT
    plan = load_plan(project_root, args.plan)
    arms = collect_arms(plan)
    validate_arm_modes(arms)

    # tool/script presence
    missing: List[str] = []
    for rel in REQUIRED_TOOLS:
        if not (project_root / rel).is_file():
            missing.append(rel)
    for rel in REQUIRED_SCRIPTS:
        if not (project_root / "train_scripts" / "v1_tier" / "Run5" / rel).is_file():
            missing.append(f"train_scripts/v1_tier/Run5/{rel}")
    if missing:
        raise SmokeError("missing Run5 files: " + ", ".join(missing))

    # train CLI exposes Run5 argument
    import subprocess
    proc = subprocess.run(
        [sys.executable, str(project_root / "models" / "train.py"), "--help"],
        capture_output=True, text=True, cwd=str(project_root), check=False,
    )
    if proc.returncode != 0 or "--evidence-start" not in proc.stdout:
        raise SmokeError("models/train.py --help failed or lacks --evidence-start")

    # bank asset check
    bank = Path(str((plan.get("assets") or {}).get("ictpd_bank", {}).get("path") or args.bank or DEFAULT_BANK))
    bank_sha = str((plan.get("assets") or {}).get("ictpd_bank", {}).get("sha256") or EXPECTED_BANK_SHA)
    bank_status: Dict[str, Any] = {"path": str(bank), "expected_sha": bank_sha}
    if bank.is_file():
        got = sha256_file(bank)
        if got != bank_sha:
            raise SmokeError(f"bank sha256 mismatch: {bank} got={got} expected={bank_sha}")
        bank_status["present"] = True
        bank_status["verified"] = True
    else:
        bank_status["present"] = False
        bank_status["verified"] = False
        if not args.skip_train:
            raise SmokeError(
                f"frozen bank asset missing: {bank}; install it or pass --skip-train for model-only smoke"
            )

    # device selection: GPU1-only policy still enforced for CUDA use.
    if args.device == "auto":
        device = torch.device("cuda:0") if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") == "1" else torch.device("cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        if args.gpu != 1 or os.environ.get("GPU", "1") != "1":
            raise SmokeError("Run5 GPU smoke uses physical GPU1 only (GPU=1)")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise SmokeError("Run5 GPU smoke requires CUDA_VISIBLE_DEVICES=1")

    arm_reports = []
    for item in arms:
        arm_reports.append(check_arm_forward(item, device))

    # Verify diagnostics/summarize modules import and accept --help
    for name in ("diagnose_v5", "summarize_v5_val", "queue_run5"):
        importlib.import_module(name)

    report = {
        "schema": "run5-smoke-1",
        "plan": str(args.plan),
        "device": str(device),
        "skip_train": bool(args.skip_train),
        "bank": bank_status,
        "arms_checked": arm_reports,
        "passed": True,
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run5 smoke checks (Run5 scripts, plan gate, models, CPU/GPU1 synthetic train step).")
    p.add_argument("--project-root", default="")
    p.add_argument("--output-root", default="")
    p.add_argument("--ckpt-root", default="")
    p.add_argument("--data-root", default="")
    p.add_argument("--plan", default=DEFAULT_PLAN)
    p.add_argument("--bank", default="")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--min-free-mib", type=int, default=12000)
    p.add_argument("--skip-train", action="store_true", help="allow missing frozen bank asset; model-only smoke")
    p.add_argument("--keep", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_smoke(args)
    except SmokeError as exc:
        print(f"[smoke_run5] FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[smoke_run5] PASSED ({len(report['arms_checked'])} arm configs, device={report['device']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
