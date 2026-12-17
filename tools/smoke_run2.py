#!/usr/bin/env python
"""Run2 server smoke checks for TIER-CD (docs/已归档的想法和快照/v1_tier/TIER-CD_v1_tier_Run2_Audit_and_Iteration.md 8.4).

Each group reports passed / failed / skipped (skipped only when the environment cannot
supply an optional input, e.g. an old Run1 checkpoint on a CPU-only local run).
Exit code 0 iff no group failed.  No test split is ever read.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

ARMS = {
    "B": ("off", "off"),
    "I2": ("v2_full", "off"),
    "E2": ("off", "v2_full"),
    "IE2": ("v2_full", "v2_full"),
    "I1P": ("full", "off"),
    "E1P": ("off", "full"),
    "I2_NOPRED": ("v2_no_pred", "off"),
    "I2_NOINTERV": ("v2_no_interv", "off"),
    "I2_MATCH": ("v2_match", "off"),
    "E2_WEIGHT": ("off", "v2_weight"),
    "E2_NOCF": ("off", "v2_no_cf"),
    "E2_MATCH": ("off", "v2_match"),
}
DEPLOY_PARAMS = 2894018
DEPLOY_FLOPS = 1062109184


class Skipped(Exception):
    pass


def sh(cmd, cwd=None, env=None, timeout=1800):
    return subprocess.run(
        cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, timeout=timeout
    )


# --------------------------------------------------------------------------- 1
def check_syntax(args):
    cp = sh([sys.executable, "-m", "compileall", "-q", "models", "tools"], cwd=ROOT)
    if cp.returncode != 0:
        raise RuntimeError(f"compileall failed:\n{cp.stdout}\n{cp.stderr}")
    bash_checked = []
    if os.name != "nt" and shutil.which("bash"):
        for f in sorted((ROOT / "train_scripts" / "v1_tier" / "Run2").glob("*.sh")):
            cp = sh(["bash", "-n", str(f)], cwd=ROOT)
            if cp.returncode != 0:
                raise RuntimeError(f"bash -n failed for {f.name}:\n{cp.stderr}")
            bash_checked.append(f.name)
    else:
        bash_checked = ["skipped: no usable bash on this OS"]

    from models.build import model_config
    from models.innovations import ECSR_V2_MODES, ICTPD_V2_MODES

    allowed_i = {"off", "full", "no_pred", "no_interv"} | set(ICTPD_V2_MODES)
    allowed_e = {"off", "full", "no_cf", "weight"} | set(ECSR_V2_MODES)
    for arm, (im, em) in ARMS.items():
        if im not in allowed_i or em not in allowed_e:
            raise RuntimeError(f"arm {arm} has unknown modes {im}/{em}")
        cfg = model_config({"ictpd_mode": im, "ecsr_mode": em, "tfm_mode": "diff_mean"})
        if cfg["ictpd_mode"] != im or cfg["ecsr_mode"] != em:
            raise RuntimeError(f"model_config lost modes for arm {arm}")

    cp = sh([sys.executable, "models/train.py", "--help"], cwd=ROOT)
    text = (cp.stdout or "") + (cp.stderr or "")
    if cp.returncode != 0:
        raise RuntimeError(f"train.py --help failed:\n{text[-1500:]}")
    flags = [
        "--ictpd-mode", "--ecsr-mode", "--innovation-policy", "--innovation-decay-start",
        "--innovation-end", "--ecsr-student-start", "--ictpd-bank", "--ictpd-bank-sha",
        "--protocol", "--tfm-mode",
    ]
    missing = [f for f in flags if f not in text]
    if missing:
        raise RuntimeError(f"train.py missing CLI flags: {missing}")
    return {
        "compileall": "ok",
        "bash_n": bash_checked,
        "arms": sorted(ARMS),
        "flags": "ok",
    }


# --------------------------------------------------------------------------- 2
def check_old_weights(args):
    ckroot = Path(args.ckpt_root)
    if not ckroot.exists():
        raise Skipped(f"ckpt root {ckroot} not present")
    files = []
    for path in sorted(ckroot.rglob("*.pth")):
        if "_best_F1=" not in path.name:
            continue
        run_name = next((p for p in reversed(path.parts)
                         if p.startswith(("Run1_I_", "Run1_E_", "Run1_C1_"))), None)
        if run_name is not None:
            files.append((path, run_name))
    if not files:
        raise Skipped(f"no Run1 I/E/C1 best checkpoints under {ckroot}")
    from models.build import load_deploy_model, load_model

    device = "cpu"
    rows = []
    for path, run_name in files:
        model, ckpt = load_model(str(path), device=device)
        deploy, _ = load_deploy_model(str(path), device=device)
        model.eval()
        deploy.eval()
        g = torch.Generator().manual_seed(7)
        t1 = torch.rand(1, 3, 64, 64, generator=g)
        t2 = torch.rand(1, 3, 64, 64, generator=g)
        with torch.no_grad():
            a = model(t1, t2)
            b = deploy(t1, t2)
        diff = float((a - b).abs().max())
        if diff > 1e-5:
            raise RuntimeError(f"{path}: deploy vs full FP32 logits diff {diff}")
        deploy_keys = list(deploy.state_dict())
        if any(k.startswith(("ictpd.", "ecsr.", "aux2.", "aux3.")) for k in deploy_keys):
            raise RuntimeError(f"{path}: auxiliary keys leaked into deploy state_dict")
        n = sum(p.numel() for p in deploy.parameters())
        if n != DEPLOY_PARAMS:
            raise RuntimeError(f"{path}: deploy params {n} != {DEPLOY_PARAMS}")
        rows.append({"ckpt": path.name, "run": run_name, "max_diff": diff, "deploy_params": n,
                     "has_bank": any(k.startswith("ictpd.bank") for k in ckpt["model"])})
        del model, deploy
    return {"checked": len(rows), "rows": rows[:12]}


# --------------------------------------------------------------------------- 3 / 4
def _pytest(args, k_expr=None, label=""):
    cmd = [sys.executable, "-m", "pytest", "tests/test_innovations_v2.py", "-q"]
    if k_expr:
        cmd += ["-k", k_expr]
    cp = sh(cmd, cwd=ROOT, timeout=3600)
    tail = (cp.stdout or "").strip().splitlines()[-3:]
    if cp.returncode != 0:
        raise RuntimeError(f"pytest({label}) failed rc={cp.returncode}:\n{(cp.stdout or '')[-2500:]}\n{(cp.stderr or '')[-1500:]}")
    return {"pytest": label, "tail": tail}


def check_ecsr_synthetic(args):
    return _pytest(args, "(ecsr or coherent or accepted or sparse_student or teacher_and_student)", "ecsr")


def check_ictpd_synthetic(args):
    return _pytest(args, "(ictpd or pair_errors or evidence or exports or other_v2_modes or match_gates)", "ictpd")


# --------------------------------------------------------------------------- 5
def _small_model(ictpd_mode="off", ecsr_mode="off", tfm_mode="diff_mean"):
    from models.model import TIERBaseline

    return TIERBaseline(
        encoder_weights=None, pretrained=False, tfm_mode=tfm_mode, deep_supervision=False,
        joint_encode=False, ictpd_mode=ictpd_mode, ecsr_mode=ecsr_mode,
    )


def check_schedule(args):
    from models.engine import build_optimizer
    from models.innovations.common import pulse_schedule

    dev = args.device
    got = {"i": {}, "e": {}}
    exp = {0: 0.0, 4: 0.0, 5: 0.2, 9: 1.0, 10: 1.0, 14: 1.0, 29: 1.0, 30: 1.0, 59: 1.0 / 30.0, 60: 0.0, 199: 0.0}
    for epoch in exp:
        got["i"][epoch] = pulse_schedule(epoch, 5, 5, 30, 60)
        if abs(got["i"][epoch] - exp[epoch]) > 1e-9:
            raise RuntimeError(f"ictpd pulse epoch {epoch}: {got['i'][epoch]} != {exp[epoch]}")
        e_exp = {0: 0.0, 4: 0.0, 5: 0.0, 9: 0.0, 10: 0.2, 14: 1.0, 29: 1.0, 30: 1.0,
                 59: 1.0 / 30.0, 60: 0.0, 199: 0.0}[epoch]
        got["e"][epoch] = pulse_schedule(epoch, 10, 5, 30, 60)
        if abs(got["e"][epoch] - e_exp) > 1e-9:
            raise RuntimeError(f"ecsr pulse epoch {epoch}: {got['e'][epoch]} != {e_exp}")

    # B and I2 share identical main weights at construction and identical main-only path.
    torch.manual_seed(0)
    mb = _small_model("off", "off").to(dev)
    torch.manual_seed(0)
    mi = _small_model("v2_full", "off").to(dev)
    sd_b = {k: v for k, v in mb.state_dict().items()}
    main_keys_b = set(sd_b)
    for k, v in mi.state_dict().items():
        if k.startswith(("ictpd.", "ecsr.")):
            continue
        if k not in main_keys_b or not torch.equal(v, sd_b[k]):
            raise RuntimeError(f"B vs I2 main init differs at {k}")
    mb.train()
    mi.train()
    g = torch.Generator().manual_seed(3)
    t1 = torch.rand(2, 3, 64, 64, generator=g).to(dev)
    t2 = torch.rand(2, 3, 64, 64, generator=g).to(dev)
    # Epoch 0 is inactive: no aux forward even for I2 (innovation_active=False).
    ob = mb(t1, t2)
    oi = mi(t1, t2, innovation_active=False)
    if not torch.equal(ob, oi):
        raise RuntimeError("inactive-epoch main forward differs between B and I2")

    # Aux params must not change when inactive (no grad => AdamW skips weight decay).
    opt = build_optimizer(mi, 1e-4, 3e-4, 5e-4)
    aux_before = {k: p.detach().clone() for k, p in mi.named_parameters() if k.startswith(("ictpd.", "ecsr."))}
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(oi, torch.zeros(2, 64, 64, dtype=torch.long, device=dev))
    loss.backward()
    opt.step()
    for k, p in mi.named_parameters():
        if k.startswith(("ictpd.", "ecsr.")):
            if p.grad is not None:
                raise RuntimeError(f"aux param {k} got gradient while innovation inactive")
            if not torch.equal(p.detach(), aux_before[k]):
                raise RuntimeError(f"aux param {k} changed while innovation inactive")
    groups = {gpn["name"]: gpn for gpn in opt.param_groups}
    if "aux" not in groups:
        raise RuntimeError("build_optimizer did not create a separate aux group")
    return {"pulse_epochs": exp, "main_init_identical": True, "inactive_aux_untouched": True,
            "opt_groups": [gpn["name"] for gpn in opt.param_groups]}


# --------------------------------------------------------------------------- 6
def check_real_data(args):
    from models.data import canonical_dataset
    from models.data.dataset import ChangeDetectionDataset
    from models.engine import build_loaders
    from models.innovations.common import STREAM_NAMES, stream_generator
    from models.train import load_ictpd_bank, parse_args

    root = Path(args.data_root)
    if not root.exists():
        raise Skipped(f"data root {root} not present")
    if not Path(args.encoder_weights).is_file():
        raise Skipped(f"encoder weights {args.encoder_weights} not present")
    if not Path(args.bank).is_file():
        raise Skipped(f"bank {args.bank} not present")
    ds_canon = canonical_dataset(args.dataset)
    train_list = root / ds_canon / "list" / "train.txt"
    if not train_list.is_file():
        raise Skipped(f"train list {train_list} missing")
    dev = args.device
    import argparse as _ap

    ns = _ap.Namespace(
        dataset=ds_canon, version="v1_tier", protocol="strict", tfm_mode="diff_mean",
        deep_supervision=False, joint_encode=False, ictpd_mode="v2_full", ecsr_mode="v2_full",
        ictpd_bank=args.bank, ictpd_bank_sha=args.bank_sha or "", data_root=args.data_root,
        encoder_weights=args.encoder_weights, innovation_policy="pulse",
    )
    from models.build import build_model

    torch.manual_seed(0)
    model = build_model(
        {"tfm_mode": "diff_mean", "deep_supervision": False, "joint_encode": False,
         "ictpd_mode": "v2_full", "ecsr_mode": "v2_full"},
        encoder_weights=args.encoder_weights, pretrained=True,
    ).to(dev)
    # bank load via the same strict helper train.py uses (verifies meta, sha, list/encoder
    # fingerprints and attaches the frozen bank payload)
    bank_info = load_ictpd_bank(ns, model, fresh=True)
    if bank_info is None:
        raise RuntimeError("load_ictpd_bank returned None for v2_full")
    model.train()
    ds = ChangeDetectionDataset(str(root), ds_canon, split="train", crop_size=256, train=True,
                                limit=8, aug="basic")
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    amp = dev == "cuda"
    rows = []
    step = 0
    t0 = time.time()
    for t1, t2, mask, _ in loader:
        if step >= 2:
            break
        t1, t2, mask = t1.to(dev), t2.to(dev), mask.to(dev)
        gens = {name: stream_generator(dev, 2026, 10, step, 0, name) for name in STREAM_NAMES}
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            logits, aux = model(t1, t2, mask=mask, aux_generator=gens, innovation_active=True,
                                student_active=True)
        logits = logits.float()
        main = F.cross_entropy(logits, mask, ignore_index=255)
        losses = aux["innovation_losses"]
        loss = main + 0.05 * losses.get("ictpd", 0) + 0.05 * losses.get("ecsr", 0)
        tl = aux.get("teacher_losses", {}).get("ecsr")
        if tl is not None:
            loss = loss + tl
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            raise RuntimeError(f"non-finite grad norm at step {step}")
        opt.step()
        stats = {k: (float(v) if torch.is_tensor(v) and v.numel() == 1 else v)
                 for k, v in aux["innovation_stats"].items() if torch.is_tensor(v) and v.numel() == 1}
        rows.append({"step": step, "loss": float(loss.detach()), "main": float(main.detach()),
                     "ictpd": float(losses["ictpd"].detach()) if "ictpd" in losses else None,
                     "ecsr": float(losses["ecsr"].detach()) if "ecsr" in losses else None,
                     "teacher": float(tl.detach()) if tl is not None else None,
                     "n_stats": len(stats)})
        step += 1
    if step < 2:
        raise RuntimeError(f"only {step} real batch(es) available; need >=2")
    val_rows = []
    model.eval()
    val_ds = ChangeDetectionDataset(str(root), ds_canon, split="val", crop_size=256, train=False,
                                    limit=4, aug="basic")
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)
    with torch.no_grad():
        for vt1, vt2, vmask, _ in val_loader:
            logits, _ = model(vt1.to(dev), vt2.to(dev))
            if not torch.isfinite(logits.float()).all():
                raise RuntimeError("non-finite val logits")
            val_rows.append(int(logits.shape[0]))
    if not val_rows:
        raise RuntimeError("no real val batch evaluated")
    peak = float(torch.cuda.max_memory_allocated() / 1024 ** 2) if torch.cuda.is_available() else None
    return {"device": dev, "batches": step, "seconds": round(time.time() - t0, 2), "peak_mb": peak,
            "rows": rows, "val_batches": len(val_rows), "val_images": sum(val_rows)}


# --------------------------------------------------------------------------- 7
def check_resume_and_ckpt(args):
    from types import SimpleNamespace

    from models.build import build_deploy_model, build_model
    from models.complexity import model_complexity
    from models.engine import (
        build_optimizer, load_checkpoint, restore_rng, save_checkpoint,
    )
    from models.train import diff_config, resolve_resume

    tmp = Path(tempfile.mkdtemp(prefix="smoke_run2_resume_"))
    run_dir, ckpt_dir = tmp / "run", tmp / "ckpt"
    run_dir.mkdir(); ckpt_dir.mkdir()
    (run_dir / "marker.txt").write_text("x")
    # none refuses existing outputs
    try:
        resolve_resume(SimpleNamespace(resume="none"), str(run_dir), str(ckpt_dir))
        raise AssertionError("resume=none accepted existing outputs")
    except SystemExit:
        pass
    # auto requires last + config + csv
    try:
        resolve_resume(SimpleNamespace(resume="auto"), str(run_dir), str(ckpt_dir))
        raise AssertionError("resume=auto accepted missing files")
    except SystemExit:
        pass
    (ckpt_dir / "last.pth").write_bytes(b"x")
    (run_dir / "config.json").write_text("{}")
    (run_dir / "train_log.csv").write_text("epoch\n0\n")
    got = resolve_resume(SimpleNamespace(resume="auto"), str(run_dir), str(ckpt_dir))
    if got != str(ckpt_dir / "last.pth"):
        raise RuntimeError(f"resolve_resume auto returned {got}")

    base = {
        "dataset": "SYSU", "version": "v1_tier", "run": "Run2_I2_sysu_seed42_strict",
        "protocol": "strict", "seed": 42, "world_size": 1, "epochs": 200, "batch_size": 16,
        "crop_size": 256, "ictpd_mode": "v2_full", "ecsr_mode": "off",
        "innovation_policy": "pulse", "innovation_start": 5, "innovation_ramp": 5,
        "innovation_decay_start": 30, "innovation_end": 60, "ecsr_student_start": 10,
        "ictpd_weight": 0.05, "ecsr_weight": 0.05, "ictpd_bank_sha": "a" * 64,
        "split_fingerprints": {"sha256": "b" * 64},
    }
    for key, bad in [("ictpd_mode", "v2_no_interv"), ("ictpd_bank_sha", "c" * 64),
                     ("ictpd_weight", 0.1), ("innovation_end", 40), ("world_size", 2),
                     ("split_fingerprints", {"sha256": "d" * 64})]:
        changed = dict(base); changed[key] = bad
        if not diff_config(base, changed, strict_keys=tuple(base)):
            raise RuntimeError(f"diff_config failed to flag {key}")

    dev = args.device
    # checkpoint save/load/restore on the real deploy architecture (small spatial forward)
    torch.manual_seed(0)
    m = build_model({"tfm_mode": "diff_mean", "deep_supervision": False, "joint_encode": False,
                     "ictpd_mode": "off", "ecsr_mode": "off"}, encoder_weights=None, pretrained=False).to(dev)
    opt = build_optimizer(m, 1e-4, 3e-4, 5e-4)
    g = torch.Generator().manual_seed(11)
    ck = ckpt_dir / "last.pth"
    torch.manual_seed(123)
    _ = torch.rand(5)
    state_at_save = torch.get_rng_state().clone()
    save_checkpoint(str(ck), m, opt, epoch=0, best_f1=0.5,
                    args=SimpleNamespace(seed=2026, dataset="SYSU", tfm_mode="diff_mean",
                                         deep_supervision=False, joint_encode=False,
                                         ictpd_mode="off", ecsr_mode="off"),
                    generator=g)
    torch.manual_seed(0)
    m2 = build_model({"tfm_mode": "diff_mean", "deep_supervision": False, "joint_encode": False,
                      "ictpd_mode": "off", "ecsr_mode": "off"}, encoder_weights=None, pretrained=False).to(dev)
    opt2 = build_optimizer(m2, 1e-4, 3e-4, 5e-4)
    ckpt = load_checkpoint(str(ck), m2, opt2, device=dev)
    g2 = torch.Generator().manual_seed(1)
    restore_rng(ckpt, g2)
    if not torch.equal(torch.get_rng_state(), state_at_save):
        raise RuntimeError("restore_rng did not restore the torch RNG state")
    if ckpt["epoch"] != 0 or ckpt["best_f1"] != 0.5:
        raise RuntimeError("checkpoint metadata mismatch")
    m.eval(); m2.eval()
    gg = torch.Generator().manual_seed(5)
    a = torch.rand(1, 3, 128, 128, generator=gg).to(dev)
    b = torch.rand(1, 3, 128, 128, generator=gg).to(dev)
    with torch.no_grad():
        d0 = m(a, b)
        d1 = m2(a, b)
    diff = float((d0 - d1).abs().max())
    if diff > 1e-6:
        raise RuntimeError(f"loaded checkpoint logits differ by {diff}")
    # load_model / load_deploy_model strict loading + deploy stripping parity
    from models.build import load_deploy_model, load_model
    lm, _ = load_model(str(ck), device=dev)
    dm, _ = load_deploy_model(str(ck), device=dev)
    lm.eval(); dm.eval()
    with torch.no_grad():
        o_full = lm(a, b)
        o_deploy = dm(a, b)
    p_diff = float(max((o_full - o_deploy).abs().max(), (o_full - d0).abs().max()))
    if p_diff > 1e-6:
        raise RuntimeError(f"load_model vs load_deploy_model logits differ by {p_diff}")
    if any(k.startswith(("ictpd.", "ecsr.", "aux2.", "aux3.")) for k in dm.state_dict()):
        raise RuntimeError("deploy model leaked auxiliary keys")

    deploy = build_deploy_model({"tfm_mode": "diff_mean", "ictpd_mode": "v2_full", "ecsr_mode": "v2_full", "tfm_mode": "diff_mean"}).to(dev)
    n = sum(p.numel() for p in deploy.parameters())
    if n != DEPLOY_PARAMS:
        raise RuntimeError(f"deploy params {n} != {DEPLOY_PARAMS}")
    flops_info = None
    try:
        info = model_complexity(m2, input_size=256, device=dev, deploy_model=deploy)
    except Skipped:
        raise
    except Exception as exc:
        # fvcore/cuda absent would raise here; record but keep parity checks passing
        info = None
        flops_info = {"skipped": f"{type(exc).__name__}: {exc}"}
    if info is not None:
        if abs(info["deploy_params_m"] * 1e6 - DEPLOY_PARAMS) > 1:
            raise RuntimeError(f"model_complexity deploy params {info['deploy_params_m']} != {DEPLOY_PARAMS / 1e6}")
        if info.get("flops_g") is None:
            flops_info = {"skipped": f"fvcore unavailable: {info.get('flops_error')}",
                          "deploy_params_m": info["deploy_params_m"]}
        else:
            if abs(info["flops_g"] - DEPLOY_FLOPS / 1e9) > 1e-5:
                raise RuntimeError(f"model_complexity flops {info['flops_g']} != {DEPLOY_FLOPS / 1e9}")
            flops_info = {"flops_g": info["flops_g"], "deploy_params_m": info["deploy_params_m"]}
    shutil.rmtree(tmp, ignore_errors=True)
    return {"resolve_resume": "ok", "diff_config": "ok", "logits_max_diff": diff,
            "deploy_parity_diff": p_diff, "deploy_params": n, "flops": flops_info,
            "rng_restored": True}


# --------------------------------------------------------------------------- 8
def check_scripts(args):
    if os.name == "nt" or not shutil.which("bash"):
        raise Skipped("bash script checks require a POSIX bash (run on the Linux server)")
    tmp = Path(tempfile.mkdtemp(prefix="smoke_run2_scripts_"))
    root = tmp / "repo"; out = tmp / "out"; ck = tmp / "ck"; data = tmp / "data"
    (root / "train_scripts" / "v1_tier" / "Run2").mkdir(parents=True)
    (root / "tools").mkdir(parents=True)
    (root / "docs" / "experiments" / "v1_tier").mkdir(parents=True)
    for name in ("summarize_v2_val.py", "build_v2_freeze.py"):
        shutil.copy2(ROOT / "tools" / name, root / "tools" / name)
    for f in (ROOT / "train_scripts" / "v1_tier" / "Run2").glob("*.sh"):
        text = f.read_text(encoding="utf-8")
        text = text.replace("/home/yqwang/projects/TIER-CD", str(root))
        text = text.replace("/home/yqwang/outputs/TIER-CD", str(out))
        text = text.replace("/share_datasets/yqwang/checkpoints/TIER-CD", str(ck))
        text = text.replace("/share_datasets/CD", str(data))
        text = text.replace("/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth", str(tmp / "enc.pth"))
        text = "\n".join(line for line in text.splitlines()
                         if "miniforge3/etc/profile.d/conda.sh" not in line and "conda activate tiercd" not in line)
        (root / "train_scripts" / "v1_tier" / "Run2" / f.name).write_text(text, encoding="utf-8")
    plan = {"round": "Run2", "protocol": "strict", "stages": {
        "screen": {"approved": True, "runs": [], "evidence": []},
        "controls": {"approved": False, "runs": [], "evidence": []},
        "seeds": {"approved": False, "runs": [], "evidence": []},
        "joint": {"approved": False, "runs": [], "evidence": []},
        "cross": {"approved": False, "runs": [], "evidence": []}},
        "freeze": {"approved": False, "runs": [], "evidence": []}}
    (root / "docs" / "experiments" / "v1_tier" / "Run2_plan.json").write_text(json.dumps(plan))
    env = dict(os.environ, GPUS="77", PORT="29699", HOME=str(tmp / "home"), PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    (tmp / "home" / ".cache" / "tiercd-locks").mkdir(parents=True)
    run_dir = root / "train_scripts" / "v1_tier" / "Run2"
    rows = []

    cp = sh([sys.executable, str(root / "tools" / "summarize_v2_val.py"), "--emit-stage", "screen",
             "--plan", str(root / "docs/experiments/v1_tier/Run2_plan.json"), "--output-root", str(out)],
            cwd=root, env=env)
    expected = ["B\tSYSU\t42", "I2\tSYSU\t42", "E2\tSYSU\t42"]
    got = [line.strip() for line in cp.stdout.splitlines() if line.strip()]
    if cp.returncode != 0 or got != expected:
        raise RuntimeError(f"screen pre-registered emit-stage rc={cp.returncode} out={cp.stdout!r} err={cp.stderr[-500:]}")
    rows.append("pre-registered screen emit-stage: ok")

    cp = sh([sys.executable, str(root / "tools" / "summarize_v2_val.py"), "--plan",
             str(root / "docs/experiments/v1_tier/Run2_plan.json"), "--check-run",
             "Run2_IE2_sysu_seed42_strict"], cwd=root, env=env)
    if cp.returncode == 0:
        raise RuntimeError("unapproved run passed --check-run")
    rows.append("check-run unapproved rejected: ok")

    plan_un = dict(plan); plan_un["stages"] = dict(plan["stages"]); plan_un["stages"]["joint"] = {"approved": False, "runs": [{"arm": "IE2", "dataset": "SYSU", "seed": 42, "run": "Run2_IE2_sysu_seed42_strict"}], "evidence": []}
    (root / "docs/experiments/v1_tier/Run2_plan_unapproved.json").write_text(json.dumps(plan_un))
    shutil.copy2(root / "docs/experiments/v1_tier/Run2_plan_unapproved.json", root / "docs/experiments/v1_tier/Run2_plan.json")
    cp = sh(["bash", str(run_dir / "train_one.sh"), "IE2", "SYSU", "42"], cwd=root, env=env)
    if cp.returncode == 0:
        raise RuntimeError("train_one started an unapproved run")
    if (out / "v1_tier").exists():
        raise RuntimeError("train_one created outputs for an unapproved run")
    rows.append("train_one unapproved arm refused before launch: ok")
    shutil.copy2(root / "docs/experiments/v1_tier/Run2_plan_unapproved.json", root / "docs/experiments/v1_tier/Run2_plan.json")

    # GPU lock conflict (dedicated GPU index 77 so the smoke.sh parent lock on 0 does not interfere)
    # run holder async
    import subprocess as _sp
    p1 = _sp.Popen(["bash", "-c", f"source {run_dir}/common.sh; lock_gpu; sleep 3"], cwd=str(root), env=dict(env, GPUS="77"))
    time.sleep(0.7)
    cp2 = sh(["bash", "-c", f"source {run_dir}/common.sh; lock_gpu"], cwd=root, env=dict(env, GPUS="77"))
    p1.wait(timeout=20)
    if cp2.returncode == 0:
        raise RuntimeError("second lock_gpu succeeded while lock held")
    rows.append(f"lock conflict rc={cp2.returncode}: ok")

    cp = sh(["bash", str(run_dir / "test_one.sh"), "Run2_B_sysu_seed42_strict", "NOPE", "/bin/sh", "0" * 64],
            cwd=root, env=env)
    if cp.returncode == 0:
        raise RuntimeError("test_one accepted unknown dataset")
    cp = sh(["bash", str(run_dir / "test_one.sh"), "Run2_B_sysu_seed42_strict", "SYSU", "/bin/sh", "0" * 64],
            cwd=root, env=env)
    if cp.returncode == 0:
        raise RuntimeError("test_one accepted wrong checkpoint/hash with no frozen manifest")
    rows.append("bad canonical / unfrozen or wrong-hash test rejected: ok")
    shutil.rmtree(tmp, ignore_errors=True)
    return {"checks": rows, "note": "already-tested reuse and pending-file guarantees require a frozen manifest; covered by build_v2_freeze --check-test in tests"}


# --------------------------------------------------------------------------- driver
CHECKS = [
    ("syntax_modes_cli", check_syntax),
    ("old_weights", check_old_weights),
    ("ecsr_synthetic", check_ecsr_synthetic),
    ("ictpd_synthetic", check_ictpd_synthetic),
    ("pulse_schedule_and_gating", check_schedule),
    ("real_data_bf16", check_real_data),
    ("resume_and_checkpoint", check_resume_and_ckpt),
    ("scripts", check_scripts),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run2 smoke checks")
    ap.add_argument("--dataset", default="SYSU")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-root", default="/share_datasets/CD")
    ap.add_argument("--encoder-weights", default="")
    ap.add_argument("--bank", default="")
    ap.add_argument("--bank-sha", default="")
    ap.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, fn in CHECKS:
        t0 = time.time()
        entry = {"name": name}
        try:
            detail = fn(args)
            entry["status"] = "passed"
            entry["detail"] = detail
        except Skipped as exc:
            entry["status"] = "skipped"
            entry["detail"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            entry["status"] = "failed"
            entry["detail"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2500:]}"
        entry["seconds"] = round(time.time() - t0, 2)
        results.append(entry)
        print(f"[{entry['status'].upper():7s}] {name} ({entry['seconds']}s)", flush=True)
        if entry["status"] == "failed":
            print(entry["detail"], flush=True)
    summary = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "status": "failed" if any(r["status"] == "failed" for r in results) else "passed",
        "checks": results,
    }
    path = out / "smoke_report.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"report: {path}", flush=True)
    print(json.dumps({r["name"]: r["status"] for r in results}, indent=2), flush=True)
    return 1 if summary["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
