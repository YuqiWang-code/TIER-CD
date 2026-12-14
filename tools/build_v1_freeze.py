#!/usr/bin/env python3
"""Validate v1_tier Run1 runs and build docs/experiments/v1_tier/Run1_freeze.json.

The freeze manifest is the only allow-list that test_one.sh / test_all.sh serve: a
checkpoint enters it only after strict-protocol validation, and the checkpoint
sha256 is recorded there so a later retrain cannot silently swap the weights that
were actually tested.  A frozen manifest is a record, not a reward: build it from
a human-confirmed arm list, never by scanning test numbers.

Modes
-----
build (default):   python tools/build_v1_freeze.py [--apply] --arms B I E IE \
                       [--datasets SYSU ...] [--seeds 42 ...] [--manifest PATH]
check an entry:    python tools/build_v1_freeze.py --check-entry RUN DS CKPT HASH
check a test json: python tools/build_v1_freeze.py --check-test RUN DS JSON [--apply]

The default build set is SYSU seed 42; pass --datasets/--seeds explicitly for the
cross-dataset stage.  --apply without --force never rewrites an already frozen
entry whose checkpoint or hash changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

VERSION = "v1_tier"
DATASETS = {
    "LEVIR": "LEVIR-CD-256",
    "WHU": "WHU-CD-256",
    "SYSU": "SYSU-CD-256",
    "CDD": "CDD-CD-256",
}
DATASET_ORDER = list(DATASETS)
DS_BY_LOWER = {key.lower(): key for key in DATASETS}
ARM_MODES = {
    "B": {"ictpd": "off", "ecsr": "off"},
    "I": {"ictpd": "full", "ecsr": "off"},
    "E": {"ictpd": "off", "ecsr": "full"},
    "IE": {"ictpd": "full", "ecsr": "full"},
    "I_NOPRED": {"ictpd": "no_pred", "ecsr": "off"},
    "I_NOINTERV": {"ictpd": "no_interv", "ecsr": "off"},
    "E_WEIGHT": {"ictpd": "off", "ecsr": "weight"},
    "E_NOCF": {"ictpd": "off", "ecsr": "no_cf"},
}
ARM_ORDER = list(ARM_MODES)
C1_FLAGS = {
    "protocol": "strict",
    "loss_type": "hinge",
    "lovasz_weight": 2.0,
    "aug": "basic",
    "cutmix_prob": 0.0,
    "tfm_mode": "diff_mean",
    "deep_supervision": False,
    "joint_encode": False,
    "sync_bn": False,
    "batch_size": 16,
    "crop_size": 256,
    "epochs": 200,
}
INNOVATION_FIXED = {
    "ictpd_weight": 0.10,
    "ecsr_weight": 0.10,
    "innovation_start": 5,
    "innovation_ramp": 5,
}
V1_DEPLOY_PARAMS_M = 2.894018
V1_DEPLOY_FLOPS_G = 1.062109184
DEFAULT_MANIFEST = "docs/experiments/v1_tier/Run1_freeze.json"
DEFAULT_OUTPUT_ROOT = "/home/yqwang/outputs/TIER-CD"
DEFAULT_CKPT_ROOT = "/share_datasets/yqwang/checkpoints/TIER-CD"
DEFAULT_DATA_ROOT = "/share_datasets/CD"
RUN_RE = re.compile(r"^Run1_(?P<arm>[A-Za-z0-9_]+)_(?P<ds>[a-z]+)_seed(?P<seed>\d+)_strict$")
METRIC_KEYS = ("recall", "precision", "oa", "f1", "iou", "kappa")

PREREGISTERED = {
    "stage_a_sysu_seed42": {
        "criterion": "best val F1 delta vs B >= +0.5 pp, IoU delta same direction",
        "tail20_mean_drop_pp_max": 0.3,
        "note": "single-seed screening signal, not a conclusion",
    },
    "i_controls": {
        "arms": ["I", "I_NOPRED", "I_NOINTERV"],
        "criterion": "I beats I_NOPRED and I_NOINTERV by >= +0.2 pp on val F1 before multi-seed budget",
    },
    "e_controls": {
        "arms": ["E", "E_WEIGHT", "E_NOCF"],
        "criterion": "E beats E_WEIGHT and E_NOCF by >= +0.2 pp on val F1",
    },
    "joint_ie": {
        "criterion": "IE >= max(I, E) and target +0.3 pp; report interaction F1_IE - F1_I - F1_E + F1_B",
    },
    "multi_seed": {
        "seeds": [42, 43, 44],
        "mean_delta_pp_min": 0.5,
        "positive_seeds_min": 2,
    },
    "selection": {
        "basis": "validation only",
        "metric": "best val F1 with tail-20 stability",
    },
    "efficiency": {
        "deploy_params": V1_DEPLOY_PARAMS_M,
        "deploy_flops": V1_DEPLOY_FLOPS_G,
        "note": "must equal arm B exactly at 256x256; trainable params reported separately",
    },
}


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_name(arm, dataset_key, seed):
    return f"Run1_{arm}_{dataset_key.lower()}_seed{seed}_strict"


def parse_run_name(name):
    match = RUN_RE.match(name)
    if not match:
        return None
    dataset_key = match.group("ds").upper()
    if dataset_key not in DATASETS:
        return None
    arm = match.group("arm")
    if arm not in ARM_MODES:
        return None
    return arm, dataset_key, int(match.group("seed"))


def dedup(items):
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class RunCheck:
    """Validation errors/warnings for one run; empty errors means freezable."""

    def __init__(self, run):
        self.run = run
        self.errors = []
        self.warnings = []

    def need(self, condition, message):
        if not condition:
            self.errors.append(message)
        return condition

    def warn(self, condition, message):
        if not condition:
            self.warnings.append(message)

    def fail(self, message):
        self.errors.append(message)


def close(a, b, tol=1e-12):
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def collect_run(arm, dataset_key, seed, args):
    """Validate one run end-to-end; return (entry, check)."""
    run = run_name(arm, dataset_key, seed)
    check = RunCheck(run)
    canonical = DATASETS[dataset_key]
    modes = ARM_MODES[arm]
    out_dir = Path(args.output_root) / VERSION / run / canonical
    ckpt_dir = Path(args.ckpt_root) / VERSION / run / canonical

    for name in ("config.json", "summary.json", "train_log.csv", "complexity.json"):
        if not (out_dir / name).is_file():
            check.fail(f"missing {out_dir / name}")
    if not (ckpt_dir / "last.pth").is_file():
        check.fail(f"missing {ckpt_dir / 'last.pth'} (training did not complete all epochs)")
    if check.errors:
        return None, check

    cfg = read_json(out_dir / "config.json")
    summary = read_json(out_dir / "summary.json")
    rows = read_csv_rows(out_dir / "train_log.csv")
    complexity = read_json(out_dir / "complexity.json")

    # --- identity -------------------------------------------------------
    check.need(cfg.get("version") == VERSION, f"config version {cfg.get('version')!r} != {VERSION!r}")
    check.need(cfg.get("run") == run, f"config run {cfg.get('run')!r} != {run!r}")
    check.need(cfg.get("dataset") == canonical, f"config dataset {cfg.get('dataset')!r} != {canonical!r}")
    check.need(int(cfg.get("seed", -1)) == seed, f"config seed {cfg.get('seed')!r} != {seed}")

    # --- protocol / C1 flags / no limits ---------------------------------
    for key, want in C1_FLAGS.items():
        got = cfg.get(key)
        ok = close(got, want) if isinstance(want, float) else got == want
        check.need(ok, f"C1 drift {key}={got!r} expected {want!r} (strict C1 recipe)")
    check.need(int(cfg.get("limit_train", 0)) == 0, f"limit_train={cfg.get('limit_train')!r} (no --limit-* in frozen runs)")
    check.need(int(cfg.get("limit_test", 0)) == 0, f"limit_test={cfg.get('limit_test')!r} (no --limit-* in frozen runs)")
    check.need(int(cfg.get("world_size", 0)) == 1, f"world_size={cfg.get('world_size')!r} (single GPU protocol)")

    # --- innovation modes and fixed-v1 constants --------------------------
    check.need(cfg.get("ictpd_mode") == modes["ictpd"], f"ictpd_mode={cfg.get('ictpd_mode')!r} != {modes['ictpd']!r} for arm {arm}")
    check.need(cfg.get("ecsr_mode") == modes["ecsr"], f"ecsr_mode={cfg.get('ecsr_mode')!r} != {modes['ecsr']!r} for arm {arm}")
    innovation = cfg.get("innovation") or {}
    check.need(innovation.get("ictpd_mode") == modes["ictpd"], f"innovation.ictpd_mode={innovation.get('ictpd_mode')!r}")
    check.need(innovation.get("ecsr_mode") == modes["ecsr"], f"innovation.ecsr_mode={innovation.get('ecsr_mode')!r}")
    for key in ("ictpd_weight", "ecsr_weight"):
        check.need(close(innovation.get(key), INNOVATION_FIXED[key]), f"innovation.{key}={innovation.get(key)!r} != {INNOVATION_FIXED[key]}")
        check.need(close(cfg.get(key), INNOVATION_FIXED[key]), f"{key}={cfg.get(key)!r} != {INNOVATION_FIXED[key]}")
    check.need(int(innovation.get("start", -1)) == INNOVATION_FIXED["innovation_start"], f"innovation.start={innovation.get('start')!r}")
    check.need(int(innovation.get("ramp", -1)) == INNOVATION_FIXED["innovation_ramp"], f"innovation.ramp={innovation.get('ramp')!r}")
    check.need(int(cfg.get("innovation_start", -1)) == INNOVATION_FIXED["innovation_start"], f"innovation_start={cfg.get('innovation_start')!r}")
    check.need(int(cfg.get("innovation_ramp", -1)) == INNOVATION_FIXED["innovation_ramp"], f"innovation_ramp={cfg.get('innovation_ramp')!r}")

    # --- dataset fingerprint --------------------------------------------
    fingerprints = cfg.get("split_fingerprints") or {}
    for split in ("train", "val", "test"):
        fp = fingerprints.get(split) or {}
        digest = str(fp.get("sha256", ""))
        check.need(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest.lower()),
                   f"missing/invalid {split} split fingerprint in config.json")
    check.warn(str(cfg.get("git_commit") or "").strip() != "", "config git_commit is empty (provenance is incomplete)")
    check.warn(isinstance(cfg.get("environment"), dict) and bool(cfg.get("environment")), "config environment is empty")

    # --- 200 contiguous eval epochs --------------------------------------
    check.need(int(cfg.get("epochs", -1)) == 200, f"epochs={cfg.get('epochs')!r} != 200")
    check.need(len(rows) == 200, f"train_log.csv has {len(rows)} rows != 200")
    epochs = [int(r["epoch"]) for r in rows] if rows and "epoch" in rows[0] else []
    check.need(epochs == list(range(200)), "train_log.csv epochs are not contiguous 0..199")
    for row in rows:
        check.need((row.get("eval_split") or "") == "val", f"epoch {row.get('epoch')}: eval_split={row.get('eval_split')!r} != 'val'")
        check.need((row.get("protocol") or "") == "strict", f"epoch {row.get('epoch')}: protocol={row.get('protocol')!r} != 'strict'")
        check.need((row.get("f1") or "") != "", f"epoch {row.get('epoch')}: empty val f1")
    if check.errors:
        return None, check

    f1_by_epoch = {int(r["epoch"]): float(r["f1"]) for r in rows}
    iou_by_epoch = {int(r["epoch"]): float(r["iou"]) for r in rows}
    f1_values = [f1_by_epoch[i] for i in range(200)]
    tail20 = sum(f1_values[-20:]) / 20.0

    # --- best epoch / val F1 must match the log --------------------------
    check.need("best_epoch" in summary, "summary.json has no best_epoch (no epoch improved)")
    check.need("best_checkpoint" in summary, "summary.json has no best_checkpoint (no epoch improved)")
    if check.errors:
        return None, check
    best_epoch = int(summary["best_epoch"])
    best_f1 = float(summary["best_f1"])
    check.need(0 <= best_epoch <= 199, f"best_epoch={best_epoch} outside 0..199")
    check.need(close(f1_by_epoch.get(best_epoch), best_f1, 1e-6),
               f"summary best_f1={best_f1:.6f} != train_log epoch {best_epoch} f1={f1_by_epoch.get(best_epoch)}")
    check.need(close(best_f1, max(f1_values), 1e-6),
               f"summary best_f1={best_f1:.6f} is not the max train_log f1={max(f1_values):.6f}")

    # --- actual best checkpoint path + hash ------------------------------
    best_path = Path(str(summary.get("best_checkpoint", "")))
    check.need(best_path.is_file(), f"best checkpoint missing: {best_path}")
    check.need(best_path.parent.resolve() == ckpt_dir.resolve(),
               f"best checkpoint {best_path} is not inside this run dir {ckpt_dir}")
    expected_name = f"{canonical}_best_F1={best_f1:.4f}.pth"
    check.need(best_path.name == expected_name, f"best checkpoint name {best_path.name!r} != {expected_name!r}")

    # --- deployment graph unchanged --------------------------------------
    params = complexity.get("deploy_params_m")
    flops = complexity.get("flops_g")
    train_params = complexity.get("train_params_m")
    check.need(close(params, V1_DEPLOY_PARAMS_M, 1e-9), f"deploy params {params!r}M != {V1_DEPLOY_PARAMS_M}M")
    check.need(close(flops, V1_DEPLOY_FLOPS_G, 1e-5 * V1_DEPLOY_FLOPS_G), f"deploy flops {flops!r}G != {V1_DEPLOY_FLOPS_G}G")
    check.need(close(summary.get("params_m"), params, 1e-9), "summary params_m != complexity.json deploy_params_m")
    check.need(close(summary.get("flops_g"), flops, 1e-9), "summary flops_g != complexity.json flops_g")
    check.need(train_params is not None and float(train_params) > float(params), "train_params_m missing or not > deploy params")
    if check.errors:
        return None, check

    bank = None
    bank_cfg = cfg.get("ictpd_bank")
    if modes["ictpd"] != "off":
        check.need(isinstance(bank_cfg, dict), "ictpd_mode is on but config has no ictpd_bank record")
        if isinstance(bank_cfg, dict):
            bank_path = Path(str(bank_cfg.get("path", "")))
            recorded = str(bank_cfg.get("sha256", ""))
            check.need(bank_path.is_file(), f"ICTPD bank missing: {bank_path}")
            check.need(len(recorded) == 64, "ICTPD bank sha256 recorded in config is missing/truncated")
            if bank_path.is_file() and len(recorded) == 64:
                actual = sha256_file(bank_path)
                check.need(actual == recorded, f"ICTPD bank sha256 changed: {actual} != {recorded}")
                check.need(str(canonical) in str(bank_path), f"ICTPD bank {bank_path} does not belong to {canonical}")
            bank = {"path": str(bank_path.resolve()) if bank_path.exists() else str(bank_path),
                    "sha256": recorded, "meta": bank_cfg.get("meta") or {}}
    else:
        check.need(bank_cfg is None, f"ictpd off but config records a bank: {bank_cfg!r}")

    if check.errors:
        return None, check

    checkpoint = str(best_path.resolve())
    checkpoint_sha = sha256_file(best_path)
    entry = {
        "arm": arm,
        "run": run,
        "dataset_key": dataset_key,
        "canonical": canonical,
        "seed": seed,
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_bytes": best_path.stat().st_size,
        "expected_best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "best_val_iou": iou_by_epoch.get(best_epoch),
        "tail20_val_f1": tail20,
        "protocol": "strict",
        "params_m": float(params),
        "train_params_m": float(train_params),
        "flops_g": float(flops),
        "summary": summary,
        "config": cfg,
        "split_fingerprints": fingerprints,
        "bank": bank,
        "bank_hash": bank["sha256"] if bank else None,
        "complexity": complexity,
        "train_log": str((out_dir / "train_log.csv").resolve()),
        "output_dir": str(out_dir.resolve()),
        "ckpt_dir": str(ckpt_dir.resolve()),
        "git_commit": cfg.get("git_commit"),
        "environment": cfg.get("environment"),
        "innovation": innovation,
        "world_size": int(cfg.get("world_size", 0)),
    }
    return entry, check


def resolve_plan(args):
    """Expand --runs or --arms/--datasets/--seeds into a validated run plan."""
    errors = []
    if args.runs:
        plan = []
        for name in args.runs:
            parsed = parse_run_name(name)
            if not parsed:
                errors.append(f"run name must be Run1_<ARM>_<dataset>_seed<seed>_strict, got {name!r}")
                continue
            arm, dataset_key, seed = parsed
            if run_name(arm, dataset_key, seed) != name:
                errors.append(f"run name is not canonical: {name!r} != {run_name(arm, dataset_key, seed)!r}")
                continue
            plan.append((arm, dataset_key, seed))
        if len(plan) != len({run_name(*item) for item in plan}):
            errors.append("duplicate run names in --runs")
        return plan, errors

    if not args.arms:
        return [], ["nothing to do: pass --arms or --runs (or --check-entry/--check-test)"]
    arms = dedup([str(a).upper() for a in args.arms])
    datasets = dedup([str(d).upper() for d in args.datasets])
    seeds = dedup([int(s) for s in args.seeds])
    for arm in arms:
        if arm not in ARM_MODES:
            errors.append(f"unknown arm {arm!r}; choose from {', '.join(ARM_ORDER)}")
    for dataset_key in datasets:
        if dataset_key not in DATASETS:
            errors.append(f"unknown dataset {dataset_key!r}; choose from {', '.join(DATASET_ORDER)}")
    if not seeds or any(s < 0 for s in seeds):
        errors.append(f"invalid seeds {seeds!r}")
    if errors:
        return [], errors
    plan = [(arm, dataset_key, seed) for dataset_key in datasets for seed in seeds for arm in arms]
    return plan, []


def check_group(entries):
    """Cross-run consistency: same dataset => same split fingerprints, graph, bank."""
    errors, warnings = [], []
    by_dataset = {}
    for entry in entries:
        by_dataset.setdefault(entry["canonical"], []).append(entry)
    for canonical, group in by_dataset.items():
        ref = group[0]
        for entry in group[1:]:
            for split in ("train", "val", "test"):
                ref_sha = (ref.get("split_fingerprints") or {}).get(split, {}).get("sha256")
                sha = (entry.get("split_fingerprints") or {}).get(split, {}).get("sha256")
                if ref_sha and sha and ref_sha != sha:
                    errors.append(
                        f"{entry['run']}: {split} split fingerprint {sha[:16]} != {ref['run']} {ref_sha[:16]}"
                    )
            if not close(entry["params_m"], ref["params_m"], 1e-9):
                errors.append(f"{entry['run']}: deploy params {entry['params_m']} != {ref['run']} {ref['params_m']}")
            if not close(entry["flops_g"], ref["flops_g"], 1e-9):
                errors.append(f"{entry['run']}: flops {entry['flops_g']} != {ref['run']} {ref['flops_g']}")
            if not close(entry["train_params_m"], ref["train_params_m"], 1e-9):
                warnings.append(f"{entry['run']}: trainable params {entry['train_params_m']}M != {ref['run']} {ref['train_params_m']}M")
        banks = {(e["bank"]["path"], e["bank"]["sha256"]) for e in group if e.get("bank")}
        if len(banks) > 1:
            errors.append(f"{canonical}: runs use different ICTPD banks {sorted(b[0] for b in banks)}")
        for entry in group:
            if entry.get("bank") and entry["bank"]["sha256"] and len(entry["bank"]["sha256"]) != 64:
                errors.append(f"{entry['run']}: bank sha256 is not full sha256")
    names = [entry["run"] for entry in entries]
    if len(names) != len(set(names)):
        errors.append("duplicate run names in manifest")
    return errors, warnings


def build(args):
    plan, plan_errors = resolve_plan(args)
    for message in plan_errors:
        print(f"ERROR {message}")
    if plan_errors:
        return 2

    print(f"[freeze] {len(plan)} run(s): {', '.join(run_name(*item) for item in plan)}")
    entries, checks = [], []
    for arm, dataset_key, seed in plan:
        entry, check = collect_run(arm, dataset_key, seed, args)
        checks.append(check)
        if entry is not None:
            entries.append(entry)

    warnings = [msg for check in checks for msg in check.warnings]
    errors = [msg for check in checks for msg in check.errors]
    for check in checks:
        for message in check.errors:
            print(f"ERROR {check.run}: {message}")
        for message in check.warnings:
            print(f"WARN  {check.run}: {message}")
    if errors:
        print(f"[freeze] REFUSED: {len(errors)} validation error(s); no manifest written")
        return 1

    existing = None
    if Path(args.manifest).is_file():
        try:
            existing = read_json(args.manifest)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"ERROR cannot read existing manifest {args.manifest}: {exc}")
            return 1
        if existing.get("status") != "frozen" and not args.force:
            print(f"ERROR {args.manifest} exists with status={existing.get('status')!r}; pass --force to rebuild")
            return 3

    merged = {}
    if existing and existing.get("status") == "frozen":
        merged = {entry["run"]: entry for entry in existing.get("checkpoints", [])}
    for entry in entries:
        old = merged.get(entry["run"])
        if old is not None and (
            old.get("checkpoint_sha256") != entry["checkpoint_sha256"]
            or old.get("checkpoint") != entry["checkpoint"]
        ) and not args.force:
            print(
                f"ERROR {entry['run']}: frozen entry already points to {old.get('checkpoint')} "
                f"(sha {str(old.get('checkpoint_sha256'))[:16]}); refusing silent overwrite. "
                "Pass --force only if the previous freeze is known stale."
            )
            return 3
        merged[entry["run"]] = entry

    all_entries = sorted(merged.values(), key=lambda e: (DATASET_ORDER.index(e["dataset_key"]),
                                                         ARM_ORDER.index(e["arm"]), e["seed"]))
    cross_errors, cross_warnings = check_group(all_entries)
    for message in cross_errors:
        print(f"ERROR {message}")
    for message in cross_warnings:
        print(f"WARN  {message}")
    if cross_errors:
        print("[freeze] REFUSED: cross-run consistency check failed")
        return 1
    warnings.extend(cross_warnings)

    commits = sorted({str(e.get("git_commit")) for e in all_entries if e.get("git_commit")})
    envs = [json.dumps(e.get("environment"), sort_keys=True) for e in all_entries]
    envs = sorted(set(envs))
    manifest = {
        "version": VERSION,
        "protocol": "strict",
        "status": "frozen",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": commits[0] if len(commits) == 1 else {e["run"]: e.get("git_commit") for e in all_entries},
        "environment": json.loads(envs[0]) if len(envs) == 1 else {e["run"]: e.get("environment") for e in all_entries},
        "selection": {
            "basis": "human-confirmed arm list; val-only comparison; test numbers never used for selection",
            "arms": dedup([e["arm"] for e in all_entries]),
            "datasets": dedup([e["canonical"] for e in all_entries]),
            "seeds": dedup([e["seed"] for e in all_entries]),
            "runs": [e["run"] for e in all_entries],
        },
        "preregistered_rules": PREREGISTERED,
        "val_deltas_vs_B": val_deltas(all_entries),
        "checkpoints": all_entries,
        "test_pending": any("final_test" not in e for e in all_entries),
    }
    rows = "\n".join(
        f"  {e['run']:<38} best_epoch={e['expected_best_epoch']:>3} "
        f"valF1={e['best_val_f1']:.4f} tail20={e['tail20_val_f1']:.4f} "
        f"params={e['params_m']:.3f}M sha={e['checkpoint_sha256'][:12]}"
        for e in all_entries
    )
    print(f"[freeze] manifest candidates ({len(all_entries)} runs):\n{rows}")
    if warnings:
        print(f"[freeze] {len(warnings)} warning(s); see above")
    if not args.apply:
        print(f"[freeze] dry run; nothing written. Re-run with --apply to write {args.manifest}")
        return 0

    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[freeze] wrote {args.manifest} (status=frozen, {len(all_entries)} checkpoints, "
          f"test_pending={manifest['test_pending']})")
    return 0


def val_deltas(entries):
    by_key = {(e["dataset_key"], e["seed"], e["arm"]): e for e in entries}
    out = {}
    for (dataset_key, seed, arm), entry in sorted(by_key.items()):
        if arm == "B":
            continue
        base = by_key.get((dataset_key, seed, "B"))
        if base is None:
            continue
        arm_iou, base_iou = entry.get("best_val_iou"), base.get("best_val_iou")
        same_direction = None
        if arm_iou is not None and base_iou is not None:
            same_direction = (entry["best_val_f1"] >= base["best_val_f1"]) == (arm_iou >= base_iou)
        out[f"{dataset_key}_seed{seed}:{arm}"] = {
            "best_val_f1_delta_pp": round((entry["best_val_f1"] - base["best_val_f1"]) * 100.0, 3),
            "tail20_val_f1_delta_pp": round((entry["tail20_val_f1"] - base["tail20_val_f1"]) * 100.0, 3),
            "iou_same_direction": same_direction,
        }
    return out


def load_frozen_manifest(path):
    if not Path(path).is_file():
        print(f"ERROR manifest not found: {path}")
        return None
    manifest = read_json(path)
    if manifest.get("status") != "frozen":
        print(f"ERROR manifest status={manifest.get('status')!r}, expected 'frozen'")
        return None
    return manifest


def find_entry(manifest, run, dataset):
    matches = [e for e in manifest["checkpoints"] if e["run"] == run]
    if not matches:
        available = ", ".join(e["run"] for e in manifest["checkpoints"])
        print(f"ERROR {run} not registered in manifest; available: {available}")
        return None
    entry = matches[0]
    dataset_key = str(dataset).upper()
    if dataset_key not in DATASETS:
        dataset_key = next((k for k, v in DATASETS.items() if v == dataset), None)
    if dataset_key is None or DATASETS[dataset_key] != entry["canonical"]:
        print(f"ERROR dataset {dataset!r} does not match manifest canonical {entry['canonical']!r}")
        return None
    return entry


def check_entry(args):
    manifest = load_frozen_manifest(args.manifest)
    if manifest is None:
        return 1
    run, dataset, checkpoint, claimed = args.check_entry
    entry = find_entry(manifest, run, dataset)
    if entry is None:
        return 1
    errors = []
    actual_path = os.path.abspath(checkpoint)
    if actual_path != entry["checkpoint"]:
        errors.append(f"checkpoint path {actual_path} != manifest {entry['checkpoint']}")
    if not os.path.isfile(actual_path):
        errors.append(f"checkpoint does not exist: {actual_path}")
    claimed = claimed.strip().lower()
    if claimed != entry["checkpoint_sha256"]:
        errors.append(f"claimed sha256 {claimed[:16]}... != manifest {entry['checkpoint_sha256'][:16]}...")
    if os.path.isfile(actual_path):
        actual = sha256_file(actual_path)
        if actual != entry["checkpoint_sha256"]:
            errors.append(f"actual sha256 {actual} != manifest {entry['checkpoint_sha256']} (checkpoint was replaced)")
        if entry.get("checkpoint_bytes") and os.path.getsize(actual_path) != entry["checkpoint_bytes"]:
            errors.append(f"checkpoint bytes {os.path.getsize(actual_path)} != manifest {entry['checkpoint_bytes']}")
    if entry.get("protocol") != "strict":
        errors.append(f"manifest protocol={entry.get('protocol')!r} != 'strict'")
    parsed = parse_run_name(entry["run"])
    if not parsed or parsed[0] != entry["arm"] or parsed[1] != entry["dataset_key"] or parsed[2] != entry["seed"]:
        errors.append(f"manifest entry identity is inconsistent with run name {entry['run']!r}")
    for message in errors:
        print(f"ERROR {message}")
    if errors:
        return 1
    print(f"[check-entry] OK {entry['run']} canonical={entry['canonical']} seed={entry['seed']} "
          f"best_epoch={entry['expected_best_epoch']} sha256={entry['checkpoint_sha256'][:16]}...")
    return 0


def check_test(args):
    manifest = load_frozen_manifest(args.manifest)
    if manifest is None:
        return 1
    run, dataset, json_path = args.check_test
    entry = find_entry(manifest, run, dataset)
    if entry is None:
        return 1
    if not Path(json_path).is_file():
        print(f"ERROR test json not found: {json_path}")
        return 1
    test = read_json(json_path)
    crop = int((entry.get("config") or {}).get("crop_size", 256))
    errors, warnings = [], []

    def need(condition, message):
        if not condition:
            errors.append(message)

    need(test.get("split") == "test", f"split={test.get('split')!r} != 'test'")
    need(test.get("protocol") == "strict", f"protocol={test.get('protocol')!r} != 'strict'")
    need(test.get("dataset") == entry["canonical"], f"dataset={test.get('dataset')!r} != {entry['canonical']!r}")
    need(test.get("seed") == entry["seed"], f"seed={test.get('seed')!r} != {entry['seed']}")
    need(test.get("epoch") == entry["expected_best_epoch"], f"epoch={test.get('epoch')!r} != best epoch {entry['expected_best_epoch']}")
    need(test.get("checkpoint_kind") == "best", f"checkpoint_kind={test.get('checkpoint_kind')!r} != 'best'")
    need(os.path.abspath(str(test.get("checkpoint", ""))) == entry["checkpoint"],
         f"checkpoint {test.get('checkpoint')!r} != manifest {entry['checkpoint']!r}")
    need(close(test.get("threshold"), 0.5, 1e-12), f"threshold={test.get('threshold')!r} != 0.5")
    need(test.get("world_size") == 1, f"world_size={test.get('world_size')!r} != 1")
    need(test.get("evaluated_model") == "deploy", f"evaluated_model={test.get('evaluated_model')!r} != 'deploy'")
    need(not test.get("innovation_on"), "innovation modules must be dropped in final test (deploy graph)")
    if entry.get("best_val_f1") is not None and test.get("best_f1_in_ckpt") is not None:
        need(close(test.get("best_f1_in_ckpt"), entry["best_val_f1"], 1e-6),
             f"best_f1_in_ckpt={test.get('best_f1_in_ckpt')!r} != manifest {entry['best_val_f1']}")
    if entry.get("params_m") is not None:
        need(close(test.get("params_m"), entry["params_m"], 1e-9),
             f"params_m={test.get('params_m')!r} != manifest {entry['params_m']!r}")
    if entry.get("flops_g") is not None:
        need(close(test.get("flops_g"), entry["flops_g"], 1e-9),
             f"flops_g={test.get('flops_g')!r} != manifest {entry['flops_g']!r}")

    verify = test.get("deploy_verify") or {}
    need(bool(verify.get("passed")), f"deploy_verify passed={verify.get('passed')!r} (needs --verify-deploy)")

    num_images = test.get("num_images")
    total_pixels = test.get("total_pixels")
    need(isinstance(num_images, int) and num_images > 0, f"num_images={num_images!r}")
    list_path = Path(args.data_root) / entry["canonical"] / "list" / "test.txt"
    if list_path.is_file():
        n_lines = sum(1 for line in list_path.open(encoding="utf-8") if line.strip())
        need(num_images == n_lines, f"num_images={num_images} != test.txt {n_lines}")
        need(total_pixels == n_lines * crop ** 2,
             f"total_pixels={total_pixels} != {n_lines}*{crop}^2 (house convention)")
    else:
        warnings.append(f"cannot cross-check image count: {list_path} missing")
    need(isinstance(total_pixels, int) and total_pixels > 0, f"total_pixels={total_pixels!r}")

    metrics = test.get("metrics") or {}
    for key in METRIC_KEYS:
        value = metrics.get(key)
        need(isinstance(value, (int, float)) and math.isfinite(float(value)), f"metrics.{key}={value!r} missing/non-finite")
    for key in ("tp", "fp", "tn", "fn"):
        value = metrics.get(key)
        need(isinstance(value, int) and value >= 0, f"metrics.{key}={value!r} missing/invalid")
    if not errors and isinstance(total_pixels, int):
        tp, fp, tn, fn = (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"])
        need(tp + fp + tn + fn == total_pixels,
             f"tp+fp+tn+fn={tp + fp + tn + fn} != total_pixels {total_pixels}")

    for message in warnings:
        print(f"WARN  {message}")
    for message in errors:
        print(f"ERROR {message}")
    if errors:
        print(f"[check-test] FAILED {run} {json_path} ({len(errors)} error(s))")
        return 1

    summary = {k: metrics[k] for k in METRIC_KEYS + ("tp", "fp", "tn", "fn")}
    print(f"[check-test] OK {run} {entry['canonical']} test "
          f"F1={metrics['f1']:.4f} IoU={metrics['iou']:.4f} images={num_images} "
          f"pixels={total_pixels} checkpoint_sha={entry['checkpoint_sha256'][:16]}...")
    if args.apply:
        digest = sha256_file(json_path)
        record = {
            "test_json": os.path.abspath(json_path),
            "test_json_sha256": digest,
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "epoch": test.get("epoch"),
            "num_images": num_images,
            "total_pixels": total_pixels,
            "metrics": summary,
        }
        old = entry.get("final_test")
        if old and old.get("test_json_sha256") not in (None, digest) and not args.force:
            print("ERROR final_test already recorded with a different json digest; pass --force to update")
            return 3
        entry["final_test"] = record
        manifest["test_pending"] = any("final_test" not in e for e in manifest["checkpoints"])
        with open(args.manifest, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(f"[check-test] recorded final_test in {args.manifest} (test_pending={manifest['test_pending']})")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Validate v1_tier Run1 runs and build/check the freeze manifest.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python tools/build_v1_freeze.py --apply --arms B I E IE\n"
            "  python tools/build_v1_freeze.py --apply --arms B I E IE --datasets LEVIR WHU CDD\n"
            "  python tools/build_v1_freeze.py --check-entry Run1_IE_sysu_seed42_strict SYSU CKPT SHA256\n"
            "  python tools/build_v1_freeze.py --check-test Run1_IE_sysu_seed42_strict SYSU test_metrics.json\n"
        ),
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help=f"freeze manifest (default {DEFAULT_MANIFEST})")
    parser.add_argument("--apply", action="store_true", help="write the manifest / record the checked test json")
    parser.add_argument("--force", action="store_true", help="allow replacing a changed frozen entry")
    parser.add_argument("--arms", nargs="+", default=None, help=f"arms to freeze, e.g. B I E IE (of {', '.join(ARM_ORDER)})")
    parser.add_argument("--datasets", nargs="+", default=["SYSU"], help="datasets to freeze (default SYSU)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="seeds to freeze (default 42)")
    parser.add_argument("--runs", nargs="+", default=None, help="explicit canonical run names instead of arms/datasets/seeds")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help=f"training output root (default {DEFAULT_OUTPUT_ROOT})")
    parser.add_argument("--ckpt-root", default=DEFAULT_CKPT_ROOT, help=f"checkpoint root (default {DEFAULT_CKPT_ROOT})")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help=f"dataset root (default {DEFAULT_DATA_ROOT})")
    parser.add_argument("--check-entry", nargs=4, metavar=("RUN", "DS", "CKPT", "HASH"),
                        help="verify a checkpoint before test")
    parser.add_argument("--check-test", nargs=3, metavar=("RUN", "DS", "JSON"),
                        help="verify a produced test_metrics.json against the manifest")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_entry and (args.check_test or args.arms or args.runs):
        parser.error("--check-entry cannot be combined with --check-test/--arms/--runs")
    if args.check_test and (args.check_entry or args.arms or args.runs):
        parser.error("--check-test cannot be combined with --check-entry/--arms/--runs")
    if args.check_entry:
        return check_entry(args)
    if args.check_test:
        return check_test(args)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
