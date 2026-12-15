#!/usr/bin/env python
"""Run3 TIER-CD freeze manifest builder / checker.

Analogous to tools/build_v2_freeze.py.  The freeze manifest is only written
after the Run3 plan marks ``freeze.approved`` true with non-empty evidence, and
after every freeze run validates against the Run3 strict-val artifacts
(config.json / summary.json / train_log.csv / complexity.json / diagnostics /
best checkpoint) and the required stage reports.

Run3-specific checks added on top of the Run2 pattern:
- checkpoint args must carry ``impl_version == "run3-router-1"`` and the
  registered ``router_mode`` for the arm;
- deploy complexity budget:
  * router-off family: params_m == 2.894018 and flops_g == 1.062109184
  * router-on family : params_m == 2.902276 (2.894018M + 8,258 router params)
    and flops_g within [1.002, 1.010] * 1.062109184;
- best checkpoint state_dict deploy-parameter count must equal the expected
  integer count (2,894,018 router-off / 2,902,276 router-on) and router keys
  must total exactly 8,258 params when router_mode != off.

Usage mirrors Run2:
  python tools/build_v3_freeze.py [--plan ...] [--manifest ...] [--apply]
  python tools/build_v3_freeze.py --check-entry RUN DATASET CKPT SHA256
  python tools/build_v3_freeze.py --check-test RUN DATASET JSONFILE [--apply]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import summarize_v3_val as sv  # noqa: E402

DEFAULT_MANIFEST = sv.DEFAULT_REPORT_DIR / "Run3_freeze.json"
DEFAULT_CKPT_ROOT = "/share_datasets/yqwang/checkpoints/TIER-CD"
DEFAULT_DATA_ROOT = "/share_datasets/CD"

EXPECTED_IMPL_VERSION = getattr(sv, "EXPECTED_IMPL_VERSION", "run3-router-1")
EXPECTED_ROUTER_PARAMS = getattr(sv, "EXPECTED_ROUTER_PARAMS", 8258)
EXPECTED_ROUTER_MACS = getattr(sv, "EXPECTED_ROUTER_MACS", 4476928)
EXPECTED_DEPLOY_PARAMS = 2894018
EXPECTED_ROUTER_PARAMS_TOTAL = EXPECTED_DEPLOY_PARAMS + EXPECTED_ROUTER_PARAMS  # 2,902,276
EXPECTED_DEPLOY_PARAMS_M = EXPECTED_DEPLOY_PARAMS / 1e6  # 2.894018
EXPECTED_ROUTER_PARAMS_M = EXPECTED_ROUTER_PARAMS_TOTAL / 1e6  # 2.902276
ROUTER_FLOPS_FACTOR_LOW = 1.002
ROUTER_FLOPS_FACTOR_HIGH = 1.010
FLOP_WINDOW_LOW = ROUTER_FLOPS_FACTOR_LOW * sv.EXPECTED_FLOPS_G
FLOP_WINDOW_HIGH = ROUTER_FLOPS_FACTOR_HIGH * sv.EXPECTED_FLOPS_G
AUX_PREFIXES = ("aux2.", "aux3.", "ictpd.", "ecsr.")


def eprint(msg=""):
    print(msg, file=sys.stderr)


def map_dataset(ds):
    key = sv.canonical_to_key(ds)
    canonical = sv.DATASETS[key]
    return key, canonical


def paths_equal(a, b):
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
        return False
    return bool(sv.same_path(a, b))


def load_manifest(path):
    p = Path(path)
    if not p.is_file():
        raise sv.ToolError("freeze manifest not found: %s" % p)
    try:
        with open(p, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception as exc:
        raise sv.ToolError("freeze manifest unreadable (%s): %s" % (p, exc))
    if not isinstance(manifest, dict):
        raise sv.ToolError("freeze manifest is not a JSON object")
    if manifest.get("round") != sv.ROUND:
        raise sv.ToolError("freeze manifest round=%r expected %r" % (manifest.get("round"), sv.ROUND))
    if manifest.get("status") != "frozen":
        raise sv.ToolError("freeze manifest status=%r expected 'frozen'" % (manifest.get("status"),))
    if manifest.get("protocol") != sv.PROTOCOL:
        raise sv.ToolError("freeze manifest protocol=%r expected %r" % (manifest.get("protocol"), sv.PROTOCOL))
    cps = manifest.get("checkpoints")
    if not isinstance(cps, list) or not cps:
        raise sv.ToolError("freeze manifest checkpoints missing or empty")
    for i, entry in enumerate(cps):
        if not isinstance(entry, dict):
            raise sv.ToolError("freeze manifest checkpoints[%d] is not an object" % i)
        run = entry.get("run")
        if not isinstance(run, str) or not run:
            raise sv.ToolError("freeze manifest checkpoints[%d].run missing" % i)
        if run.startswith("Run1_") or run.startswith("Run2_"):
            raise sv.ToolError("freeze manifest entry rejects non-Run3 run: %s" % run)
        parsed, err = sv.parse_run_name(run)
        if err:
            raise sv.ToolError("freeze manifest checkpoints[%d]: %s" % (i, err))
    return manifest


def find_manifest_entry(manifest, run):
    for entry in manifest.get("checkpoints", []):
        if entry.get("run") == run:
            return entry
    raise sv.ToolError("run %s not found in freeze manifest" % run)


def validate_entry_identity(entry, run, dskey, canonical):
    parsed, err = sv.parse_run_name(run)
    if err:
        raise sv.ToolError(err)
    if parsed["run"] != run:
        raise sv.ToolError("run name is not canonical: %s" % run)
    arm = parsed["arm"]
    if arm not in sv.ARM_MODES:
        raise sv.ToolError("unknown arm in run name: %s" % arm)
    if entry.get("arm") != arm:
        raise sv.ToolError("manifest entry arm=%r does not match run arm=%r" % (entry.get("arm"), arm))
    if entry.get("dataset_key") != dskey:
        raise sv.ToolError(
            "manifest entry dataset_key=%r does not match requested dataset_key=%r"
            % (entry.get("dataset_key"), dskey)
        )
    entry_canonical = entry.get("canonical")
    if entry_canonical is not None and entry_canonical != canonical:
        raise sv.ToolError(
            "manifest entry canonical=%r does not match requested canonical=%r"
            % (entry_canonical, canonical)
        )
    if entry.get("seed") != parsed["seed"]:
        raise sv.ToolError(
            "manifest entry seed=%r does not match run seed=%r" % (entry.get("seed"), parsed["seed"])
        )
    if entry.get("run") != run:
        raise sv.ToolError("manifest entry run=%r does not match requested run=%r" % (entry.get("run"), run))
    sha = entry.get("checkpoint_sha256")
    if not isinstance(sha, str) or not sv._is_sha256(sha):
        raise sv.ToolError("manifest entry checkpoint_sha256 missing or not 64-hex")
    return parsed, sha.lower()


def _torch_load(path, label):
    try:
        import torch
    except Exception as exc:
        raise sv.ToolError("torch is required to load the %s (%s)" % (label, exc))
    try:
        try:
            return torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(str(path), map_location="cpu")
    except Exception as exc:
        raise sv.ToolError("failed to load %s (%s): %s" % (label, path, exc))


def inspect_checkpoint(ckpt_path, r, cfg):
    errors = []
    info = {}
    arm = r["arm"]
    modes = sv.ARM_MODES[arm]
    try:
        obj = _torch_load(ckpt_path, "checkpoint")
    except sv.ToolError as exc:
        return [str(exc)], info
    if not isinstance(obj, dict):
        return ["checkpoint payload is not a dict"], info
    ep = obj.get("epoch")
    if not sv._is_int(ep) or ep != r["best_epoch"]:
        errors.append("checkpoint.epoch=%r expected best epoch %r" % (ep, r["best_epoch"]))
    info["checkpoint_epoch"] = ep
    bf = obj.get("best_f1")
    if bf is not None:
        bnf = sv._as_num(bf)
        if bnf is None:
            errors.append("checkpoint.best_f1 is not finite")
        elif abs(bnf - r["best_f1"]) > 1e-6:
            errors.append("checkpoint.best_f1=%.8f does not match summary best_f1=%.8f" % (bnf, r["best_f1"]))
    args = obj.get("args")
    if not isinstance(args, dict):
        errors.append("checkpoint.args missing or not a dict")
        return errors, info
    info["args_keys"] = len(args)

    def req(key, expected, kind):
        if key not in args:
            errors.append("checkpoint.args.%s missing" % key)
            return
        val = args[key]
        if kind == "str":
            if not isinstance(val, str) or val != expected:
                errors.append("checkpoint.args.%s=%r expected %r" % (key, val, expected))
        elif kind == "int":
            if not sv._is_int(val) or val != expected:
                errors.append("checkpoint.args.%s=%r expected %r" % (key, val, expected))
        elif kind == "num":
            nv = sv._as_num(val)
            if nv is None or abs(nv - expected) > 1e-9:
                errors.append("checkpoint.args.%s=%r expected %r" % (key, val, expected))
        elif kind == "bool":
            if not isinstance(val, bool) or val is not expected:
                errors.append("checkpoint.args.%s=%r expected %r" % (key, val, expected))

    def opt(key, expected, kind):
        if key in args:
            req(key, expected, kind)

    # Smoke-rejection fields are mandatory in checkpoint args.
    req("limit_train", 0, "int")
    req("limit_test", 0, "int")
    req("version", sv.VERSION, "str")
    req("run", r["run"], "str")
    req("dataset", r["canonical"], "str")
    req("seed", r["seed"], "int")
    req("protocol", sv.PROTOCOL, "str")
    req("epochs", sv.EXPECTED_EPOCHS, "int")
    req("batch_size", sv.EXPECTED_BATCH_SIZE, "int")
    req("router_mode", modes["router"], "str")
    req("ictpd_mode", modes["ictpd"], "str")
    req("ecsr_mode", modes["ecsr"], "str")
    req("impl_version", EXPECTED_IMPL_VERSION, "str")
    req("innovation_policy", "pulse", "str")
    req("ictpd_weight", modes["ictpd_weight"], "num")
    req("ecsr_weight", modes["ecsr_weight"], "num")
    opt("world_size", 1, "int")
    opt("crop_size", sv.EXPECTED_CROP_SIZE, "int")
    opt("tfm_mode", "diff_mean", "str")
    opt("aug", "basic", "str")
    opt("loss_type", "hinge", "str")
    opt("lovasz_weight", 2.0, "num")
    opt("innovation_start", 5, "int")
    opt("innovation_ramp", 5, "int")
    opt("innovation_decay_start", 30, "int")
    opt("innovation_end", 60, "int")
    opt("ecsr_student_start", 10, "int")
    opt("deep_supervision", False, "bool")
    opt("joint_encode", False, "bool")
    opt("sync_bn", False, "bool")
    opt("cutmix_prob", 0.0, "num")
    if "encoder_weights_sha256" in args:
        req("encoder_weights_sha256", r.get("encoder_weights_sha256"), "str")
    if "ictpd_bank_sha" in args:
        cfg_sha = (cfg or {}).get("ictpd_bank_sha") or ""
        req("ictpd_bank_sha", cfg_sha, "str")

    # State-dict deploy parameter accounting (router budget).
    state = obj.get("model")
    router_on = modes["router"] != "off"
    expected_total = EXPECTED_ROUTER_PARAMS_TOTAL if router_on else EXPECTED_DEPLOY_PARAMS
    if isinstance(state, dict):
        deploy_params = 0
        router_params = 0
        handled = 0
        for key, val in state.items():
            if not hasattr(val, "numel"):
                continue
            numel = int(val.numel())
            handled += numel
            if key.startswith("routers."):
                router_params += numel
            if any(key.startswith(pref) for pref in AUX_PREFIXES):
                continue
            deploy_params += numel
        info["state_dict_deploy_params"] = deploy_params
        info["state_dict_router_params"] = router_params
        if deploy_params != expected_total:
            errors.append(
                "checkpoint deploy params count=%d expected %d (router_mode=%s)"
                % (deploy_params, expected_total, modes["router"])
            )
        if router_on:
            if router_params != EXPECTED_ROUTER_PARAMS:
                errors.append(
                    "checkpoint router params count=%d expected %d"
                    % (router_params, EXPECTED_ROUTER_PARAMS)
                )
        else:
            if router_params != 0:
                errors.append(
                    "checkpoint router params count=%d expected 0 for router_mode=off" % router_params
                )
            bad_router_keys = [k for k in state if str(k).startswith("routers.")]
            if bad_router_keys:
                errors.append("checkpoint has router keys for router_mode=off: %s" % ", ".join(bad_router_keys[:4]))
    else:
        errors.append("checkpoint.model state_dict missing or not a dict")
    return errors, info


def validate_deploy_budget(r, cfg, errors, info=None):
    """Check deploy complexity budget recorded for the run."""
    info = info if info is not None else {}
    comp = r.get("complexity")
    if not isinstance(comp, dict):
        errors.append("complexity.json unavailable")
        info["deploy_budget"] = None
        return info.get("deploy_budget")
    router_mode = (cfg or {}).get("router_mode", sv.ARM_MODES[r["arm"]]["router"])
    router_on = router_mode != "off"
    params_m = sv._as_num(comp.get("deploy_params_m"))
    flops_g = sv._as_num(comp.get("flops_g"))
    train_params_m = sv._as_num(comp.get("train_params_m"))
    if params_m is None:
        errors.append("complexity.deploy_params_m missing or not finite")
    if flops_g is None:
        errors.append("complexity.flops_g missing or not finite")
    if train_params_m is not None and params_m is not None and train_params_m + 1e-9 < params_m:
        errors.append(
            "complexity.train_params_m=%r < deploy_params_m=%r" % (train_params_m, params_m)
        )
    if router_on:
        exp_params = EXPECTED_ROUTER_PARAMS_M
        if params_m is not None and abs(params_m - exp_params) > sv.PARAMS_TOL:
            errors.append(
                "complexity.deploy_params_m=%r expected %r for router_mode=%s"
                % (params_m, exp_params, router_mode)
            )
        if flops_g is not None and not (FLOP_WINDOW_LOW <= flops_g <= FLOP_WINDOW_HIGH):
            errors.append(
                "complexity.flops_g=%r outside router-on window [%r, %r] (1.062109184G * [1.002, 1.010])"
                % (flops_g, FLOP_WINDOW_LOW, FLOP_WINDOW_HIGH)
            )
        budget = {
            "router_mode": router_mode,
            "deploy_params_m": params_m,
            "flops_g": flops_g,
            "expected_params_m": exp_params,
            "flops_window_g": [FLOP_WINDOW_LOW, FLOP_WINDOW_HIGH],
            "router_params": EXPECTED_ROUTER_PARAMS,
            "router_macs": EXPECTED_ROUTER_MACS,
        }
    else:
        exp_params = EXPECTED_DEPLOY_PARAMS_M
        if params_m is not None and abs(params_m - exp_params) > sv.PARAMS_TOL:
            errors.append(
                "complexity.deploy_params_m=%r expected %r for router_mode=off" % (params_m, exp_params)
            )
        if flops_g is not None and abs(flops_g - sv.EXPECTED_FLOPS_G) > sv.FLOPS_TOL:
            errors.append(
                "complexity.flops_g=%r expected %r for router_mode=off" % (flops_g, sv.EXPECTED_FLOPS_G)
            )
        budget = {
            "router_mode": router_mode,
            "deploy_params_m": params_m,
            "flops_g": flops_g,
            "expected_params_m": exp_params,
            "expected_flops_g": sv.EXPECTED_FLOPS_G,
            "router_params": 0,
            "router_macs": 0,
        }
    if r.get("params_m") is not None and params_m is not None and abs(r["params_m"] - params_m) > 1e-9:
        errors.append(
            "complexity.deploy_params_m=%r does not match summary params_m=%r" % (params_m, r["params_m"])
        )
    if r.get("flops_g") is not None and flops_g is not None and abs(r["flops_g"] - flops_g) > 1e-9:
        errors.append("complexity.flops_g=%r does not match summary flops_g=%r" % (flops_g, r["flops_g"]))
    info["deploy_budget"] = budget
    return budget


def validate_bank_asset(r, cfg, cfg_info, ckpt_root):
    errors = []
    canonical = r["canonical"]
    cfg_bank = (cfg or {}).get("ictpd_bank")
    mode = (cfg or {}).get("ictpd_mode", sv.ARM_MODES[r["arm"]]["ictpd"])
    needs = sv.needs_ictpd_bank(mode)
    if not needs:
        if cfg_bank not in (None, {}, ""):
            errors.append("config.ictpd_bank must be null for ictpd_mode=%s" % mode)
        return errors, None
    if not isinstance(cfg_bank, dict):
        return ["config.ictpd_bank missing or not an object"], None
    path = cfg_bank.get("path")
    sha = cfg_bank.get("sha256")
    asset_path = Path(ckpt_root) / sv.VERSION / "assets" / canonical / "ictpd_bank_k16.pth"
    if not isinstance(path, str) or not path:
        errors.append("config.ictpd_bank.path missing")
    elif not paths_equal(path, str(asset_path)):
        errors.append(
            "config.ictpd_bank.path=%r expected Run2-compatible asset path %r" % (path, str(asset_path))
        )
    if not isinstance(sha, str) or not sv._is_sha256(sha):
        errors.append("config.ictpd_bank.sha256 missing or not 64-hex")
    if not sv._is_sha256(cfg_info.get("ictpd_bank_sha") or ""):
        errors.append("config.ictpd_bank_sha missing or not 64-hex")
    elif isinstance(sha, str) and sha.lower() != cfg_info["ictpd_bank_sha"].lower():
        errors.append("config.ictpd_bank.sha256 does not match config.ictpd_bank_sha")
    if not asset_path.is_file():
        errors.append("bank asset missing on disk: %s" % asset_path)
        return errors, None
    actual_sha = sv.sha256_file(str(asset_path))
    if isinstance(sha, str) and sv._is_sha256(sha) and actual_sha.lower() != sha.lower():
        errors.append(
            "bank asset sha256=%s does not match config.ictpd_bank.sha256=%s" % (actual_sha, sha)
        )
    if sv._is_sha256(cfg_info.get("ictpd_bank_sha") or "") and actual_sha.lower() != cfg_info["ictpd_bank_sha"].lower():
        errors.append(
            "bank asset sha256=%s does not match config.ictpd_bank_sha=%s"
            % (actual_sha, cfg_info["ictpd_bank_sha"])
        )
    try:
        payload = _torch_load(asset_path, "ictpd bank")
    except sv.ToolError as exc:
        errors.append(str(exc))
        return errors, None
    if not isinstance(payload, dict):
        errors.append("bank payload is not a dict")
        return errors, None
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        errors.append("bank payload.meta missing or not an object")
        return errors, {"path": str(asset_path), "sha256": actual_sha}
    expected_meta = {
        "dataset": canonical,
        "split": "train",
        "train_list_sha256": ((r.get("split_fingerprints") or {}).get("train") or {}).get("sha256"),
        "encoder_weights_sha256": r.get("encoder_weights_sha256"),
        "k": 16,
        "temperature": 0.1,
        "algorithm_version": "ictpd-bank-v1",
        "seed": 2026,
    }
    for key, exp in expected_meta.items():
        if exp is None:
            errors.append("bank meta cannot verify %s: run value missing" % key)
            continue
        if meta.get(key) != exp:
            errors.append("bank meta.%s=%r expected %r" % (key, meta.get(key), exp))
    cfg_meta = cfg_bank.get("meta")
    if isinstance(cfg_meta, dict):
        for key, exp in expected_meta.items():
            if key in cfg_meta and exp is not None and cfg_meta.get(key) != exp:
                errors.append(
                    "config.ictpd_bank.meta.%s=%r expected %r" % (key, cfg_meta.get(key), exp)
                )
    return errors, {"path": str(asset_path), "sha256": actual_sha}


def validate_data_root_fingerprints(canonical, fp, data_root):
    errors = []
    warnings = []
    root = Path(data_root)
    if not isinstance(fp, dict):
        return ["split_fingerprints missing or not an object"], warnings
    for split in ("train", "val", "test"):
        block = fp.get(split)
        if not isinstance(block, dict):
            errors.append("split_fingerprints.%s missing" % split)
            continue
        path = root / canonical / "list" / ("%s.txt" % split)
        if not path.is_file():
            warnings.append(
                "data_root list missing (cannot cross-check %s): %s" % (split, path)
            )
            continue
        actual = sv.sha256_file(str(path))
        if actual != block.get("sha256"):
            errors.append(
                "data_root %s list sha256=%s does not match config split_fingerprints.%s.sha256=%s"
                % (split, actual, split, block.get("sha256"))
            )
        try:
            lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        except Exception as exc:
            errors.append("cannot read %s: %s" % (path, exc))
            continue
        if len(lines) != block.get("lines"):
            errors.append(
                "data_root %s list lines=%d does not match config lines=%r"
                % (split, len(lines), block.get("lines"))
            )
    return errors, warnings


def validate_stage_reports(plan, freeze, report_dir, frozen_mechs):
    errors = []
    stage_sgs = {}
    report_paths = {}
    report_dir = Path(report_dir)
    rep, screen_reasons = sv.load_report("screen", report_dir)
    report_paths["screen"] = str(report_dir / ("%s_screen_report.json" % sv.ROUND))
    if rep is None or screen_reasons:
        return ["screen report missing or invalid: %s" % "; ".join(screen_reasons)], report_paths
    sg = rep.get("stage_gates")
    if not isinstance(sg, dict):
        errors.append("screen report stage_gates missing or not an object")
        sg = {}
    stage_sgs["screen"] = sg
    stages = plan.get("stages") or {}
    for stage in ("controls", "seeds", "joint", "cross"):
        block = stages.get(stage) if isinstance(stages, dict) else None
        block = block if isinstance(block, dict) else {}
        rp = report_dir / ("%s_%s_report.json" % (sv.ROUND, stage))
        listed = block.get("runs") or []
        active = bool(listed) or block.get("approved") is True or rp.exists()
        if not active:
            continue
        if block.get("approved") is not True:
            errors.append("plan.stages.%s.active but approved is not true" % stage)
        srep, sreasons = sv.load_report(stage, report_dir)
        report_paths[stage] = str(rp)
        if srep is None or sreasons:
            errors.append("%s report missing or invalid: %s" % (stage, "; ".join(sreasons)))
            continue
        ssg = srep.get("stage_gates")
        if not isinstance(ssg, dict):
            errors.append("%s report stage_gates missing or not an object" % stage)
            ssg = {}
        stage_sgs[stage] = ssg
    for mech in sorted(frozen_mechs):
        val = stage_sgs.get("screen", {}).get(mech)
        if val is not True:
            errors.append(
                "screen report stage_gates.%s=%r expected True for frozen mechanism" % (mech, val)
            )
    for stage in ("controls", "seeds", "joint", "cross"):
        if stage not in stage_sgs:
            continue
        for mech in sorted(frozen_mechs):
            val = stage_sgs.get(stage, {}).get(mech)
            if val is not True:
                errors.append(
                    "%s report stage_gates.%s=%r expected True for frozen mechanism" % (stage, mech, val)
                )
    return errors, report_paths


def parse_freeze_run_entries(freeze):
    errors = []
    entries = []
    seen = set()
    raw = freeze.get("runs")
    if not isinstance(raw, list) or len(raw) == 0:
        return ["plan.freeze.runs must be a non-empty list"], entries
    for i, item in enumerate(raw):
        if isinstance(item, str):
            parsed, err = sv.parse_run_name(item)
            if err:
                errors.append("plan.freeze.runs[%d]: %s" % (i, err))
                continue
            if parsed["arm"] not in sv.ARM_MODES:
                errors.append("plan.freeze.runs[%d]: unknown arm %s" % (i, parsed["arm"]))
                continue
            e = {
                "run": item,
                "arm": parsed["arm"],
                "dataset": parsed["dataset"],
                "canonical": sv.DATASETS[parsed["dataset"]],
                "seed": parsed["seed"],
            }
        elif isinstance(item, dict):
            rv = item.get("run")
            if isinstance(rv, str) and (rv.startswith("Run1_") or rv.startswith("Run2_")):
                errors.append("plan.freeze.runs[%d]: non-Run3 entry rejected: %s" % (i, rv))
                continue
            try:
                e = sv.normalize_run_entry(item, "plan.freeze.runs[%d]" % i)
            except sv.ToolError as exc:
                errors.append(str(exc))
                continue
        else:
            errors.append("plan.freeze.runs[%d] must be object or run-name string" % i)
            continue
        if e["run"] in seen:
            errors.append("duplicate run in plan.freeze.runs: %s" % e["run"])
            continue
        seen.add(e["run"])
        entries.append(e)
    if not entries and not errors:
        errors.append("plan.freeze.runs has no valid entries")
    return errors, entries


def build_manifest_entries(args, plan, plan_path, plan_sha, freeze):
    errors = []
    warnings = []
    parse_errors, run_entries = parse_freeze_run_entries(freeze)
    errors.extend(parse_errors)
    manifest_entries = []
    fp_by_ds = {}
    frozen_mechs = set()
    for e in run_entries:
        run = e["run"]
        try:
            r = sv.validate_run(e, args.output_root, require_complexity=True)
        except sv.ToolError as exc:
            errors.append("%s: %s" % (run, exc))
            continue
        if not isinstance(r, dict) or r.get("status") != "complete":
            errors.extend("%s: %s" % (run, msg) for msg in (r or {}).get("errors", ["validation failed"]))
            continue
        cfg = r.get("config")
        if not isinstance(cfg, dict):
            errors.append("%s: config unavailable" % run)
            continue
        de, dw = validate_data_root_fingerprints(r["canonical"], r["split_fingerprints"], args.data_root)
        errors.extend("%s: %s" % (run, msg) for msg in de)
        warnings.extend("%s: %s" % (run, msg) for msg in dw)

        budget_info = {}
        validate_deploy_budget(r, cfg, errors, budget_info)

        sv.evaluate_mechanisms_for_run(r, "freeze")
        diags = r.get("diagnostics") or {}
        for kind in ("best", "last"):
            dres = diags.get(kind)
            if not isinstance(dres, dict):
                errors.append("%s: diagnostics %s missing" % (run, kind))
                continue
            if dres.get("status") != "ok":
                errors.append(
                    "%s: diagnostics_val_%s invalid/missing (status=%s): %s"
                    % (run, kind, dres.get("status"), "; ".join(dres.get("errors", []))[:800])
                )
        for mech in sv._active_mechs_for_arm(r["arm"]):
            frozen_mechs.add(mech)
            m = (r.get("mechanisms") or {}).get(mech) or {}
            if m.get("pass") is not True:
                errors.append(
                    "%s: %s mechanism gate failed: %s"
                    % (run, mech, "; ".join(m.get("reasons", ["gate failed"])))
                )

        ck_errors, ck_info = inspect_checkpoint(r["best_checkpoint"], r, cfg)
        errors.extend("%s: %s" % (run, msg) for msg in ck_errors)

        cfg_info = {
            "encoder_weights_sha256": r.get("encoder_weights_sha256"),
            "ictpd_bank_sha": cfg.get("ictpd_bank_sha"),
        }
        b_errors, bank_asset = validate_bank_asset(r, cfg, cfg_info, args.ckpt_root)
        errors.extend("%s: %s" % (run, msg) for msg in b_errors)

        fp = r.get("split_fingerprints")
        if not isinstance(fp, dict):
            errors.append("%s: split_fingerprints unavailable" % run)
        else:
            prev = fp_by_ds.get(r["canonical"])
            if prev is None:
                fp_by_ds[r["canonical"]] = (run, fp)
            elif fp != prev[1]:
                errors.append(
                    "%s: split fingerprints differ from %s for dataset %s"
                    % (run, prev[0], r["canonical"])
                )

        best_d = diags.get("best") or {}
        last_d = diags.get("last") or {}
        arm_modes = sv.ARM_MODES[r["arm"]]
        entry = {
            "run": run,
            "dataset_key": r["dataset"],
            "canonical": r["canonical"],
            "seed": r["seed"],
            "arm": r["arm"],
            "impl_version": cfg.get("impl_version") or EXPECTED_IMPL_VERSION,
            "router_mode": cfg.get("router_mode") or arm_modes["router"],
            "checkpoint": str(Path(r["best_checkpoint"]).resolve()),
            "checkpoint_sha256": r["best_checkpoint_sha256"],
            "checkpoint_bytes": os.path.getsize(r["best_checkpoint"]),
            "expected_best_epoch": r["best_epoch"],
            "best_val_f1": r["best_f1"],
            "train_log": str(Path(r["train_log_path"]).resolve()),
            "train_log_sha256": r.get("train_log_sha256"),
            "config": cfg,
            "config_sha256": r.get("config_sha256"),
            "summary": r.get("summary"),
            "summary_sha256": r.get("summary_sha256"),
            "diagnostics": {
                "best": {
                    "path": best_d.get("path"),
                    "sha256": best_d.get("sha256"),
                    "epoch": best_d.get("epoch"),
                    "main_f1": best_d.get("main_f1"),
                    "status": best_d.get("status"),
                    "mechanism_gates": best_d.get("mechanism_gates"),
                },
                "last": {
                    "path": last_d.get("path"),
                    "sha256": last_d.get("sha256"),
                    "epoch": last_d.get("epoch"),
                    "main_f1": last_d.get("main_f1"),
                    "status": last_d.get("status"),
                    "mechanism_gates": last_d.get("mechanism_gates"),
                },
            },
            "bank": bank_asset,
            "params_m": r["params_m"],
            "flops_g": r["flops_g"],
            "deploy_budget": budget_info.get("deploy_budget"),
            "train_params_m": (r.get("summary") or {}).get("train_params_m"),
            "split_lines": {split: fp[split]["lines"] for split in ("train", "val", "test")} if isinstance(fp, dict) else None,
            "split_fingerprints": fp,
            "crop_size": cfg.get("crop_size"),
            "test_pending": True,
        }
        manifest_entries.append(entry)

    report_errs, report_paths = validate_stage_reports(plan, freeze, sv.get_report_dir(), frozen_mechs)
    errors.extend(report_errs)
    return errors, warnings, manifest_entries, report_paths, frozen_mechs


def existing_manifest_compare(manifest_path, new_manifest):
    p = Path(manifest_path)
    if not p.exists():
        return "none"
    try:
        with open(p, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
    except Exception as exc:
        raise sv.ToolError("existing manifest unreadable (%s); refusing to overwrite: %s" % (p, exc))
    if not isinstance(existing, dict):
        raise sv.ToolError("existing manifest is not a JSON object; refusing to overwrite")
    if existing.get("round") in ("Run1", "Run2"):
        raise sv.ToolError(
            "existing manifest is %s; earlier-round files are rejected and will not be overwritten"
            % existing.get("round")
        )
    if existing.get("round") != sv.ROUND:
        raise sv.ToolError(
            "existing manifest round=%r is not %s; refusing to overwrite" % (existing.get("round"), sv.ROUND)
        )
    if existing.get("status") == "frozen":
        cps = existing.get("checkpoints")
        if isinstance(cps, list) and len(cps) > 0:
            if cps != new_manifest["checkpoints"]:
                raise sv.ToolError(
                    "existing frozen manifest contains entries that differ from the new manifest; "
                    "refusing to overwrite (no --force option exists)"
                )
            return "identical_entries"
    return "overwrite"


def cmd_freeze(args):
    plan, plan_path, plan_sha = sv.load_plan(args.plan)
    freeze = plan.get("freeze")
    if not isinstance(freeze, dict):
        raise sv.ToolError("plan.freeze missing or not an object")
    if freeze.get("approved") is not True:
        raise sv.ToolError("plan.freeze.approved must be true; this tool never approves the plan itself")
    evidence_raw = freeze.get("evidence", [])
    if not isinstance(evidence_raw, list) or len(evidence_raw) == 0:
        raise sv.ToolError("plan.freeze.evidence must be a non-empty list")
    evidence = sv.validate_evidence(evidence_raw, plan_path)
    if not evidence["valid"]:
        raise sv.ToolError("plan.freeze.evidence invalid: " + "; ".join(evidence["errors"]))

    errors, warnings, entries, report_paths, frozen_mechs = build_manifest_entries(
        args, plan, plan_path, plan_sha, freeze
    )
    for w in warnings:
        eprint("WARN: " + w)
    if errors:
        eprint("ERROR: freeze validation failed:")
        for msg in errors:
            eprint("  - " + msg)
        return 1
    if not entries:
        eprint("ERROR: freeze validation produced no entries")
        return 1

    manifest = {
        "round": sv.ROUND,
        "status": "frozen",
        "protocol": sv.PROTOCOL,
        "impl_version": EXPECTED_IMPL_VERSION,
        "created_at": sv.now_str(),
        "plan": str(plan_path),
        "plan_sha256": plan_sha,
        "evidence": evidence["entries"],
        "checkpoints": entries,
    }
    manifest_path = Path(args.manifest)
    comparison = existing_manifest_compare(manifest_path, manifest)
    if not args.apply:
        print("DRY RUN: freeze validation passed; would write manifest to %s" % manifest_path.resolve())
        print("  plan: %s (sha256=%s)" % (plan_path, plan_sha))
        print("  stage reports validated: %s" % ", ".join(sorted(report_paths.keys())))
        print("  entries (%d):" % len(entries))
        for e in entries:
            print(
                "    run=%s dataset_key=%s seed=%s arm=%s router=%s checkpoint=%s sha256=%s "
                "best_f1=%.8f best_epoch=%s bank=%s params_m=%s flops_g=%s"
                % (
                    e["run"], e["dataset_key"], e["seed"], e["arm"], e.get("router_mode"),
                    e["checkpoint"], e["checkpoint_sha256"], e["best_val_f1"],
                    e["expected_best_epoch"], "yes" if e.get("bank") else "no",
                    e["params_m"], e["flops_g"],
                )
            )
        if comparison == "identical_entries":
            print("  existing manifest has identical entries; --apply would rewrite atomically")
        elif comparison == "overwrite":
            print("  existing non-frozen manifest would be overwritten by --apply")
        return 0

    sv.atomic_write_json(manifest_path, manifest)
    print("OK: freeze manifest written atomically: %s (%d entries)" % (manifest_path.resolve(), len(entries)))
    if comparison == "identical_entries":
        print("INFO: existing frozen manifest entries were identical; manifest refreshed with same entries")
    return 0


def cmd_check_entry(args):
    run, ds, ckpt, claimed = args.check_entry
    if run.startswith("Run1_") or run.startswith("Run2_"):
        raise sv.ToolError("non-Run3 run is rejected by Run3 entry points: %s" % run)
    parsed, perr = sv.parse_run_name(run)
    if perr:
        raise sv.ToolError(perr)
    dskey, canonical = map_dataset(ds)
    if parsed["dataset"] != dskey:
        raise sv.ToolError(
            "run %s dataset=%s does not match requested DATASET=%s (canonical %s)"
            % (run, parsed["dataset"], ds, canonical)
        )
    if not isinstance(claimed, str) or not sv._is_sha256(claimed):
        raise sv.ToolError("claimed SHA256 must be 64 hex characters")
    manifest = load_manifest(args.manifest)
    entry = find_manifest_entry(manifest, run)
    validate_entry_identity(entry, run, dskey, canonical)
    entry_sha = entry["checkpoint_sha256"].lower()
    if claimed.lower() != entry_sha:
        raise sv.ToolError(
            "claimed sha256=%s does not match manifest entry checkpoint_sha256=%s" % (claimed.lower(), entry_sha)
        )
    entry_ckpt = entry.get("checkpoint")
    if not isinstance(entry_ckpt, str) or not entry_ckpt:
        raise sv.ToolError("manifest entry checkpoint path missing")
    if not paths_equal(entry_ckpt, ckpt):
        raise sv.ToolError(
            "checkpoint path mismatch: argument=%r manifest entry=%r" % (ckpt, entry_ckpt)
        )
    if not Path(entry_ckpt).is_file():
        raise sv.ToolError("checkpoint file not found on disk: %s" % entry_ckpt)
    actual = sv.sha256_file(entry_ckpt)
    if actual.lower() != entry_sha:
        raise sv.ToolError(
            "checkpoint file sha256=%s does not match manifest entry checkpoint_sha256=%s" % (actual, entry_sha)
        )
    print("OK")
    return 0


def _get_ci(d, key):
    if not isinstance(d, dict):
        return None, False
    for k, v in d.items():
        if str(k).lower() == key:
            return v, True
    return None, False


def _metric_expected(counts, total_pixels):
    tp = counts["tp"]
    fp = counts["fp"]
    tn = counts["tn"]
    fn = counts["fn"]
    exp = {}
    exp["recall"] = tp / (tp + fn) if (tp + fn) > 0 else None
    exp["precision"] = tp / (tp + fp) if (tp + fp) > 0 else None
    exp["oa"] = (tp + tn) / total_pixels if total_pixels > 0 else None
    exp["f1"] = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else None
    exp["iou"] = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None
    if total_pixels > 0:
        po = (tp + tn) / float(total_pixels)
        pred_pos = tp + fp
        pred_neg = tn + fn
        actual_pos = tp + fn
        actual_neg = tn + fp
        pe = (actual_pos * pred_pos + actual_neg * pred_neg) / float(total_pixels * total_pixels)
        exp["kappa"] = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-15 else None
    else:
        exp["kappa"] = None
    return exp


def _check_budget_values(router_on, params_m, flops_g, label, errors):
    if router_on:
        exp_params = EXPECTED_ROUTER_PARAMS_M
        if params_m is not None and abs(params_m - exp_params) > sv.PARAMS_TOL:
            errors.append("%s.params_m=%r expected %r for router_mode=v3" % (label, params_m, exp_params))
        if flops_g is not None and not (FLOP_WINDOW_LOW <= flops_g <= FLOP_WINDOW_HIGH):
            errors.append(
                "%s.flops_g=%r outside router-on window [%r, %r]" % (label, flops_g, FLOP_WINDOW_LOW, FLOP_WINDOW_HIGH)
            )
    else:
        exp_params = EXPECTED_DEPLOY_PARAMS_M
        if params_m is not None and abs(params_m - exp_params) > sv.PARAMS_TOL:
            errors.append("%s.params_m=%r expected %r for router_mode=off" % (label, params_m, exp_params))
        if flops_g is not None and abs(flops_g - sv.EXPECTED_FLOPS_G) > sv.FLOPS_TOL:
            errors.append("%s.flops_g=%r expected %r for router_mode=off" % (label, flops_g, sv.EXPECTED_FLOPS_G))


def cmd_check_test(args):
    run, ds, jsonfile = args.check_test
    if run.startswith("Run1_") or run.startswith("Run2_"):
        raise sv.ToolError("non-Run3 run is rejected by Run3 entry points: %s" % run)
    parsed, perr = sv.parse_run_name(run)
    if perr:
        raise sv.ToolError(perr)
    if parsed["arm"] not in sv.ARM_MODES:
        raise sv.ToolError("unknown arm in run name: %s" % parsed["arm"])
    dskey, canonical = map_dataset(ds)
    if parsed["dataset"] != dskey:
        raise sv.ToolError(
            "run %s dataset=%s does not match requested DATASET=%s (canonical %s)"
            % (run, parsed["dataset"], ds, canonical)
        )
    arm_modes = sv.ARM_MODES[parsed["arm"]]
    router_on = arm_modes["router"] != "off"
    manifest = load_manifest(args.manifest)
    entry = find_manifest_entry(manifest, run)
    validate_entry_identity(entry, run, dskey, canonical)

    entry_ckpt = entry.get("checkpoint")
    entry_sha = entry["checkpoint_sha256"].lower()
    if not isinstance(entry_ckpt, str) or not entry_ckpt:
        raise sv.ToolError("manifest entry checkpoint path missing")
    if not Path(entry_ckpt).is_file():
        raise sv.ToolError("checkpoint file not found on disk: %s" % entry_ckpt)
    actual_ck_sha = sv.sha256_file(entry_ckpt)
    if actual_ck_sha.lower() != entry_sha:
        raise sv.ToolError(
            "checkpoint file sha256=%s does not match manifest entry checkpoint_sha256=%s" % (actual_ck_sha, entry_sha)
        )

    jp = Path(jsonfile)
    if not jp.is_file():
        raise sv.ToolError("test JSON file not found: %s" % jp)
    try:
        raw_bytes = jp.read_bytes()
        json_sha = sv.hashlib.sha256(raw_bytes).hexdigest()
        test = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise sv.ToolError("test JSON parse failed (%s): %s" % (jp, exc))
    if not isinstance(test, dict):
        raise sv.ToolError("test JSON must be an object")
    errors = []

    def req_eq(key, expected, label=None):
        if key not in test:
            errors.append("test.%s missing" % key)
            return False
        if test[key] != expected:
            errors.append("test.%s=%r expected %r" % (key, test[key], expected))
            return False
        return True

    if "round" in test and test.get("round") != sv.ROUND:
        errors.append("test.round=%r expected %r (non-Run3 test JSON rejected)" % (test.get("round"), sv.ROUND))
    req_eq("version", sv.VERSION)
    req_eq("checkpoint_kind", "best")
    req_eq("run", run)
    req_eq("dataset", canonical)
    req_eq("protocol", sv.PROTOCOL)
    req_eq("split", "test")
    req_eq("evaluated_model", "deploy")
    req_eq("world_size", 1)
    req_eq("router_mode", arm_modes["router"])
    req_eq("impl_version", EXPECTED_IMPL_VERSION)
    if not sv._is_int(test.get("seed")) or test.get("seed") != entry["seed"]:
        errors.append("test.seed=%r expected %r" % (test.get("seed"), entry["seed"]))
    if not sv._is_int(test.get("epoch")) or test.get("epoch") != entry.get("expected_best_epoch"):
        errors.append(
            "test.epoch=%r expected expected_best_epoch=%r" % (test.get("epoch"), entry.get("expected_best_epoch"))
        )
    thr = sv._as_num(test.get("threshold"))
    if thr is None or abs(thr - 0.5) > 1e-9:
        errors.append("test.threshold=%r expected 0.5" % (test.get("threshold"),))

    ck = test.get("checkpoint")
    if not isinstance(ck, str) or not ck.strip():
        errors.append("test.checkpoint missing or empty")
    elif not paths_equal(ck, entry_ckpt):
        errors.append("test.checkpoint=%r does not match manifest checkpoint=%r" % (ck, entry_ckpt))
    tsha = test.get("checkpoint_sha256")
    if not sv._is_sha256(tsha):
        errors.append("test.checkpoint_sha256 missing or not 64-hex")
    elif tsha.lower() != entry_sha:
        errors.append("test.checkpoint_sha256 does not match manifest entry checkpoint_sha256")
    elif tsha.lower() != actual_ck_sha.lower():
        errors.append("test.checkpoint_sha256 does not match checkpoint file on disk")

    # deploy verification (includes router graph path when router_mode=v3)
    dv = test.get("deploy_verify")
    if not isinstance(dv, dict):
        errors.append("test.deploy_verify missing or not an object")
    else:
        if dv.get("passed") is not True:
            errors.append("test.deploy_verify.passed=%r expected true" % (dv.get("passed"),))
        if "checkpoint" in dv:
            if not isinstance(dv.get("checkpoint"), str) or not paths_equal(dv.get("checkpoint"), entry_ckpt):
                errors.append("test.deploy_verify.checkpoint does not match manifest checkpoint")
        if "max_abs_diff" in dv:
            mad = sv._as_num(dv.get("max_abs_diff"))
            if mad is None or mad < 0:
                errors.append("test.deploy_verify.max_abs_diff invalid: %r" % (dv.get("max_abs_diff"),))
        if "router_mode" in dv and dv.get("router_mode") != arm_modes["router"]:
            errors.append(
                "test.deploy_verify.router_mode=%r expected %r" % (dv.get("router_mode"), arm_modes["router"])
            )

    # params / flops (Run3 router budget)
    params_m = sv._as_num(test.get("params_m"))
    if params_m is None:
        errors.append("test.params_m missing or not finite")
    flops_g = sv._as_num(test.get("flops_g"))
    if flops_g is None:
        errors.append("test.flops_g missing or not finite")
    _check_budget_values(router_on, params_m, flops_g, "test", errors)
    if params_m is not None:
        ep = sv._as_num(entry.get("params_m"))
        if ep is not None and abs(params_m - ep) > 1e-9:
            errors.append("test.params_m=%r does not match manifest params_m=%r" % (params_m, ep))
    if flops_g is not None:
        ef = sv._as_num(entry.get("flops_g"))
        if ef is not None and abs(flops_g - ef) > 1e-9:
            errors.append("test.flops_g=%r does not match manifest flops_g=%r" % (flops_g, ef))
    if "train_params_m" in test:
        tpm = sv._as_num(test.get("train_params_m"))
        if tpm is None:
            errors.append("test.train_params_m is not finite")
        else:
            es = entry.get("summary") if isinstance(entry.get("summary"), dict) else {}
            etpm = sv._as_num(es.get("train_params_m"))
            if etpm is not None and abs(tpm - etpm) > 1e-9:
                errors.append("test.train_params_m=%r does not match summary train_params_m=%r" % (tpm, etpm))

    # num_images / total_pixels / confusion / metrics
    cfg = entry.get("config") if isinstance(entry.get("config"), dict) else {}
    crop = entry.get("crop_size", cfg.get("crop_size", sv.EXPECTED_CROP_SIZE))
    if not sv._is_int(crop) or crop != sv.EXPECTED_CROP_SIZE:
        errors.append("manifest/config crop_size=%r expected %r" % (crop, sv.EXPECTED_CROP_SIZE))
    ni = test.get("num_images")
    tp = test.get("total_pixels")
    if not sv._is_int(ni) or ni <= 0:
        errors.append("test.num_images=%r missing or not positive int" % (ni,))
        ni = None
    if not sv._is_int(tp) or tp <= 0:
        errors.append("test.total_pixels=%r missing or not positive int" % (tp,))
        tp = None
    expected_test_lines = None
    if isinstance(entry.get("split_lines"), dict):
        expected_test_lines = entry["split_lines"].get("test")
    if expected_test_lines is None:
        sfp = cfg.get("split_fingerprints") if isinstance(cfg.get("split_fingerprints"), dict) else {}
        tblock = sfp.get("test") if isinstance(sfp.get("test"), dict) else {}
        expected_test_lines = tblock.get("lines")
    if ni is not None:
        if expected_test_lines is not None:
            if ni != expected_test_lines:
                errors.append(
                    "test.num_images=%r does not match frozen test split lines=%r" % (ni, expected_test_lines)
                )
        else:
            errors.append("cannot verify num_images: frozen test split lines not recorded")
    if ni is not None and tp is not None and sv._is_int(crop):
        exp_pixels = ni * crop * crop
        if tp != exp_pixels:
            errors.append(
                "test.total_pixels=%r does not equal num_images*crop^2=%d" % (tp, exp_pixels)
            )

    mm = test.get("metrics")
    metrics_norm = {}
    if not isinstance(mm, dict):
        errors.append("test.metrics missing or not an object")
    else:
        for mk in ("recall", "precision", "oa", "f1", "iou", "kappa"):
            val, ok = _get_ci(mm, mk)
            if not ok:
                errors.append("test.metrics.%s missing" % mk)
                continue
            fv = sv._as_num(val)
            if fv is None:
                errors.append("test.metrics.%s=%r not finite" % (mk, val))
                continue
            if mk != "kappa" and (fv < -1e-12 or fv > 1.0 + 1e-12):
                errors.append("test.metrics.%s=%r outside [0,1]" % (mk, fv))
            metrics_norm[mk] = fv

    counts = {}
    sources = [test.get("confusion"), test.get("counts"), test.get("metrics"), test]
    for key in ("tp", "fp", "tn", "fn"):
        found = False
        for src in sources:
            if isinstance(src, dict):
                val, ok = _get_ci(src, key)
                if ok:
                    found = True
                    if not sv._is_int(val) or val < 0:
                        errors.append("confusion count %s=%r is not a non-negative int" % (key, val))
                    else:
                        counts[key] = val
                    break
        if not found:
            errors.append("confusion count %s missing" % key)
    if len(counts) == 4:
        total_sum = counts["tp"] + counts["fp"] + counts["tn"] + counts["fn"]
        if tp is not None and total_sum != tp:
            errors.append(
                "confusion counts sum=%d does not equal test.total_pixels=%d" % (total_sum, tp)
            )
        if tp is not None and tp > 0:
            exp = _metric_expected(counts, tp)
            for mk, ev in exp.items():
                if ev is None:
                    continue
                if mk in metrics_norm:
                    if abs(metrics_norm[mk] - ev) > 1e-4:
                        errors.append(
                            "test.metrics.%s=%.8f inconsistent with confusion counts (expected %.8f)"
                            % (mk, metrics_norm[mk], ev)
                        )

    if errors:
        eprint("ERROR: test result validation failed for %s (%s):" % (run, jp))
        for msg in errors:
            eprint("  - " + msg)
        return 1

    if not args.apply:
        print("OK")
        return 0

    ft_existing = entry.get("final_test")
    if ft_existing is not None:
        if not isinstance(ft_existing, dict):
            raise sv.ToolError("manifest entry %s has malformed final_test; refusing to overwrite" % run)
        if ft_existing.get("test_json_sha256") == json_sha:
            print("OK: final_test already recorded with identical content; reuse (no manifest change)")
            return 0
        raise sv.ToolError(
            "manifest entry %s already has final_test with different content; refusing to overwrite" % run
        )
    if entry.get("test_pending") is False:
        raise sv.ToolError(
            "manifest entry %s has test_pending=false but no final_test; refusing ambiguous state" % run
        )
    record = {
        "test_json": str(jp.resolve()),
        "test_json_sha256": json_sha,
        "recorded_at": sv.now_str(),
        "checkpoint": entry_ckpt,
        "checkpoint_sha256": entry_sha,
        "dataset": canonical,
        "seed": entry["seed"],
        "epoch": test.get("epoch"),
        "protocol": sv.PROTOCOL,
        "split": "test",
        "threshold": 0.5,
        "impl_version": EXPECTED_IMPL_VERSION,
        "router_mode": arm_modes["router"],
        "num_images": ni,
        "total_pixels": tp,
        "metrics": metrics_norm,
        "confusion": counts,
    }
    entry["final_test"] = record
    entry["test_pending"] = False
    sv.atomic_write_json(Path(args.manifest), manifest)
    print(
        "OK: final_test metadata recorded atomically for %s in %s (test_pending=false)"
        % (run, Path(args.manifest).resolve())
    )
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        description="Run3 TIER-CD freeze manifest builder/checker (dry-run unless --apply)"
    )
    p.add_argument("--plan", default=str(sv.DEFAULT_PLAN), help="path to Run3_plan.json")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="freeze manifest path")
    p.add_argument("--output-root", default=sv.DEFAULT_OUTPUT_ROOT)
    p.add_argument("--ckpt-root", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--apply", action="store_true", help="write manifest / attach final_test")
    p.add_argument(
        "--check-entry", nargs=4, metavar=("RUN", "DATASET", "CKPT", "SHA256"),
        default=None, help="check a frozen checkpoint entry",
    )
    p.add_argument(
        "--check-test", nargs=3, metavar=("RUN", "DATASET", "JSONFILE"),
        default=None, help="validate a final test JSON result against the manifest",
    )
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.check_entry and args.check_test:
        eprint("ERROR: --check-entry and --check-test are mutually exclusive")
        return 2
    try:
        if args.check_entry:
            return cmd_check_entry(args)
        if args.check_test:
            return cmd_check_test(args)
        return cmd_freeze(args)
    except sv.ToolError as exc:
        eprint("ERROR: " + str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
