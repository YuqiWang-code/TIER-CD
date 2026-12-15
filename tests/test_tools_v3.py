"""Fast CPU-only tests for the Run3 evaluation / freezing tooling.

Covers plan-approval gating, performance/module gate math, diagnostics
validation (run3-diagnostics-1), fixed-subset determinism and split guards,
freeze manifest/budget checks, diagnose_v2 validation and the collect_metrics
Run3 parser.  No GPU, datasets or real checkpoints are required.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_v3_freeze as bf  # noqa: E402
import collect_metrics as cm  # noqa: E402
import diagnose_v2 as dv2  # noqa: E402
import diagnose_v3 as dv3  # noqa: E402
import summarize_v3_val as sv  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _run_entry(arm: str, dataset: str = "SYSU", seed: int = 42) -> dict:
    return {
        "arm": arm,
        "dataset": dataset,
        "seed": seed,
        "run": sv.run_name(arm, dataset, seed),
    }


def _synthetic_plan(path: Path, *, controls_approved=False, seeds_evidence=None, joint_evidence=None) -> dict:
    plan = {
        "round": "Run3",
        "protocol": "strict",
        "stages": {
            "screen": {
                "approved": True,
                "runs": [_run_entry("B"), _run_entry("I3_ARCH"), _run_entry("I3"), _run_entry("E3_WEIGHT"), _run_entry("E3")],
                "evidence": [],
            },
            "controls": {
                "approved": controls_approved,
                "runs": [_run_entry("E3_MATCH")],
                "evidence": [],
            },
            "seeds": {
                "approved": True,
                "runs": [_run_entry("E3", seed=43)],
                "evidence": seeds_evidence if seeds_evidence is not None else [],
            },
            "joint": {
                "approved": True,
                "runs": [_run_entry("IE3")],
                "evidence": joint_evidence if joint_evidence is not None else [],
            },
            "cross": {"approved": False, "runs": [], "evidence": []},
        },
        "freeze": {"approved": False, "runs": [], "evidence": []},
    }
    _write_json(path, plan)
    return plan


def _diag_doc(
    run: str,
    canonical: str,
    ckpt_path: Path,
    ckpt_sha: str,
    epoch: int,
    *,
    arm="I3",
    subset_mode="fixed_subset",
    subset_size=256,
    ictpd_gate=None,
    ecsr_gate=None,
    ictpd_mode=None,
    ecsr_mode=None,
    router_mode=None,
    split="val",
    version="run3-diagnostics-1",
    config_sha=None,
) -> dict:
    modes = sv.ARM_MODES[arm]
    router_mode = modes["router"] if router_mode is None else router_mode
    ictpd_mode = modes["ictpd"] if ictpd_mode is None else ictpd_mode
    ecsr_mode = modes["ecsr"] if ecsr_mode is None else ecsr_mode
    if arm == "I3" and ictpd_gate is None:
        ictpd_gate = {
            "raw_excess_auroc": 0.65,
            "effective_weight_coverage": 0.20,
            "effective_change_weight_fraction": 0.25,
            "pass": True,
            "reasons": [],
        }
    if arm == "E3" and ecsr_gate is None:
        ecsr_gate = {
            "values": {
                "raw_precision": 0.92,
                "net_gain": 50,
                "fg_damage_rate": 0.004,
                "bg_damage_rate": 0.004,
                "structural_coverage": 0.06,
            },
            "pass": True,
            "reasons": [],
        }
    entry = {
        "checkpoint": {"path": str(ckpt_path), "sha256": ckpt_sha, "epoch": epoch},
        "epoch_tag": str(epoch),
        "subset": {
            "mode": subset_mode,
            "seed": 42,
            "size": subset_size,
            "fingerprint": "f" * 64,
            "val_size": 300,
        },
        "main": {
            "metrics": {"recall": 0.81, "precision": 0.82, "oa": 0.91, "f1": 0.81, "iou": 0.69, "kappa": 0.75},
            "num_images": subset_size,
            "total_pixels": subset_size * 256 * 256,
        },
        "mode": {"router_mode": router_mode, "ictpd_mode": ictpd_mode, "ecsr_mode": ecsr_mode},
        "ictpd": (
            {"available": True, "errors": [], "mechanism_gate": ictpd_gate}
            if ictpd_mode != "off"
            else {"available": False, "applicable": False, "errors": [], "reason": "mode off"}
        ),
        "ecsr": (
            {
                "available": True,
                "errors": [],
                "summary": {
                    "raw_accepted": {
                        "precision": (ecsr_gate or {}).get("values", {}).get("raw_precision"),
                        "net_gain": (ecsr_gate or {}).get("values", {}).get("net_gain"),
                        "structural_coverage": (ecsr_gate or {}).get("values", {}).get("structural_coverage"),
                    },
                    "damage": {
                        "fg_damage_rate": (ecsr_gate or {}).get("values", {}).get("fg_damage_rate"),
                        "bg_damage_rate": (ecsr_gate or {}).get("values", {}).get("bg_damage_rate"),
                    },
                },
                "mechanism_gate": ecsr_gate,
            }
            if ecsr_mode != "off"
            else {"available": False, "applicable": False, "errors": [], "reason": "mode off"}
        ),
    }
    cfg = {
        "seed": 42,
        "protocol": "strict",
        "version": "v1_tier",
        "impl_version": "run3-router-1",
        "tfm_mode": "diff_mean",
        "router_mode": router_mode,
        "ictpd_mode": ictpd_mode,
        "ecsr_mode": ecsr_mode,
    }
    if config_sha:
        cfg["sha256"] = config_sha
    return {
        "version": version,
        "round": "Run3",
        "run": run,
        "dataset": canonical,
        "split": split,
        "config": cfg,
        "checkpoint": {"path": str(ckpt_path), "sha256": ckpt_sha, "epoch": epoch},
        "errors": [],
        "epochs": {str(epoch): entry},
        "summary": {"reference_epoch": str(epoch)},
    }


def _run_dict(tmp_path: Path, arm: str = "I3") -> dict:
    run = sv.run_name(arm, "SYSU", 42)
    best = tmp_path / "ckpt" / "SYSU-CD-256_best_F1=0.8100.pth"
    last = tmp_path / "ckpt" / "last.pth"
    best.parent.mkdir(parents=True, exist_ok=True)
    best.write_bytes(b"best-checkpoint-bytes")
    last.write_bytes(b"last-checkpoint-bytes")
    return {
        "run": run,
        "arm": arm,
        "dataset": "SYSU",
        "seed": 42,
        "out_dir": str(tmp_path / "out"),
        "best_epoch": 10,
        "best_checkpoint": str(best),
        "best_checkpoint_sha256": _sha("best-checkpoint-bytes"),
        "last_checkpoint": str(last),
        "last_checkpoint_sha256": _sha("last-checkpoint-bytes"),
        "ckpt_dir": str(best.parent),
        "config_sha256": "c" * 64,
        "split_fingerprints": {
            "train": {"sha256": "a" * 64, "lines": 100},
            "val": {"sha256": "b" * 64, "lines": 300},
            "test": {"sha256": "d" * 64, "lines": 50},
        },
    }


# ---------------------------------------------------------------------------
# Plan approval gating
# ---------------------------------------------------------------------------


def test_run3_plan_structure_and_check_run_gating(tmp_path, monkeypatch, capsys):
    plan_path = REPO_ROOT / "docs" / "experiments" / "v1_tier" / "Run3_plan.json"
    plan, resolved, sha = sv.load_plan(str(plan_path))
    assert plan["round"] == "Run3" and plan["protocol"] == "strict"
    assert resolved == plan_path.resolve() and len(sha) == 64
    screen = plan["stages"]["screen"]
    assert screen["approved"] is True
    assert [r["arm"] for r in screen["runs"]] == ["B", "I3_ARCH", "E3_WEIGHT", "I3", "E3"]
    for stage in ("controls", "seeds", "joint", "cross"):
        assert plan["stages"][stage]["approved"] is False
        assert plan["stages"][stage]["runs"] == []
        assert plan["stages"][stage]["evidence"] == []
    assert plan["freeze"]["approved"] is False
    entries, block, fallback = sv.get_stage_entries(plan, "screen")
    assert len(entries) == 5 and fallback is False

    monkeypatch.setenv("TIERCD_RUN3_REPORT_DIR", str(tmp_path / "reports"))
    args = SimpleNamespace(check_run="Run3_B_levir_seed42_strict", output_root=str(tmp_path / "outputs"))
    assert sv.cmd_check_run(args, plan, resolved, sha) == 1
    out = capsys.readouterr()
    assert "not listed in any stage" in out.err

    # A run listed only in an unapproved stage must be rejected.
    syn = _synthetic_plan(tmp_path / "plan.json")
    plan2, resolved2, sha2 = sv.load_plan(str(tmp_path / "plan.json"))
    args2 = SimpleNamespace(check_run=sv.run_name("E3_MATCH", "SYSU", 42), output_root=str(tmp_path / "outputs"))
    assert sv.cmd_check_run(args2, plan2, resolved2, sha2) == 1
    out = capsys.readouterr()
    assert "unapproved stage" in out.err


def test_plan_stage_approval_and_evidence_gating(tmp_path):
    plan_path = tmp_path / "plan.json"
    _synthetic_plan(plan_path, seeds_evidence=[])
    plan, resolved, sha = sv.load_plan(str(plan_path))
    # Approved screen stage accepted; evidence optional for screen.
    entries, block, fallback, evidence = sv.load_stage_submission(plan, resolved, "screen")
    assert len(entries) == 5 and block["approved"] is True

    # Unapproved controls stage rejected even though it lists runs.
    with pytest.raises(sv.ToolError) as exc:
        sv.load_stage_submission(plan, resolved, "controls")
    assert "not approved" in str(exc.value)

    # Approved stage requires non-empty evidence and valid evidence entries.
    with pytest.raises(sv.ToolError) as exc:
        sv.load_stage_submission(plan, resolved, "seeds")
    assert "empty evidence list" in str(exc.value)

    ev_file = tmp_path / "seed_evidence.md"
    ev_file.write_text("evidence\n", encoding="utf-8")
    _synthetic_plan(plan_path, seeds_evidence=[{"path": "seed_evidence.md", "note": "seeds"}])
    plan, resolved, sha = sv.load_plan(str(plan_path))
    entries, block, fallback, evidence = sv.load_stage_submission(plan, resolved, "seeds")
    assert evidence["valid"] and len(evidence["entries"]) == 1
    assert entries[0]["run"] == sv.run_name("E3", "SYSU", 43)

    # Missing evidence file is rejected.
    _synthetic_plan(plan_path, joint_evidence=[{"path": "missing_file.md"}])
    plan, resolved, sha = sv.load_plan(str(plan_path))
    with pytest.raises(sv.ToolError) as exc:
        sv.load_stage_submission(plan, resolved, "joint")
    assert "evidence invalid" in str(exc.value)

    # Malformed run entries / unknown arms are rejected by normalize_run_entry.
    with pytest.raises(sv.ToolError):
        sv.normalize_run_entry({"arm": "NOT_AN_ARM", "dataset": "SYSU", "seed": 42, "run": "Run3_NOT_AN_ARM_sysu_seed42_strict"}, "x")
    with pytest.raises(sv.ToolError):
        sv.normalize_run_entry({"arm": "B", "dataset": "SYSU", "seed": 42, "run": "Run2_B_sysu_seed42_strict"}, "x")
    with pytest.raises(sv.ToolError):
        sv.normalize_run_entry({"arm": "B", "dataset": "SYSU", "seed": 42}, "x")


# ---------------------------------------------------------------------------
# Performance / mechanism gate math
# ---------------------------------------------------------------------------


def test_performance_gate_thresholds():
    base = {"best_f1": 0.80, "best_iou": 0.67, "tail20": 0.70, "drop": 0.05, "drop_pp": 5.0}
    good = {"best_f1": 0.81, "best_iou": 0.68, "tail20": 0.71, "drop": 0.05, "drop_pp": 5.0}
    deltas, ok, reasons = sv.compute_delta_fields(good, base)
    assert ok and reasons == []
    assert abs(deltas["best_f1_pp"] - 1.0) < 1e-9
    assert abs(deltas["tail20_pp"] - 1.0) < 1e-9
    assert deltas["unstable_drop"] is False

    # F1 delta just below +0.5 pp fails; just above passes.
    low_f1 = dict(good, best_f1=0.8045)
    _, ok, reasons = sv.compute_delta_fields(low_f1, base)
    assert not ok and any("best F1 delta" in r for r in reasons)
    high_f1 = dict(good, best_f1=0.8055)
    assert sv.compute_delta_fields(high_f1, base)[1] is True

    # IoU must not decrease (same direction).
    low_iou = dict(good, best_iou=0.6699)
    _, ok, reasons = sv.compute_delta_fields(low_iou, base)
    assert not ok and any("IoU delta" in r for r in reasons)
    same_iou = dict(good, best_iou=0.67)
    assert sv.compute_delta_fields(same_iou, base)[1] is True

    # tail20 >= B - 0.3 pp.
    low_tail = dict(good, tail20=0.6965)
    _, ok, reasons = sv.compute_delta_fields(low_tail, base)
    assert not ok and any("tail20 delta" in r for r in reasons)
    ok_tail = dict(good, tail20=0.6975)
    assert sv.compute_delta_fields(ok_tail, base)[1] is True

    # Unstable drop > 0.5 pp is flagged as a diagnostic warning only.
    dr = dict(good, drop=0.07)
    deltas, ok, _ = sv.compute_delta_fields(dr, base)
    assert ok and deltas["unstable_drop"] is True

    assert sv.F1_DELTA_MIN_PP == 0.5
    assert sv.TAIL20_DELTA_MIN_PP == -0.3
    assert sv.IOU_DELTA_MIN == 0.0
    assert sv.MODULE_EXTRA_MIN_PP == 0.2


def test_i3_mechanism_gate_diagnostics(tmp_path):
    r = _run_dict(tmp_path, "I3")
    out_dir = tmp_path / "out"
    ckpt = Path(r["best_checkpoint"])
    ckpt_sha = r["best_checkpoint_sha256"]
    # exact AUROC threshold passes
    diag = _diag_doc(r["run"], "SYSU-CD-256", ckpt, ckpt_sha, 10, arm="I3", config_sha=r["config_sha256"])
    diag["epochs"]["10"]["ictpd"]["mechanism_gate"] = {
        "raw_excess_auroc": 0.60,
        "effective_weight_coverage": 0.01,
        "effective_change_weight_fraction": 0.0,
        "pass": True,
        "reasons": [],
    }
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "ok", res["errors"]
    assert res["mechanism_gates"]["ictpd"]["pass"] is True
    assert res["mechanism_gates"]["ictpd"]["metrics"]["raw_excess_auroc"] == 0.60
    assert res["mechanism_gates"]["ecsr"]["applicable"] is False

    # AUROC 0.59 fails
    diag["epochs"]["10"]["ictpd"]["mechanism_gate"]["raw_excess_auroc"] = 0.59
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "ok"
    assert res["mechanism_gates"]["ictpd"]["pass"] is False
    assert any("raw_excess_auroc" in x for x in res["mechanism_gates"]["ictpd"]["reasons"])

    # near-zero effective coverage/change-weight fails
    diag["epochs"]["10"]["ictpd"]["mechanism_gate"].update(
        {"raw_excess_auroc": 0.70, "effective_weight_coverage": 0.0, "effective_change_weight_fraction": 0.0}
    )
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["mechanism_gates"]["ictpd"]["pass"] is False
    assert any("coverage" in x for x in res["mechanism_gates"]["ictpd"]["reasons"])

    # change-weight fraction >= 0.01 alone satisfies the coverage condition
    diag["epochs"]["10"]["ictpd"]["mechanism_gate"].update(
        {"effective_weight_coverage": 0.0, "effective_change_weight_fraction": 0.01}
    )
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["mechanism_gates"]["ictpd"]["pass"] is True

    # declared gate pass False always fails
    diag["epochs"]["10"]["ictpd"]["mechanism_gate"]["pass"] = False
    diag["epochs"]["10"]["ictpd"]["mechanism_gate"]["reasons"] = ["module gate failed"]
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["mechanism_gates"]["ictpd"]["pass"] is False
    assert any("module gate failed" in x for x in res["mechanism_gates"]["ictpd"]["reasons"])


def test_e3_mechanism_gate_diagnostics(tmp_path):
    r = _run_dict(tmp_path, "E3")
    out_dir = tmp_path / "out"
    ckpt = Path(r["best_checkpoint"])
    ckpt_sha = r["best_checkpoint_sha256"]

    def run_gate(values, declared=True):
        diag = _diag_doc(
            r["run"],
            "SYSU-CD-256",
            ckpt,
            ckpt_sha,
            10,
            arm="E3",
            ecsr_gate={"values": values, "pass": declared, "reasons": [] if declared else ["declared fail"]},
            config_sha=r["config_sha256"],
        )
        _write_json(out_dir / "diagnostics_val_best.json", diag)
        return sv.validate_diagnostics_file(r, "best")["mechanism_gates"]["ecsr"]

    base = {
        "raw_precision": 0.90,
        "net_gain": 1,
        "fg_damage_rate": 0.005,
        "bg_damage_rate": 0.005,
        "structural_coverage": 0.05,
    }
    gate = run_gate(base)
    assert gate["pass"] is True, gate["reasons"]
    assert gate["metrics"]["raw_precision"] == 0.90
    assert gate["metrics"]["structural_coverage"] == 0.05

    for key, bad in (
        ("raw_precision", 0.899),
        ("net_gain", 0),
        ("fg_damage_rate", 0.006),
        ("bg_damage_rate", 0.006),
        ("structural_coverage", 0.049),
    ):
        gate = run_gate(dict(base, **{key: bad}))
        assert gate["pass"] is False, (key, gate)
        assert gate["reasons"], (key, gate)
    assert run_gate(base, declared=False)["pass"] is False


def test_diagnostics_validation_rejects_stubs_bad_split_and_mismatch(tmp_path):
    r = _run_dict(tmp_path, "I3")
    out_dir = tmp_path / "out"
    ckpt = Path(r["best_checkpoint"])
    ckpt_sha = r["best_checkpoint_sha256"]

    # 692B-style error stub
    _write_json(out_dir / "diagnostics_val_best.json", {
        "version": "run2-diagnose-v1",
        "round": "Run2",
        "run": r["run"],
        "dataset": "SYSU-CD-256",
        "split": "val",
        "epoch": None,
        "num_images": 0,
        "errors": ["config.json not found"],
    })
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "invalid"
    assert any("stub" in e for e in res["errors"])
    assert res["mechanism_gates"]["ictpd"]["pass"] is False

    # split=test is never accepted
    diag = _diag_doc(r["run"], "SYSU-CD-256", ckpt, ckpt_sha, 10, arm="I3", split="test", config_sha=r["config_sha256"])
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "invalid"
    assert any("split" in e for e in res["errors"])

    # missing expected epoch entry
    diag = _diag_doc(r["run"], "SYSU-CD-256", ckpt, ckpt_sha, 30, arm="I3", config_sha=r["config_sha256"])
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "invalid"
    assert any("epoch" in e.lower() for e in res["errors"])

    # subset fingerprint must be recorded (64-hex)
    diag = _diag_doc(r["run"], "SYSU-CD-256", ckpt, ckpt_sha, 10, arm="I3", config_sha=r["config_sha256"])
    diag["epochs"]["10"]["subset"]["fingerprint"] = "not-a-digest"
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "invalid"
    assert any("fingerprint" in e for e in res["errors"])

    # config impl_version / mode mismatch vs arm
    diag = _diag_doc(r["run"], "SYSU-CD-256", ckpt, ckpt_sha, 10, arm="I3", config_sha=r["config_sha256"])
    diag["config"]["impl_version"] = "run2-pulse-1"
    _write_json(out_dir / "diagnostics_val_best.json", diag)
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "invalid"
    assert any("impl_version" in e for e in res["errors"])

    # missing diagnostics file -> status missing, gate not passed
    (out_dir / "diagnostics_val_best.json").unlink()
    res = sv.validate_diagnostics_file(r, "best")
    assert res["status"] == "missing"
    assert res["mechanism_gates"]["ictpd"]["pass"] is False


# ---------------------------------------------------------------------------
# diagnose_v3 subset determinism, split guards, identity validation
# ---------------------------------------------------------------------------


def test_diagnose_v3_subset_determinism_and_fingerprint():
    names = [f"img_{i:04d}.png" for i in range(400)]
    ids_a, fp_a = dv3.select_subset_names(names, 256, 42)
    ids_b, fp_b = dv3.select_subset_names(list(reversed(names)), 256, 42)
    assert ids_a == ids_b and fp_a == fp_b
    assert len(ids_a) == 256 and len(set(ids_a)) == 256
    assert len(fp_a) == 64 and all(c in "0123456789abcdef" for c in fp_a)
    assert set(ids_a) <= set(names)
    assert ids_a == sorted(ids_a)
    # seed changes the subset
    ids_c, fp_c = dv3.select_subset_names(names, 256, 43)
    assert ids_c != ids_a and fp_c != fp_a
    # deterministic full-val fingerprint
    assert dv3.full_val_fingerprint(names) == dv3.full_val_fingerprint(names)
    assert len(dv3.full_val_fingerprint(names)) == 64
    # invalid subset requests are refused (no fabricated subsets)
    with pytest.raises(dv3.ToolError):
        dv3.select_subset_names(names, 401, 42)
    with pytest.raises(dv3.ToolError):
        dv3.select_subset_names(names + [names[0]], 10, 42)
    with pytest.raises(dv3.ToolError):
        dv3.select_subset_names(names, 0, 42)


def test_diagnose_v3_rejects_test_and_train_splits(tmp_path):
    with pytest.raises(SystemExit):
        dv3.parse_args([
            "--checkpoint", "x.pth", "--dataset", "SYSU-CD", "--run", "Run3_I3_sysu_seed42_strict",
            "--split", "test", "--output", "o.json",
        ])
    with pytest.raises(SystemExit):
        dv3.parse_args([
            "--checkpoint", "x.pth", "--dataset", "SYSU-CD", "--run", "Run3_I3_sysu_seed42_strict",
            "--split", "train", "--output", "o.json",
        ])
    args = dv3.parse_args([
        "--checkpoint", "x.pth", "--dataset", "SYSU-CD", "--run", "Run3_I3_sysu_seed42_strict",
        "--split", "val", "--output", "o.json",
    ])
    assert args.split == "val" and args.epochs == "10,30,59" and args.subset == 256
    assert args.full_epoch == 59 and args.seed == 42

    base = dict(
        dataset="SYSU-CD", split="test", subset_seed=42, subset=256, epochs="10,30,59",
        full_epoch=59, allow_test_split=False,
    )
    res, code = dv3.run_diagnostics(SimpleNamespace(**base))
    assert code == 1 and res["errors"] and "split must be 'val'" in res["errors"][0]
    res, code = dv3.run_diagnostics(SimpleNamespace(**dict(base, split="val", allow_test_split=True)))
    assert code == 1 and any("allow-test-split" in e for e in res["errors"])


def _valid_run3_cfg():
    return {
        "version": "v1_tier",
        "protocol": "strict",
        "run": "Run3_I3_sysu_seed42_strict",
        "dataset": "SYSU-CD-256",
        "seed": 42,
        "epochs": 200,
        "world_size": 1,
        "tfm_mode": "diff_mean",
        "impl_version": "run3-router-1",
        "router_mode": "v3",
        "ictpd_mode": "v3_full",
        "ecsr_mode": "off",
        "innovation_policy": "pulse",
        "ictpd_bank_sha": "e" * 64,
        "limit_train": 0,
        "limit_test": 0,
        "split_fingerprints": {
            "train": {"sha256": "1" * 64, "lines": 100},
            "val": {"sha256": "2" * 64, "lines": 300},
            "test": {"sha256": "3" * 64, "lines": 50},
        },
    }


def _valid_ckpt_args():
    return {
        "dataset": "SYSU-CD",
        "run": "Run3_I3_sysu_seed42_strict",
        "seed": 42,
        "protocol": "strict",
        "tfm_mode": "diff_mean",
        "impl_version": "run3-router-1",
        "router_mode": "v3",
        "ictpd_mode": "v3_full",
        "ecsr_mode": "off",
    }


def test_diagnose_v3_checkpoint_identity(tmp_path):
    expected = {"run": "Run3_I3_sysu_seed42_strict", "dataset": "SYSU-CD", "split": "val", "epochs": 200}
    errors, warnings, info = dv3.validate_checkpoint_identity(_valid_run3_cfg(), _valid_ckpt_args(), expected)
    assert errors == [], errors
    assert info["val_lines"] == 300
    assert info["modes"] == {"router_mode": "v3", "ictpd_mode": "v3_full", "ecsr_mode": "off"}

    # checkpoint args run mismatch
    bad = _valid_ckpt_args(); bad["run"] = "Run3_E3_sysu_seed42_strict"
    errors, _, _ = dv3.validate_checkpoint_identity(_valid_run3_cfg(), bad, expected)
    assert errors
    # config protocol mismatch
    cfg = _valid_run3_cfg(); cfg["protocol"] = "test-as-val"
    errors, _, _ = dv3.validate_checkpoint_identity(cfg, _valid_ckpt_args(), expected)
    assert any("protocol" in e for e in errors)
    # wrong impl_version (Run2 config)
    cfg = _valid_run3_cfg(); cfg["impl_version"] = "run2-pulse-1"
    errors, _, _ = dv3.validate_checkpoint_identity(cfg, _valid_ckpt_args(), expected)
    assert any("impl_version" in e for e in errors)
    # v3 ictpd mode without router
    cfg = _valid_run3_cfg(); cfg["router_mode"] = "off"
    errors, _, _ = dv3.validate_checkpoint_identity(cfg, _valid_ckpt_args(), expected)
    assert any("router" in e for e in errors)
    # missing checkpoint mode key
    bad = _valid_ckpt_args(); bad.pop("router_mode")
    errors, _, _ = dv3.validate_checkpoint_identity(_valid_run3_cfg(), bad, expected)
    assert any("router_mode" in e for e in errors)
    # split=test rejected even if called programmatically
    errors, _, _ = dv3.validate_checkpoint_identity(
        _valid_run3_cfg(), _valid_ckpt_args(), dict(expected, split="test")
    )
    assert any("split 'val'" in e for e in errors)
    # malformed config json / malformed checkpoint payload
    cfg_path = tmp_path / "bad_cfg.json"
    cfg_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(dv3.ToolError):
        dv3.load_json_file(cfg_path)
    stub_ckpt = tmp_path / "stub.pth"
    stub_ckpt.write_text('{"version": "run3-diagnostics-1", "errors": ["failed"]}', encoding="utf-8")
    with pytest.raises(dv3.ToolError) as exc:
        dv3.load_checkpoint_payload(stub_ckpt)
    assert "JSON" in str(exc.value)
    empty_ckpt = tmp_path / "empty.pth"
    empty_ckpt.write_bytes(b"")
    with pytest.raises(dv3.ToolError) as exc:
        dv3.load_checkpoint_payload(empty_ckpt)
    assert "empty" in str(exc.value)


# ---------------------------------------------------------------------------
# Freeze manifest / deploy budget checks
# ---------------------------------------------------------------------------


def test_freeze_manifest_schema_and_identity(tmp_path):
    run = "Run3_I3_sysu_seed42_strict"
    sha = "a" * 64
    manifest = {
        "round": "Run3",
        "status": "frozen",
        "protocol": "strict",
        "impl_version": "run3-router-1",
        "checkpoints": [
            {
                "run": run,
                "arm": "I3",
                "dataset_key": "sysu",
                "canonical": "SYSU-CD-256",
                "seed": 42,
                "checkpoint": "/tmp/ckpt.pth",
                "checkpoint_sha256": sha,
                "router_mode": "v3",
            }
        ],
    }
    path = _write_json(tmp_path / "Run3_freeze.json", manifest)
    loaded = bf.load_manifest(str(path))
    entry = bf.find_manifest_entry(loaded, run)
    parsed, got_sha = bf.validate_entry_identity(entry, run, "sysu", "SYSU-CD-256")
    assert parsed["arm"] == "I3" and got_sha == sha
    with pytest.raises(bf.sv.ToolError):
        bf.validate_entry_identity(entry, run, "sysu", "LEVIR-CD-256")
    with pytest.raises(bf.sv.ToolError):
        bf.validate_entry_identity(entry, run, "levir", "LEVIR-CD-256")
    bad = dict(entry, arm="E3")
    with pytest.raises(bf.sv.ToolError):
        bf.validate_entry_identity(bad, run, "sysu", "SYSU-CD-256")
    bad = dict(entry, seed=43)
    with pytest.raises(bf.sv.ToolError):
        bf.validate_entry_identity(bad, run, "sysu", "SYSU-CD-256")

    # Wrong round / non-frozen status / non-Run3 run names are rejected.
    _write_json(path, dict(manifest, round="Run2"))
    with pytest.raises(bf.sv.ToolError):
        bf.load_manifest(str(path))
    _write_json(path, dict(manifest, status="draft"))
    with pytest.raises(bf.sv.ToolError):
        bf.load_manifest(str(path))
    _write_json(path, dict(manifest, checkpoints=[dict(manifest["checkpoints"][0], run="Run2_I2_sysu_seed42_strict")]))
    with pytest.raises(bf.sv.ToolError):
        bf.load_manifest(str(path))
    with pytest.raises(bf.sv.ToolError):
        bf.load_manifest(str(tmp_path / "missing.json"))


def test_freeze_deploy_budget_checks():
    # B/E3 family (router off): exact C1 deploy complexity.
    errors = []
    info = {}
    r = {
        "arm": "B",
        "complexity": {"deploy_params_m": 2.894018, "flops_g": 1.062109184, "train_params_m": 2.90},
        "params_m": 2.894018,
        "flops_g": 1.062109184,
    }
    bf.validate_deploy_budget(r, {"router_mode": "off"}, errors, info)
    assert errors == []
    assert info["deploy_budget"]["router_params"] == 0
    assert info["deploy_budget"]["deploy_params_m"] == 2.894018

    # Router-on family includes the router params (2.902276M) and is inside the FLOPs window.
    errors = []
    info = {}
    flops = (bf.FLOP_WINDOW_LOW + bf.FLOP_WINDOW_HIGH) / 2.0
    r = {
        "arm": "I3",
        "complexity": {"deploy_params_m": bf.EXPECTED_ROUTER_PARAMS_M, "flops_g": flops, "train_params_m": 2.91},
        "params_m": bf.EXPECTED_ROUTER_PARAMS_M,
        "flops_g": flops,
    }
    bf.validate_deploy_budget(r, {"router_mode": "v3"}, errors, info)
    assert errors == []
    assert info["deploy_budget"]["router_params"] == bf.EXPECTED_ROUTER_PARAMS
    assert bf.EXPECTED_ROUTER_PARAMS_M == pytest.approx(2.894018 + 8258 / 1e6, abs=1e-9)

    # Router-on run claiming C1 params/flops fails (no silent router drop).
    errors = []
    r["complexity"]["deploy_params_m"] = 2.894018
    r["complexity"]["flops_g"] = 1.062109184
    r["params_m"] = 2.894018
    r["flops_g"] = 1.062109184
    bf.validate_deploy_budget(r, {"router_mode": "v3"}, errors, {})
    assert any("deploy_params_m" in e for e in errors)
    assert any("flops_g" in e for e in errors)

    # Router-off run claiming router-on params fails.
    errors = []
    r = {
        "arm": "B",
        "complexity": {"deploy_params_m": bf.EXPECTED_ROUTER_PARAMS_M, "flops_g": flops, "train_params_m": 2.91},
    }
    bf.validate_deploy_budget(r, {"router_mode": "off"}, errors, {})
    assert any("expected" in e for e in errors)

    # FLOPs outside the router-on window fails.
    errors = []
    bf._check_budget_values(True, bf.EXPECTED_ROUTER_PARAMS_M, bf.FLOP_WINDOW_HIGH * 1.01, "x", errors)
    assert errors
    errors = []
    bf._check_budget_values(False, 2.894018, 1.062109184, "x", errors)
    assert errors == []


def test_build_v3_freeze_refuses_unapproved_plan(tmp_path):
    plan = {
        "round": "Run3",
        "protocol": "strict",
        "stages": {
            "screen": {"approved": True, "runs": [], "evidence": []},
            "controls": {"approved": False, "runs": [], "evidence": []},
            "seeds": {"approved": False, "runs": [], "evidence": []},
            "joint": {"approved": False, "runs": [], "evidence": []},
            "cross": {"approved": False, "runs": [], "evidence": []},
        },
        "freeze": {"approved": False, "runs": [], "evidence": []},
    }
    plan_path = _write_json(tmp_path / "Run3_plan.json", plan)
    args = SimpleNamespace(
        plan=str(plan_path),
        manifest=str(tmp_path / "Run3_freeze.json"),
        output_root=str(tmp_path / "outputs"),
        ckpt_root=str(tmp_path / "ckpts"),
        data_root=str(tmp_path / "data"),
        report_dir=str(tmp_path / "reports"),
        apply=False,
    )
    with pytest.raises(sv.ToolError) as exc:
        bf.cmd_freeze(args)
    assert "approved must be true" in str(exc.value)
    plan["freeze"] = {"approved": True, "runs": [], "evidence": []}
    _write_json(plan_path, plan)
    with pytest.raises(sv.ToolError) as exc:
        bf.cmd_freeze(args)
    assert "evidence" in str(exc.value)


# ---------------------------------------------------------------------------
# diagnose_v2 validation enhancement
# ---------------------------------------------------------------------------


def test_diagnose_v2_validate_existing_flags_stub(tmp_path):
    # The 692-byte failure stub has round/version/run/dataset/epoch/errors but no main/subset.
    stub = {
        "version": "run2-diagnose-v1",
        "round": "Run2",
        "run": "Run2_B_sysu_seed42_strict",
        "dataset": "SYSU-CD-256",
        "seed": None,
        "epoch": None,
        "split": "val",
        "num_images": 0,
        "errors": ["config.json not found next to checkpoint"],
    }
    errors, warnings = dv2.validate_diagnostics_document(stub)
    assert any("errors non-empty" in e for e in errors)
    assert any("stub" in e for e in errors)
    assert any("epoch" in e for e in errors)
    assert any("subset" in e.lower() for e in errors)

    out = _write_json(tmp_path / "diagnostics_val_best.json", stub)
    expected = {
        "run": "Run2_B_sysu_seed42_strict",
        "dataset": "SYSU-CD-256",
        "seed": 42,
        "protocol": "strict",
        "tfm_mode": "diff_mean",
        "impl_version": "run2-pulse-1",
        "epoch": 10,
        "val_lines": 300,
    }
    errors, warnings = dv2.validate_diagnostics_document(stub, expected)
    assert any("config.json not found" in e for e in errors)

    # Epoch absent from the document is flagged when an expected epoch is provided.
    doc = {
        "version": "run2-diagnose-v1",
        "round": "Run2",
        "run": "Run2_B_sysu_seed42_strict",
        "dataset": "SYSU-CD-256",
        "split": "val",
        "epoch": 30,
        "num_images": 300,
        "args": {
            "run": "Run2_B_sysu_seed42_strict",
            "dataset": "SYSU-CD-256",
            "seed": 42,
            "protocol": "strict",
            "tfm_mode": "diff_mean",
            "impl_version": "run2-pulse-1",
        },
        "subset": {"mode": "full_val", "size": 300, "fingerprint": "f" * 64, "seed": 42},
        "errors": [],
        "main": {"metrics": {"recall": 0.8, "precision": 0.8, "oa": 0.9, "f1": 0.8, "iou": 0.68, "kappa": 0.7}},
        "ictpd": {"available": False},
        "ecsr": {"available": False},
    }
    errors, warnings = dv2.validate_diagnostics_document(doc, expected)
    assert any("epoch" in e for e in errors)

    # CLI --validate-existing on the stub returns exit code 1.
    rc = dv2.main(["--validate-existing", str(out)])
    assert rc == 1


# ---------------------------------------------------------------------------
# collect_metrics Run3 parser
# ---------------------------------------------------------------------------


def test_collect_metrics_run3_parser(tmp_path):
    run = "Run3_I3_sysu_seed42_strict"
    ds_dir = tmp_path / "v1_tier" / run / "SYSU-CD-256"
    ds_dir.mkdir(parents=True)
    log = ds_dir / "train_log.csv"
    header = ["epoch", "loss", "f1", "iou", "recall", "precision", "oa", "kappa", "protocol", "eval_split"]
    rows = [
        [0, "0.50", "0.75", "0.60", "0.70", "0.81", "0.88", "0.72", "strict", "val"],
        [1, "0.40", "0.8125", "0.6849", "0.78", "0.85", "0.90", "0.78", "strict", "val"],
    ]
    with log.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    parsed = cm.parse_log(log)
    assert parsed["best_epoch"] == 1
    assert parsed["f1"] == pytest.approx(0.8125)
    assert parsed["protocol"] == "strict" and parsed["eval_split"] == "val"

    cfg = {
        "version": "v1_tier",
        "run": run,
        "seed": 42,
        "dataset": "SYSU-CD-256",
        "protocol": "strict",
        "epochs": 200,
        "impl_version": "run3-router-1",
        "router_mode": "v3",
        "ictpd_mode": "v3_full",
        "ecsr_mode": "off",
    }
    summary = {"run": run, "protocol": "strict", "best_f1": 0.8125}
    _write_json(ds_dir / "summary.json", summary)
    comp = {"deploy_params_m": 2.902276, "train_params_m": 2.91, "flops_g": 1.066, "input_size": 256}
    _write_json(ds_dir / "config.json", cfg)
    _write_json(ds_dir / "complexity.json", comp)
    rec = cm.build_record(ds_dir, log, parsed, cfg, comp)
    assert rec["Version"] == "v1_tier"
    assert rec["Run"] == run
    assert rec["Protocol"] == "strict-val"
    assert rec["F1"] == pytest.approx(0.8125, abs=1e-4)
    assert rec["Params 部署(M)"] == pytest.approx(2.9023, abs=1e-4)
    assert "Run3 arm=I3" in rec["备注"]
    assert "impl=run3-router-1" in rec["备注"]
    assert "router=v3" in rec["备注"]
    assert "ictpd=v3_full" in rec["备注"]
    assert "ecsr=off" in rec["备注"]
    assert "final test pending" in rec["备注"]

    # collect() picks up the strict-val row for v1_tier
    records = cm.collect(tmp_path, "v1_tier")
    assert [r["Run"] for r in records] == [run]

    # Non-Run3 run names keep the old behavior (no Run3 metadata).
    assert cm._run3_meta("v1_tier", "Run2_I2_sysu_seed42_strict") is None
    assert cm._run3_meta("v0_baseline", run) is None

    # Invalid Run3 identity is rejected before reaching the metrics table.
    bad_cfg = dict(cfg, impl_version="run2-pulse-1")
    with pytest.raises(RuntimeError):
        cm.build_record(ds_dir, log, parsed, bad_cfg, comp)
    bad_summary = dict(summary, best_f1=0.99)
    _write_json(ds_dir / "summary.json", bad_summary)
    with pytest.raises(RuntimeError):
        cm.build_record(ds_dir, log, parsed, cfg, comp)
    bad_cfg = dict(cfg, seed=43)
    with pytest.raises(RuntimeError):
        cm.build_record(ds_dir, log, parsed, bad_cfg, comp)
