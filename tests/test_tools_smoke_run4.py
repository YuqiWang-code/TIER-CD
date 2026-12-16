#!/usr/bin/env python3
"""CPU-only tests for tools/smoke_run4.py (Run4 smoke checker).

Covers GPU 1 policy refusals, plan/asset gate, script LF/BOM/syntax checks, common.sh
arm-table parsing, train.py CLI argv validation (all 10 arms + negative cases),
model/complexity checks on CPU, GPU1 preflight parsing/failure paths, dataset layout
detection, synthetic train-smoke output validation, and an end-to-end CPU smoke run
with ``--skip-train``.  No GPU, server datasets, or checkpoints are required.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import smoke_run4 as sr  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ctx(tmp_path: Path, **overrides) -> sr.SmokeContext:
    kwargs = dict(
        project_root=REPO_ROOT,
        output_root=tmp_path / "out",
        ckpt_root=tmp_path / "ckpt",
        data_root=tmp_path / "data",
        device="cpu",
        gpu=1,
        min_free_mib=12000,
        skip_train=True,
        keep=False,
        smoke_dir=tmp_path / "smoke",
        plan_path=REPO_ROOT / sr.PLAN_REL,
    )
    kwargs.update(overrides)
    return sr.SmokeContext(**kwargs)


def _flag_value(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def _write_synthetic_train_outputs(run_dir: Path, arm: str) -> None:
    cfg = sr.EXPECTED_ARM_TABLE[arm]
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": "SYSU-CD-256",
        "version": "v1_tier",
        "run": f"Smoke_Run4_{arm}",
        "protocol": "strict",
        "eval_split": "val",
        "seed": 42,
        "epochs": 1,
        "batch_size": 2,
        "limit_train": 3,
        "limit_test": 1,
        "workers": 0,
        "eval_workers": 0,
        "impl_version": "run4-router-1",
        "impl_version_num": 4,
        "router_mode": cfg["router"],
        "ictpd_mode": cfg["ictpd"],
        "ecsr_mode": cfg["ecsr"],
        "ictpd_bank_sha": sr.BANK_SHA if cfg["bank"] else "",
        "ictpd_v4_stats_sha": sr.STATS_SHA if cfg["stats"] else "",
        "innovation": {**sr.expected_innovation(cfg), "impl_version": "run4-router-1"},
        "ictpd_bank": {"sha256": sr.BANK_SHA} if cfg["bank"] else None,
        "ictpd_v4_center_stats": {"sha256": sr.STATS_SHA} if cfg["stats"] else None,
    }
    params = sr.ROUTER_DEPLOY_PARAMS if cfg["router"] == "v3" else sr.BASE_DEPLOY_PARAMS
    flops = sr.ROUTER_DEPLOY_FLOPS_G if cfg["router"] == "v3" else sr.BASE_DEPLOY_FLOPS_G
    summary = {
        "dataset": "SYSU-CD-256",
        "run": f"Smoke_Run4_{arm}",
        "protocol": "strict",
        "eval_split": "val",
        "seed": 42,
        "epochs": 1,
        "impl_version": "run4-router-1",
        "router_mode": cfg["router"],
        "params_m": params / 1e6,
        "flops_g": flops,
        "innovation": sr.expected_innovation(cfg),
        "ictpd_bank": {"sha256": sr.BANK_SHA} if cfg["bank"] else None,
        "ictpd_v4_center_stats": {"sha256": sr.STATS_SHA} if cfg["stats"] else None,
        "finished": "2026-12-16 17:00:00",
    }
    entry = {
        "epoch": 0,
        "innovation_policy": "pulse",
        "innovation_ramp": 0.0,
        "i_weight_eff": 0.0,
        "e_weight_eff": 0.0,
        "main_loss": 0.5,
        "total_loss": 0.5,
    }
    if cfg["ictpd"].startswith("v4_"):
        entry["i4_teacher"] = 0.1
    if cfg["ecsr"].startswith("v4_"):
        entry["e4_student"] = 0.1
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "innovation_stats.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# GPU policy
# ---------------------------------------------------------------------------


def test_gpu_flag_refuses_non_gpu1(tmp_path):
    for gpu in (0, 2, -1):
        out = tmp_path / f"out_{gpu}"
        with pytest.raises(SystemExit) as exc:
            sr.main(["--gpu", str(gpu), "--device", "cpu", "--skip-train", "--output-root", str(out)])
        assert exc.value.code == 2
        assert not out.exists(), "--gpu refusal must happen before creating output directories"
        assert sr.build_parser().parse_args(["--gpu", "1"]).gpu == 1


def test_env_cuda_visible_devices_refuses_gpu0(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit) as exc:
        sr.main([
            "--gpu", "1", "--device", "cpu", "--skip-train",
            "--output-root", str(tmp_path / "out"),
        ])
    assert exc.value.code == 2
    assert not (tmp_path / "out").exists()

    for raw in ("0", "0,1", "1,2", "2", "-1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", raw)
        with pytest.raises(SystemExit) as err:
            sr.configure_device("cpu")
        assert err.value.code == 2


def test_configure_device_auto_and_explicit(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert sr.configure_device("auto") == "cpu"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") is None

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert sr.configure_device("auto") == "cpu"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert sr.configure_device("cpu") == "cpu"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert sr.configure_device("cuda") == "cuda"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    device = sr.configure_device("auto")
    assert device in ("cpu", "cuda")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ("1" if device == "cuda" else "")


# ---------------------------------------------------------------------------
# Scripts / bytes
# ---------------------------------------------------------------------------


def test_script_lf_bom_and_queue_checks(tmp_path):
    good = b"#!/usr/bin/env bash\nset -euo pipefail\necho hi\n"
    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    target = script_dir / "common.sh"
    target.write_bytes(good)
    names = ("common.sh",)
    assert sr.script_lf_bom_problems(script_dir, names) == []

    target.write_bytes(b"\xef\xbb\xbf" + good)
    probs = sr.script_lf_bom_problems(script_dir, names)
    assert any("BOM" in p for p in probs)

    target.write_bytes(good.replace(b"\n", b"\r\n"))
    probs = sr.script_lf_bom_problems(script_dir, names)
    assert any("CR" in p for p in probs)

    target.write_bytes(b"echo missing shebang\n")
    probs = sr.script_lf_bom_problems(script_dir, names)
    assert any("shebang" in p for p in probs)
    assert any("set -euo pipefail" in p for p in probs)

    target.unlink()
    probs = sr.script_lf_bom_problems(script_dir, names)
    assert any("missing" in p for p in probs)

    queue = tmp_path / "queue_run4.py"
    queue.write_bytes(b"#!/usr/bin/env python3\nx = 1\n")
    assert sr.queue_tool_problems(queue) == []
    queue.write_bytes(b"#!/usr/bin/env python3\ndef broken(:\n")
    probs = sr.queue_tool_problems(queue)
    assert any("syntax" in p for p in probs)
    queue.write_bytes(b"\xef\xbb\xbfx = 1\r\n")
    probs = sr.queue_tool_problems(queue)
    assert any("BOM" in p for p in probs)
    assert any("CR" in p for p in probs)

    readme = tmp_path / "README.md"
    readme.write_bytes(b"# Run4\n")
    assert sr.readme_problems(readme) == []
    readme.write_bytes(b"# Run4\r\n")
    assert any("CR" in p for p in sr.readme_problems(readme))


def test_check_scripts_on_repo(ctx=None):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        context = _ctx(Path(tmp))
        detail = sr.check_scripts(context, sr.require)
    assert "7 scripts" in detail
    assert "queue_run4.py compiles" in detail
    assert "README LF ok" in detail


# ---------------------------------------------------------------------------
# Arm table / plan gate
# ---------------------------------------------------------------------------


def test_load_arm_table_parses_common_sh(tmp_path):
    table = sr.load_arm_table(REPO_ROOT / sr.SCRIPTS_REL / "common.sh")
    assert table == sr.EXPECTED_ARM_TABLE
    assert table["I4"] == {
        "router": "v3", "ictpd": "v4_full", "ecsr": "off", "bank": True, "stats": True,
    }
    assert table["I4_SIGN"]["bank"] is False
    assert tuple(table) == (
        "B", "A", "I4", "E4_POINT", "E4", "I4_SIGN", "I4_NOINTERV", "E4_PAIR", "A_E4", "I4_E4",
    )

    bad = tmp_path / "common.sh"
    bad.write_text("#!/usr/bin/env bash\nset -euo pipefail\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sr.load_arm_table(bad)

    broken = tmp_path / "broken.sh"
    broken.write_text(
        'arm_config() {\n  case "$arm" in\n    B)\n      ROUTER=off\n      ;;\n  esac\n}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sr.load_arm_table(broken)


def test_plan_gate_real_and_tampered(tmp_path):
    ctx = _ctx(tmp_path)
    detail = sr.check_plan_gate(ctx, sr.require)
    assert "arms=['B', 'A', 'I4', 'E4_POINT', 'E4']" in detail
    digest = hashlib.sha256((REPO_ROOT / sr.PLAN_REL).read_bytes()).hexdigest()
    assert ctx.plan_sha == digest
    assert ctx.plan["gpu"] == 1

    original = json.loads((REPO_ROOT / sr.PLAN_REL).read_text(encoding="utf-8"))

    def tampered(mutate) -> Path:
        plan = json.loads(json.dumps(original))
        mutate(plan)
        path = tmp_path / "tampered_plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        return path

    def check_fails(mutate, needle: str) -> None:
        path = tampered(mutate)
        c = _ctx(tmp_path, plan_path=path)
        with pytest.raises(AssertionError, match=needle):
            sr.check_plan_gate(c, sr.require)

    check_fails(lambda p: p.__setitem__("gpu", 0), "gpu")
    check_fails(lambda p: p["stages"]["screen"].__setitem__("approved", False), "approved")
    check_fails(lambda p: p["stages"]["screen"]["arms"].reverse(), "arms")
    check_fails(
        lambda p: p["assets"]["ictpd_bank"].__setitem__("sha256", "0" * 64), "bank sha"
    )
    check_fails(
        lambda p: p["assets"]["ictpd_v4_center_stats"].__setitem__("path", "/tmp/x.json"),
        "stats path",
    )
    check_fails(lambda p: p.__setitem__("schema", "run3-plan-1"), "schema")
    check_fails(lambda p: p["schedule"].__setitem__("end", 61), "schedule.end")


# ---------------------------------------------------------------------------
# train.py CLI
# ---------------------------------------------------------------------------


def test_train_argv_composition_and_overrides(tmp_path):
    ctx = _ctx(tmp_path)
    b_argv = sr.train_argv(ctx, "B", sr.EXPECTED_ARM_TABLE["B"])
    assert "--smoke" not in b_argv
    assert "--limit-train" not in b_argv
    assert _flag_value(b_argv, "--run") == "Run4_B_sysu_seed42_strict"
    assert _flag_value(b_argv, "--epochs") == "200"
    assert _flag_value(b_argv, "--batch-size") == "16"
    assert _flag_value(b_argv, "--workers") == "8"
    assert _flag_value(b_argv, "--eval-workers") == "4"
    assert _flag_value(b_argv, "--eval-batch-size") == "8"
    assert _flag_value(b_argv, "--master-port") == "29701"
    assert _flag_value(b_argv, "--impl-version") == "4"
    assert _flag_value(b_argv, "--innovation-policy") == "pulse"
    assert _flag_value(b_argv, "--router-mode") == "off"
    assert _flag_value(b_argv, "--ictpd-student-start") == "5"
    assert "--ictpd-bank" not in b_argv and "--ictpd-v4-stats" not in b_argv

    i4_argv = sr.train_argv(ctx, "I4", sr.EXPECTED_ARM_TABLE["I4"])
    assert _flag_value(i4_argv, "--router-mode") == "v3"
    assert _flag_value(i4_argv, "--ictpd-mode") == "v4_full"
    assert _flag_value(i4_argv, "--ictpd-student-start") == "6"
    assert _flag_value(i4_argv, "--ictpd-bank-sha") == sr.BANK_SHA
    assert _flag_value(i4_argv, "--ictpd-v4-stats-sha") == sr.STATS_SHA
    assert _flag_value(i4_argv, "--ictpd-bank").endswith("ictpd_bank_k16.pth")
    assert _flag_value(i4_argv, "--ictpd-v4-stats").endswith("ictpd_v4_center_stats.json")

    e4_argv = sr.train_argv(ctx, "E4", sr.EXPECTED_ARM_TABLE["E4"])
    assert _flag_value(e4_argv, "--ecsr-mode") == "v4_full"
    assert _flag_value(e4_argv, "--ecsr-student-start") == "5"
    assert _flag_value(e4_argv, "--ictpd-student-start") == "5"
    assert "--ictpd-bank" not in e4_argv

    smoke = sr.train_argv(
        ctx, "I4", sr.EXPECTED_ARM_TABLE["I4"], smoke=True,
        output_root=tmp_path / "smoke_out", ckpt_root=tmp_path / "smoke_ckpt",
    )
    assert "--smoke" not in smoke
    assert _flag_value(smoke, "--run") == "Smoke_Run4_I4"
    assert _flag_value(smoke, "--epochs") == "1"
    assert _flag_value(smoke, "--batch-size") == "2"
    assert _flag_value(smoke, "--limit-train") == "3"
    assert _flag_value(smoke, "--limit-test") == "1"
    assert _flag_value(smoke, "--workers") == "0"
    assert _flag_value(smoke, "--eval-workers") == "0"
    assert _flag_value(smoke, "--eval-batch-size") == "2"
    assert _flag_value(smoke, "--resume") == "none"
    assert _flag_value(smoke, "--output-root") == str(tmp_path / "smoke_out")
    assert _flag_value(smoke, "--ckpt-root") == str(tmp_path / "smoke_ckpt")
    # Read-only assets still come from ctx.ckpt_root.
    assert str(tmp_path / "ckpt") in _flag_value(smoke, "--ictpd-bank")

    assert sr.override_flag(b_argv, "--epochs", None) == [
        tok for idx, tok in enumerate(b_argv)
        if not (tok == "--epochs" or (idx > 0 and b_argv[idx - 1] == "--epochs"))
    ]
    changed = sr.override_flag(b_argv, "--epochs", "201")
    assert _flag_value(changed, "--epochs") == "201"
    changed2 = sr.override_flags(i4_argv, {"--ictpd-bank": None, "--ictpd-bank-sha": None})
    assert "--ictpd-bank" not in changed2 and "--ictpd-bank-sha" not in changed2
    added = sr.override_flag(b_argv, "--limit-train", "3")
    assert _flag_value(added, "--limit-train") == "3"


def test_train_cli_validation_all_arms_and_negatives(tmp_path):
    ctx = _ctx(tmp_path)
    detail = sr.check_cli_args(ctx, sr.require)
    assert "validated 10 arms + 4 smoke CLIs + 10 negative cases" in detail
    assert ctx.arm_table == sr.EXPECTED_ARM_TABLE

    train = sr._import_train(REPO_ROOT)
    accept = sr.train_argv(ctx, "B", sr.EXPECTED_ARM_TABLE["B"])
    with pytest.raises(AssertionError, match="expected models/train.py to reject"):
        sr._expect_rejected(train, accept, sr.require, "B arm")
    with pytest.raises(AssertionError, match="expected valid CLI"):
        bad = sr.train_argv(ctx, "B", sr.EXPECTED_ARM_TABLE["B"])
        bad = sr.override_flag(bad, "--router-mode", "v3")
        bad = sr.override_flag(bad, "--tfm-mode", "concat")
        sr._parse_validate(train, bad, sr.require, "bad B")


# ---------------------------------------------------------------------------
# Model/complexity
# ---------------------------------------------------------------------------


def test_model_complexity_cpu_all_screen_arms(tmp_path):
    ctx = _ctx(tmp_path)
    detail = sr.check_model_complexity(ctx, sr.require)
    assert "B: 2.894018M" in detail
    assert "E4: 2.894018M" in detail
    assert "E4_POINT: 2.894018M" in detail
    assert "A: 2.902276M" in detail
    assert "I4: 2.902276M" in detail


# ---------------------------------------------------------------------------
# GPU1 preflight / nvidia-smi parsing
# ---------------------------------------------------------------------------


def test_parse_nvidia_smi():
    rows = sr.parse_nvidia_smi("0, 100, 24576\n1, 2000.5, 24576\n\n")
    assert rows == {0: (100.0, 24576.0), 1: (2000.5, 24576.0)}
    with pytest.raises(ValueError):
        sr.parse_nvidia_smi("0, 100\n")
    with pytest.raises(ValueError):
        sr.parse_nvidia_smi("x, 100, 24576\n")


def test_gpu1_preflight_failure_paths(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, device="cpu")
    with pytest.raises(sr.CheckSkip):
        sr.check_gpu1_preflight(ctx, sr.require)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(sr, "find_nvidia_smi", lambda: "nvidia-smi")

    def fake_run_low_mem(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="0, 100, 24576\n1, 23000, 24576\n", stderr="")

    monkeypatch.setattr(sr.subprocess, "run", fake_run_low_mem)
    ctx_cuda = _ctx(tmp_path, device="cuda")
    with pytest.raises(AssertionError, match="GPU1 has 1576 MiB free"):
        sr.check_gpu1_preflight(ctx_cuda, sr.require)
    assert ctx_cuda.gpu_preflight_ok is False

    def fake_run_no_gpu1(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="0, 100, 24576\n", stderr="")

    monkeypatch.setattr(sr.subprocess, "run", fake_run_no_gpu1)
    with pytest.raises(AssertionError, match="GPU 1 not listed"):
        sr.check_gpu1_preflight(ctx_cuda, sr.require)

    def fake_run_bad(*args, **kwargs):
        return SimpleNamespace(returncode=9, stdout="", stderr="driver error")

    monkeypatch.setattr(sr.subprocess, "run", fake_run_bad)
    with pytest.raises(AssertionError, match="nvidia-smi failed rc=9"):
        sr.check_gpu1_preflight(ctx_cuda, sr.require)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(AssertionError, match="CUDA_VISIBLE_DEVICES"):
        sr.check_gpu1_preflight(ctx_cuda, sr.require)


# ---------------------------------------------------------------------------
# Dataset layout / train smoke skip + output validation
# ---------------------------------------------------------------------------


def test_dataset_layout_problems(tmp_path):
    root = tmp_path / "data"
    dataset = root / "SYSU-CD-256"
    assert sr.dataset_layout_problems(root)
    (dataset / "A").mkdir(parents=True)
    (dataset / "B").mkdir()
    (dataset / "label").mkdir()
    (dataset / "list").mkdir()
    (dataset / "list" / "train.txt").write_text("a\n", encoding="utf-8")
    probs = sr.dataset_layout_problems(root)
    assert any("val.txt" in p for p in probs)
    (dataset / "list" / "val.txt").write_text("b\n", encoding="utf-8")
    assert sr.dataset_layout_problems(root) == []
    (dataset / "list" / "val.txt").write_text("", encoding="utf-8")
    assert any("empty" in p for p in sr.dataset_layout_problems(root))

    split_root = tmp_path / "split_data"
    split_ds = split_root / "SYSU-CD-256"
    (split_ds / "train" / "T1").mkdir(parents=True)
    (split_ds / "val" / "T1").mkdir(parents=True)
    assert sr.dataset_layout_problems(split_root) == []


def test_train_smoke_skip_rules(tmp_path):
    skip_ctx = _ctx(tmp_path, skip_train=True)
    with pytest.raises(sr.CheckSkip, match="--skip-train"):
        sr.check_train_smoke(skip_ctx, sr.require)

    cpu_ctx = _ctx(tmp_path, skip_train=False, device="cpu")
    with pytest.raises(sr.CheckSkip, match="device=cpu"):
        sr.check_train_smoke(cpu_ctx, sr.require)

    cuda_ctx = _ctx(tmp_path, skip_train=False, device="cuda", gpu_preflight_ok=False)
    with pytest.raises(sr.CheckSkip, match="preflight"):
        sr.check_train_smoke(cuda_ctx, sr.require)


def test_verify_train_smoke_outputs_synthetic(tmp_path):
    for arm in sr.TRAIN_SMOKE_ARMS:
        run_dir = tmp_path / arm
        _write_synthetic_train_outputs(run_dir, arm)
        detail = sr.verify_train_smoke_outputs(
            arm, sr.EXPECTED_ARM_TABLE[arm], run_dir, sr.require,
        )
        assert "params=" in detail and "flops=" in detail

    # Missing finished timestamp.
    run_dir = tmp_path / "I4"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary.pop("finished")
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(AssertionError, match="finished"):
        sr.verify_train_smoke_outputs("I4", sr.EXPECTED_ARM_TABLE["I4"], run_dir, sr.require)

    # Test split must never appear.
    _write_synthetic_train_outputs(run_dir, "I4")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary["eval_split"] = "test"
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(AssertionError, match="eval_split"):
        sr.verify_train_smoke_outputs("I4", sr.EXPECTED_ARM_TABLE["I4"], run_dir, sr.require)

    # I4 must carry i4_* innovation fields and v4 stats provenance.
    _write_synthetic_train_outputs(run_dir, "I4")
    entry = {
        "epoch": 0, "innovation_policy": "pulse", "innovation_ramp": 0.0,
        "i_weight_eff": 0.0, "e_weight_eff": 0.0, "main_loss": 0.5, "total_loss": 0.5,
    }
    (run_dir / "innovation_stats.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="i4_"):
        sr.verify_train_smoke_outputs("I4", sr.EXPECTED_ARM_TABLE["I4"], run_dir, sr.require)

    _write_synthetic_train_outputs(run_dir, "E4")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config["ictpd_v4_center_stats"] = {"sha256": sr.STATS_SHA}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(AssertionError, match="ictpd_v4_center_stats"):
        sr.verify_train_smoke_outputs("E4", sr.EXPECTED_ARM_TABLE["E4"], run_dir, sr.require)


def test_check_train_smoke_dataset_failure_on_cuda(tmp_path):
    ctx = _ctx(tmp_path, skip_train=False, device="cuda", gpu_preflight_ok=True)
    with pytest.raises(AssertionError, match="dataset not ready"):
        sr.check_train_smoke(ctx, sr.require)


# ---------------------------------------------------------------------------
# End-to-end local CPU smoke (no training)
# ---------------------------------------------------------------------------


def test_main_cpu_skip_train_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    out = tmp_path / "out"
    rc = sr.main([
        "--device", "cpu", "--skip-train",
        "--output-root", str(out),
        "--data-root", str(tmp_path / "data"),
    ])
    assert rc == 0

    reports = list(out.glob("_smoke/v1_tier/Run4_*/smoke_report.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["schema"] == sr.REPORT_SCHEMA
    assert report["version"] == 1
    assert report["device"] == "cpu"
    assert report["gpu_flag"] == 1
    assert report["skip_train"] is True
    assert report["plan_sha256"] == hashlib.sha256(
        (REPO_ROOT / sr.PLAN_REL).read_bytes()
    ).hexdigest()

    names = [c["name"] for c in report["checks"]]
    assert names == ["scripts", "plan_gate", "train_cli", "gpu1_preflight", "model_complexity", "train_smoke"]
    by_name = {c["name"]: c for c in report["checks"]}
    for name in ("scripts", "plan_gate", "train_cli", "model_complexity"):
        assert by_name[name]["status"] == "passed", by_name[name]
        assert by_name[name]["required"] is True
    assert by_name["gpu1_preflight"]["status"] == "skipped"
    assert by_name["gpu1_preflight"]["required"] is False
    assert by_name["train_smoke"]["status"] == "skipped"
    assert by_name["train_smoke"]["required"] is False
    assert "--skip-train" in by_name["train_smoke"]["details"]
    assert report["summary"]["all_required_passed"] is True
    assert report["summary"]["failed"] == 0
    assert report["env"]["device"] == "cpu"
    assert report["env"]["cuda_visible_devices"] == ""

    for check in report["checks"]:
        assert set(check) == {"name", "status", "required", "seconds", "details"}
        assert check["status"] in ("passed", "failed", "skipped")
        assert "\n" not in check["details"]
