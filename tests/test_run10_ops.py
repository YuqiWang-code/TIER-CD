"""Run10 launch gates, C10 command lines, matched checkpoints and workbook input."""
import json
from pathlib import Path

import pytest

from models.metrics import metrics_from_counts
from tools import collect_metrics, queue_run10 as queue


def _plan():
    return queue.load_plan(queue.PLAN)


def _tasks(tmp_path, stage="main", **kwargs):
    return queue.build_tasks(_plan(), queue.PLAN, stage, queue.ROOT, tmp_path,
                             require_approved=False, ckpt_root=tmp_path / "ckpt", **kwargs)


def test_dry_run_never_launches_or_reuses_main_approval_for_raw(tmp_path, monkeypatch, capsys):
    plan = _plan()
    plan["gpu"] = 1
    for stage in ("main", "extension", "raw"):
        plan["stages"][stage]["approved"] = False
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("APPROVED", "1")
    args = ["--plan", str(path), "--output-root", str(tmp_path), "--auto-start"]
    assert queue.main(args + ["--dry-run"]) == 2
    assert "does not match" in capsys.readouterr().err
    args.extend(["--gpu", "1"])
    assert queue.main(args + ["--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert "51 tasks on GPU1" in preview and "RAW_SYSU" not in preview
    assert queue.main(args) == 2
    assert "not approved" in capsys.readouterr().err
    plan["stages"]["main"]["approved"] = True
    path.write_text(json.dumps(plan))
    assert queue.main(args + ["--stage", "raw"]) == 2
    assert "approved main and raw" in capsys.readouterr().err
    assert queue.main(args + ["--stage", "extension"]) == 2
    assert "extension is not approved" in capsys.readouterr().err
    assert queue.main(args + ["--stage", "extension", "--dry-run"]) == 0
    extension = capsys.readouterr().out
    assert "51 tasks on GPU1" in extension and "RAW_SYSU" not in extension and "SYSU" not in extension
    assert "WHU" not in preview and "CDD" not in preview
    plan["stages"]["main"]["approved"] = False
    plan["stages"]["extension"]["approved"] = True
    assert len(queue.stage_arms(plan, "extension")) == 8
    monkeypatch.delenv("APPROVED")
    assert queue.main(args) == 2
    assert "APPROVED=1" in capsys.readouterr().err
    assert not (tmp_path / "v1_tier").exists()


@pytest.mark.parametrize("field,value", [
    ("impl_version", "run10-evidence-1"), ("target_metric", "strict_val_f1_percent_gt"),
    ("targets.CDD-CD-256", 95), ("protocol.sysu_ema.decay", 0.999),
    ("modules.c10.match_channels", [32, 32]), ("modules.ictpd.q_weight", 0),
    ("modules.ecsr.protect_weight", 0), ("stages.extension.prefixes", ["PREFIX_SYSU"]),
    ("protocol.architecture", "C1"), ("protocol.innovation_end", 60),
    ("protocol.ictpd_student_start", 10), ("protocol.sysu_confidence.start", 60),
    ("modules.ictpd.sample_pairs", 2), ("modules.ecsr.include_block_seams", False),
    ("diagnostics.grad_epochs", [10, 20, 30, 59]), ("diagnostics.paired_references.ALL", ["E"]),
    ("raw.fork_epoch", 59), ("gates.performance.f1_gain_pp_min", 0.2),
    ("sysu_stability.tail_nonpositive_px", ["fp"]), ("preflight.train_batches_per_dataset", 1),
])
def test_reject_protocol_drift(tmp_path, field, value):
    plan = _plan()
    obj, keys = plan, field.split(".")
    for key in keys[:-1]:
        obj = obj[key]
    obj[keys[-1]] = value
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(queue.QueueError):
        queue.load_plan(path)


def test_run10_commands_match_training_and_diagnostic_parsers(tmp_path, monkeypatch):
    from models import train
    from tools.diagnose_v10 import build_parser

    monkeypatch.delenv("MASTER_PORT", raising=False)
    raw = _tasks(tmp_path, "raw")
    commands = raw[:1]
    for stage in ("main", "extension"):
        tasks = _tasks(tmp_path, stage)
        assert len(tasks) == 51
        assert tasks[-1]["id"] == f"summarize:{stage}"
        assert set(tasks[-1]["depends_on"]) == {t["id"] for t in tasks[:-1]}
        assert any(x.endswith(f"Run10_{stage}_report.json") for x in tasks[-1]["cmd"])
        assert {t["dataset"] for t in tasks[:-1]} == set(queue.stage_labels(_plan(), stage))
        commands.extend(tasks[:-1])
    assert [t["id"] for t in raw] == ["train:RAW_SYSU", "summarize:raw"]
    assert raw[-1]["depends_on"] == ["train:RAW_SYSU"]
    assert any(x.endswith("Run10_raw_report.json") for x in raw[-1]["cmd"])
    ports = set()
    for task in commands:
        cmd, arm = task["cmd"], task["arm"]
        label = task["dataset"].split("-")[0]
        if task["kind"] == "diagnose":
            opts = build_parser().parse_args(cmd[2:])
            assert opts.run == task["run"] and opts.split == "val" and opts.num_images == 256
            assert f"_B_{label}_" in opts.reference_checkpoint
            if arm == "ALL":
                assert set(task["depends_on"]) == {f"train:{a}_{label}" for a in queue.ARMS}
                assert f"_I_{label}_" in opts.i_reference_checkpoint
                assert f"_E_{label}_" in opts.e_reference_checkpoint
            else:
                assert not opts.i_reference_checkpoint and not opts.e_reference_checkpoint
            pk = queue.PREVIOUS_KIND.get(task["diag_kind"])
            if pk:
                assert opts.previous_checkpoint.endswith(f"diagnostic_{pk}.pth")
            else:
                assert not opts.previous_checkpoint
            continue
        opts = train.parse_args(cmd[cmd.index("--") + 2:])
        opts.dataset = train.canonical_dataset(opts.dataset)
        opts.impl_version = train.impl_version(opts)
        train.validate_v1(opts)
        assert opts.run == task["run"] and opts.architecture == "C10" and opts.impl_version == "run10-evidence-2"
        assert opts.run10_prefix == (arm == "PREFIX")
        assert opts.run10_raw == (arm == "RAW")
        assert not opts.ictpd_bank
        if arm in ("I", "E", "ALL"):
            assert task["depends_on"] == [f"train:PREFIX_{label}", f"train:B_{label}"]
        assert opts.master_port == int(cmd[cmd.index("--master_port") + 1])
        ports.add(opts.master_port)
    assert len(ports) == 21


def test_extension_status_is_separate_from_main_and_raw(tmp_path, capsys):
    output = tmp_path / "v1_tier"
    output.mkdir()
    for stage, stem in (("main", "Run10"), ("extension", "Run10_extension"), ("raw", "Run10_raw")):
        state = dict(status="running", gpu=0, max_parallel=1, min_free_mib=6000,
                     resume="none", git_commit=None, tasks=[dict(id=stage, status="running")])
        (output / f"{stem}_queue_state.json").write_text(json.dumps(state))
    for stage in ("main", "extension", "raw"):
        assert queue.main(["--output-root", str(tmp_path), "--stage", stage, "--status"]) == 0
        assert json.loads(capsys.readouterr().out)["tasks"] == {stage: "running"}


def test_training_waits_for_paired_batch_and_diagnostics_wait_for_completed_arms(tmp_path):
    tasks = {t["id"]: t for t in _tasks(tmp_path)}
    b = tasks["train:B_SYSU"]
    b["status"] = "running"
    args = queue.build_parser().parse_args(["--output-root", str(tmp_path), "--ckpt-root", str(tmp_path)])
    path = tmp_path / "v1_tier" / b["run"] / b["dataset"]
    path.mkdir(parents=True)
    (path / "train_log.csv").write_text("epoch\n4\n5\n")
    assert not queue.dependency_ready(tasks["train:I_SYSU"], b, args)
    (path / "first_batch.pth").touch()
    for arm in ("I", "E", "ALL"):
        assert queue.dependency_ready(tasks[f"train:{arm}_SYSU"], b, args)
    diagnostic = tasks["diagnose:ALL_SYSU:best"]
    assert not queue.dependency_ready(diagnostic, b, args)
    for arm in queue.ARMS:
        task = tasks[f"train:{arm}_SYSU"]
        folder = tmp_path / "v1_tier" / task["run"] / task["dataset"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(dict(best_checkpoint=f"/train/{arm}.pth")))
    cmd = queue.resolve_command(diagnostic)
    for prefix, arm in (("", "ALL"), ("reference-", "B"), ("i-reference-", "I"), ("e-reference-", "E")):
        assert Path(cmd[cmd.index(f"--{prefix}checkpoint") + 1]).name == f"{arm}.pth"


def test_auto_resume_uses_only_the_branches_own_last(tmp_path):
    raw = _plan()["raw"]
    relative = Path("v1_tier") / raw["run"] / raw["dataset"]
    for root, files in ((tmp_path, ["config.json", "train_log.csv"]), (tmp_path / "ckpt", ["last.pth"])):
        (root / relative).mkdir(parents=True)
        for file in files:
            (root / relative / file).touch()
    for stage, expected in (("main", "none"), ("raw", "auto")):
        for task in _tasks(tmp_path, stage, resume="auto"):
            cmd = task["cmd"]
            if task["kind"] == "train":
                assert cmd[cmd.index("--resume") + 1] == expected


def test_preflight_requires_four_datasets_matching_capacity_and_sysu_ema(tmp_path, monkeypatch):
    args = queue.build_parser().parse_args(["--auto-start", "--output-root", str(tmp_path)])
    plan = _plan()
    memory = dict(peak_reserved_mb=3530, max_sampled_process_mib=3700, device_total_mib=32607, precision="bf16")
    assert queue.memory_budget(memory, 8, minimum=6000) == (6000, 5)
    smoke = dict(schema="run10-smoke-2", physical_gpu=args.gpu, passed=True, impl_version=plan["impl_version"],
                 deployment=dict(deploy_params=3_000_000, flops_g=1.18),
                 arms_checked=[dict(arm_id=a["id"], deploy_params=3_000_000, ema_checked=a["label"] == "SYSU")
                               for a in plan["arms"]],
                 preflight={label: dict(batches=32) for label in queue.LABELS.values()}, training_memory=memory)

    waits, sleeps = [], []
    attempts = iter([queue.SMOKE_CUDA_OOM, queue.SMOKE_CUDA_OOM, 0])
    report = tmp_path / "v1_tier/Run10_gpu_smoke.json"

    def run(cmd, cwd, stdout, env):
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and "--strict-assets" in cmd
        assert cmd[cmd.index("--preflight-batches") + 1] == "32"
        code = next(attempts, 0)
        if code:
            assert not report.exists()
            stdout.write("incomplete")
            return queue.subprocess.CompletedProcess(cmd, code)
        json.dump(smoke, stdout)
        return queue.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(queue, "wait_gpu_free", lambda threshold, *a, **kw: waits.append(threshold))
    monkeypatch.setattr(queue.time, "sleep", sleeps.append)
    monkeypatch.setattr(queue.subprocess, "run", run)
    queue.prepare_gpu(args, plan)
    assert waits == [4608, 8192, 8192]
    assert sleeps == [args.poll_seconds] * 2
    assert json.loads(report.read_text()) == smoke
    assert (args.min_free_mib, args.max_parallel) == (4224, 7)
    args.auto_start, args.gpu = False, 1
    with pytest.raises(queue.QueueError, match="preflight"):
        queue.prepare_gpu(args, plan)
    args.auto_start, args.gpu = True, 0
    for target, key, bad in [
        (smoke, "schema", "run10-smoke-1"), (smoke, "impl_version", "run10-evidence-1"),
        (smoke["preflight"]["CDD"], "batches", 31), (smoke, "arms_checked", smoke["arms_checked"][:8]),
        (smoke["arms_checked"][4], "ema_checked", False), (smoke["deployment"], "flops_g", 1.21),
        (smoke["deployment"], "deploy_params", 5_000_000), (smoke["arms_checked"][0], "deploy_params", 2_894_018),
    ]:
        original, target[key] = target[key], bad
        with pytest.raises(queue.QueueError, match="preflight"):
            queue.prepare_gpu(args, plan)
        target[key] = original


def test_strict_smoke_stops_on_non_oom_and_preserves_report(tmp_path, monkeypatch):
    args = queue.build_parser().parse_args(["--auto-start", "--output-root", str(tmp_path)])
    report = tmp_path / "v1_tier/Run10_gpu_smoke.json"
    report.parent.mkdir()
    report.write_text("previous")
    monkeypatch.setattr(queue, "wait_gpu_free", lambda *a, **kw: 31000)
    monkeypatch.setattr(queue.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    monkeypatch.setattr(queue.subprocess, "run", lambda cmd, **kw: queue.subprocess.CompletedProcess(cmd, 1))
    with pytest.raises(queue.QueueError, match="exit 1"):
        queue.prepare_gpu(args, _plan())
    assert report.read_text() == "previous"


def test_workbook_collects_sixteen_finished_c10_branches_with_the_correct_stage_date(tmp_path):
    plan = _plan()
    header = "epoch,tp,fp,fn,tn,protocol,eval_split"
    rows = [f"{e},4,1,1,10,strict,val" for e in range(200)]
    best = metrics_from_counts(4, 1, 1, 10)
    folders = {}
    for arm in plan["prefixes"] + plan["arms"] + [plan["raw"]]:
        path = tmp_path / "v1_tier" / arm["run"] / arm["dataset"]
        path.mkdir(parents=True)
        folders[arm["id"]] = path
        cfg = dict(plan["protocol"], **arm)
        if arm["label"] != "SYSU":
            cfg["sysu_ema"] = None
        cfg.update(impl_version=plan["impl_version"], version=plan["version"])
        summary = dict(cfg, finished=True, pairing_ok=True, best_f1=best["f1"], best_epoch=0,
                       prefix_run=f"Run10_PREFIX_{arm['label']}_seed42_strict")
        (path / "config.json").write_text(json.dumps(cfg))
        (path / "summary.json").write_text(json.dumps(summary))
        (path / "train_log.csv").write_text("\n".join([header, *rows]))
    finished = dict(kind="train", run=folders["I_CDD"].parent.name, status="completed",
                    finished_utc="2026-12-30T18:00:00Z")
    (tmp_path / "v1_tier" / "Run10_extension_queue_state.json").write_text(json.dumps(dict(tasks=[finished])))
    records = collect_metrics.collect(tmp_path, "v1_tier")
    assert len(records) == 16
    assert next(r["日期"] for r in records if r["Run"] == finished["run"]) == "2026-12-31"
    assert {r["Run"] for r in records} == {a["run"] for a in plan["arms"]}
    assert all(r["Protocol"] == "strict-val" and r["Best Epoch"] == 0 for r in records)
    for arm, file, key, value in [
        ("I_SYSU", "config", "architecture", "C1"), ("E_LEVIR", "config", "ecsr_weight", 0.025),
        ("ALL_LEVIR", "summary", "pairing_ok", False), ("B_SYSU", "config", "run10_raw", True),
        ("ALL_SYSU", "config", "innovation_end", 60), ("I_LEVIR", "config", "ictpd_mode", "v9_full"),
        ("E_SYSU", "config", "sysu_ema", None), ("ALL_WHU", "config", "sysu_ema", plan["protocol"]["sysu_ema"]),
        ("B_CDD", "config", "impl_version", "run10-evidence-1"),
    ]:
        path = folders[arm] / f"{file}.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
    assert len(collect_metrics.collect(tmp_path, "v1_tier")) == 7
