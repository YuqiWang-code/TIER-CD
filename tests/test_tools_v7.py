"""Run7 protocol, command compatibility, checkpoint pairing and validation decisions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.metrics import metrics_from_counts
from tools import queue_run7 as queue
from tools import summarize_v7_val as summary


def tasks(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    return queue.build_tasks(plan, queue.PLAN, "main", queue.ROOT, tmp_path,
                             ckpt_root=tmp_path / "ckpt", require_approved=False)


def test_plan_and_queue_preflight(tmp_path, monkeypatch, capsys):
    plan = queue.load_plan(queue.PLAN)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    args = ["--output-root", str(tmp_path), "--gpu", str(plan["gpu"])]
    assert queue.main([*args, "--dry-run"]) == 0
    assert "51 tasks" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    plan["stages"]["main"]["approved"] = False
    with pytest.raises(queue.QueueError, match="not approved"):
        queue.stage_arms(plan, "main")
    with pytest.raises(queue.QueueError, match="does not match"):
        queue.gpu_policy_check(plan["gpu"] + 1, plan["gpu"], None)
    rows = tasks(tmp_path)
    assert len(rows) == 51
    assert [t["arm_id"] for t in rows if t["kind"] == "prefix"] == ["PREFIX_LEVIR", "PREFIX_SYSU"]
    assert [t["arm_id"] for t in rows if t["kind"] == "train"] == plan["stages"]["main"]["arms"]
    by_id = {t["id"]: t for t in rows}
    assert len(by_id) == 51 and len(rows[-1]["depends_on"]) == 50
    assert set(by_id["train:ALL_SYSU"]["depends_on"]) == {"train:PREFIX_SYSU", "train:B_SYSU", "train:E_SYSU"}
    assert "train:B_LEVIR" in by_id["train:I_LEVIR"]["depends_on"]


@pytest.mark.parametrize("failure", ["gate", "mode", "protocol", "kind", "gradient"])
def test_plan_drift_rejected(tmp_path, failure):
    plan = queue.load_plan(queue.PLAN)
    if failure == "gate":
        plan["gates"]["module_contribution"]["ecsr"]["require_single_gain_positive"] = False
    elif failure == "mode":
        plan["arms"][0]["ictpd_mode"] = "v7_full"
    elif failure == "kind":
        plan["diagnostics"]["reference_kind"] = "best"
    elif failure == "gradient":
        plan["diagnostics"]["grad_epochs"] = [10, 59]
    else:
        plan["protocol"]["epochs"] = 5
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(queue.QueueError):
        queue.load_plan(path)


def test_training_commands_parse_and_validate(tmp_path):
    from models import train

    for t in tasks(tmp_path):
        if t["kind"] not in ("train", "prefix"):
            continue
        cmd = t["cmd"]
        args = train.parse_args(cmd[cmd.index("--") + 2:])
        args.dataset = train.canonical_dataset(args.dataset)
        args.impl_version = train.impl_version(args)
        train.validate_v1(args)
        assert args.run7_prefix == (t["kind"] == "prefix")
        assert args.epochs == 200 and args.workers > 0
        assert bool(args.ictpd_bank) == (t["arm"] in ("I", "ALL"))
        assert args.run == t["run"] and args.impl_version == "run7-evidence-1"


def test_diagnostic_commands_match_reference_kind(tmp_path):
    from tools.diagnose_v7 import build_parser

    for task in tasks(tmp_path):
        if task["kind"] != "diagnose":
            continue
        cmd = task["cmd"]
        key = task["diag_kind"]
        if key == "best":
            for opt in ("--config", "--reference-config"):
                s = Path(cmd[cmd.index(opt)+1]).with_name("summary.json")
                s.parent.mkdir(parents=True, exist_ok=True)
                score = "0.81" if "_B_" in str(s) else "0.83"
                s.write_text(json.dumps({"best_checkpoint": f"folder/model_best_F1={score}.pth"}))
        args = build_parser().parse_args(queue.resolve_command(task)[2:])
        assert args.split == "val" and args.seed == 42 and args.num_images == 256
        assert f"Run7_B_{task['dataset'].split('-')[0]}_seed42_strict" in args.reference_checkpoint
        if key == "best":
            assert args.reference_checkpoint.endswith("model_best_F1=0.81.pth")
            if task["arm"] != "B":
                assert args.checkpoint.endswith("model_best_F1=0.83.pth")
        else:
            expected = "last.pth" if key == "last" else f"diagnostic_{key}.pth"
            assert args.reference_checkpoint.endswith(expected) and args.checkpoint.endswith(expected)


def write_run(root, arm):
    folder = root / "v1_tier" / arm["run"] / arm["dataset"]
    folder.mkdir(parents=True)
    epoch_count = 5 if arm["arm"] == "PREFIX" else 200
    rows = ["epoch,tp,fp,fn,tn,protocol,eval_split,f1,main_loss"]
    metrics = []
    for epoch in range(epoch_count):
        # The common best is retained by I, while B improves after branching.
        tp = 790 if epoch == 2 else 700
        if epoch >= 10:
            tp = dict(B=800, I=780, E=820, ALL=840)[arm["arm"]]
        fp = 900 - tp
        rows.append(f"{epoch},{tp},{fp},{1000-tp},{2000-fp},strict,val,0.0000,0.9")
        metrics.append(metrics_from_counts(tp, fp, 1000-tp, 2000-fp))
    (folder / "train_log.csv").write_text("\n".join(rows))
    best = max(range(epoch_count), key=lambda x: metrics[x]["f1"])
    innovation = {k: arm[k] for k in ("ictpd_mode", "ecsr_mode", "ictpd_weight", "ecsr_weight",
                                      "ictpd_student_start", "ecsr_student_start")}
    innovation.update(policy="pulse", start=5, ramp=5, decay_start=30, end=60, evidence_start=10)
    obj = dict(run=arm["run"], dataset=arm["dataset"], seed=42, impl_version="run7-evidence-1",
               eval_split="val", protocol="strict", test_pending=True, pairing_ok=True,
               prefix_run=f"Run7_PREFIX_{arm['label']}_seed42_strict", epochs=epoch_count, epochs_planned=200,
               innovation=innovation, router_mode="off", best_epoch=best, best_f1=metrics[best]["f1"],
               prefix_best=best < 5, prefix_seconds=5, branch_seconds=epoch_count-5, steps_per_epoch=100,
               throughput_pairs_s=1600, peak_alloc_mb=2800, peak_reserved_mb=3600, params_m=2.894018,
               train_params_m=5.124386, flops_g=1.062109184, finished="done")
    (folder / "summary.json").write_text(json.dumps(obj))
    if arm["arm"] == "PREFIX":
        return
    if arm["arm"] != "B":
        probe = dict(ictpd_ratio=0.1, ictpd_cos=0.5, ecsr_ratio=0.2, ecsr_cos=0.4,
                     ictpd_ecsr_cos=0.3, joint_fn_n=10, joint_fp_n=7)
        (folder / "grad_diag.jsonl").write_text("\n".join(
            json.dumps(dict(probe, epoch=e, step=s)) for e in (10, 30, 59) for s in (0, 50, 99)))
    for k in queue.DIAG_KINDS:
        epoch = best if k == "best" else 199 if k == "last" else int(k[6:])
        ref = dict(run=f"Run7_B_{arm['label']}_seed42_strict", kind=k, epoch=10 if k == "best" else epoch)
        trans = dict(fn_to_tp=0, tp_to_fn=0, fp_to_tn=0, tn_to_fp=0)
        normal = {"global": trans}
        local = dict(plus=normal, minus=normal)
        evidence = epoch >= 10 and arm["ictpd_mode"] != "off"
        diag = dict(schema="run7-diagnostics-1", run=arm["run"], dataset=arm["dataset"], split="val",
                    subset=dict(size=256, seed=42, fingerprint=arm["dataset"]), checkpoint=dict(epoch=epoch, kind=k),
                    error_subtypes={"whole_miss_px": 0},
                    photometric_perturbation=dict(available=True, candidate=normal, reference=normal),
                    ictpd_v7=dict(evidence_strata=dict(available=evidence, student_weighting={"fn_edge": {}},
                                                      n_background_flip={"available": False})),
                    ecsr_v7=dict(available=epoch >= 5 and arm["ecsr_mode"] != "off", scalars={"e7_fix": 0},
                                 own_selection_coverage={"small_objects": {}}, local_perturbation=local),
                    reference_comparison=dict(reference=ref, normal_transitions=normal, local_perturbation=local))
        (folder / f"diagnostics_val_{k}.json").write_text(json.dumps(diag))


def test_summary_preserves_prefix_best_and_requires_both_increments(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    for arm in plan["prefixes"] + plan["arms"]:
        write_run(tmp_path, arm)
    report = summary.build_report(plan, queue.PLAN, tmp_path)
    assert report["complete"] and report["all_pass_both_datasets"]
    for info in report["datasets"].values():
        assert info["actual_training_seconds"] == 785
        assert info["arms"]["I"]["best"]["epoch"] == 2
        assert info["arms"]["B"]["best"]["epoch"] == 10
        assert info["arms"]["B"]["best"]["f1"] == metrics_from_counts(800, 100, 200, 1900)["f1"]
        assert info["arms"]["E"]["best5"]["start_epoch"] == 10
        assert info["arms"]["ALL"]["intervals"]["180-199"]["wins_f1_vs_B"] == 20
        c = info["gates"]["module_contribution"]
        assert c["ictpd"]["single_delta_pp"] < 0 < c["ictpd"]["combined_increment_pp"]
        assert c["ictpd"]["pass"] is False and c["ecsr"]["pass"] is True
        assert info["verdicts"]["module_contribution"] == {"ictpd_pass": False, "ecsr_pass": True}
    diag = next(tmp_path.glob("v1_tier/Run7_B_LEVIR*/*/diagnostics_val_epoch_030.json"))
    bad = json.loads(diag.read_text())
    bad["reference_comparison"]["reference"]["kind"] = "best"
    diag.write_text(json.dumps(bad))
    diag = next(tmp_path.glob("v1_tier/Run7_I_SYSU*/*/diagnostics_val_last.json"))
    bad = json.loads(diag.read_text())
    bad["subset"]["fingerprint"] = "other images"
    diag.write_text(json.dumps(bad))
    invalid = summary.build_report(plan, queue.PLAN, tmp_path)
    assert set(invalid["incomplete_arms"]) == {"B_LEVIR", "I_SYSU"} and not invalid["all_pass_both_datasets"]


def test_missing_mechanism_diagnostics_prevent_delivery(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    for arm in plan["prefixes"] + plan["arms"]:
        write_run(tmp_path, arm)
    for arm, key in (("I_LEVIR", "ictpd_v7"), ("E_LEVIR", "ecsr_v7"), ("ALL_SYSU", "photometric_perturbation")):
        path = next(tmp_path.glob(f"v1_tier/Run7_{arm}*/*/diagnostics_val_epoch_010.json"))
        data = json.loads(path.read_text())
        del data[key]
        path.write_text(json.dumps(data))
    path = next(tmp_path.glob("v1_tier/Run7_ALL_LEVIR*/*/grad_diag.jsonl"))
    path.write_text("\n".join(path.read_text().splitlines()[1:]))
    report = summary.build_report(plan, queue.PLAN, tmp_path)
    assert set(report["incomplete_arms"]) == {"I_LEVIR", "E_LEVIR", "ALL_LEVIR", "ALL_SYSU"}
    assert not report["complete"] and not report["all_pass_both_datasets"]


def test_resume_auto_only_for_complete_checkpoint_set(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    ckpt = tmp_path / "checkpoints"
    old = plan["arms"][0]
    rel = Path("v1_tier") / old["run"] / old["dataset"]
    for path in (ckpt / rel / "last.pth", tmp_path / rel / "config.json", tmp_path / rel / "train_log.csv"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    items = queue.build_tasks(plan, queue.PLAN, "main", queue.ROOT, tmp_path, ckpt_root=ckpt,
                              require_approved=False, resume="auto")
    for item in items:
        if item["kind"] in ("prefix", "train"):
            cmd = item["cmd"]
            assert cmd[cmd.index("--resume")+1] == ("auto" if item["arm_id"] == old["id"] else "none")


def test_dry_summary_preserves_real_report(tmp_path):
    report = tmp_path / "report.json"
    args = ["--output-root", str(tmp_path), "--report", str(report)]
    report.write_text("existing")
    assert summary.main([*args, "--dry-run"]) == 0 and report.read_text() == "existing"
    assert summary.main(args) == 2
    incomplete = json.loads(report.read_text())
    assert len(incomplete["incomplete_arms"]) == 8 and len(incomplete["incomplete_prefixes"]) == 2


def test_queue_retry_keeps_completed_prefix_and_reruns_blocked_arm(tmp_path, monkeypatch):
    args = queue.build_parser().parse_args(["--output-root", str(tmp_path)])
    state = tmp_path / "queue.json"
    calls = []

    def mock_exec(cmd, **kwargs):
        calls.append(cmd[cmd.index("--run") + 1])
        return SimpleNamespace(returncode=1 if len(calls) == 1 else 0)

    monkeypatch.setattr(queue, "wait_gpu_free", lambda *a, **kw: None)
    monkeypatch.setattr(queue.subprocess, "run", mock_exec)
    assert queue.run_queue(args, state, tasks(tmp_path)[:3]) == 5
    assert len(calls) == 2
    assert json.loads(state.read_text())["tasks"][2]["returncode"] == 125
    args.reset_failed = True
    assert queue.run_queue(args, state, tasks(tmp_path)[:3]) == 0
    assert calls == ["Run7_PREFIX_LEVIR_seed42_strict", "Run7_PREFIX_SYSU_seed42_strict",
                     "Run7_PREFIX_LEVIR_seed42_strict", "Run7_B_LEVIR_seed42_strict"]
