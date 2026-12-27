"""Run8 protocol, command compatibility, checkpoint pairing and validation decisions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.metrics import metrics_from_counts
from tools import queue_run8 as queue
from tools import summarize_v8_val as summary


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
    paused = tmp_path / "paused.json"
    paused.write_text(json.dumps(plan))
    monkeypatch.setenv("APPROVED", "1")
    assert queue.main([*args, "--plan", str(paused)]) == 2
    assert "not approved" in capsys.readouterr().err
    assert not (tmp_path / "v1_tier").exists()
    with pytest.raises(queue.QueueError, match="not approved"):
        queue.stage_arms(plan, "main")
    with pytest.raises(queue.QueueError, match="does not match"):
        queue.gpu_policy_check(plan["gpu"] + 1, plan["gpu"], None)
    rows = tasks(tmp_path)
    assert len(rows) == 51
    defaults = queue.build_parser().parse_args([])
    assert defaults.min_free_mib == plan["min_free_mib"] == 4608
    assert defaults.max_parallel == plan["protocol"]["max_parallel"] == 8
    assert defaults.poll_seconds == 15
    assert [t["arm_id"] for t in rows if t["kind"] == "prefix"] == ["PREFIX_LEVIR", "PREFIX_SYSU"]
    assert [t["arm_id"] for t in rows if t["kind"] == "train"] == plan["stages"]["main"]["arms"]
    by_id = {t["id"]: t for t in rows}
    assert len(by_id) == 51 and len(rows[-1]["depends_on"]) == 50
    assert set(by_id["train:ALL_SYSU"]["depends_on"]) == {"train:PREFIX_SYSU", "train:B_SYSU", "train:E_SYSU"}
    assert "train:B_LEVIR" in by_id["train:I_LEVIR"]["depends_on"]
    assert "train:E_SYSU" in by_id["diagnose:ALL_SYSU:best"]["depends_on"]


@pytest.mark.parametrize("failure", ["gate", "mode", "protocol", "kind", "gradient",
                                     "revision", "normalization", "boundary", "interior"])
def test_plan_drift_rejected(tmp_path, failure):
    plan = queue.load_plan(queue.PLAN)
    if failure == "gate":
        plan["gates"]["module_contribution"]["ecsr"]["require_single_gain_positive"] = False
    elif failure == "mode":
        plan["arms"][0]["ictpd_mode"] = "v8_full"
    elif failure == "kind":
        plan["diagnostics"]["reference_kind"] = "best"
    elif failure == "gradient":
        plan["diagnostics"]["grad_epochs"] = [10, 59]
    elif failure == "revision":
        plan["impl_version"] = "run8-evidence-1"
    elif failure == "normalization":
        plan["modules"]["ictpd"]["normalization"] = "raw_mass"
    elif failure == "boundary":
        plan["modules"]["ecsr"]["boundary_radii"] = [1]
    elif failure == "interior":
        plan["modules"]["ecsr"]["interior_outer_scale"] = 1
    else:
        plan["protocol"]["epochs"] = 5
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(queue.QueueError):
        queue.load_plan(path)


def test_training_commands_parse_and_validate(tmp_path):
    from models import train

    ports = set()
    for t in tasks(tmp_path):
        if t["kind"] not in ("train", "prefix"):
            continue
        cmd = t["cmd"]
        port = cmd[cmd.index("--master_port") + 1]
        assert port == cmd[cmd.index("--master-port") + 1]
        ports.add(port)
        args = train.parse_args(cmd[cmd.index("--") + 2:])
        args.dataset = train.canonical_dataset(args.dataset)
        args.impl_version = train.impl_version(args)
        train.validate_v1(args)
        assert args.run8_prefix == (t["kind"] == "prefix")
        assert args.epochs == 200 and args.workers > 0
        assert bool(args.ictpd_bank) == (t["arm"] in ("I", "ALL"))
        assert args.run == t["run"] and args.impl_version == "run8-evidence-2"
    assert len(ports) == 10


def test_diagnostic_commands_match_reference_kind(tmp_path):
    from tools.diagnose_v8 import build_parser

    for task in tasks(tmp_path):
        if task["kind"] != "diagnose":
            continue
        cmd = task["cmd"]
        key = task["diag_kind"]
        if key == "best":
            for opt in ("--config", "--reference-config", "--e-reference-config"):
                if opt not in cmd:
                    continue
                s = Path(cmd[cmd.index(opt)+1]).with_name("summary.json")
                s.parent.mkdir(parents=True, exist_ok=True)
                score = "0.81" if "_B_" in str(s) else "0.82" if "_E_" in str(s) else "0.83"
                s.write_text(json.dumps({"best_checkpoint": f"folder/model_best_F1={score}.pth"}))
        args = build_parser().parse_args(queue.resolve_command(task)[2:])
        assert args.split == "val" and args.seed == 42 and args.num_images == 256
        assert f"Run8_B_{task['dataset'].split('-')[0]}_seed42_strict" in args.reference_checkpoint
        if key in queue.PREVIOUS_KIND:
            assert args.previous_checkpoint.endswith(f"diagnostic_{queue.PREVIOUS_KIND[key]}.pth")
            assert task["run"] in args.previous_checkpoint
        else:
            assert not args.previous_checkpoint
        if task["arm"] == "ALL":
            assert f"Run8_E_{task['dataset'].split('-')[0]}_seed42_strict" in args.e_reference_config
            assert "_E_" in args.e_reference_checkpoint
            if key == "best":
                assert args.e_reference_checkpoint.endswith("model_best_F1=0.82.pth")
        else:
            assert not args.e_reference_checkpoint
        if key == "best":
            assert args.reference_checkpoint.endswith("model_best_F1=0.81.pth")
            if task["arm"] not in ("B", "E"):
                assert args.checkpoint.endswith("model_best_F1=0.83.pth")
        else:
            expected = "last.pth" if key == "last" else f"diagnostic_{key}.pth"
            assert args.reference_checkpoint.endswith(expected) and args.checkpoint.endswith(expected)


def write_run(root, arm, i_tp=780):
    folder = root / "v1_tier" / arm["run"] / arm["dataset"]
    folder.mkdir(parents=True)
    epoch_count = 5 if arm["arm"] == "PREFIX" else 200
    rows = ["epoch,tp,fp,fn,tn,protocol,eval_split,f1,main_loss,seconds,peak_alloc_mb," +
            ",".join(queue.ERROR_FIELDS)]
    metrics = []
    for epoch in range(epoch_count):
        # By default I retains the prefix best, while B improves after branching.
        tp = 790 if epoch == 2 else 700
        if epoch >= 10:
            tp = dict(B=800, I=i_tp, E=820, ALL=840)[arm["arm"]]
        fp = 900 - tp
        sec = 2 if 10 <= epoch < 60 and arm["needs_bank"] else 1
        rows.append(f"{epoch},{tp},{fp},{1000-tp},{2000-fp},strict,val,0.0000,0.9,{sec},123,{1000-tp},0,0,0,{fp},0")
        metrics.append(metrics_from_counts(tp, fp, 1000-tp, 2000-fp))
    (folder / "train_log.csv").write_text("\n".join(rows))
    best = max(range(epoch_count), key=lambda x: metrics[x]["f1"])
    innovation = {k: arm[k] for k in ("ictpd_mode", "ecsr_mode", "ictpd_weight", "ecsr_weight",
                                      "ictpd_student_start", "ecsr_student_start")}
    innovation.update(policy="pulse", start=5, ramp=5, decay_start=30, end=60, evidence_start=10)
    obj = dict(run=arm["run"], dataset=arm["dataset"], seed=42, impl_version="run8-evidence-2",
               eval_split="val", protocol="strict", test_pending=True, pairing_ok=True,
               prefix_run=f"Run8_PREFIX_{arm['label']}_seed42_strict", epochs=epoch_count, epochs_planned=200,
               innovation=innovation, router_mode="off", best_epoch=best, best_f1=metrics[best]["f1"],
               prefix_best=best < 5, prefix_seconds=5, branch_seconds=epoch_count-5+50*arm["needs_bank"],
               steps_per_epoch=100,
               phase_costs={"5_9": {}, "10_59": {"seconds_per_epoch": 1+arm["needs_bank"]}, "60_199": {}},
               throughput_pairs_s=1600, peak_alloc_mb=2800, peak_reserved_mb=3600, params_m=2.894018,
               train_params_m=5.124386, flops_g=1.062109184, finished="done")
    (folder / "summary.json").write_text(json.dumps(obj))
    if arm["arm"] == "PREFIX":
        return
    if arm["arm"] != "B":
        probe = dict(ictpd_ratio=0.1, ictpd_cos=0.5, ecsr_ratio=0.2, ecsr_cos=0.4,
                     ictpd_ecsr_cos=0.3, joint_fn_n=10, joint_fp_n=7)
        (folder / "grad_diag.jsonl").write_text("\n".join(
            json.dumps(dict(probe, epoch=e, step=s, ictpd_ratio=e / 100 + s / 1000))
            for e in (10, 20, 30, 59) for s in (0, 50, 99)))
        data = []
        for epoch in range(5, 60):
            entry = {"epoch": epoch}
            if arm["ictpd_mode"] != "off" and epoch >= 10:
                entry.update(dict.fromkeys(summary.I_DIRECTION_FIELDS, 0))
            if arm["ecsr_mode"] != "off":
                entry.update(dict.fromkeys(summary.E8_MODULE_FIELDS, 0))
            data.append(json.dumps(entry))
        (folder / "innovation_stats.jsonl").write_text("\n".join(data))
    for k in queue.DIAG_KINDS:
        epoch = best if k == "best" else 199 if k == "last" else int(k[6:])
        ref = dict(run=f"Run8_B_{arm['label']}_seed42_strict", kind=k, epoch=10 if k == "best" else epoch)
        trans = dict(fn_to_tp=0, tp_to_fn=0, fp_to_tn=0, tn_to_fp=0)
        base = dict(tp=1, fp=1, fn=1, tn=1)
        trans.update({"base_" + c: n for c, n in base.items()})
        empty = {name: 0 for name in trans}
        normal = {"global": trans, "selected_errors": empty, "region_remainder": empty, "outside_region": trans}
        groups = dict(fn_interior=1, fn_edge=0, fp_near=0, fp_far=1)
        normal.update({g: {**empty, "base_" + g[:2]: val} for g, val in groups.items()})
        bins = {}
        for signal in ("support", "opposite", "zero", "i7"):
            for group in ("fn_interior", "fp_far"):
                for band in ("lt1", "1_to_2", "ge2"):
                    n = int(band == "lt1")
                    count = n if signal == "zero" else 0
                    bins[f"{signal}/{group}/{band}"] = dict(eligible=n, remaining_eligible=n,
                                                           positive=count, residual=count, corrected=0)
        e_ref = dict(available=arm["arm"] == "ALL")
        if e_ref["available"]:
            e_ref.update(reference={**ref, "run": ref["run"].replace("_B_", "_E_")},
                         normal_transitions=normal)
        previous = dict(available=k in queue.PREVIOUS_KIND)
        if previous["available"]:
            pk = queue.PREVIOUS_KIND[k]
            previous.update(reference=dict(run=arm["run"], kind=pk, epoch=int(pk[6:])),
                            normal_transitions=normal, support_comparison={"bins": bins})
        local = dict(plus=normal, minus=normal)
        evidence = epoch >= 10 and arm["ictpd_mode"] != "off"
        diag = dict(schema="run8-diagnostics-1", run=arm["run"], dataset=arm["dataset"], split="val",
                    subset=dict(size=256, seed=42, fingerprint=arm["dataset"]), checkpoint=dict(epoch=epoch, kind=k),
                    error_groups=groups, error_subtypes={"whole_miss_px": 0}, elapsed_seconds=2, backbone=base,
                    e_reference_comparison=e_ref, cross_epoch=previous,
                    photometric_perturbation=dict(available=True, candidate=normal, reference=normal),
                    ictpd_v8=dict(evidence_strata=dict(available=evidence, student_weighting={"fn_interior": {}},
                                                      support_comparison={"bins": bins},
                                                      n_background_flip={"available": False})),
                    ecsr_v8=dict(available=epoch >= 5 and arm["ecsr_mode"] != "off",
                                 scalars=dict.fromkeys(summary.E8_MODULE_FIELDS, 0),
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
        assert info["actual_training_seconds"] == 885
        assert not info["both_modules_pass"] and not report["recommend_seed_confirmation"]
        assert info["diagnostic_seconds"] == 40
        pair = info["arms"]["ALL"]
        assert pair["intervals_vs_E"]["10-29"]["wins_f1_vs_E"] == 20
        assert pair["phase_best"]["60-199"]["epoch"] == 60
        assert pair["cost"]["phases"]["10-59"]["seconds_per_epoch"] == 2
        assert pair["precision_budget"]["maximum_delta_fp"] == 4
        assert len(pair["gradients"]) == 12
        medians = pair["gradient_medians_by_epoch"]
        assert list(medians) == ["10", "20", "30", "59"]
        assert medians["10"]["ictpd_ratio"] == pytest.approx(0.15)
        assert medians["59"]["ictpd_ratio"] == pytest.approx(0.64)
        assert info["arms"]["B"]["gradient_medians_by_epoch"] == {}
        assert pair["diagnostics"]["last"]["previous_support_bins"]["zero/fn_interior/lt1"]["residual"] == 1
        assert pair["diagnostics"]["best"]["structure"]["e8_boundary_pairs_2_4px_n"] == 0
        assert "ictpd" not in pair["training_intervals"]["5-9"]
        assert "5-9" not in info["arms"]["I"]["training_intervals"]
        assert info["arms"]["B"]["training_intervals"] == {}
        assert info["arms"]["I"]["best"]["epoch"] == 2
        assert info["arms"]["B"]["best"]["epoch"] == 10
        assert info["arms"]["B"]["best"]["f1"] == metrics_from_counts(800, 100, 200, 1900)["f1"]
        assert info["arms"]["E"]["best5"]["start_epoch"] == 10
        assert info["arms"]["ALL"]["intervals"]["180-199"]["wins_f1_vs_B"] == 20
        c = info["gates"]["module_contribution"]
        assert c["ictpd"]["single_delta_pp"] < 0 < c["ictpd"]["combined_increment_pp"]
        assert c["ictpd"]["pass"] is False and c["ecsr"]["pass"] is True
        assert info["verdicts"]["module_contribution"] == {"ictpd_pass": False, "ecsr_pass": True}
    diag = next(tmp_path.glob("v1_tier/Run8_B_LEVIR*/*/diagnostics_val_epoch_030.json"))
    bad = json.loads(diag.read_text())
    bad["reference_comparison"]["reference"]["kind"] = "best"
    diag.write_text(json.dumps(bad))
    diag = next(tmp_path.glob("v1_tier/Run8_I_SYSU*/*/diagnostics_val_last.json"))
    bad = json.loads(diag.read_text())
    bad["subset"]["fingerprint"] = "other images"
    diag.write_text(json.dumps(bad))
    invalid = summary.build_report(plan, queue.PLAN, tmp_path)
    assert set(invalid["incomplete_arms"]) == {"B_LEVIR", "I_SYSU"} and not invalid["all_pass_both_datasets"]


def test_training_intervals_pool_raw_denominators_and_separate_probes(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    arm = next(arm for arm in plan["arms"] if arm["id"] == "ALL_LEVIR")
    write_run(tmp_path, arm)
    path = next(tmp_path.rglob("innovation_stats.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].update(e8_boundary_pairs_n=17)
    rows[5].update(i8_fn_px_n=2, i8_fn_positive_n=2, i8_fn_remaining_n=1, i8_fn_raw_mass_sum=1,
                   i8_fn_remaining_px_n=1, i8_fn_z_before=2, i8_fn_uncompensated_margin_grad_sum=0.1,
                   e8_boundary_pairs_2_4px_n=7, e8_interior_5_8_supported_n=1,
                   e8_fp_2_4px_sel_n=5, e8_fp_2_4px_paired_n=3,
                   e8_fn_plus_harm_n=2, e8_fp_minus_vetoed_n=2, e8_fn_plus_reward_sum=1.5,
                   i8_fn_residual_mass_sum=0.5, i8_fn_z=1, i8_fn_eta=0.5, i8_fn_pre_grad_sum=0.4,
                   i8_fn_margin_grad_sum=0.2, i8_fn_weighted_margin_grad_sum=0.00032,
                   e8_fn_interior_px_n=2, e8_fn_interior_sel_n=2, e8_interior_supported_n=1,
                   e8_fn_n=2, e8_fn_rewarded_n=2, e8_fix_grad_sum=3, e8_keep_grad_sum=1)
    rows[6].update(i8_fn_px_n=8, i8_fn_positive_n=4, i8_fn_raw_mass_sum=3, i8_fn_z=3,
                   i8_fn_remaining_px_n=2, i8_fn_z_before=3, e8_fn_plus_reward_sum=1,
                   e8_fn_interior_px_n=8, e8_fn_interior_sel_n=3, e8_fn_n=3, e8_fix_grad_sum=1)
    path.write_text("\n".join(json.dumps(row) for row in rows))
    probes = [dict(epoch=epoch, ictpd_ratio=ratio) for epoch, ratio in ((10, 0.1), (20, 0.3), (30, 0.7))]
    intervals = summary._training_intervals(path.parent, arm, probes)
    assert intervals["5-9"]["ecsr"]["e8_boundary_pairs_n"] == 17
    active = intervals["10-29"]
    assert active["probe_count"] == 2 and active["gradient_medians"]["ictpd_ratio"] == pytest.approx(0.2)
    i, e = active["ictpd"], active["ecsr"]
    assert i["i8_fn_positive_fraction"] == 0.6 and i["i8_fn_residual_mass_fraction"] == 0.125
    assert i["i8_fn_z"] == 0.2 and i["i8_fn_eta"] == 0.025
    assert i["i8_fn_z_before"] == 0.25 and i["i8_fn_remaining_px_n"] == 3
    assert i["i8_fn_uncompensated_margin_grad_sum"] == 0.1
    assert e["e8_boundary_pairs_2_4px_n"] == 7 and e["e8_interior_5_8_supported_n"] == 1
    assert e["e8_fn_plus_harm_n"] == 2 and e["e8_fp_minus_vetoed_n"] == 2
    assert e["e8_fn_plus_reward_sum"] == 2.5
    assert e["e8_fp_2_4px_paired_fraction"] == 0.6
    assert i["i8_fn_margin_grad_sum"] == 0.2 and i["i8_fn_weighted_margin_grad_sum"] == 0.00032
    assert i["i8_fp_positive_fraction"] is None and i["i8_fp_residual_mass_fraction"] is None
    assert e["e8_fn_interior_coverage"] == 0.5 and e["e8_interior_supported_fraction"] == 0.2
    assert e["e8_fn_rewarded_fraction"] == 0.4 and e["e8_fp_rewarded_fraction"] is None
    assert e["e8_protect_grad_share"] == 0.2 and e["e8_repair_grad_share"] == 0.8
    assert intervals["30-59"]["ecsr"]["e8_protect_grad_share"] is None
    assert intervals["30-59"]["gradient_medians"]["ictpd_ratio"] == 0.7
    path.write_text("\n".join(json.dumps(row) for row in rows[:-1]))
    with pytest.raises(summary.SummaryError, match="training statistics"):
        summary._training_intervals(path.parent, arm, probes)


def test_historical_comparisons_cannot_replace_main_or_contribution_gates(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    for arm in plan["prefixes"] + plan["arms"]:
        write_run(tmp_path, arm, i_tp=810)
    # Use a stronger historical baseline to distinguish the two comparison scopes.
    src = next(tmp_path.glob("v1_tier/Run8_ALL_SYSU*/*/train_log.csv"))
    for name in ("B", "E", "ALL"):
        old = tmp_path / "v1_tier" / f"Run7_{name}_SYSU_seed42_strict" / "SYSU-CD-256"
        old.mkdir(parents=True)
        (old / "train_log.csv").write_text(src.read_text())
    report = summary.build_report(plan, queue.PLAN, tmp_path)
    assert report["all_pass_both_datasets"] and report["recommend_seed_confirmation"]
    historical = report["datasets"]["SYSU-CD-256"]["run7_reference"]
    assert historical["B"]["b8_0_59_delta_pp"]["f1"] < 0
    assert historical["B"]["b8_tail20_delta_pp"] < 0
    assert all(x["all8_delta_pp"]["f1"] == 0 for x in historical.values())
    assert not report["datasets"]["LEVIR-CD-256"]["run7_reference"]["B"]["available"]


def test_missing_mechanism_diagnostics_prevent_delivery(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    for arm in plan["prefixes"] + plan["arms"]:
        write_run(tmp_path, arm)
    for arm, key in (("I_LEVIR", "ictpd_v8"), ("E_LEVIR", "ecsr_v8"), ("ALL_SYSU", "photometric_perturbation")):
        path = next(tmp_path.glob(f"v1_tier/Run8_{arm}*/*/diagnostics_val_epoch_010.json"))
        data = json.loads(path.read_text())
        del data[key]
        path.write_text(json.dumps(data))
    path = next(tmp_path.glob("v1_tier/Run8_ALL_LEVIR*/*/grad_diag.jsonl"))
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


def test_parallel_branch_readiness(tmp_path):
    args = queue.build_parser().parse_args(["--output-root", str(tmp_path),
                                            "--ckpt-root", str(tmp_path / "ckpt")])
    rows = {t["id"]: t for t in tasks(tmp_path)}
    b, i, e, joint = [rows["train:" + arm + "_SYSU"] for arm in ("B", "I", "E", "ALL")]
    diag = rows["diagnose:ALL_SYSU:best"]

    def epoch(task, n):
        rel = Path("v1_tier") / task["run"] / task["dataset"]
        path = args.output_root / rel / "train_log.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("epoch,main_loss\n" + "".join(f"{j},0.1\n" for j in range(n + 1)))
        return args.ckpt_root / rel / "first_batch.pth"

    b["status"] = e["status"] = "running"
    first = epoch(b, 5)
    assert not queue.dependency_ready(e, b, args)
    first.parent.mkdir(parents=True)
    first.touch()
    assert queue.dependency_ready(e, b, args)
    epoch(b, 8)
    assert not queue.dependency_ready(i, b, args)
    assert not queue.dependency_ready(joint, b, args)
    epoch(b, 9)
    assert queue.dependency_ready(i, b, args)
    assert queue.dependency_ready(joint, b, args)
    epoch(e, 8)
    assert not queue.dependency_ready(joint, e, args)
    epoch(e, 9)
    assert queue.dependency_ready(joint, e, args)
    for ref in (b, e):
        assert not queue.dependency_ready(diag, ref, args)
        ref["status"] = "completed"
        assert queue.dependency_ready(diag, ref, args)


def test_parallel_queue_rechecks_memory_before_adding_a_second_prefix(tmp_path, monkeypatch):
    args = queue.build_parser().parse_args(["--output-root", str(tmp_path)])
    state = tmp_path / "queue.json"
    ticks, starts = [], []

    def sleep(seconds):
        ticks.append(seconds)
        assert len(ticks) < 10

    def spawn(cmd, **kwargs):
        starts.append((cmd[cmd.index("--run") + 1], len(ticks)))
        return SimpleNamespace(pid=100 + len(starts), poll=lambda: 0 if len(ticks) >= 4 else None)

    monkeypatch.setattr(queue, "gpu_free_mib", lambda gpu: 4607 if len(ticks) in (0, 2) else 10000)
    monkeypatch.setattr(queue.time, "sleep", sleep)
    monkeypatch.setattr(queue.subprocess, "Popen", spawn)
    assert queue.run_queue(args, state, tasks(tmp_path)[:2]) == 0
    assert starts == [("Run8_PREFIX_LEVIR_seed42_strict", 1), ("Run8_PREFIX_SYSU_seed42_strict", 3)]
    assert json.loads(state.read_text())["max_parallel"] == 8


def test_queue_retry_keeps_completed_prefix_and_reruns_blocked_arm(tmp_path, monkeypatch):
    args = queue.build_parser().parse_args(["--output-root", str(tmp_path)])
    state = tmp_path / "queue.json"
    calls = []

    def mock_exec(cmd, **kwargs):
        calls.append(cmd[cmd.index("--run") + 1])
        code = 1 if len(calls) == 1 else 0
        return SimpleNamespace(pid=100 + len(calls), poll=lambda: code)

    monkeypatch.setattr(queue, "gpu_free_mib", lambda gpu: 32000)
    monkeypatch.setattr(queue.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(queue.subprocess, "Popen", mock_exec)
    assert queue.run_queue(args, state, tasks(tmp_path)[:3]) == 5
    assert len(calls) == 2
    saved = json.loads(state.read_text())
    assert saved["tasks"][2]["returncode"] == 125
    assert saved["min_free_mib"] == 4608 and "git_commit" in saved
    args.reset_failed = True
    assert queue.run_queue(args, state, tasks(tmp_path)[:3]) == 0
    assert calls == ["Run8_PREFIX_LEVIR_seed42_strict", "Run8_PREFIX_SYSU_seed42_strict",
                     "Run8_PREFIX_LEVIR_seed42_strict", "Run8_B_LEVIR_seed42_strict"]


def test_breakdown_must_match_each_error_count(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    write_run(tmp_path, plan["prefixes"][0])
    file = next(tmp_path.rglob("train_log.csv"))
    file.write_text(file.read_text().replace(",300,0,0,0,200,0", ",299,0,0,0,201,0", 1))
    with pytest.raises(summary.SummaryError, match="partition"):
        summary.read_rows(file, 5)


def test_reject_wrong_previous_weight_and_wrong_reference_partitions(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    for arm in plan["prefixes"] + plan["arms"]:
        write_run(tmp_path, arm)
    for name in ("I_SYSU", "ALL_LEVIR", "E_SYSU"):
        file = next(tmp_path.glob(f"v1_tier/Run8_{name}*/*/diagnostics_val_epoch_030.json"))
        data = json.loads(file.read_text())
        if name.startswith("I_"):
            data["cross_epoch"]["reference"]["epoch"] = 20
        elif name.startswith("ALL_"):
            data["e_reference_comparison"]["normal_transitions"]["outside_region"]["base_fn"] += 1
        else:
            data["reference_comparison"]["normal_transitions"]["selected_errors"]["base_fp"] += 1
        file.write_text(json.dumps(data))
    report = summary.build_report(plan, queue.PLAN, tmp_path)
    assert set(report["incomplete_arms"]) == {"I_SYSU", "ALL_LEVIR", "E_SYSU"}
    assert not report["recommend_seed_confirmation"]


def test_checkpoints_must_match_independently_recorded_reference_counts(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    for arm in plan["prefixes"] + plan["arms"]:
        write_run(tmp_path, arm)
    for name, kind, role in (
        ("I_SYSU", "best", "reference_comparison"),
        ("ALL_LEVIR", "best", "e_reference_comparison"),
        ("E_SYSU", "last", "cross_epoch"),
        ("E_LEVIR", "epoch_030", "reference_comparison"),
    ):
        file = next(tmp_path.glob(f"v1_tier/Run8_{name}*/*/diagnostics_val_{kind}.json"))
        data = json.loads(file.read_text())
        parts = data[role]["normal_transitions"]
        if name == "E_LEVIR":
            parts["fn_interior"]["base_fn"] = 0
            parts["fn_edge"]["base_fn"] = 1
        else:
            for part in ("global", "outside_region"):
                parts[part].update(base_tp=0, base_fn=2, fn_to_tp=1)
            parts["fn_edge"].update(base_fn=1, fn_to_tp=1)
        # Local identities still hold. The separate reference file is decisive.
        summary._check_transitions(parts, data["backbone"])
        file.write_text(json.dumps(data))
    report = summary.build_report(plan, queue.PLAN, tmp_path)
    assert set(report["incomplete_arms"]) == {"I_SYSU", "ALL_LEVIR", "E_SYSU", "E_LEVIR"}
    assert all("counts differ" in report["arms"][name]["errors"][0] for name in report["incomplete_arms"])
    assert not report["all_pass_both_datasets"]


def test_empty_evidence_is_an_explicit_control_at_both_time_points(tmp_path):
    plan = queue.load_plan(queue.PLAN)
    for arm in plan["prefixes"] + plan["arms"]:
        write_run(tmp_path, arm)
    for name in ("I_LEVIR", "ALL_SYSU"):
        path = next(tmp_path.glob(f"v1_tier/Run8_{name}*/*/diagnostics_val_epoch_030.json"))
        data = json.loads(path.read_text())
        if name.startswith("I_"):
            del data["ictpd_v8"]["evidence_strata"]["support_comparison"]["bins"]["zero/fp_far/ge2"]
        else:
            data["cross_epoch"]["support_comparison"]["bins"]["zero/fn_interior/lt1"]["residual"] = 0
        path.write_text(json.dumps(data))
    report = summary.build_report(plan, queue.PLAN, tmp_path)
    assert set(report["incomplete_arms"]) == {"I_LEVIR", "ALL_SYSU"}
    assert not report["complete"]


def test_missing_gradient_signal_is_not_a_zero_cosine(tmp_path):
    arm = dict(ictpd_mode="v8_full", ecsr_mode="v8_full")
    probes = [
        dict(epoch=10, step=i, ictpd_ratio=0, ictpd_cos=None, ecsr_ratio=0.01,
             ecsr_cos=0.2, ictpd_ecsr_cos=None) for i in (0, 50, 99)]
    probes[2].update(ictpd_ratio=0.08, ictpd_cos=0.8, ictpd_ecsr_cos=0.3)
    (tmp_path / "grad_diag.jsonl").write_text("\n".join(json.dumps(p) for p in probes))
    medians = summary._gradient_medians(summary.read_gradients(tmp_path, arm, [10], 100))
    assert medians["ictpd_ecsr_cos"] == 0.3 and medians["ictpd_cos"] == 0.8
