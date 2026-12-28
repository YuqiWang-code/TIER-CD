"""Run9 plan, paired queue, validation reports and metric collection."""
import json

import pytest

from models.metrics import metrics_from_counts
from tools import collect_metrics, queue_run9 as queue, summarize_v9_val as summary


def _plan():
    return queue.load_plan(queue.PLAN)


def test_unapproved_plan_only_previews_the_matrix(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    plan = _plan()
    plan["stages"]["main"]["approved"] = False
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    args = ["--plan", str(path), "--output-root", str(tmp_path)]
    monkeypatch.setenv("APPROVED", "1")
    assert queue.main([*args, "--dry-run"]) == 0
    assert "51 tasks on GPU0" in capsys.readouterr().out
    assert queue.main(args) == 2
    assert "not approved" in capsys.readouterr().err
    assert summary.main([*args, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not preview["complete"] and len(preview["incomplete_arms"]) == 8
    assert not (tmp_path / "v1_tier").exists()


@pytest.mark.parametrize("field,value", [
    ("gpu", 1),
    ("protocol.sysu_backbone_lr.excess_scale", 1),
    ("sysu_stability.tail_max_delta_fp_px", 100),
    ("modules.ictpd.transfer.max_receiver_increment", 1),
    ("modules.ecsr.transfer.fp_donor_min_margin", 0),
    ("modules.ecsr.transfer.weak_tp_radius", 4),
    ("diagnostics.paired_references.ALL", "B"),
    ("impl_version", "run8-evidence-2"),
    ("gates.performance.f1_gain_pp_min", 0.1),
])
def test_protocol_drift_is_rejected(tmp_path, field, value):
    plan = _plan()
    section, keys = plan, field.split(".")
    for key in keys[:-1]:
        section = section[key]
    section[keys[-1]] = value
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(queue.QueueError):
        queue.load_plan(path)


def test_queue_commands_use_real_train_and_diagnostic_parsers(tmp_path, monkeypatch):
    from models import train
    from tools.diagnose_v9 import build_parser

    monkeypatch.delenv("MASTER_PORT", raising=False)
    tasks = queue.build_tasks(_plan(), queue.PLAN, "main", queue.ROOT, tmp_path,
                              ckpt_root=tmp_path / "ckpt", require_approved=False)
    by_id = {t["id"]: t for t in tasks}
    assert len(by_id) == 51
    assert set(tasks[-1]["depends_on"]) == set(by_id) - {"summarize:main"}
    assert "summarize_v9_val.py" in tasks[-1]["cmd"][1]
    assert tasks[-1]["cmd"][tasks[-1]["cmd"].index("--report") + 1].endswith("Run9_main_report.json")
    ports = set()
    for t in tasks[:-1]:
        cmd = t["cmd"]
        assert "Run9_logs" in t["log"]
        if t["kind"] == "diagnose":
            assert "diagnose_v9.py" in cmd[1]
            opt = build_parser().parse_args(cmd[2:])
            assert opt.run == t["run"] and opt.split == "val"
            assert "_B_" in opt.reference_checkpoint
            if t["arm"] == "ALL":
                assert "_E_" in opt.e_reference_checkpoint
                assert "train:E_" + t["dataset"].split("-")[0] in t["depends_on"]
            key = queue.PREVIOUS_KIND.get(t["diag_kind"])
            if key:
                assert opt.previous_checkpoint.endswith(f"diagnostic_{key}.pth")
            else:
                assert not opt.previous_checkpoint
        else:
            opts = train.parse_args(cmd[cmd.index("--") + 2:])
            opts.dataset = train.canonical_dataset(opts.dataset)
            opts.impl_version = train.impl_version(opts)
            train.validate_v1(opts)
            assert opts.run == t["run"] and opts.impl_version == "run9-evidence-1"
            assert opts.run9_prefix == (t["kind"] == "prefix")
            assert opts.master_port == int(cmd[cmd.index("--master_port") + 1])
            ports.add(opts.master_port)
    assert ports == set(range(29918, 29928))
    assert set(by_id["train:ALL_SYSU"]["depends_on"]) == {"train:PREFIX_SYSU", "train:B_SYSU", "train:E_SYSU"}


def _write_run(root, arm):
    folder = root / "v1_tier" / arm["run"] / arm["dataset"]
    folder.mkdir(parents=True)
    name = arm["arm"]
    label = arm["label"]
    n = 5 if name == "PREFIX" else 200
    rows = ["epoch,tp,fp,fn,tn,protocol,eval_split,main_loss," + ",".join(queue.ERROR_FIELDS)]
    metrics = []
    for e in range(n):
        tp = 700 if e < 10 else {"B": 800, "I": 810, "E": 820, "ALL": 840}[name]
        fp = 900 - tp
        rows.append(f"{e},{tp},{fp},{1000-tp},{2000-fp},strict,val,0.9,{1000-tp},0,0,0,{fp},0")
        metrics.append(metrics_from_counts(tp, fp, 1000 - tp, 2000 - fp))
    (folder / "train_log.csv").write_text("\n".join(rows))
    best = max(range(n), key=lambda i: metrics[i]["f1"])
    flags = {k: arm[k] for k in ("ictpd_mode", "ecsr_mode", "ictpd_weight", "ecsr_weight",
                                 "ictpd_student_start", "ecsr_student_start")}
    config = dict(dataset=arm["dataset"], run=arm["run"], seed=42, protocol="strict",
                  version="v1_tier", impl_version="run9-evidence-1", router_mode="off",
                  batch_size=16, workers=8, world_size=1, steps_per_epoch=100, crop_size=256,
                  aug="basic", limit_train=0, cutmix_prob=0,
                  split_fingerprints={"train": {"lines": 1600}, "val": {"lines": 256}},
                  innovation_policy="pulse", innovation_start=5, innovation_ramp=5,
                  innovation_decay_start=30, innovation_end=60, evidence_start=10, epochs=200, **flags)
    (folder / "config.json").write_text(json.dumps(config))
    info = dict(config, test_pending=True, pairing_ok=True, eval_split="val", finished="done",
                prefix_run=f"Run9_PREFIX_{label}_seed42_strict", epochs=n, epochs_planned=200,
                prefix_best=best < 5, best_epoch=best, best_f1=metrics[best]["f1"],
                innovation=dict(flags, policy="pulse", start=5, ramp=5, decay_start=30, end=60, evidence_start=10),
                prefix_seconds=5, branch_seconds=n-5, steps_per_epoch=100, params_m=2.894018,
                train_params_m=5.12, flops_g=1.062109184, throughput_pairs_s=1600,
                peak_alloc_mb=2800, peak_reserved_mb=3600, phase_costs={"5_9": {}, "10_59": {}, "60_199": {}})
    (folder / "summary.json").write_text(json.dumps(info))
    if n == 5:
        return
    use_i, use_e = name in ("I", "ALL"), name in ("E", "ALL")
    if name != "B":
        logs, grads = [], []
        for e in range(5, 60):
            row = {"epoch": e}
            if use_i and e >= 10:
                row.update(dict.fromkeys(summary.I_DIRECTION_FIELDS, 0))
                row["i9_fn_transfer_sum"] = 0.4
                row["i9_fn_margin_grad_sum"] = 2
            if use_e:
                row.update(dict.fromkeys(summary.E9_MODULE_FIELDS, 0))
                if use_i and e >= 10:
                    row.update(e9_fn_unrestricted_transfer_sum=0.5, e9_fn_transfer_sum=0.25)
            logs.append(json.dumps(row))
            if e in (10, 20, 30, 59):
                for step, norm in ((0, 0), (50, 0.008), (99, 0.012)):
                    probe = dict(epoch=e, step=step, main_grad_norm=1., head_main_grad_norm=2.,
                                 ictpd_ratio=0.1, ictpd_cos=0.5, ecsr_ratio=0.2, ecsr_cos=0.4, ictpd_ecsr_cos=0.3)
                    for part in ("ictpd", "ecsr", "joint"):
                        key = f"head_{part}_delta_"
                        probe.update({key+"grad_norm": norm, key+"ratio": norm/2, key+"cos": 0.5 if norm else None})
                    grads.append(json.dumps(probe))
        (folder / "grad_diag.jsonl").write_text("\n".join(grads))
        (folder / "innovation_stats.jsonl").write_text("\n".join(logs))
    for k in queue.DIAG_KINDS:
        epoch = best if k == "best" else 199 if k == "last" else int(k[6:])
        ref = dict(run=f"Run9_B_{arm['label']}_seed42_strict", kind=k, epoch=10 if k == "best" else epoch)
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
            if name != "B":
                end = e_ref.get("reference", ref)
                start = dict(end, kind=pk, epoch=int(pk[6:]))
                groups0 = {"global": trans, "both_wrong": empty, "both_correct": trans,
                           "candidate_only_correct": empty, "reference_only_correct": empty}
                repair = dict(normal, added_errors=empty, weak_tp_adjacent=empty, weak_tp_other=empty)
                temporal = {**repair, **groups0}
                support = {g: dict(pixels=v["residual"], both_wrong=0, candidate_only_fixed=0,
                                   reference_only_fixed=0, net_fixed=0) for g, v in bins.items()}
                previous["paired"] = dict(start_reference=start, end_reference=end, transitions=groups0,
                                          candidate_transitions=temporal, reference_transitions=temporal,
                                          repair_regions=repair, support_bins=support)
        weights = {g: dict(transfer_sum=0., no_receiver_images_n=0, transferred_images_n=0)
                   for g in ("fn_interior", "fp_far")}
        local = dict(plus=normal, minus=normal)
        evidence = epoch >= 10 and arm["ictpd_mode"] != "off"
        diag = dict(schema="run9-diagnostics-1", run=arm["run"], dataset=arm["dataset"], split="val",
                    subset=dict(size=256, seed=42, fingerprint=arm["dataset"]), checkpoint=dict(epoch=epoch, kind=k),
                    error_groups=groups, error_subtypes={"whole_miss_px": 0}, elapsed_seconds=2, backbone=base,
                    e_reference_comparison=e_ref, cross_epoch=previous,
                    photometric_perturbation=dict(available=True, candidate=normal, reference=normal),
                    ictpd_v9=dict(evidence_strata=dict(available=evidence, student_weighting=weights,
                                                      support_comparison={"bins": bins},
                                                      n_background_flip={"available": False})),
                    ecsr_v9=dict(available=epoch >= 5 and arm["ecsr_mode"] != "off",
                                 scalars=dict.fromkeys(summary.E9_MODULE_FIELDS, 0),
                                 own_selection_coverage={"small_objects": {}}, local_perturbation=local),
                    reference_comparison=dict(reference=ref, normal_transitions=normal, local_perturbation=local))
        (folder / f"diagnostics_val_{k}.json").write_text(json.dumps(diag))


def test_full_report_pairs_diagnostics_and_preserves_head_probe_counts(tmp_path):
    plan = _plan()
    for arm in plan["prefixes"] + plan["arms"]:
        _write_run(tmp_path, arm)
    for run, arm in ((7, "I"), (7, "E"), (8, "B"), (8, "ALL")):
        root = tmp_path / "v1_tier"
        src = next(root.glob(f"Run9_{arm}_SYSU*/*/train_log.csv"))
        dest = root / src.parent.parent.name.replace("Run9", f"Run{run}") / src.parent.name
        dest.mkdir(parents=True)
        (dest / "train_log.csv").write_text(src.read_text())
        (dest / "config.json").write_text(src.with_name("config.json").read_text())
    report = summary.build_report(plan, queue.PLAN, tmp_path)
    assert report["complete"] and report["recommend_seed_confirmation"]
    sysu = report["datasets"]["SYSU-CD-256"]
    assert sysu["run7_best_single"]["arm"] == "E"
    assert sysu["run8_reference"]["B"]["history_0_59_matches"]
    assert sysu["run8_reference"]["B"]["sampling_inputs_match"]
    assert not sysu["run8_reference"]["B"]["supports_stabilization"]
    joint = sysu["arms"]["ALL"]
    assert joint["phase_best"]["60-199"]["epoch"] == 60
    assert joint["trajectory_vs_E"]["intervals"]["10-59"]["f1_wins"] == 50
    assert joint["intervals"]["180-199"]["median_f1_delta_pp"] > 0
    for epoch in ("10", "20", "30", "59"):
        medians = joint["gradient_medians_by_epoch"][epoch]
        counts = joint["gradient_valid_counts_by_epoch"][epoch]
        assert counts["head_joint_delta_cos"] == 2
        assert counts["head_joint_delta_grad_norm"] == 3
        assert medians["main_grad_norm"] == 1.0
        assert medians["head_joint_delta_ratio"] == 0.004
    phase = joint["training_intervals"]["10-29"]
    assert phase["ecsr"]["e9_fn_unrestricted_minus_actual"] == 5
    assert phase["ictpd"]["i9_fn_transfer_fraction"] == pytest.approx(0.2)
    assert joint["diagnostics"]["last"]["paired"]["transitions"]["global"]["target_margin_delta"] == 0
    path = next(tmp_path.glob("v1_tier/Run9_ALL_SYSU*/*/diagnostics_val_epoch_030.json"))
    bad = json.loads(path.read_text())
    bad["cross_epoch"]["paired"]["repair_regions"]["added_errors"]["fn_to_tp"] = 2
    path.write_text(json.dumps(bad))
    failed = summary.build_report(plan, queue.PLAN, tmp_path)
    assert not failed["complete"] and failed["incomplete_arms"] == ["ALL_SYSU"]
    assert not failed["recommend_seed_confirmation"]


def test_collect_only_finished_paired_v9_branches(tmp_path):
    plan = _plan()
    for arm in plan["prefixes"] + plan["arms"]:
        _write_run(tmp_path, arm)
    rows = collect_metrics.collect(tmp_path, "v1_tier")
    assert len(rows) == 8 and all("Run9 arm=" in row["备注"] for row in rows)
    for arm, field, value in [("E", "impl_version", "run8-evidence-2"), ("ALL", "pairing_ok", False)]:
        path = next(tmp_path.glob(f"v1_tier/Run9_{arm}_LEVIR*/*/summary.json"))
        path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    path = next(tmp_path.glob("v1_tier/Run9_I_SYSU*/*/config.json"))
    path.write_text(json.dumps({**json.loads(path.read_text()), "ictpd_mode": "v8_full"}))
    assert len(collect_metrics.collect(tmp_path, "v1_tier")) == 5


def _comparison(fp=0, interior=-1):
    pp = dict(f1=0.01, recall=0.2, precision=0., oa=0., kappa=0., iou=0.01)
    tail = dict(mean_delta_pp=pp, mean_delta_px=dict(fp=fp, fn_interior=interior))
    return dict(intervals={"180-199": tail}, best_delta_pp=dict(f1=0.))


def test_tail_recovery_is_distinct_from_stabilization():
    comp = _comparison()
    ok = summary._sysu_stability(comp, True, True)
    assert ok["supports_stabilization"] and ok["control_anchor"] is None
    assert not summary._sysu_stability(_comparison(fp=1), True, True)["supports_stabilization"]
    # Recover 100k internal FN at the expense of 140k extra FP on Run8 SYSU-B.
    comp = _comparison(140000, -100000)
    comp["intervals"]["180-199"]["mean_delta_pp"].update(
        recall=0.17719, precision=-0.21867, oa=-0.01526, f1=0.00844, iou=0.01165, kappa=-0.00623)
    result = summary._sysu_stability(comp, True, True)
    assert result["tail_recall_recovered"] and not result["tail_fp_tradeoff_clear"]
    assert not result["supports_stabilization"] and result["control_anchor"] is None


@pytest.mark.parametrize("metric", ["precision", "oa", "kappa", "iou", "recall", "f1"])
def test_stability_rejects_tail_regression(metric):
    comp = _comparison()
    comp["intervals"]["180-199"]["mean_delta_pp"][metric] = -0.001
    assert not summary._sysu_stability(comp, True, True)["supports_stabilization"]


def test_unpaired_history_takes_priority_over_persistent_underprediction():
    comp = _comparison(interior=0)
    for paired, sampling in ((False, True), (True, None), (True, False)):
        result = summary._sysu_stability(comp, paired, sampling)
        assert result["requires_same_59_control"] and result["control_anchor"] == "B8-59"
        assert not result["supports_stabilization"]
    assert summary._sysu_stability(comp, True, True)["control_anchor"] == "B9-59"
    comp = _comparison()
    comp["best_delta_pp"]["f1"] = -0.01
    assert not summary._sysu_stability(comp, True, True)["supports_stabilization"]


def test_gpu_memory_report_tracks_own_pid_and_distinct_peaks(monkeypatch):
    from tools import smoke_run8 as smoke

    rows = f"1, 17000\n{smoke.os.getpid()}, 3722\n"
    monkeypatch.setattr(smoke.subprocess, "check_output", lambda *a, **kw: rows)
    assert smoke._process_mib() == 3722
    samples = [dict(epoch=e, peak_alloc_mb=a, peak_reserved_mb=r, process_mib=p)
               for e, a, r, p in [(5, 1, 2, 4), (10, 3, 4, 5), (30, 7, 8, 9),
                                  (59, 6, 9, 10), (60, 1, 4, 6), (60, 2, 8, 11)]]
    result = smoke._memory_report(samples)
    assert (result["peak_alloc_mb"], result["peak_reserved_mb"], result["max_sampled_process_mib"]) == (7, 9, 11)
    assert result["samples"] == samples


def test_fp_pressure_normalizes_after_pooling():
    from tools.run9_fp_pressure import aggregate

    batches = [{name: dict(q=q, weak_pressure=p) for name in ("A", "B", "C")}
               for q, p in ((1, 3), (3, 1), (0, 0))]
    assert aggregate(batches)["C"]["pressure_per_q"] == 1
    assert aggregate(batches[-1:])["A"]["pressure_per_q"] is None



def test_gpu0_auto_budget_and_failed_smoke(tmp_path, monkeypatch):
    args = queue.build_parser().parse_args(["--auto-start", "--output-root", str(tmp_path)])
    assert args.gpu == 0 and args.auto_start
    plan = _plan()
    memory = dict(peak_reserved_mb=3530, max_sampled_process_mib=3700, device_total_mib=32607)
    assert queue.memory_budget(memory, 8) == (4224, 7)
    assert queue.memory_budget(dict(memory, peak_reserved_mb=3800), 4) == (4352, 4)

    def wait(threshold, interval, gpu, **kwargs):
        assert (threshold, gpu) == (4608, 0)
        return 31000

    def smoke(cmd, cwd, stdout, env):
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and "--strict-assets" in cmd
        json.dump(dict(passed=True, arms_checked=plan["arms"], training_memory=memory), stdout)
        return queue.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(queue, "wait_gpu_free", wait)
    monkeypatch.setattr(queue.subprocess, "run", smoke)
    queue.prepare_gpu(args, plan)
    assert (args.min_free_mib, args.max_parallel) == (4224, 7)
    monkeypatch.setattr(queue.subprocess, "run", lambda cmd, **kw: queue.subprocess.CompletedProcess(cmd, 1))
    with pytest.raises(queue.QueueError, match="smoke failed"):
        queue.prepare_gpu(args, plan)
