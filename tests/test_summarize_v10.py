"""Exercise the Run10 summary with two complete paired histories and fixed-subset ledgers."""
import csv
import json

import pytest

from models import run10
from models.metrics import metrics_from_counts
from tools import summarize_v10_val as report

ZERO = dict.fromkeys(run10.FLIPS, 0)
SAMPLE = dict(size=256, seed=42, indices=list(range(256)), names=list(map(str, range(256))), is_full_val=False)


def dump(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def diagnostic(arm, folder, kind, best):
    name = arm["arm"]
    counts = dict(tp=10, fp=2, fn=1, tn=87)
    flips = dict(ZERO, **{"base_" + k: v for k, v in counts.items()})
    table = {"global": flips, **{k: dict.fromkeys(flips, 0) for k in report.START}}
    table["both_correct"] = dict(flips, base_fp=0, base_fn=0)
    table["both_wrong"] = dict(flips, base_tp=0, base_tn=0)

    def point(who, which):
        epoch = best[who] if which == "best" else 199 if which == "last" else int(which[6:])
        return dict(run=f"Run10_{who}_{arm['label']}_seed42_strict", arm=who, kind=which, epoch=epoch,
                    validation_weights="ema" if arm["label"] == "SYSU" and epoch >= 5 else "online")

    previous = report.PREVIOUS_KIND.get(kind)
    cross = dict(available=bool(previous), paired={})
    if previous:
        cross.update(reference=point(name, previous), normal_transitions=table)
    views = dict.fromkeys(("normal", "photometric", "shift_1px", "same_source"), {"metrics": counts})
    entry = dict(schema="run10-diagnostics-2", dataset=arm["dataset"], split="val", errors=[],
                 config=dict(architecture="C10", impl_version="run10-evidence-2"),
                 subset=SAMPLE, views=views, backbone=counts, region=counts, checkpoint=point(name, kind),
                 detail_transitions=table, cross_epoch=cross, elapsed_seconds=1, confidence={},
                 error_groups={}, error_subtypes={}, ictpd_v10={}, ecsr_v10={}, detail_objects={})
    for ref in ("B", "I", "E") if name == "ALL" else ("B",):
        field = ("reference" if ref == "B" else ref.lower() + "_reference") + "_comparison"
        entry[field] = dict(reference=point(ref, kind), normal_transitions=table, objects={})
        if previous and ref != name:
            cross["paired"][ref] = dict(start_reference=point(ref, previous), end_reference=point(ref, kind),
                                        transitions=table, candidate_transitions=table, reference_transitions=table)
    dump(folder / f"diagnostics_val_{kind}.json", entry)


def write_run(root, arm):
    folder = root / "v1_tier" / arm["run"] / arm["dataset"]
    folder.mkdir(parents=True)
    name = arm["arm"]
    raw = name == "RAW"
    ema = run10.SYSU_EMA if arm['label'] == 'SYSU' else None
    n = 5 if name == "PREFIX" else 200
    gains = dict(PREFIX=0, B=0, I=2, E=3, ALL=4, RAW=0)
    best = dict(PREFIX=0, B=0, I=5, E=6, ALL=7, RAW=0)
    rows, logs = [], []
    for epoch in range(n):
        gain = gains[name] if epoch >= best[name] else 0
        error = 20 - gain
        tp, fp, fn, tn = 100-error, error, error, 900-error
        metrics = metrics_from_counts(tp, fp, fn, tn)
        rows.append(dict(protocol="strict", eval_split="val", epoch=epoch, main_loss=1,
                         tp=tp, fp=fp, tn=tn, fn=fn, fn_interior=fn, fn_edge=0, fp_far=fp, fp_empty=0,
                         fp_1px=0, fp_2_4px=0, region_tp=tp, region_fp=fp, region_fn=fn, region_tn=tn,
                         region_f1=metrics["f1"], balanced_brier=.25, detail_mean_abs_max=0,
                         extreme_fn=0, extreme_fp=0, **ZERO))
        conf = .01 * min(1, max(0, (epoch-19)/10)) if arm["label"] == "SYSU" and not raw else 0
        pulse = report.pulse_schedule(epoch, 5, 5, 60, 120)
        i, e = (arm[k + "_weight"] * pulse for k in ("ictpd", "ecsr"))
        logs.append(json.dumps(dict(epoch=epoch, main_loss=1, total_loss=1 + conf + i + e,
                                    i_weight_eff=i, e_weight_eff=e, ictpd_loss=1 if i else None,
                                    ecsr_loss=1 if e else None, clip_fraction=0, clipped_grad_norm=.3,
                                    confidence_weight=conf, confidence_loss=1, **dict.fromkeys(report.SUPPORT_FIELDS, 0),
                                    i10_loss_q=None, i10_spectral_delta=None, e10_loss_protect=None,
                                    detail_groups=dict(phase=[ZERO]*16))))
    with (folder / "train_log.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "innovation_stats.jsonl").write_text("\n".join(logs))
    proto = dict(policy="pulse", start=5, ramp=5, decay_start=60, end=120, evidence_start=5)
    proto.update({k: v for k, v in arm.items() if k.startswith(("ictpd_", "ecsr_"))})
    dump(folder / "summary.json", dict(
        architecture="C10", run10_raw=raw, run=arm["run"], dataset=arm["dataset"], seed=42,
        protocol="strict", eval_split="val", test_pending=True, epochs=n, epochs_planned=200,
        impl_version="run10-evidence-2", pairing_ok=True, params_m=2.925610, train_params_m=2.925610,
        sysu_ema=ema, validation_weights='ema' if ema and best[name]>=5 else 'online',
        prefix_run=f"Run10_{'B' if raw else 'PREFIX'}_{arm['label']}_seed42_strict", finished=True,
        flops_g=1.12077, innovation=proto, best_epoch=best[name], best_f1=metrics["f1"], prefix_best=best[name]<5,
        steps_per_epoch=3, prefix_seconds=5, branch_seconds=195, peak_alloc_mb=1200, phase_costs={}))
    dump(folder / "config.json", dict(sysu_ema=ema, seed=42, batch_size=16, workers=8, world_size=1, steps_per_epoch=3,
                                      crop_size=256, aug="basic", limit_train=None, cutmix_prob=0.,
                                      split_fingerprints=dict(train={"lines": 48}, val={"lines": 8})))
    if name in ("I", "E", "ALL"):
        probe = dict(ictpd_ecsr_cos=None, before_clip=1.2, after_clip=1.)
        for k in ("ictpd", "ecsr"):
            if arm[k + "_weight"]:
                probe.update({k + "_grad_norm": .5, k + "_main_grad_norm": 2, k + "_ratio": .25})
        (folder / "grad_diag.jsonl").write_text("\n".join(
            json.dumps(dict(epoch=e, step=s, **probe)) for e in run10.PROBE_EPOCHS for s in range(3)))
    if name not in ("PREFIX", "RAW"):
        for kind in report.DIAG_KINDS:
            diagnostic(arm, folder, kind, best)
    return folder


def test_main_and_raw_reports(tmp_path):
    plan = report.load_plan(report.PLAN)
    folders = {a["id"]: write_run(tmp_path, a) for a in [*plan["prefixes"], *plan["arms"], plan["raw"]]}
    r = report.build_report(plan, report.PLAN, tmp_path)
    assert r["complete"], {k: v["errors"] for k, v in r["arms"].items()}
    assert r["all_pass_both_datasets"] and r["recommend_seed_confirmation"]
    assert sum(len(v["gradients"]) for v in r["arms"].values()) == 72
    for ds in r["datasets"].values():
        assert ds["actual_training_seconds"] == 785 and ds["diagnostic_seconds"] == 20
        assert "vs_Run9_ALL" in ds["history"]
        assert ds["best_error_delta_px"]["ALL"] == {"fp": -4, "fn": -4}
        assert ds["history"]["best_prior"]["all_above_history"] == (ds["label"] == "SYSU")
    extension = report.build_report(plan, report.PLAN, tmp_path, "extension")
    assert extension["complete"] and extension["all_pass_both_datasets"]
    assert set(extension["arms"]).isdisjoint(r["arms"])
    assert len(extension["arms"]) == 8
    for key, goal in (("WHU-CD-256", 95), ("CDD-CD-256", 98)):
        result = extension["datasets"][key]
        assert result["target"]["threshold_percent"] == goal
        assert result["target"]["test_pass"] is None
        assert result["target"]["all_val_minus_target_pp"] < 0
        assert result["actual_training_seconds"] == 785 and result["diagnostic_seconds"] == 20
    raw = report.build_report(plan, report.PLAN, tmp_path, "raw")
    assert raw["complete"] and raw["support"] is False
    path = folders["ALL_SYSU"] / "diagnostics_val_last.json"
    d = json.loads(path.read_text())
    del d["cross_epoch"]["paired"]["I"]
    dump(path, d)
    broken = report.build_report(plan, report.PLAN, tmp_path)
    assert not broken["complete"] and not broken["recommend_seed_confirmation"]
    assert broken["incomplete_arms"] == ["ALL_SYSU"]
    assert "missing cross-epoch reference" in broken["arms"]["ALL_SYSU"]["errors"][0]


def test_missing_gradient_probe_and_impossible_flips(tmp_path):
    (tmp_path / "grad_diag.jsonl").write_text("")
    with pytest.raises(report.SummaryError, match="gradient probe"):
        report.read_gradients(tmp_path, dict(arm="I"), run10.PROBE_EPOCHS, 3)
    cm = dict(tp=1, fp=0, fn=0, tn=1)
    with pytest.raises(report.SummaryError, match="flip counts"):
        report._flips(cm, cm, dict(ZERO, fn_to_tp=1, tp_to_fn=1))
