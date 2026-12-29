"""Run7 prefixes are training history, never leaderboard entries."""
import json
import pytest

from tools import collect_metrics as metrics


def test_prefix_is_not_an_arm(tmp_path):
    dry = tmp_path / "v1_tier" / "Run7_PREFIX_SYSU_seed42_strict" / "SYSU-CD-256"
    dry.mkdir(parents=True)
    header = "epoch,protocol,eval_split,tp,fp,fn,tn\n"
    rows = [f"{i},strict,val,12,{2 if i == 0 else 1},1,24\n" for i in range(200)]
    (dry / "train_log.csv").write_text(header + "".join(rows[:5]))
    run = "Run7_ALL_SYSU_seed42_strict"
    cfg = dict(dataset=dry.name, run=run, version="v1_tier", impl_version="run7-evidence-1",
               protocol="strict", seed=42, ictpd_mode="v7_full", ecsr_mode="v7_full",
               router_mode="off", ictpd_weight=0.008, ecsr_weight=0.025,
               innovation_policy="pulse", innovation_start=5, innovation_ramp=5,
               innovation_decay_start=30, innovation_end=60, ecsr_student_start=5,
               ictpd_student_start=10, evidence_start=10, epochs=200)
    ds = tmp_path / "v1_tier" / run / dry.name
    ds.mkdir(parents=True)
    log = ds / "train_log.csv"
    (ds / "config.json").write_text(json.dumps(cfg))
    log.write_text(header + "".join(rows[:5]))
    assert metrics.collect(tmp_path, "v1_tier") == []
    log.write_text(header + "".join(rows))
    assert metrics.collect(tmp_path, "v1_tier") == []
    summary = dict(run=run, protocol="strict", finished="done", epochs=200, pairing_ok=True,
                   prefix_run=dry.parent.name, best_epoch=1, best_f1=metrics.metrics_from_counts(12, 1, 1, 24)["f1"])
    (ds / "summary.json").write_text(json.dumps(summary))
    log.write_text(header + "".join(rows[:90] + rows[91:]))
    assert metrics.collect(tmp_path, "v1_tier") == []
    log.write_text(header + "".join(rows))
    rows = metrics.collect(tmp_path, "v1_tier")
    assert len(rows) == 1 and rows[0]["Run"] == run and rows[0]["Protocol"] == "strict-val"
    assert "Run7 arm=ALL" in rows[0]["备注"] and rows[0]["Best Epoch"] == 1
    with pytest.raises(RuntimeError, match="ictpd_weight"):
        metrics.build_record(ds, log, metrics.parse_log(log), {**cfg, "ictpd_weight": 0.025}, {})


def test_paired_date_uses_training_completion_in_beijing(tmp_path):
    run = "Run7_B_LEVIR_seed42_strict"
    root = tmp_path / "v1_tier"
    log = root / run / "LEVIR-CD-256" / "train_log.csv"
    log.parent.mkdir(parents=True)
    log.touch()
    tasks = [
        dict(kind="diagnose", run=run, status="completed", finished_utc="2026-12-27T01:00:00Z"),
        dict(kind="train", run=run, status="completed", finished_utc="2026-12-25T23:30:00Z"),
    ]
    (root / "Run7_queue_state.json").write_text(json.dumps(dict(tasks=tasks)))
    assert metrics._training_date(log) == "2026-12-26"
