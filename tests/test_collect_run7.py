"""Run7 prefixes are training history, never leaderboard entries."""
import json
import pytest

from tools import collect_metrics as metrics


def test_prefix_is_not_an_arm(tmp_path):
    dry = tmp_path / "v1_tier" / "Run7_PREFIX_SYSU_seed42_strict" / "SYSU-CD-256"
    dry.mkdir(parents=True)
    csv = "epoch,protocol,eval_split,tp,fp,fn,tn\n0,strict,val,12,2,1,23\n1,strict,val,12,1,1,24\n"
    (dry / "train_log.csv").write_text(csv)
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
    log.write_text(csv)
    (ds / "config.json").write_text(json.dumps(cfg))
    rows = metrics.collect(tmp_path, "v1_tier")
    assert len(rows) == 1 and rows[0]["Run"] == run and rows[0]["Protocol"] == "strict-val"
    assert "Run7 arm=ALL" in rows[0]["备注"] and rows[0]["Best Epoch"] == 1
    with pytest.raises(RuntimeError, match="ictpd_weight"):
        metrics.build_record(ds, log, metrics.parse_log(log), {**cfg, "ictpd_weight": 0.025}, {})
