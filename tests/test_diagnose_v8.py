"""Run8 checkpoint pairing, geometric supports and forward-only validation diagnostics."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from models.build import build_model
from models.innovations.ictpd_v8 import ICTPDV8
from tools import diagnose_v8 as d8


def test_split_and_paired_kind():
    args = d8.build_parser().parse_args([
        "--checkpoint", "i", "--reference-checkpoint", "b", "--dataset", "SYSU",
        "--output", "ignored", "--split", "test",
    ])
    with pytest.raises(d8.ToolError, match="only allow --split val"):
        d8.run_diagnostics(args)
    candidate = dict(arm="ALL", seed=42, kind="best", epoch=140)
    e = dict(candidate, epoch=146, arm="E")
    d8._validate_pair(candidate, e, "E")
    with pytest.raises(d8.ToolError, match="kind"):
        d8._validate_pair(candidate, dict(e, kind="epoch_030"), "E")
    with pytest.raises(d8.ToolError, match="seed"):
        d8._validate_pair(candidate, dict(e, seed=43), "E")
    with pytest.raises(d8.ToolError, match="expected Run8 B"):
        d8._validate_pair(candidate, e)


def test_partition_is_disjoint_and_rejects_ignored_pixels():
    gt = torch.tensor([[[True, True, False, False, False]]])
    valid = torch.tensor([[[True, True, True, True, False]]])
    base = torch.tensor([[[False, True, True, False, False]]])
    state = {
        "selected": torch.zeros((1, 4, 1, 5), dtype=torch.bool),
        "intervention_region": torch.tensor([[[True, True, True, False, False]]]),
    }
    state["selected"][0, 1, 0, 0] = True
    regions = d8._regions(state)
    transitions = d8._net_transitions(d8.transitions_from_masks(base, ~base, valid, gt, regions))
    assert transitions["global"]["pixels"] == 4
    for key in ("pixels", "fn_to_tp", "tp_to_fn", "fp_to_tn", "tn_to_fp"):
        assert sum(transitions[group][key] for group in regions) == transitions["global"][key]
    assert transitions["selected_errors"]["net_fn_recovered"] == 1
    assert transitions["region_remainder"]["net_fn_recovered"] == -1
    assert transitions["region_remainder"]["net_fp_removed"] == 1
    assert transitions["outside_region"]["net_fp_removed"] == -1


def test_small_object_turnover_and_common_interiors():
    gt = torch.zeros((1, 24, 24), dtype=torch.bool)
    gt[0, 0, 0] = gt[0, 1, 1] = gt[0, 0, 20] = True
    gt[0, 10:15, 10:15] = True
    reserved = torch.zeros_like(gt)
    reserved[0, 0, 0] = True
    base, pred = torch.zeros_like(gt), torch.zeros_like(gt)
    base[0, 0, 20] = base[0, 10, 10] = True
    pred[0, 1, 1] = pred[0, 11, 11] = pred[0, 1, 2] = True
    pairs = d8.ObjectPairs()
    pairs.add(gt, torch.ones_like(gt), base, pred, reserved, 2)
    rows = pairs.report()
    assert rows["small"]["objects"] == 2
    assert rows["small"]["reference_missed_area_px"] == 2
    assert rows["small"]["candidate_missed_area_px"] == 1
    assert rows["small"]["candidate_recall"] == pytest.approx(1 / 3)
    assert rows["small"]["candidate_band_fp"] == 1
    assert rows["small"]["new_whole_misses"] == 1
    assert rows["reserved_small"]["recovered_objects"] == 1
    assert rows["reserved_small"]["new_whole_misses"] == 0
    assert rows["all"]["common_hit_objects"] == 1
    assert rows["all"]["reference_common_interior_fn"] == 9
    assert rows["all"]["candidate_common_interior_fn"] == 8


def test_origin_error_support_correction_and_neighborhood_damage():
    y = torch.zeros((1, 12, 12), dtype=torch.bool)
    y[0, 2, 2:5] = True
    main = torch.zeros(1, 2, 12, 12)
    main[0, 1, 2, 3:5] = torch.tensor([-0.25, -1.])
    groups = torch.zeros(1, 4, 12, 12, dtype=torch.bool)
    groups[:, 0] = y
    selected = torch.zeros_like(groups)
    selected[0, 0, 2, 2] = True
    state = dict(y=y, valid=torch.ones_like(y), pred=torch.zeros_like(y),
                 groups=groups, selected=selected)
    signals = {"support": (y.float(), torch.zeros_like(y).float())}
    nxt = torch.zeros_like(y)
    nxt[0, 2, 3] = nxt[0, 3, 4] = nxt[0, 11, 11] = True
    tracker = d8.SupportComparison()
    tracker.add(main, state, signals, True, nxt)
    out = tracker.report()
    b = out["bins"]["support/fn_interior/lt1"]
    assert b["eligible"] == b["positive"] == 2
    assert b["residual"] == 1 and b["correction_rate"] == 1
    assert out["bins"]["support/fn_interior/1_to_2"]["correction_rate"] == 0
    assert out["bins"]["support/fn_interior/ge2"]["correction_rate"] is None
    regions = out["neighborhoods"]["support"]
    assert regions["inside"]["net_fn_recovered"] == 1
    assert regions["inside"]["net_fp_removed"] == -1
    assert regions["outside"]["net_fp_removed"] == -1
    first = out["neighborhoods"]["support/fn_interior/lt1"]
    second = out["neighborhoods"]["support/fn_interior/1_to_2"]
    empty = out["neighborhoods"]["support/fn_interior/ge2"]
    assert first["inside"]["net_fp_removed"] == second["inside"]["net_fp_removed"] == -1
    assert empty["inside"]["pixels"] == 0 and empty["outside"]["pixels"] == y.numel()


def test_support_opposite_and_zero_partition_remaining_origin_errors():
    y = torch.zeros(1, 3, 4, dtype=torch.bool)
    y[:, 0] = True
    groups = torch.zeros(1, 4, 3, 4, dtype=torch.bool)
    groups[:, 0, 0] = groups[:, 3, 2] = True
    selected = torch.zeros_like(groups)
    selected[:, 0, 0, 3] = selected[:, 3, 2, 3] = True
    state = dict(y=y, valid=torch.ones_like(y), pred=~y, groups=groups, selected=selected)
    main = torch.zeros(1, 2, 3, 4)
    main[:, 1] = torch.where(y, -0.5, 0.5)
    v = torch.zeros_like(main[:, :1])
    c = torch.zeros_like(v)
    v[:, :, :, 0] = c[:, :, :, 1] = 0.75
    v[:, :, :, 2] = 0.125  # Neutral under the noise margin.
    maps = {"scales": [dict(C=c, V=v, N=torch.full_like(v, 0.25), active=True)]}
    signals = d8._signals(ICTPDV8(), y.long(), maps)
    nxt = state["pred"].clone()
    nxt[:, :, 0] = y[:, :, 0]
    nxt[:, :, 2:] = y[:, :, 2:]
    for subtract_e in (True, False):
        tracker = d8.SupportComparison()
        tracker.add(main, state, signals, subtract_e, nxt)
        rows = tracker.report()["bins"]
        assert len(rows) == 24
        for group, rates in (("fn_interior", [1, 0, 1]), ("fp_far", [0, 1, 1])):
            bins = [rows[f"{name}/{group}/lt1"] for name in ("support", "opposite", "zero")]
            assert [row["positive"] for row in bins] == [1, 1, 2]
            assert [row["residual"] for row in bins] == [1, 1, 1 if subtract_e else 2]
            assert [row["remaining_eligible"] for row in bins] == [3 if subtract_e else 4] * 3
            assert sum(row["conditional_coverage"] for row in bins) == pytest.approx(1)
            assert [row["correction_rate"] for row in bins] == rates
            assert [row["residual_mass"] for row in bins] == [0.5, 0.5, 0.]


def _checkpoint(tmp_path, arm, epoch, name):
    cfg = {
        "dataset": "SYSU-CD-256", "run": f"Run8_{arm}_SYSU_seed42_strict",
        "impl_version": "run8-evidence-2", "protocol": "strict", "seed": 42,
        "tfm_mode": "diff_mean", "router_mode": "off",
        "ictpd_mode": "v8_full" if arm in ("I", "ALL") else "off",
        "ecsr_mode": "v8_full" if arm in ("E", "ALL") else "off",
    }
    net = build_model(cfg, pretrained=False)
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.zero_()
        if arm in ("I", "ALL"):
            net.ictpd.used_ref_valid.fill_(1)
            net.ictpd.used_q90.fill_(1)
            net.ictpd.used_ref_epoch.fill_(epoch - 1)
    path = tmp_path / arm / name
    path.parent.mkdir(exist_ok=True)
    (path.parent / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.save(dict(epoch=epoch, prefix_best=epoch < 5, model=net.state_dict(), args=cfg), path)
    return str(path)


@pytest.fixture
def small_val(tmp_path):
    root = tmp_path / "SYSU-CD-256" / "val"
    for name in ("T1", "T2", "GT"):
        folder = root / name
        folder.mkdir(parents=True)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[4:7, 4:7] = 255
        Image.fromarray(mask).save(folder / "a.png")
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield [
        "--data-root", str(tmp_path), "--dataset", "SYSU", "--workers", "0",
        "--device", "cpu", "--output", str(tmp_path / "diag.json"),
        "--small-object-threshold-px", "9",
    ]
    torch.set_num_threads(prior)


def test_run8_end_to_end_all_epoch_030(tmp_path, small_val):
    current = "diagnostic_epoch_030.pth"
    b, e, candidate = (_checkpoint(tmp_path, arm, 30, current) for arm in ("B", "E", "ALL"))
    previous = _checkpoint(tmp_path, "ALL", 10, "diagnostic_epoch_010.pth")
    argv = small_val + ["--checkpoint", candidate, "--reference-checkpoint", b,
                        "--e-reference-checkpoint", e, "--previous-checkpoint", previous]
    assert d8.main(argv) == 0
    report = json.loads((tmp_path / "diag.json").read_text(encoding="utf-8"))
    assert report["schema"] == "run8-diagnostics-1" and report["elapsed_seconds"] > 0
    assert report["reference_comparison"]["reference"]["kind"] == "epoch_030"
    assert report["e_reference_comparison"]["reference"]["arm"] == "E"
    assert report["e_reference_comparison"]["normal_transitions"]["selected_errors"]["pixels"] == 9
    assert report["e_reference_comparison"]["normal_transitions"]["fn_interior"]["base_fn"] == 1
    assert report["cross_epoch"]["reference"]["kind"] == "epoch_010"
    assert report["cross_epoch"]["support_comparison"]["bins"]["support/fn_interior/lt1"]["eligible"] == 1
    assert report["backbone"]["fn"] == 9
    assert report["error_subtypes"]["whole_miss_px"] == 9
    assert report["diagnostic_protocol"]["independent_n_view"]
    evidence = report["ictpd_v8"]["evidence_strata"]
    assert evidence["available"] and evidence["regions"]["fn_edge"]["count"] == 8
    assert evidence["student_weighting"]["fn_interior"]["remaining_n"] == 0
    assert "n_background_flip" in evidence and "n_background_flip_same_view" in evidence
    assert len(evidence["support_comparison"]["bins"]) == 24
    assert evidence["support_comparison"]["bins"]["zero/fn_interior/lt1"]["conditional_coverage"] is None
    e8 = report["ecsr_v8"]
    assert e8["own_selection_coverage"]["small_objects"]["coverage"] == 1
    assert e8["pixel_quota_coverage"]["small_objects"]["coverage"] == 1
    for key in ("own_selection_coverage", "pixel_quota_coverage"):
        assert e8[key]["fn_edge"]["selected_pixels"] == 8
        assert e8[key]["fp_far"]["coverage"] is None
    assert e8["local_perturbation"]["plus"]["global"]["base_fn"] == 9
    assert e8["scalars"]["e8_loss"] > 0
    assert e8["shared_candidate_scalars"]["e8_fn_n"] == 9
    args = d8.build_parser().parse_args(argv)
    args.previous_checkpoint = candidate
    with pytest.raises(d8.ToolError, match="preceding fixed epoch"):
        d8.run_diagnostics(args)


def test_mismatched_algorithm_in_checkpoint_is_rejected():
    record = dict(config={"impl_version": d8.IMPL_VERSION}, ckpt={}, modes={},
                  args={"impl_version": "run8-evidence-1"})
    with pytest.raises(d8.ToolError, match="config and checkpoint"):
        d8._checkpoint_info(record, "SYSU-CD-256")


def test_prefix_best_needs_matching_e_only_for_all(tmp_path, small_val):
    b = _checkpoint(tmp_path, "B", 3, "best.pth")
    candidate = _checkpoint(tmp_path, "ALL", 3, "best.pth")
    args = d8.build_parser().parse_args(small_val + ["--checkpoint", b, "--reference-checkpoint", b])
    report = d8.run_diagnostics(args)
    assert report["checkpoint"]["prefix_best"]
    assert not report["ictpd_v8"]["available"]
    assert not report["ecsr_v8"]["available"]
    assert not report["cross_epoch"]["available"]
    assert not report["e_reference_comparison"]["available"]
    assert not report["diagnostic_protocol"]["independent_n_view"]
    args.checkpoint = candidate
    with pytest.raises(d8.ToolError, match="--e-reference-checkpoint"):
        d8.run_diagnostics(args)
