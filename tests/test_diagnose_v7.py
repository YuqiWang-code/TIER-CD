"""CPU validation of paired checkpoints, object coverage and I7 evidence diagnostics."""

import json
from collections import Counter

import numpy as np
import pytest
import torch
from PIL import Image

from models.build import build_model
from tools import diagnose_v7 as d7


def test_run7_rejects_test_split():
    args = d7.build_parser().parse_args([
        "--checkpoint", "i", "--reference-checkpoint", "b", "--dataset", "SYSU",
        "--output", "ignored", "--split", "test",
    ])
    with pytest.raises(d7.ToolError, match="only allow --split val"):
        d7.run_diagnostics(args)


def test_matching_reference_kind_and_epoch():
    ref = dict(run="Run7_B_SYSU_seed42_strict", seed=42, ictpd_mode="off", ecsr_mode="off",
               kind="best", epoch=8)
    candidate = dict(ref, run="Run7_E_SYSU_seed42_strict", ecsr_mode="v7_full", epoch=27)
    d7._validate_pair(candidate, ref)
    with pytest.raises(d7.ToolError, match="kind"):
        d7._validate_pair(dict(candidate, kind="epoch_030", epoch=30), ref)
    with pytest.raises(d7.ToolError, match="epoch"):
        d7._validate_pair(dict(candidate, kind="last"), dict(ref, kind="last"))
    with pytest.raises(d7.ToolError, match="baseline B"):
        d7._validate_pair(candidate, candidate)


def test_n_decile_uses_subset_and_clean_tn_denominator():
    # Both tied highest observations are in the second batch. The first
    # was already a false positive and must not dilute the new-FP rate.
    n = np.array([0] * 18 + [0.2, 0.2], dtype=np.float32)
    pred = np.zeros_like(n, dtype=bool)
    pred[18] = True
    photo = pred.copy()
    photo[[1, 19]] = True
    result = d7._n_background_flip([(n[i:i+10], pred[i:i+10], photo[i:i+10]) for i in (0, 10)])
    assert result["high"] == dict(background_pixels=2, base_tn=1, new_fp_px=1, new_fp_rate=1.0)
    assert result["low"]["new_fp_rate"] == pytest.approx(1/18)
    flat = d7._n_background_flip([(n[:10], pred[:10], photo[:10])])
    assert not flat["available"] and flat["low"]["new_fp_rate"] is None


def test_small_target_coverage_distinguishes_whole_miss_from_detected_interior():
    gt = torch.zeros(1, 16, 16, dtype=torch.bool)
    gt[0, 0, 0] = gt[0, 1, 1] = True
    gt[0, 6:11, 6:11] = True
    pred = torch.zeros_like(gt)
    pred[0, 6, 6] = True
    selected = torch.zeros(1, 4, 16, 16, dtype=torch.bool)
    selected[0, 1, 0, 0] = selected[0, 0, 8, 8] = True
    acc = Counter()
    d7._add_coverage(acc, gt, pred, {"selected": selected}, 2)
    rows = d7._coverage_report(acc)
    assert rows["whole_miss"]["error_pixels"] == 2
    assert rows["small_objects"]["coverage"] == 0.5
    assert rows["detected_interior"]["coverage"] == pytest.approx(1/9)
    assert rows["detected_edge"]["error_pixels"] == 15
    # The diagonal pair is a single 8-connected component.
    small, _ = d7._component_masks(gt, pred, 1)
    assert not small.any()


def _checkpoint(tmp_path, arm, epoch, name):
    cfg = {
        "dataset": "SYSU-CD-256", "run": f"Run7_{arm}_SYSU_seed42_strict",
        "impl_version": "run7-evidence-1", "protocol": "strict", "seed": 42,
        "tfm_mode": "diff_mean", "router_mode": "off",
        "ictpd_mode": "v7_full" if arm == "ALL" else "off",
        "ecsr_mode": "v7_full" if arm == "ALL" else "off",
    }
    net = build_model(cfg, pretrained=False)
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.zero_()
        if arm == "ALL":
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


def test_diagnose_epoch_real_models_cpu(tmp_path, small_val):
    name = "diagnostic_epoch_010.pth"
    reference = _checkpoint(tmp_path, "B", 10, name)
    candidate = _checkpoint(tmp_path, "ALL", 10, name)
    assert d7.main(small_val + ["--checkpoint", candidate, "--reference-checkpoint", reference]) == 0
    report = json.loads((tmp_path / "diag.json").read_text(encoding="utf-8"))
    assert report["schema"] == "run7-diagnostics-1"
    assert report["checkpoint"]["kind"] == "epoch_010"
    assert report["reference_comparison"]["reference"]["kind"] == "epoch_010"
    assert report["backbone"]["fn"] == 9
    points = {p["threshold"]: p for p in report["threshold_sweep"]["points"]}
    assert points[0.5]["fn"] == 9 and points[0.5]["tn"] == 64 * 64 - 9
    assert points[0.05]["tp"] == 9 and points[0.05]["fp"] == 64 * 64 - 9
    assert report["error_groups"]["fn_interior"] == 1
    assert report["error_subtypes"]["whole_miss_px"] == 9
    i7 = report["ictpd_v7"]["evidence_strata"]
    assert i7["available"] and i7["regions"]["fn_edge"]["count"] == 8
    weights = i7["student_weighting"]
    assert weights["fn_interior"]["abs_margin_gradient_sum"] > 0
    assert weights["fn_edge"]["mean_increment"] == 0
    scalars = report["ictpd_v7"]["scalars"]
    assert scalars["i7_fp_far_boost_fraction"] is weights["fp_far"]["nonzero_fraction"] is None
    assert scalars["i7_fp_far_boost_mean"] is weights["fp_far"]["mean_increment"] is None
    assert scalars["i7_fn_interior_boost_mean"] == weights["fn_interior"]["mean_increment"]
    assert sum(v["normalized_weight_share"] for v in weights.values()) == pytest.approx(1)
    e7 = report["ecsr_v7"]
    assert e7["own_selection_coverage"]["small_objects"]["coverage"] == 1
    assert e7["local_perturbation"]["plus"]["global"]["base_fn"] == 9
    assert e7["scalars"]["e7_loss"] > 0


def test_prefix_best_and_self_comparison(tmp_path, small_val):
    b = _checkpoint(tmp_path, "B", 3, "best.pth")
    candidate = _checkpoint(tmp_path, "ALL", 3, "best.pth")
    for model in (b, candidate):
        args = d7.build_parser().parse_args(small_val + ["--checkpoint", model, "--reference-checkpoint", b])
        report = d7.run_diagnostics(args)
        assert report["checkpoint"]["prefix_best"]
        assert not report["ictpd_v7"]["student_active_at_checkpoint"]
        assert not report["ictpd_v7"]["available"]
        assert not report["ictpd_v7"]["evidence_strata"]["available"]
        assert not report["ecsr_v7"]["available"]
        global_counts = report["reference_comparison"]["normal_transitions"]["global"]
        assert all(global_counts[k] == 0 for k in ("fp_to_tn", "fn_to_tp", "tp_to_fn", "tn_to_fp"))
