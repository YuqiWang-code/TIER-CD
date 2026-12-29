"""Run10 validation accounting on known masks and actual C10 checkpoint files."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from models.build import build_model
from models.run10_objects import OBJECT_FIELDS, object_flips
from tools import diagnose_v10 as d10


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def test_object_flips_empty_and_eight_connected():
    y = torch.zeros(2, 16, 16, dtype=torch.long)
    y[0, 0, 0] = y[0, 1, 1] = 1
    y[0, 10:12, 10:12] = 1
    y[1, 0, 0] = 255
    a = torch.zeros_like(y, dtype=torch.bool)
    a[0, 10, 10] = a[0, 0, 1] = a[1, 1, 1] = True
    b = torch.zeros_like(a)
    b[0, 1, 1] = b[0, 9, 9] = b[1, 0, 0] = b[1, 4, 4] = True
    row = object_flips(a, b.long(), y, "SYSU")
    assert tuple(row) == OBJECT_FIELDS
    assert row["object_whole_miss_n"] == row["object_partial_hit_n"] == 1
    assert row["object_whole_miss_fn_to_tp"] == row["object_whole_miss_fp_to_tn"] == 1
    assert row["object_partial_hit_tp_to_fn"] == row["object_partial_hit_tn_to_fp"] == 1
    assert row["object_recovered"] == row["object_lost"] == row["object_empty_n"] == 1
    assert row["object_empty_tn_to_fp"] == row["object_empty_fp_to_tn"] == 1
    assert row["object_small_n"] == 2
    assert row["object_small_recovered"] == row["object_small_lost"] == 1

    # 21 x 21 is above the LEVIR Q25 and below the SYSU Q25.
    full = torch.ones((1, 21, 21), dtype=torch.long)
    assert object_flips(full, full, full, "LEVIR")["object_small_n"] == 0
    assert object_flips(full, full, full, "SYSU-CD-256")["object_small_n"] == 1


def test_right_closed_sweep_brier_and_saturation():
    stats = d10.Confidence()
    p = torch.tensor([0., .05, .5, .95, .99, 1., 1.])
    y = torch.tensor([0, 1, 1, 0, 0, 1, 255])
    stats.add(p[:2], y[:2])
    stats.add(p[2:], y[2:])
    cm = d10.metrics_from_counts(1, 2, 2, 1)
    sweep, row = stats.report(cm)
    assert row["extreme_fn"] == row["extreme_fp"] == 1
    assert row["extreme_error_rate"] == .5
    assert row["balanced_brier"] == pytest.approx(((p[:-1] - y[:-1]) ** 2).mean().item())
    assert row["reliability"][0]["foreground_rate"] == .5
    assert row["reliability"][-1]["mean_probability"] == pytest.approx(.995)
    assert row["reliability"][1]["foreground_rate"] is None
    for point in sweep["points"]:
        actual = d10._confusion(p > point["threshold"], y == 1, y != 255)
        assert actual.tolist() == [point[key] for key in ("tp", "fp", "fn", "tn")]


def test_start_partitions_and_net_corrections():
    y = torch.zeros(1, 8, 8, dtype=torch.long)
    y[0, 0, :4] = 1
    y[0, 6, 6] = 1
    y[0, 5, 5] = 255
    t = d10.Targets(y, 2)
    start = torch.zeros_like(t.gt)
    start[0, 0, 3] = start[0, 7, 7] = True
    ref_start = start.clone()
    ref_start[0, 0, 2:4] = torch.tensor([True, False])
    end = torch.zeros_like(start)
    end[0, 0, 0] = end[0, 6, 6] = end[0, 3, 4] = end[0, 5, 5] = True
    ref_end = torch.zeros_like(start)
    ref_end[0, 0, 1] = ref_end[0, 7, 7] = True
    pair = d10.PairedInterval()
    pair.add(t, start, ref_start, end, ref_end)
    report = pair.report({}, {})
    for key in ("transitions", "candidate_transitions", "reference_transitions"):
        rows = report[key]
        for field in ("pixels", "fn_to_tp", "fp_to_tn", "tp_to_fn", "tn_to_fp",
                      "net_fn_recovered", "net_fp_removed"):
            assert sum(rows[k][field] for k in d10.START_GROUPS) == rows["global"][field]
        assert rows["global"]["pixels"] == 63
    rows = report["transitions"]
    assert rows["both_wrong"]["net_fn_recovered"] == rows["both_wrong"]["net_fp_removed"] == 1
    assert rows["both_correct"]["net_fp_removed"] == -1
    assert rows["candidate_only_correct"]["pixels"] == rows["reference_only_correct"]["pixels"] == 1
    assert report["candidate_transitions"]["both_wrong"]["fn_to_tp"] == 2
    assert report["reference_transitions"]["both_wrong"]["fn_to_tp"] == 1
    assert report["objects"]["both_wrong"]["net_objects_recovered"] == 1
    assert report["objects"]["lt12_without_P"]["objects"] == 2
    assert report["objects"]["small"]["candidate_recall"] == 1


def test_block_edges_overlap_and_consistent_errors():
    y = torch.zeros(1, 8, 8, dtype=torch.long)
    y[:, :, 2:4] = 1
    t = d10.Targets(y, 4)
    b = torch.zeros_like(y, dtype=torch.float32)
    r = torch.where(t.gt, 1., -1.)
    r[..., 4:] = 0.
    groups = t.detail_groups(b > 0)
    structure = d10.Structure()
    structure.add(t, b, r, b + r, groups)
    for key in ("within_block", "cross_block"):
        edges = structure.report()[key]
        assert edges["edges"] == edges["repaired"] == edges["final_both_correct"] == 8
        assert edges["damaged"] == 0
        assert int(groups[key].sum()) == 16
    assert structure.report()["max_abs_block_mean_r"] == {"pure": 0., "mixed": 0.}
    assert sum(int(v.sum()) for k, v in groups.items() if k.startswith("phase_")) == 64

    views = d10.Views()
    shift = t.gt.clone()
    shift[:, :, 0] = True
    views.add(t, {"normal": b > 0, "photometric": b > 0,
                  "same_source": t.gt, "shift_1px": shift})
    report = views.report()
    assert report["shift_1px"]["pixels"] == 56
    assert report["shift_1px"]["metrics"]["fp"] == 0
    assert report["same_source"]["metrics"]["fp"] == 16
    assert report["same_source"]["metrics"]["tp"] == 0
    assert report["photometric"]["both_wrong_rate"] == .25


def test_weak_real_pair_scores_and_same_source():
    masks = torch.zeros(2, 8, 8, dtype=torch.long)
    masks[0, :4, :4] = 1
    normal = torch.full_like(masks, -1., dtype=torch.float32)
    photo = torch.zeros_like(normal)
    same = torch.full_like(normal, -3.)
    normal[1] = photo[1] = 1.
    stats = d10.Evidence()
    stats.add(d10.Targets(masks, 16), normal, photo, same,
              {"i10_clip_fraction": 0., "i10_perturbation": .1, "i10_spectral_delta": .02, "i10_shadow_n": 1})
    row = stats.report()
    assert row["P"]["blocks"] == 1 and row["N"]["blocks"] == 4
    assert row["P"]["gap_ge_2_rate"] == 1
    assert row["P"]["both_wrong_rate"] == row["N"]["both_wrong_rate"] == 1
    assert row["P"]["L"]["q50"] == -1 and row["P"]["n"]["q05"] == -3
    assert row["Q"]["blocks"] == 0 and row["Q"]["L"]["q50"] is None
    assert row["spectral_delta"] == .02 and row["shadow_images"] == 1


def _checkpoint(root, arm, epoch, kind=None, dataset="SYSU"):
    kind = kind or ("last" if epoch == 199 else f"diagnostic_epoch_{epoch:03d}")
    cfg = {
        "architecture": "C10", "dataset": dataset + "-CD-256", "run": f"Run10_{arm}_{dataset}_seed42_strict",
        "sysu_ema": {"start": 5} if dataset == "SYSU" else None,
        "impl_version": d10.IMPL_VERSION, "impl_version_num": 10, "protocol": "strict", "seed": 42,
        "tfm_mode": "diff_mean", "router_mode": "off",
        "ictpd_mode": "v10_full" if arm in ("I", "ALL") else "off",
        "ecsr_mode": "v10_full" if arm in ("E", "ALL") else "off",
    }
    net = build_model(cfg, pretrained=False)
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.zero_()
        net.head.bias[1] = float(arm == "I" and epoch >= 30)
    path = root / arm / (kind + ".pth")
    path.parent.mkdir(exist_ok=True)
    (path.parent / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.save(dict(epoch=epoch, model=net.state_dict(), args=cfg), path)
    return str(path)


@pytest.fixture
def val(tmp_path):
    for key in ("T1", "T2", "GT"):
        folder = tmp_path / "SYSU-CD-256" / "val" / key
        folder.mkdir(parents=True)
        img = np.zeros((64, 64), dtype=np.uint8)
        img[4:8, 4:8] = 255
        Image.fromarray(img).save(folder / "x.png")
    return ["--dataset", "SYSU", "--data-root", str(tmp_path), "--workers", "0",
            "--device", "cpu", "--output", str(tmp_path / "diag.json")]


def test_all_needs_both_controls_at_both_epochs(tmp_path, val):
    args = val + [
        "--checkpoint", _checkpoint(tmp_path, "ALL", 30),
        "--previous-checkpoint", _checkpoint(tmp_path, "ALL", 10),
        "--reference-checkpoint", _checkpoint(tmp_path, "B", 30),
        "--e-reference-checkpoint", _checkpoint(tmp_path, "E", 30),
    ]
    with pytest.raises(d10.ToolError, match="i-reference-checkpoint"):
        d10.run_diagnostics(d10.build_parser().parse_args(args))
    args += ["--i-reference-checkpoint", _checkpoint(tmp_path, "I", 30)]
    _checkpoint(tmp_path, "B", 10)
    _checkpoint(tmp_path, "E", 10)
    with pytest.raises(d10.ToolError, match="checkpoint not found"):
        d10.run_diagnostics(d10.build_parser().parse_args(args))
    _checkpoint(tmp_path, "I", 10)
    assert d10.main(args) == 0
    report = json.loads((tmp_path / "diag.json").read_text(encoding="utf-8"))
    assert report["schema"] == "run10-diagnostics-2"
    assert report["checkpoint"]["validation_weights"] == "ema"
    assert report["backbone"]["fn"] == report["region"]["fn"] == 16
    assert report["views"]["shift_1px"]["pixels"] == 63 * 64
    assert report["i_reference_comparison"]["net_fn_recovered"] == -16
    assert report["e_reference_comparison"]["net_fn_recovered"] == 0
    pairs = report["cross_epoch"]["paired"]
    assert set(pairs) == {"I", "E", "B"}
    assert pairs["I"]["transitions"]["both_wrong"]["net_fn_recovered"] == -16
    assert pairs["E"]["transitions"]["both_wrong"]["net_fn_recovered"] == 0
    assert pairs["I"]["objects"]["both_wrong"]["new_whole_misses"] == 1
    assert report["detail_transitions"]["whole_miss"]["base_fn"] == 16
    assert report["error_subtypes"]["whole_miss_px"] == 16
    assert report["confidence"]["balanced_brier"] == .25


def test_prefix_best_and_strict_val(tmp_path, val):
    checkpoint = _checkpoint(tmp_path, "B", 3, "best")
    args = val + ["--checkpoint", checkpoint, "--reference-checkpoint", checkpoint]
    with pytest.raises(d10.ToolError, match="only allow --split val"):
        d10.run_diagnostics(d10.build_parser().parse_args(args + ["--split", "test"]))
    report = d10.run_diagnostics(d10.build_parser().parse_args(args))
    assert report["checkpoint"]["prefix_best"]
    assert not report["cross_epoch"]["available"] and not report["cross_epoch"]["paired"]
    assert not report["i_reference_comparison"]["available"]
    assert not report["e_reference_comparison"]["available"]
    assert report["reference_comparison"]["net_fp_removed"] == 0
    assert not report["ictpd_v10"]["active_at_checkpoint"]
    assert report["checkpoint"]["validation_weights"] == "online"


@pytest.mark.parametrize("dataset,area", [("LEVIR", 429), ("WHU", 669), ("CDD", 56)])
def test_four_dataset_calibration_and_sparse_targets(tmp_path, val, dataset, area):
    root = tmp_path / (dataset + "-CD-256") / "val"
    for folder in ("T1", "T2", "GT"):
        (root / folder).mkdir(parents=True)
        image = np.zeros((64, 64), np.uint8)
        image[2, 3:5] = [127, 128]
        Image.fromarray(image).save(root / folder / "x.png")
    val[val.index("SYSU")] = dataset
    ckpt = _checkpoint(tmp_path, "B", 10, dataset=dataset)
    args = val + ["--checkpoint", ckpt, "--reference-checkpoint", ckpt]
    report = d10.run_diagnostics(d10.build_parser().parse_args(args))
    assert report["dataset"] == dataset + "-CD-256"
    assert report["special_error_analysis"]["small_objects"]["threshold_info"]["threshold_px"] == area
    assert report["ictpd_v10"]["Q"]["foreground_pixels"] == 1
    assert report["ictpd_v10"]["Q"]["blocks"] == 1
    assert report["ictpd_v10"]["Q"]["both_wrong_rate"] == 1
    assert report["ictpd_v10"]["P"]["blocks"] == 0
    assert report["detail_transitions"]["protect_neg"]["pixels"] == 4096 - 9
