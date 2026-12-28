"""Run9 validation diagnostics on paired endpoints and fixed origin pixels."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from models.build import build_model
from tools import diagnose_v9 as d9


def test_strict_protocol_and_paired_kind():
    args = d9.build_parser().parse_args([
        "--checkpoint", "a", "--reference-checkpoint", "b", "--dataset", "SYSU",
        "--split", "test", "--output", "ignored",
    ])
    with pytest.raises(d9.ToolError, match="only allow --split val"):
        d9.run_diagnostics(args)
    record = dict(config={"impl_version": d9.IMPL_VERSION}, ckpt={}, modes={},
                  args={"impl_version": "run8-evidence-2"})
    with pytest.raises(d9.ToolError, match="config and checkpoint"):
        d9._checkpoint_info(record, "SYSU-CD-256")
    all_info = dict(arm="ALL", seed=42, kind="best", epoch=14)
    e = dict(all_info, epoch=43, arm="E")
    d9._validate_pair(all_info, e, "E")
    with pytest.raises(d9.ToolError, match="expected Run9 B"):
        d9._validate_pair(all_info, e)
    with pytest.raises(d9.ToolError, match="kind"):
        d9._validate_pair(all_info, dict(e, kind="epoch_030"), "E")
    with pytest.raises(d9.ToolError, match="seed"):
        d9._validate_pair(all_info, dict(e, seed=43), "E")


def test_origin_partition_joint_corrections_and_weak_tp_damage():
    gt = torch.zeros(1, 16, 16, dtype=torch.bool)
    gt[0, 2, 1:11] = True
    valid = torch.ones_like(gt)
    valid[0, -1, -1] = False
    start = torch.zeros_like(gt)
    start[0, 2, 7:11] = True
    start[0, 3, 8] = start[0, 12, 12] = True
    margin = torch.where(start, .5, -.5)
    margin[0, 2, 5:7] = torch.tensor([-1., -2.])
    ref_start = start.clone()
    ref_start[0, 2, 4] = True
    ref_start[0, 2, 7] = False

    # Pixels 1, 2 and 3 were missed by both. Pixel 4 was already correct in B.
    end = start.clone()
    end[0, 2, 1:5] = torch.tensor([True, False, True, True])
    end[0, 2, 8] = False
    end[0, 3, 8] = end[0, 12, 12] = False
    end[0, 10, 0] = end[0, -1, -1] = True
    ref_end = ref_start.clone()
    ref_end[0, 2, 2:4] = True
    groups = torch.zeros(1, 4, 16, 16, dtype=torch.bool)
    groups[:, 0] = gt & ~start
    groups[0, 2, 3, 8] = groups[0, 3, 12, 12] = True
    selected = torch.zeros_like(groups)
    selected[0, 0, 2, 6] = True
    region = torch.zeros_like(gt)
    region[0, 2, 4:9] = True
    state = dict(y=gt, valid=valid, pred=start, groups=groups, selected=selected,
                 intervention_region=region, reserved=torch.zeros(1, 1, 1, dtype=torch.bool))
    added = torch.zeros_like(groups[:, :2])
    added[0, 0, 2, 5] = added[0, 1, 3, 8] = True
    excluded = torch.zeros_like(gt)
    excluded[0, 2, 1] = True
    repair = dict(added=added, donor=selected[:, :2], excluded=excluded)
    pos = groups[:, 0].clone()
    pos[0, 2, 5] = False
    neg = gt & ~pos
    zero = ~(pos | neg)
    signals = {"support": (pos, neg), "opposite": (neg, pos), "zero": (zero, zero)}
    pair = d9.PairedInterval()
    pair.add(state, margin, ref_start, end, ref_end, 12, signals, repair)
    result = pair.report({}, {})

    transition = result["transitions"]
    assert transition["global"]["pixels"] == 255
    for key, names in (("transitions", d9.START_GROUPS), ("repair_regions", d9.REPAIR_GROUPS)):
        for field in ("pixels", "fn_to_tp", "tp_to_fn", "fp_to_tn", "tn_to_fp",
                      "base_fn", "base_tp", "base_fp", "base_tn", "net_fn_recovered", "net_fp_removed"):
            assert sum(result[key][n][field] for n in names) == transition["global"][field]
    assert transition["both_wrong"]["net_fn_recovered"] == 0
    assert transition["both_wrong"]["net_fp_removed"] == 2
    assert transition["both_correct"]["net_fp_removed"] == -1
    assert transition["candidate_only_correct"]["net_fn_recovered"] == 1
    assert transition["reference_only_correct"]["net_fn_recovered"] == 0
    assert transition["global"]["net_fn_recovered"] == 0

    bins = result["support_bins"]
    assert len(bins) == 18
    row = bins["support/fn_interior/lt1"]
    assert row["pixels"] == 4 and row["both_wrong"] == 3
    assert row["candidate_only_fixed"] == row["reference_only_fixed"] == row["both_fixed"] == 1
    assert row["net_fixed"] == 0 and row["candidate_rate"] == pytest.approx(2 / 3)
    assert row["reference_only_correct"] == row["caught_up"] == 1
    assert bins["opposite/fn_interior/1_to_2"]["pixels"] == 1
    assert bins["support/fn_interior/ge2"]["net_rate"] is None
    assert bins["zero/fp_far/lt1"]["net_fixed"] == 1

    regions = result["repair_regions"]
    assert regions["selected_errors"]["pixels"] == 1
    assert regions["added_errors"]["pixels"] == 2  # One inside the original region and one outside.
    assert regions["region_remainder"]["pixels"] == 3
    sub = result["subgroups"]
    assert sub["added_fp_1px"]["net_fp_removed"] == 1
    assert sub["fn_given_to_i"]["net_fn_recovered"] == 1
    assert sub["added_inside_4px"]["pixels"] + sub["added_outside_4px"]["pixels"] == 255
    assert sub["i_inside_4px"]["pixels"] + sub["i_outside_4px"]["pixels"] == 255
    assert result["candidate_transitions"]["weak_tp_adjacent"]["tp_to_fn_rate"] == pytest.approx(1 / 3)
    assert result["candidate_transitions"]["weak_tp_other"]["tp_to_fn_rate"] == 0
    assert result["candidate_transitions"]["shared_tp_weak_adjacent"]["tp_to_fn_rate"] == 0.5
    assert result["reference_transitions"]["shared_tp_weak_adjacent"]["tp_to_fn_rate"] == 0

    # I alone retains positive pixels that would have been selected under E.
    solo = d9.PairedInterval()
    solo.add(state, margin, ref_start, end, ref_end, 12, signals)
    assert solo.report({}, {})["support_bins"]["support/fn_interior/ge2"]["pixels"] == 1


def _checkpoint(tmp_path, arm, epoch, name):
    cfg = {
        "dataset": "SYSU-CD-256", "run": f"Run9_{arm}_SYSU_seed42_strict",
        "impl_version": d9.IMPL_VERSION, "protocol": "strict", "seed": 42,
        "tfm_mode": "diff_mean", "router_mode": "off",
        "ictpd_mode": "v9_full" if arm in ("I", "ALL") else "off",
        "ecsr_mode": "v9_full" if arm in ("E", "ALL") else "off",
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
        img = np.zeros((64, 64), dtype=np.uint8)
        img[4:7, 4:7] = 255
        Image.fromarray(img).save(folder / "a.png")
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield [
        "--data-root", str(tmp_path), "--dataset", "SYSU", "--workers", "0",
        "--device", "cpu", "--output", str(tmp_path / "diag.json"),
        "--small-object-threshold-px", "9",
    ]
    torch.set_num_threads(prior)


@pytest.mark.parametrize("arm,old,new", [("ALL", 10, 30), ("E", 30, 59), ("I", 59, 199)])
def test_paired_interval_from_checkpoints(tmp_path, small_val, arm, old, new):
    current = "last.pth" if new == 199 else f"diagnostic_epoch_{new:03d}.pth"
    start = f"diagnostic_epoch_{old:03d}.pth"
    b = _checkpoint(tmp_path, "B", new, current)
    candidate = _checkpoint(tmp_path, arm, new, current)
    previous = _checkpoint(tmp_path, arm, old, start)
    argv = small_val + ["--checkpoint", candidate, "--reference-checkpoint", b,
                        "--previous-checkpoint", previous]
    control = "E" if arm == "ALL" else "B"
    if arm == "ALL":
        argv += ["--e-reference-checkpoint", _checkpoint(tmp_path, "E", new, current)]
        with pytest.raises(d9.ToolError, match="checkpoint not found"):
            d9.run_diagnostics(d9.build_parser().parse_args(argv))
    _checkpoint(tmp_path, control, old, start)
    assert d9.main(argv) == 0
    report = json.loads((tmp_path / "diag.json").read_text(encoding="utf-8"))
    assert report["schema"] == "run9-diagnostics-1"
    assert report["reference_comparison"]["reference"]["epoch"] == new
    assert report["e_reference_comparison"]["available"] == (arm == "ALL")
    assert report["cross_epoch"]["reference"]["epoch"] == old
    pair = report["cross_epoch"]["paired"]
    assert pair["start_reference"]["arm"] == pair["end_reference"]["arm"] == control
    assert (pair["start_reference"]["epoch"], pair["end_reference"]["epoch"]) == (old, new)
    assert pair["transitions"]["both_wrong"]["pixels"] == report["backbone"]["fn"] == 9
    if arm != "I":
        assert pair["repair_regions"]["selected_errors"]["pixels"] == 9
        assert pair["repair_regions"]["added_errors"]["pixels"] == 0
        assert report["ecsr_v9"]["scalars"]["e9_fn_added_n"] == 0
        assert report["ecsr_v9"]["shared_candidate_scalars"]["e9_fn_n"] == 9
    if arm != "E":
        assert report["ictpd_v9"]["student_active_at_checkpoint"] == (new < 60)
        assert report["ictpd_v9"]["scalars"]["i9_fn_transferred_images_n"] == 0
        assert len(pair["support_bins"]) == 18
        raw = report["cross_epoch"]["support_comparison"]["bins"]
        assert len(raw) == 24
        assert sum(v["pixels"] for v in pair["support_bins"].values()) == (1 if arm == "I" else 0)
        assert report["diagnostic_protocol"]["independent_n_view"]
    if arm == "ALL":
        assert pair["subgroups"]["fn_given_to_i"]["pixels"] == 0
        assert report["ecsr_v9"]["scalars"]["e9_fn_added_owned_overlap_n"] == 0


def test_prefix_best_no_aux_or_cross_epoch(tmp_path, small_val):
    b = _checkpoint(tmp_path, "B", 3, "best.pth")
    args = d9.build_parser().parse_args(small_val + ["--checkpoint", b, "--reference-checkpoint", b])
    report = d9.run_diagnostics(args)
    assert report["checkpoint"]["prefix_best"]
    assert not report["ictpd_v9"]["available"] and not report["ecsr_v9"]["available"]
    assert not report["cross_epoch"]["available"]
    assert report["reference_comparison"]["net_fn_recovered"] == 0
