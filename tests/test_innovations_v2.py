"""CPU-only tests for the Run2 v2 innovations (ICTPDV2 / ECSRV2) and model wiring.

Every test uses synthetic tensors, deterministic CPU generators, small spatial
sizes and pretrained=False; no dataset, GPU or network is touched.
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.innovations import (  # noqa: E402
    ECSR_V2_MODES,
    ECSRV2,
    ICTPD_V2_MODES,
    ICTPDV2,
)
from models.innovations.ecsr import real_structure  # noqa: E402
from models.innovations.ecsr_v2 import (  # noqa: E402
    accepted_actions,
    coherent_cf,
    match_gates,
    sparse_student_loss,
    teacher_cost,
)
from models.innovations.ictpd import kl_map  # noqa: E402
from models.innovations.ictpd_v2 import (  # noqa: E402
    PredictScaleV2,
    _match_gates,
    covered_mean,
    evidence_gates,
    needs_bank,
    pair_errors,
)
from models.model import TIERBaseline, deploy_state_dict  # noqa: E402

ICTPD_MODES = ("v2_full", "v2_no_pred", "v2_no_interv", "v2_match")
SCALES = ("stage2", "stage3")
ICTPD_FLOAT = ("pred", "common", "rank", "inv", "evidence")
ICTPD_COUNT = ("stable_n", "changed_n", "gs_n", "gc_n")
ICTPD_EXCESS = ("excess_stable_sum", "excess_changed_sum")

ECSR_STATS = {
    "e2_teacher",
    "e2_cf",
    "e2_student",
    "e2_add_n",
    "e2_remove_n",
    "e2_acc_add_n",
    "e2_acc_remove_n",
    "e2_struct_fixed_n",
    "e2_fixed_n",
    "e2_damage_n",
    "e2_correct_n",
    "e2_correct_fg_n",
    "e2_correct_bg_n",
    "e2_damage_fg_n",
    "e2_damage_bg_n",
}
ECSR_COUNT = {key for key in ECSR_STATS if key.endswith("_n")}


# --------------------------------------------------------------------------- ICTPD helpers


def _feature_list(batch, size, channels=(64, 96, 160, 256), levels=4, seed=0, grad=False):
    generator = torch.Generator().manual_seed(seed)
    out = []
    for i in range(levels):
        spatial = size // (4 * (2**i))
        tensor = torch.randn(batch, channels[i], spatial, spatial, generator=generator)
        out.append(tensor.requires_grad_(grad))
    return out


def _ictpd_mask(batch, size):
    mask = torch.zeros(batch, size, size, dtype=torch.long)
    mask[:, size // 2 :, size // 2 :] = 1
    mask[:, : size // 16, : size // 16] = 255
    return mask


def _ictpd_inputs(batch=2, size=64, seed=0, grad=True):
    generator = torch.Generator().manual_seed(seed)
    t1 = torch.randn(batch, 3, size, size, generator=generator)
    t2 = torch.randn(batch, 3, size, size, generator=generator)
    p1 = _feature_list(batch, size, levels=4, seed=seed + 1, grad=grad)
    p2 = _feature_list(batch, size, levels=4, seed=seed + 2, grad=grad)
    ev1 = _feature_list(batch, size, levels=3, seed=seed + 3, grad=False)
    ev2 = _feature_list(batch, size, levels=3, seed=seed + 4, grad=False)
    g1 = _feature_list(batch, size, levels=3, seed=seed + 5, grad=grad)
    g2 = _feature_list(batch, size, levels=3, seed=seed + 6, grad=grad)
    main_gen = torch.Generator().manual_seed(seed + 7)
    main = torch.randn(batch, 2, size, size, generator=main_gen).requires_grad_(grad)
    return {
        "t1": t1,
        "t2": t2,
        "p1": p1,
        "p2": p2,
        "ev1": ev1,
        "ev2": ev2,
        "g1": g1,
        "g2": g2,
        "mask": _ictpd_mask(batch, size),
        "main": main,
        "batch": batch,
        "size": size,
    }


def _fill_bank(model, seed=7):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.bank2.copy_(F.normalize(torch.randn(16, 32, generator=generator), dim=1))
        model.bank3.copy_(F.normalize(torch.randn(16, 96, generator=generator), dim=1))


def _ictpd_model(mode, seed=0):
    torch.manual_seed(seed)
    model = ICTPDV2(scales=(96, 160), k=16, mode=mode)
    if mode != "v2_no_pred":
        _fill_bank(model)
    return model


def _call_ictpd(model, inputs, mode, generator=None):
    return model(
        inputs["t1"],
        inputs["t2"],
        inputs["p1"],
        inputs["p2"],
        inputs["ev1"],
        inputs["ev2"],
        inputs["g1"],
        inputs["g2"],
        inputs["mask"],
        inputs["main"],
        mode=mode,
        generator=generator,
    )


# --------------------------------------------------------------------------- ICTPD unit tests


def test_exports_and_needs_bank():
    assert tuple(ICTPD_V2_MODES) == ICTPD_MODES
    assert tuple(ECSR_V2_MODES) == ("v2_full", "v2_no_cf", "v2_weight", "v2_match")
    for mode in ("full", "no_pred", "no_interv", "v2_full", "v2_no_interv", "v2_match"):
        assert needs_bank(mode) is True, mode
    assert needs_bank("off") is False
    assert needs_bank("v2_no_pred") is False
    with pytest.raises(ValueError):
        needs_bank("bogus")


def test_v2_no_pred_constructs_no_reference_bank_or_predictor():
    model = ICTPDV2(scales=(96, 160), k=16, mode="v2_no_pred")
    assert list(model.named_parameters()) == []
    assert list(model.named_buffers()) == []
    assert model.state_dict() == {}
    assert not hasattr(model, "reference")
    assert not hasattr(model, "bank2") and not hasattr(model, "bank3")
    for scale in model.scales:
        assert isinstance(scale, PredictScaleV2)
        assert not hasattr(scale, "predict")
    # No-op provenance hooks do not inspect payloads (an ICTPD parent would fail on None).
    assert model.init_from_student(None, None) == {"source": "none", "bank_meta": {}}
    assert model.load_bank(None) is None


@pytest.mark.parametrize("mode", ("v2_full", "v2_no_interv", "v2_match"))
def test_other_v2_modes_have_reference_bank_and_predictor(mode):
    model = ICTPDV2(scales=(96, 160), k=16, mode=mode)
    buffers = dict(model.named_buffers())
    assert buffers["bank2"].shape == (16, 32)
    assert buffers["bank3"].shape == (16, 96)
    assert hasattr(model, "reference")
    assert model.reference.training is False
    assert all(not p.requires_grad for p in model.reference.parameters())
    names = [name for name, _ in model.named_parameters()]
    assert any(name.startswith("scales.0.predict.") for name in names)
    assert any(name.startswith("scales.1.predict.") for name in names)
    assert any(name.startswith("reference.") for name in names)
    assert not any(".read." in name for name in names)
    # bank payloads can be loaded through the inherited loader
    generator = torch.Generator().manual_seed(3)
    payload = {
        "bank2": F.normalize(torch.randn(16, 32, generator=generator), dim=1),
        "bank3": F.normalize(torch.randn(16, 96, generator=generator), dim=1),
        "meta": {"dataset": "synthetic"},
    }
    model.load_bank(payload)
    assert torch.equal(model.bank2, payload["bank2"])
    assert torch.equal(model.bank3, payload["bank3"])
    assert model.bank_meta == {"dataset": "synthetic"}


def test_pair_errors_and_covered_mean():

    class _ChannelLogits(torch.nn.Module):
        def forward(self, x):
            return x[:, :4]

    generator = torch.Generator().manual_seed(0)
    predictor = _ChannelLogits()
    c1 = torch.randn(2, 4, 2, 3, generator=generator)
    c2 = torch.randn(2, 4, 2, 3, generator=generator)
    q1 = torch.softmax(torch.randn(2, 4, 2, 3, generator=generator), dim=1)
    q2 = torch.softmax(torch.randn(2, 4, 2, 3, generator=generator), dim=1)

    se, ce, excess = pair_errors(predictor, c1, c2, q1, q2)
    l1, l2 = predictor(c1.float()), predictor(c2.float())
    expected_se = 0.5 * (kl_map(l1, q1) + kl_map(l2, q2))
    expected_ce = 0.5 * (kl_map(l1, q2) + kl_map(l2, q1))
    assert torch.allclose(se, expected_se, atol=1e-6)
    assert torch.allclose(ce, expected_ce, atol=1e-6)
    assert torch.allclose(excess, expected_ce - expected_se, atol=1e-6)
    assert se.dtype == torch.float32
    assert float(se.min()) >= 0.0 and float(ce.min()) >= 0.0

    # double inputs are cast to FP32
    se64, _, _ = pair_errors(predictor, c1.double(), c2.double(), q1.double(), q2.double())
    assert se64.dtype == torch.float32

    loss = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], requires_grad=True)
    gate = torch.tensor([[[[True, False], [True, False]]]])
    base = torch.tensor([[[[True, True], [True, False]]]])  # 3 base cells
    reliability = torch.tensor([[[[0.5, 1.0], [2.0, 1.0]]]], requires_grad=True)
    out = covered_mean(loss, gate, base, reliability)
    assert float(out.detach()) == pytest.approx((1.0 * 0.5 + 3.0 * 2.0) / 3.0, rel=1e-6)
    out.backward(retain_graph=True)
    assert reliability.grad is None  # reliability is detached
    assert loss.grad is not None and torch.isfinite(loss.grad).all()

    base_all = torch.ones_like(base)  # 4 base cells -> denominator uses base, not gate
    out2 = covered_mean(loss, gate, base_all, reliability)
    assert float(out2.detach()) == pytest.approx((1.0 * 0.5 + 3.0 * 2.0) / 4.0, rel=1e-6)

    empty = torch.zeros_like(gate)
    loss_zero = torch.ones(1, 1, 2, 2, requires_grad=True)
    zero = covered_mean(loss_zero, empty, base)
    assert float(zero.detach()) == 0.0 and zero.requires_grad
    zero.backward()
    assert loss_zero.grad is not None and float(loss_zero.grad.abs().sum()) == 0.0


def test_evidence_gates_thresholds_and_modes():
    stable = torch.tensor([True, True, True, False, False, False, True]).view(1, 1, 1, 7)
    changed = torch.tensor([False, False, False, True, True, True, False]).view(1, 1, 1, 7)
    se = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 1.2, 0.5]).view(1, 1, 1, 7)
    excess = torch.tensor([0.05, 0.15, 0.0, 0.2, 0.2, 0.3, 0.0]).view(1, 1, 1, 7)
    se_aug = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.1]).view(1, 1, 1, 7)
    excess_aug = torch.tensor([0.05, 0.15, 0.5, 0.2, 0.5, 0.3, 0.0]).view(1, 1, 1, 7)

    gs, gc, r = evidence_gates(se, excess, se_aug, excess_aug, stable, changed, "v2_full")
    assert gs.dtype == torch.bool and gc.dtype == torch.bool
    assert gs.view(-1).tolist() == [True, False, False, False, False, False, False]
    assert gc.view(-1).tolist() == [False, False, False, True, False, False, False]
    expected_r = torch.exp(-(excess_aug - excess).abs() / 0.5)
    assert torch.allclose(r, expected_r, atol=1e-6)
    assert float(r[0, 0, 0, 2]) == pytest.approx(math.exp(-1.0), rel=1e-6)
    assert not r.requires_grad and not gs.requires_grad and not gc.requires_grad

    # v2_no_interv ignores the aug arguments and calibrates with clean errors.
    gs_i, gc_i, r_i = evidence_gates(se, excess, se_aug, excess_aug, stable, changed, "v2_no_interv")
    assert gs_i.view(-1).tolist() == [True, False, True, False, False, False, True]
    assert gc_i.view(-1).tolist() == [False, False, False, True, True, False, False]
    assert torch.equal(r_i, torch.ones_like(r_i))

    # v2_no_pred returns the GT gates with unit reliability.
    gs_p, gc_p, r_p = evidence_gates(se, excess, se_aug, excess_aug, stable, changed, "v2_no_pred")
    assert torch.equal(gs_p, stable) and torch.equal(gc_p, changed)
    assert torch.equal(r_p, torch.ones_like(r_p))


def test_match_gates_counts_subsets_and_weights():
    batch, h, w = 2, 4, 4
    stable = torch.zeros(batch, 1, h, w, dtype=torch.bool)
    stable[:, 0, 0:2, :] = True
    changed = torch.zeros(batch, 1, h, w, dtype=torch.bool)
    changed[:, 0, 2:4, :] = True

    gs_full = torch.zeros_like(stable)
    gs_full[:, 0, 0, 0] = True
    gs_full[:, 0, 1, 1] = True
    gc_full = torch.zeros_like(changed)
    gc_full[0, 0, 2, 0] = True
    gc_full[0, 0, 2, 3] = True
    gc_full[0, 0, 3, 2] = True
    # image 1 has no accepted changed pixels (k=0 case)
    r_full = torch.full((batch, 1, h, w), 0.5)
    r_full[0, 0, 0, 0], r_full[0, 0, 1, 1] = 0.9, 0.8
    r_full[1, 0, 0, 0], r_full[1, 0, 1, 1] = 0.7, 0.6
    r_full[0, 0, 2, 0], r_full[0, 0, 2, 3], r_full[0, 0, 3, 2] = 0.95, 0.85, 0.75

    gen = torch.Generator().manual_seed(7)
    gs, gc, r_m = _match_gates(gs_full, gc_full, r_full, stable, changed, gen)
    assert gs.shape == stable.shape and gc.shape == changed.shape
    assert gs.dtype == torch.bool and gc.dtype == torch.bool
    assert int((gs & ~stable).sum()) == 0
    assert int((gc & ~changed).sum()) == 0
    assert int((gs & gc).sum()) == 0
    assert int((r_m[~(gs | gc)]).abs().sum()) == 0
    for i in range(batch):
        assert int(gs[i].sum()) == int(gs_full[i].sum())
        assert int(gc[i].sum()) == int(gc_full[i].sum())
        got_s = torch.sort(r_m[i][gs[i]]).values
        want_s = torch.sort(r_full[i][gs_full[i]]).values
        assert torch.allclose(got_s, want_s, atol=1e-6)
        got_c = torch.sort(r_m[i][gc[i]]).values
        want_c = torch.sort(r_full[i][gc_full[i]]).values
        assert torch.allclose(got_c, want_c, atol=1e-6)
    assert int(gc[1].sum()) == 0 and float(r_m[1][changed[1]].abs().sum()) == 0.0

    # deterministic for a given generator state
    gs2, gc2, r_m2 = _match_gates(
        gs_full, gc_full, r_full, stable, changed, torch.Generator().manual_seed(7)
    )
    assert torch.equal(gs, gs2) and torch.equal(gc, gc2) and torch.equal(r_m, r_m2)


def test_ictpd_v2_modes_loss_stats_gradients_and_gates():
    expected_keys = {f"i2_{name}" for name in ICTPD_FLOAT + ICTPD_COUNT + ICTPD_EXCESS}
    for stage in SCALES:
        expected_keys |= {f"i2_{stage}_{name}" for name in ICTPD_FLOAT + ICTPD_COUNT + ICTPD_EXCESS}

    for mode in ICTPD_MODES:
        model = _ictpd_model(mode)
        inputs = _ictpd_inputs(batch=2, size=64, seed=0, grad=True)
        generator = torch.Generator().manual_seed(123)
        loss, stats = _call_ictpd(model, inputs, mode, generator)

        assert loss.ndim == 0 and torch.isfinite(loss) and loss.requires_grad
        assert set(stats) == expected_keys

        for key, value in stats.items():
            assert torch.isfinite(torch.as_tensor(value).float()), key
        for name in ICTPD_COUNT:
            assert stats[f"i2_{name}"].dtype == torch.long
            for stage in SCALES:
                assert stats[f"i2_{stage}_{name}"].dtype == torch.long
            assert int(stats[f"i2_{name}"]) == sum(
                int(stats[f"i2_{stage}_{name}"]) for stage in SCALES
            )
        for name in ICTPD_FLOAT:
            expected_mean = 0.5 * sum(stats[f"i2_{stage}_{name}"] for stage in SCALES)
            assert torch.isclose(stats[f"i2_{name}"], expected_mean, atol=1e-6)
        for name in ICTPD_EXCESS:
            expected_sum = sum(stats[f"i2_{stage}_{name}"] for stage in SCALES)
            assert torch.isclose(stats[f"i2_{name}"], expected_sum, atol=1e-6)

        expected_loss = (
            0.35 * float(stats["i2_pred"])
            + 0.15 * float(stats["i2_common"])
            + 0.25 * float(stats["i2_rank"])
            + 0.10 * float(stats["i2_inv"])
            + 0.50 * float(stats["i2_evidence"])
        )
        assert float(loss.detach()) == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)

        assert int(stats["i2_stable_n"]) > 0 and int(stats["i2_changed_n"]) > 0
        assert 0 <= int(stats["i2_gs_n"]) <= int(stats["i2_stable_n"])
        assert 0 <= int(stats["i2_gc_n"]) <= int(stats["i2_changed_n"])

        if mode == "v2_no_pred":
            assert float(stats["i2_pred"]) == 0.0
            assert float(stats["i2_stage2_pred"]) == 0.0
            assert float(stats["i2_stage3_pred"]) == 0.0
            assert float(stats["i2_excess_stable_sum"]) == 0.0
            assert float(stats["i2_excess_changed_sum"]) == 0.0
            assert int(stats["i2_gs_n"]) == int(stats["i2_stable_n"])
            assert int(stats["i2_gc_n"]) == int(stats["i2_changed_n"])
            assert list(model.parameters()) == []
        if mode == "v2_no_interv":
            assert float(stats["i2_inv"]) == 0.0
            assert float(stats["i2_stage2_inv"]) == 0.0
            assert float(stats["i2_stage3_inv"]) == 0.0
        if mode == "v2_match":
            with torch.no_grad():
                _, full_stats = _call_ictpd(model, inputs, "v2_full", None)
            # matched gate preserves the full gate's per-class counts
            assert int(stats["i2_gs_n"]) == int(full_stats["i2_gs_n"])
            assert int(stats["i2_gc_n"]) == int(full_stats["i2_gc_n"])

        maps = model.evidence_maps(
            inputs["t1"].detach(),
            inputs["t2"].detach(),
            inputs["p1"],
            inputs["p2"],
            inputs["ev1"],
            inputs["ev2"],
            inputs["g1"],
            inputs["g2"],
            inputs["mask"],
            inputs["main"].detach(),
            mode=mode,
        )
        assert maps["available"] is True and maps["mode"] == mode
        assert set(maps["scales"]) == set(SCALES)
        for stage in SCALES:
            entry = maps["scales"][stage]
            assert int((entry["gs"] & ~entry["stable"]).sum()) == 0
            assert int((entry["gc"] & ~entry["changed"]).sum()) == 0
            assert int((entry["gs"] & entry["gc"]).sum()) == 0
        assert sum(int(maps["scales"][s]["gs"].sum()) for s in SCALES) == int(
            stats["i2_gs_n"]
        )
        assert sum(int(maps["scales"][s]["gc"].sum()) for s in SCALES) == int(
            stats["i2_gc_n"]
        )
        assert sum(int(maps["scales"][s]["stable"].sum()) for s in SCALES) == int(
            stats["i2_stable_n"]
        )
        assert sum(int(maps["scales"][s]["changed"].sum()) for s in SCALES) == int(
            stats["i2_changed_n"]
        )

        loss.backward()
        for name in ("p1", "p2"):
            for index in (1, 2):
                grad = inputs[name][index].grad
                assert grad is not None, f"{mode} {name}[{index}]"
                assert torch.isfinite(grad).all()
                assert float(grad.abs().sum()) > 0.0
        assert inputs["main"].grad is not None
        assert torch.isfinite(inputs["main"].grad).all()
        assert float(inputs["main"].grad.abs().sum()) > 0.0

        if mode == "v2_no_interv":
            for tensor in inputs["g1"] + inputs["g2"]:
                assert tensor.grad is None
        else:
            for name in ("g1", "g2"):
                assert inputs[name][1].grad is not None
                assert torch.isfinite(inputs[name][1].grad).all()

        if mode != "v2_no_pred":
            for name, param in model.named_parameters():
                if name.startswith("scales.") and ".predict." in name:
                    assert param.grad is not None, name
                    assert torch.isfinite(param.grad).all(), name
                if name.startswith("reference."):
                    assert not param.requires_grad and param.grad is None, name
            assert model.bank2.grad is None and model.bank3.grad is None


def test_evidence_maps_structure_and_modes():
    batch, size = 2, 64
    model = _ictpd_model("v2_full")
    inputs = _ictpd_inputs(batch=batch, size=size, seed=0, grad=True)
    args = (
        inputs["t1"],
        inputs["t2"],
        inputs["p1"],
        inputs["p2"],
        inputs["ev1"],
        inputs["ev2"],
        inputs["g1"],
        inputs["g2"],
        inputs["mask"],
        inputs["main"],
    )
    maps = model.evidence_maps(*args, mode="v2_full")
    assert maps["available"] is True and maps["mode"] == "v2_full"
    assert set(maps["scales"]) == set(SCALES)

    float_keys = (
        "se",
        "ce",
        "excess",
        "se_eval",
        "excess_eval",
        "se_aug",
        "excess_aug",
        "r",
        "dc",
        "dz",
        "margin",
        "evidence",
    )
    bool_keys = ("stable", "changed", "gs", "gc")
    scalar_keys = (
        "evidence_loss",
        "gate_coverage_stable",
        "gate_coverage_changed",
        "gate_precision_stable",
        "gate_precision_changed",
        "prototype_entropy",
        "q_entropy",
    )
    for stage in SCALES:
        spatial = size // (8 if stage == "stage2" else 16)
        entry = maps["scales"][stage]
        for key in float_keys:
            assert entry[key].shape == (batch, 1, spatial, spatial), key
            assert entry[key].dtype == torch.float32, key
            assert torch.isfinite(entry[key]).all(), key
        for key in bool_keys:
            assert entry[key].shape == (batch, 1, spatial, spatial), key
            assert entry[key].dtype == torch.bool, key
        for key in ("q1", "q2"):
            assert entry[key].shape == (batch, 16, spatial, spatial), key
            assert torch.allclose(
                entry[key].sum(1), torch.ones(batch, spatial, spatial), atol=1e-5
            )
        for key in scalar_keys:
            assert isinstance(entry[key], float) and math.isfinite(entry[key]), key
        for value in entry.values():
            if torch.is_tensor(value):
                assert not value.requires_grad
        assert entry["prototype_entropy"] == entry["q_entropy"]
        assert torch.allclose(
            entry["r"],
            torch.exp(-(entry["excess_aug"] - entry["excess_eval"]).abs() / 0.5),
            atol=1e-6,
        )
        assert int((entry["gs"] & ~entry["stable"]).sum()) == 0
        assert int((entry["gc"] & ~entry["changed"]).sum()) == 0
        assert int((entry["gs"] & entry["gc"]).sum()) == 0
        if int(entry["stable"].sum()) > 0:
            assert entry["gate_coverage_stable"] == pytest.approx(
                int(entry["gs"].sum()) / int(entry["stable"].sum()), rel=1e-5
            )
            assert entry["gate_coverage_changed"] == pytest.approx(
                int(entry["gc"].sum()) / int(entry["changed"].sum()), rel=1e-5
            )
        if int(entry["gs"].sum()) > 0:
            assert entry["gate_precision_stable"] == pytest.approx(
                int((entry["gs"] & entry["stable"]).sum()) / int(entry["gs"].sum()),
                rel=1e-5,
            )
        if int(entry["gc"].sum()) > 0:
            assert entry["gate_precision_changed"] == pytest.approx(
                int((entry["gc"] & entry["changed"]).sum()) / int(entry["gc"].sum()),
                rel=1e-5,
            )

    # v2_no_interv reports identical clean/aug maps; v2_match reports the full gates.
    no_interv = model.evidence_maps(*args, mode="v2_no_interv")
    for stage in SCALES:
        assert torch.equal(no_interv["scales"][stage]["se_aug"], no_interv["scales"][stage]["se_eval"])
        assert torch.equal(
            no_interv["scales"][stage]["excess_aug"], no_interv["scales"][stage]["excess_eval"]
        )
    matched = model.evidence_maps(*args, mode="v2_match")
    for stage in SCALES:
        assert torch.equal(matched["scales"][stage]["gs"], maps["scales"][stage]["gs"])
        assert torch.equal(matched["scales"][stage]["gc"], maps["scales"][stage]["gc"])

    # v2_no_pred carries no reference/bank and returns zero predictor maps.
    no_pred = ICTPDV2(scales=(96, 160), k=16, mode="v2_no_pred")
    maps_np = no_pred.evidence_maps(*args, mode=None)
    assert maps_np["available"] is True and maps_np["mode"] == "v2_no_pred"
    for stage in SCALES:
        spatial = size // (8 if stage == "stage2" else 16)
        entry = maps_np["scales"][stage]
        for key in ("se", "ce", "excess", "se_eval", "excess_eval", "se_aug", "excess_aug"):
            assert entry[key].shape == (batch, 1, spatial, spatial)
            assert int(entry[key].abs().sum()) == 0, key
        assert torch.equal(entry["gs"], entry["stable"])
        assert torch.equal(entry["gc"], entry["changed"])
        assert torch.equal(entry["r"], torch.ones_like(entry["r"]))
        for key in ("q1", "q2"):
            assert entry[key].shape == (batch, 16, spatial, spatial)
            assert int(entry[key].abs().sum()) == 0, key
        assert entry["prototype_entropy"] == 0.0 and entry["q_entropy"] == 0.0
        assert math.isfinite(entry["evidence_loss"]) and entry["evidence_loss"] >= 0.0
        for value in entry.values():
            if torch.is_tensor(value):
                assert not value.requires_grad


# --------------------------------------------------------------------------- ECSR helpers

H = W = 16


def _ecsr_batch(batch=1, seed=0, require_grad=False):
    mask = torch.zeros(batch, H, W, dtype=torch.long)
    mask[:, 0:2, 0:2] = 255
    mask[:, 10:13, 10:13] = 1
    margin = torch.full((batch, 1, H, W), -4.0)
    margin[:, :, 13:16, 13:16] = 4.0
    main = torch.cat([-0.5 * margin, 0.5 * margin], dim=1)
    generator = torch.Generator().manual_seed(seed)
    d1 = torch.randn(batch, 64, H, W, generator=generator)
    d2 = torch.randn(batch, 96, H // 2, W // 2, generator=generator)
    if require_grad:
        d1.requires_grad_(True)
        d2.requires_grad_(True)
        main.requires_grad_(True)
    return d1, d2, main, mask


def _bias_teacher(model, bias):
    with torch.no_grad():
        model.teacher[-1].bias.copy_(torch.tensor(bias, dtype=model.teacher[-1].bias.dtype))


# --------------------------------------------------------------------------- ECSR unit tests


@pytest.mark.parametrize("mode", ("v2_full", "v2_no_cf", "v2_weight", "v2_match"))
def test_ecsr_v2_forward_modes(mode):
    torch.manual_seed(0)
    model = ECSRV2(mode=mode)
    d1, d2, main, mask = _ecsr_batch(batch=2, seed=4, require_grad=True)
    student, teacher, stats = model(
        d1,
        d2,
        main,
        mask,
        torch.Generator().manual_seed(0),
        match_generator=torch.Generator().manual_seed(22),
    )
    assert student.ndim == 0 and teacher.ndim == 0
    assert torch.isfinite(student) and torch.isfinite(teacher)
    assert set(stats) == ECSR_STATS
    for key, value in stats.items():
        assert value.numel() == 1 and torch.isfinite(value.float()), key
        if key in ECSR_COUNT:
            assert not value.dtype.is_floating_point, key
    assert int(stats["e2_add_n"]) == 18 and int(stats["e2_remove_n"]) == 18
    assert int(stats["e2_correct_n"]) > 0
    assert int(stats["e2_correct_fg_n"]) + int(stats["e2_correct_bg_n"]) == int(
        stats["e2_correct_n"]
    )
    assert int(stats["e2_damage_fg_n"]) + int(stats["e2_damage_bg_n"]) == int(
        stats["e2_damage_n"]
    )
    assert int(stats["e2_struct_fixed_n"]) <= int(stats["e2_add_n"]) + int(
        stats["e2_remove_n"]
    )

    # The constructor mode is honored when forward() is called without an explicit mode,
    # and matches an explicit mode= call deterministic bit-for-bit.
    torch.manual_seed(0)
    model2 = ECSRV2(mode=mode)
    student2, teacher2, stats2 = model2(
        d1.detach(),
        d2.detach(),
        main.detach(),
        mask,
        torch.Generator().manual_seed(0),
        mode=mode,
        match_generator=torch.Generator().manual_seed(22),
    )
    assert torch.equal(student.detach(), student2.detach())
    assert torch.equal(teacher.detach(), teacher2.detach())
    for key in stats:
        assert torch.equal(stats[key], stats2[key]), key

    if mode == "v2_weight":
        assert float(teacher.detach()) == 0.0 and not teacher.requires_grad
        assert float(stats["e2_teacher"]) == 0.0 and float(stats["e2_cf"]) == 0.0
        # Full-candidate gate: every structural candidate is accepted, no damage.
        assert int(stats["e2_acc_add_n"]) == int(stats["e2_add_n"])
        assert int(stats["e2_acc_remove_n"]) == int(stats["e2_remove_n"])
        assert int(stats["e2_struct_fixed_n"]) == int(stats["e2_add_n"]) + int(
            stats["e2_remove_n"]
        )
        assert int(stats["e2_fixed_n"]) == int(stats["e2_struct_fixed_n"])
        assert int(stats["e2_damage_n"]) == 0
        assert float(stats["e2_student"]) == pytest.approx(
            float(student.detach()), rel=1e-6, abs=1e-7
        )
        assert float(student.detach()) > 0.0
        student.backward()
        assert main.grad is not None and torch.isfinite(main.grad).all()
        assert float(main.grad.abs().sum()) > 0.0
        assert d1.grad is None and d2.grad is None
        assert all(param.grad is None for param in model.parameters())
    else:
        assert teacher.requires_grad
        if mode == "v2_no_cf":
            assert float(stats["e2_cf"]) == 0.0
        else:
            # This fixture has add/remove candidates and cf generator seed 0 edits blocks.
            assert float(stats["e2_cf"]) != 0.0


def test_ecsr_v2_teacher_cost_present_classes():
    logits = torch.zeros(1, 3, 2, 2)
    P = torch.zeros(1, 1, 2, 2, dtype=torch.bool)
    P[0, 0, 0, 0] = True
    correct = torch.zeros_like(P)
    correct[0, 0, 0, 0] = True  # only the correct-FG keep group is present
    add = torch.zeros_like(P)
    rem = torch.zeros_like(P)
    log3 = math.log(3.0)
    cost = teacher_cost(logits, add, rem, correct, P)
    # 2*keep_mean + keep_hard + .5*(add_mean+rem_mean), absent classes do not divide.
    assert float(cost.detach()) == pytest.approx(3.0 * log3, rel=1e-5)

    P_bg = torch.zeros_like(P)
    correct_bg = torch.zeros_like(P)
    correct_bg[0, 0, 1, 1] = True
    assert float(teacher_cost(logits, add, rem, correct_bg, P_bg).detach()) == pytest.approx(
        3.0 * log3, rel=1e-5
    )

    # Both keep groups + Add present: k=-L, h=-L, a=-L, r=0 -> -3.5 L.
    correct_both = correct | correct_bg
    add_one = torch.zeros_like(P)
    add_one[0, 0, 0, 1] = True
    cost_both = teacher_cost(logits, add_one, rem, correct_both, P)
    assert float(cost_both.detach()) == pytest.approx(3.5 * log3, rel=1e-5)


def test_accepted_actions_formula():
    P = torch.tensor([False, False, False, False, True, True, False, True]).view(1, 1, 1, 8)
    q = torch.zeros(1, 3, 1, 8)
    # q[:, 0]=Keep, q[:, 1]=Add, q[:, 2]=Remove
    cols = [
        [0.05, 0.93, 0.02],  # 0: P=0 accepted Add
        [0.10, 0.91, 0.91],  # 1: P=0 add == rem -> rejected by add > rem
        [0.50, 0.30, 0.20],  # 2: P=0 weak action -> rejected
        [0.05, 0.89, 0.06],  # 3: P=0 add < .90 -> rejected
        [0.05, 0.02, 0.93],  # 4: P=1 accepted Remove
        [0.10, 0.91, 0.91],  # 5: P=1 rem == add -> rejected by rem > add
        [0.80, 0.95, 0.00],  # 6: P=0 add-keep=.15 < .30 -> rejected
        [0.80, 0.00, 0.95],  # 7: P=1 rem-keep=.15 < .30 -> rejected
    ]
    for idx, col in enumerate(cols):
        q[0, :, 0, idx] = torch.tensor(col)
    ga, gr = accepted_actions(q, P)
    assert ga.dtype == torch.bool and gr.dtype == torch.bool
    assert ga.view(-1).tolist() == [True, False, False, False, False, False, False, False]
    assert gr.view(-1).tolist() == [False, False, False, False, True, False, False, False]
    assert int((ga & P).sum()) == 0 and int((gr & ~P).sum()) == 0


def test_coherent_cf_consistency_and_edits():
    Y = torch.zeros(1, 1, H, W, dtype=torch.bool)
    Y[:, :, 2:5, 2:5] = True
    P = torch.zeros(1, 1, H, W, dtype=torch.bool)
    P[:, :, 10:12, 10:12] = True
    p = torch.full((1, 1, H, W), 0.2)
    p[P] = 0.8
    p[0, 0, 2, 2] = 0.5  # boundary background prediction, valid Add candidate
    add = Y & ~P
    rem = P & ~Y

    p_cf, P_cf, edited = coherent_cf(p, P, Y, add, rem, torch.Generator().manual_seed(0))
    assert edited.dtype == torch.bool and bool(edited.any())
    assert int((edited & ~(add | rem)).sum()) == 0
    assert torch.equal(p_cf[~edited], p[~edited])
    assert torch.equal(P_cf[~edited], P[~edited])
    assert torch.equal(P_cf[edited], Y[edited])
    assert torch.equal(p_cf > 0.5, P_cf)
    assert torch.isfinite(p_cf).all()
    # p == 0.5 Add candidate is clamped above 0.5 so P_cf agrees with Y.
    assert float(p_cf[0, 0, 2, 2]) == pytest.approx(0.5001, abs=1e-5)
    assert bool(p_cf[0, 0, 2, 2] > 0.5)
    # Remove candidates flip from p > .5 to p_cf <= .5.
    assert float(p_cf[0, 0, 10, 10]) == pytest.approx(0.2, abs=1e-6)
    assert not bool(P_cf[0, 0, 10, 10])

    empty_add = torch.zeros_like(add)
    empty_rem = torch.zeros_like(rem)
    p_cf0, P_cf0, edited0 = coherent_cf(
        p, P, Y, empty_add, empty_rem, torch.Generator().manual_seed(0)
    )
    assert not bool(edited0.any())
    assert torch.equal(p_cf0, p)
    assert torch.equal(P_cf0, P)


def test_match_gates_counts_subsets_and_weights():
    batch, h, w = 2, 4, 4
    add = torch.zeros(batch, 1, h, w, dtype=torch.bool)
    add[:, 0, 0:2, 0:3] = True  # 6 candidates per image
    rem = torch.zeros(batch, 1, h, w, dtype=torch.bool)
    rem[:, 0, 2:4, 1:4] = True  # 6 candidates per image
    ga = torch.zeros_like(add)
    ga[0, 0, 0, 0] = True
    ga[0, 0, 1, 2] = True  # image 0: 2 accepted Adds
    # image 1: no accepted Add (k=0)
    gr = torch.zeros_like(rem)
    gr[0, 0, 2, 1] = True
    gr[0, 0, 2, 2] = True
    gr[0, 0, 3, 3] = True  # image 0: 3 accepted Removes
    gr[1, 0, 2, 2] = True  # image 1: 1 accepted Remove

    q = torch.zeros(batch, 3, h, w)
    q[:, 1] = torch.linspace(0.1, 0.9, h * w).view(1, h, w)
    q[:, 2] = torch.linspace(0.2, 0.8, h * w).view(1, h, w)

    ga_m, gr_m, qa_m, qr_m = match_gates(
        add, rem, ga, gr, q, generator=torch.Generator().manual_seed(7)
    )
    assert ga_m.shape == add.shape and gr_m.shape == rem.shape
    assert qa_m.shape == (batch, 1, h, w) and qr_m.shape == (batch, 1, h, w)
    assert ga_m.dtype == torch.bool and gr_m.dtype == torch.bool
    assert int((ga_m & ~add).sum()) == 0 and int((gr_m & ~rem).sum()) == 0
    assert int((qa_m[~ga_m]).abs().sum()) == 0 and int((qr_m[~gr_m]).abs().sum()) == 0
    for i in range(batch):
        assert int(ga_m[i].sum()) == int((ga[i] & add[i]).sum())
        assert int(gr_m[i].sum()) == int((gr[i] & rem[i]).sum())
        assert torch.allclose(
            torch.sort(qa_m[i][ga_m[i]]).values,
            torch.sort(q[i, 1][(ga[i] & add[i])[0]]).values,
            atol=1e-6,
        )
        assert torch.allclose(
            torch.sort(qr_m[i][gr_m[i]]).values,
            torch.sort(q[i, 2][(gr[i] & rem[i])[0]]).values,
            atol=1e-6,
        )
    assert int(ga_m[1].sum()) == 0 and float(qa_m[1].abs().sum()) == 0.0

    ga2, gr2, qa2, qr2 = match_gates(
        add, rem, ga, gr, q, generator=torch.Generator().manual_seed(7)
    )
    assert torch.equal(ga_m, ga2) and torch.equal(gr_m, gr2)
    assert torch.equal(qa_m, qa2) and torch.equal(qr_m, qr2)


def test_sparse_student_loss_denominator_and_weights():
    margin = torch.zeros(1, 1, 2, 2, requires_grad=True)
    add = torch.zeros(1, 1, 2, 2, dtype=torch.bool)
    add[0, 0, 0, 0] = True
    add[0, 0, 0, 1] = True
    rem = torch.zeros_like(add)
    ga = add.clone()
    gr = torch.zeros_like(rem)
    ones = torch.ones(1, 1, 2, 2)
    ln2 = math.log(2.0)

    loss = sparse_student_loss(margin, add, rem, ga, gr, ones, ones)
    assert loss.requires_grad
    assert float(loss.detach()) == pytest.approx(ln2, rel=1e-5)

    # Adding non-accepted candidates dilutes the loss: denominator is all candidates.
    add_diluted = add.clone()
    add_diluted[0, 0, 1, 0] = True
    add_diluted[0, 0, 1, 1] = True
    loss_diluted = sparse_student_loss(margin, add_diluted, rem, ga, gr, ones, ones)
    assert float(loss_diluted.detach()) == pytest.approx(0.5 * float(loss.detach()), rel=1e-5)

    # q weights the numerator only (detached confidence provided by caller).
    q = torch.zeros(1, 1, 2, 2)
    q[0, 0, 0, 0] = 1.0
    q[0, 0, 0, 1] = 0.5
    loss_q = sparse_student_loss(margin, add, rem, ga, gr, q, ones)
    assert float(loss_q.detach()) == pytest.approx(0.75 * ln2, rel=1e-5)

    # Add and Remove both present divide by two present directions.
    add_b = add.clone()
    rem_b = torch.zeros_like(rem)
    rem_b[0, 0, 1, 0] = True
    rem_b[0, 0, 1, 1] = True
    loss_both = sparse_student_loss(margin, add_b, rem_b, add_b, rem_b, ones, ones)
    assert float(loss_both.detach()) == pytest.approx(ln2, rel=1e-5)

    # Empty candidate sets: exactly zero but still connected to the graph.
    empty = torch.zeros_like(add)
    zero = sparse_student_loss(margin, empty, empty, ga, empty, ones, ones)
    assert float(zero.detach()) == 0.0 and zero.requires_grad
    zero.backward()
    assert margin.grad is not None and float(margin.grad.abs().sum()) == 0.0


def test_ecsr_v2_repair_calls_detached_inputs_and_cf_branch():
    for mode, expected_calls in (("v2_full", 2), ("v2_no_cf", 1), ("v2_match", 2)):
        torch.manual_seed(0)
        model = ECSRV2(mode=mode)
        calls = []
        original = model.repair

        def recorder(*args, _original=original, _calls=calls):
            _calls.append(args)
            return _original(*args)

        model.repair = recorder
        d1, d2, main, mask = _ecsr_batch(batch=1, seed=1, require_grad=True)
        student, teacher, stats = model(
            d1,
            d2,
            main,
            mask,
            torch.Generator().manual_seed(0),
            match_generator=torch.Generator().manual_seed(22),
        )
        assert len(calls) == expected_calls, mode
        r_d1, r_d2, p_in, P_in = calls[0]
        assert not r_d1.requires_grad and not r_d2.requires_grad
        assert not p_in.requires_grad and not P_in.requires_grad
        expected_p = (main[:, 1:2].float() - main[:, 0:1].float()).detach().sigmoid()
        assert torch.equal(p_in, expected_p)
        assert P_in.dtype == torch.bool and torch.equal(P_in, expected_p > 0.5)
        if expected_calls == 2:
            c_d1, c_d2, p_cf, P_cf = calls[1]
            assert not c_d1.requires_grad and not c_d2.requires_grad
            assert torch.equal(c_d1, r_d1) and torch.equal(c_d2, r_d2)
            _, Y_s, _, _, _, add_s, rem_s, _ = real_structure(p_in, mask)
            expected_p_cf, expected_P_cf, _ = coherent_cf(
                p_in, P_in, Y_s, add_s, rem_s, torch.Generator().manual_seed(0)
            )
            assert torch.equal(p_cf, expected_p_cf)
            assert torch.equal(P_cf, expected_P_cf)
            assert not torch.equal(p_cf, p_in)
            # seed 0 edits the structural blocks in this fixture
            assert not torch.equal(P_cf, P_in)


@pytest.mark.parametrize("mode", ("v2_full", "v2_no_cf", "v2_match"))
def test_teacher_and_student_gradient_separation(mode):
    torch.manual_seed(0)
    model = ECSRV2(mode=mode)
    _bias_teacher(model, [0.0, 8.0, 0.0])
    d1, d2, main, mask = _ecsr_batch(batch=2, seed=5, require_grad=True)
    student, teacher, stats = model(
        d1,
        d2,
        main,
        mask,
        torch.Generator().manual_seed(0),
        match_generator=torch.Generator().manual_seed(22),
    )
    assert teacher.requires_grad
    teacher.backward()
    assert d1.grad is None and d2.grad is None and main.grad is None
    params = list(model.parameters())
    assert params
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in params)
    assert any(float(param.grad.abs().sum()) > 0.0 for param in params)

    model.zero_grad(set_to_none=True)
    d1b, d2b, mainb, maskb = _ecsr_batch(batch=2, seed=5, require_grad=True)
    student_b, teacher_b, stats_b = model(
        d1b,
        d2b,
        mainb,
        maskb,
        torch.Generator().manual_seed(0),
        match_generator=torch.Generator().manual_seed(22),
    )
    assert student_b.requires_grad
    student_b.backward()
    assert mainb.grad is not None and torch.isfinite(mainb.grad).all()
    assert float(mainb.grad.abs().sum()) > 0.0
    assert d1b.grad is None and d2b.grad is None
    assert all(param.grad is None for param in model.parameters())


# --------------------------------------------------------------------------- model integration

SIZE = 96


def _tier_model(ictpd_mode="off", ecsr_mode="off", seed=0):
    torch.manual_seed(seed)
    model = TIERBaseline(
        tfm_mode="diff_mean",
        pretrained=False,
        encoder_weights=None,
        ictpd_mode=ictpd_mode,
        ecsr_mode=ecsr_mode,
    )
    return model.train()


def _model_batch(batch=1, size=SIZE, seed=0):
    generator = torch.Generator().manual_seed(seed)
    t1 = torch.rand(batch, 3, size, size, generator=generator)
    t2 = torch.rand(batch, 3, size, size, generator=generator)
    mask = (torch.rand(batch, size, size, generator=generator) > 0.90).long()
    mask[:, :4, :4] = 255
    return t1, t2, mask


def _model_gens(seed=100):
    names = ("ictpd_view", "ictpd_gate", "ecsr_cf", "ecsr_gate")
    return {name: torch.Generator().manual_seed(seed + idx) for idx, name in enumerate(names)}


def _grad_sum(module):
    total = 0.0
    for param in module.parameters():
        if param.grad is not None:
            total += float(param.grad.abs().sum())
    return total


def test_model_i2_full_arm_bank_init_and_training_forward():
    model = _tier_model("v2_full", "off")
    assert isinstance(model.ictpd, ICTPDV2)
    assert not hasattr(model, "ecsr")
    meta = model.ictpd.init_from_student(model.encoder.state_dict(), None)
    assert meta == {"source": "student", "bank_meta": {}}
    assert all(not p.requires_grad for p in model.ictpd.reference.parameters())
    for key, value in model.encoder.state_dict().items():
        assert torch.equal(model.ictpd.reference.state_dict()[key], value), key

    generator = torch.Generator().manual_seed(12)
    payload = {
        "bank2": F.normalize(torch.randn(16, 32, generator=generator), dim=1),
        "bank3": F.normalize(torch.randn(16, 96, generator=generator), dim=1),
        "meta": {"dataset": "synthetic"},
    }
    model.ictpd.load_bank(payload)
    assert torch.equal(model.ictpd.bank2, payload["bank2"])
    assert torch.equal(model.ictpd.bank3, payload["bank3"])
    assert model.ictpd.bank_meta == {"dataset": "synthetic"}

    t1, t2, mask = _model_batch(batch=1, seed=0)
    main, aux = model(t1, t2, mask=mask, aux_generator=_model_gens())
    assert main.shape == (1, 2, SIZE, SIZE) and torch.isfinite(main).all()
    assert set(aux) == {"innovation_losses", "teacher_losses", "innovation_stats"}
    assert set(aux["innovation_losses"]) == {"ictpd"}
    assert aux["teacher_losses"] == {}
    stats = aux["innovation_stats"]
    for key in ("i2_pred", "i2_common", "i2_rank", "i2_inv", "i2_evidence", "i2_gs_n"):
        assert key in stats, key
    assert "i2_stage2_pred" in stats and "i2_stage3_gs_n" in stats
    for key, value in stats.items():
        assert torch.isfinite(torch.as_tensor(value, dtype=torch.float32)), key
    loss_i = aux["innovation_losses"]["ictpd"]
    assert torch.isfinite(loss_i)
    (main.mean() + loss_i).backward()
    assert _grad_sum(model.encoder) > 0.0
    assert _grad_sum(model.ictpd) > 0.0
    assert all(p.grad is None for p in model.ictpd.reference.parameters())
    assert model.ictpd.bank2.grad is None and model.ictpd.bank3.grad is None


def test_model_i2_no_pred_needs_no_bank():
    model = _tier_model("v2_no_pred", "off")
    assert isinstance(model.ictpd, ICTPDV2)
    assert not hasattr(model.ictpd, "reference")
    assert not hasattr(model.ictpd, "bank2") and not hasattr(model.ictpd, "bank3")
    assert list(model.ictpd.parameters()) == []
    assert list(model.ictpd.buffers()) == []
    t1, t2, mask = _model_batch(batch=1, seed=1)
    main, aux = model(t1, t2, mask=mask, aux_generator=_model_gens())
    stats = aux["innovation_stats"]
    assert float(stats["i2_pred"]) == 0.0
    assert int(stats["i2_gs_n"]) == int(stats["i2_stable_n"])
    assert int(stats["i2_gc_n"]) == int(stats["i2_changed_n"])
    loss_i = aux["innovation_losses"]["ictpd"]
    assert torch.isfinite(loss_i)
    (main.mean() + loss_i).backward()
    assert _grad_sum(model.encoder) > 0.0
    assert _grad_sum(model.proj) > 0.0


def test_model_e2_full_arm_teacher_and_student_separation():
    model = _tier_model("off", "v2_full")
    assert isinstance(model.ecsr, ECSRV2)
    assert not hasattr(model, "ictpd")
    t1, t2, mask = _model_batch(batch=1, seed=2)
    main, aux = model(t1, t2, mask=mask, aux_generator=_model_gens())
    assert main.shape == (1, 2, SIZE, SIZE) and torch.isfinite(main).all()
    assert set(aux) == {"innovation_losses", "teacher_losses", "innovation_stats"}
    assert set(aux["innovation_losses"]) == {"ecsr"}
    assert set(aux["teacher_losses"]) == {"ecsr"}
    stats = aux["innovation_stats"]
    assert set(stats) == ECSR_STATS
    for key, value in stats.items():
        assert torch.isfinite(torch.as_tensor(value, dtype=torch.float32)), key
    student_loss = aux["innovation_losses"]["ecsr"]
    teacher_loss = aux["teacher_losses"]["ecsr"]
    assert torch.isfinite(student_loss) and torch.isfinite(teacher_loss)

    # Teacher-only backward reaches teacher parameters, never the main graph.
    teacher_loss.backward()
    assert _grad_sum(model.ecsr) > 0.0
    for name, param in model.named_parameters():
        if not name.startswith("ecsr."):
            assert param.grad is None, name

    # Main + student backward reaches the main model, never the repair teacher.
    model.zero_grad(set_to_none=True)
    main2, aux2 = model(t1, t2, mask=mask, aux_generator=_model_gens(200))
    assert main2.shape == (1, 2, SIZE, SIZE)
    (main2.mean() + aux2["innovation_losses"]["ecsr"]).backward()
    assert _grad_sum(model.encoder) > 0.0
    assert _grad_sum(model.head) > 0.0
    assert all(p.grad is None for p in model.ecsr.parameters())


def test_model_combined_arm_deploy_strip_and_eval_matches_deploy():
    model = _tier_model("v2_full", "v2_full")
    assert isinstance(model.ictpd, ICTPDV2) and isinstance(model.ecsr, ECSRV2)
    meta = model.ictpd.init_from_student(model.encoder.state_dict(), None)
    assert meta["source"] == "student"
    generator = torch.Generator().manual_seed(13)
    model.ictpd.load_bank(
        {
            "bank2": F.normalize(torch.randn(16, 32, generator=generator), dim=1),
            "bank3": F.normalize(torch.randn(16, 96, generator=generator), dim=1),
            "meta": {"dataset": "synthetic"},
        }
    )
    t1, t2, mask = _model_batch(batch=1, seed=3)
    main, aux = model(t1, t2, mask=mask, aux_generator=_model_gens())
    assert set(aux) == {"innovation_losses", "teacher_losses", "innovation_stats"}
    assert set(aux["innovation_losses"]) == {"ictpd", "ecsr"}
    assert set(aux["teacher_losses"]) == {"ecsr"}
    stats = aux["innovation_stats"]
    assert "i2_pred" in stats and "e2_student" in stats
    for value in list(aux["innovation_losses"].values()) + list(
        aux["teacher_losses"].values()
    ) + list(stats.values()):
        assert torch.isfinite(torch.as_tensor(value, dtype=torch.float32))
    total = (
        main.mean()
        + aux["innovation_losses"]["ictpd"]
        + aux["innovation_losses"]["ecsr"]
        + aux["teacher_losses"]["ecsr"]
    )
    total.backward()
    assert _grad_sum(model.encoder) > 0.0
    assert _grad_sum(model.ictpd) > 0.0
    assert _grad_sum(model.ecsr) > 0.0

    state = deploy_state_dict(model.state_dict())
    assert not any(key.startswith(("ictpd.", "ecsr.", "aux")) for key in state)
    deploy = TIERBaseline(
        tfm_mode="diff_mean",
        pretrained=False,
        encoder_weights=None,
        ictpd_mode="off",
        ecsr_mode="off",
    ).eval()
    deploy.load_state_dict(state, strict=True)
    assert set(deploy.state_dict()) == set(state)

    model.eval()
    with torch.no_grad():
        eval_out = model(t1, t2)
        deploy_out = deploy(t1, t2)
    assert isinstance(eval_out, torch.Tensor)
    assert eval_out.shape == (1, 2, SIZE, SIZE)
    assert torch.allclose(eval_out, deploy_out, atol=1e-5)


@pytest.mark.parametrize(
    "ictpd_mode, ecsr_mode",
    (
        ("v2_no_interv", "off"),
        ("v2_match", "off"),
        ("off", "v2_no_cf"),
        ("off", "v2_weight"),
        ("off", "v2_match"),
    ),
)
def test_model_other_v2_modes_dispatch(ictpd_mode, ecsr_mode):
    model = _tier_model(ictpd_mode, ecsr_mode)
    if ictpd_mode != "off":
        meta = model.ictpd.init_from_student(model.encoder.state_dict(), None)
        assert meta["source"] == "student"
        generator = torch.Generator().manual_seed(14)
        model.ictpd.load_bank(
            {
                "bank2": F.normalize(torch.randn(16, 32, generator=generator), dim=1),
                "bank3": F.normalize(torch.randn(16, 96, generator=generator), dim=1),
            }
        )
    t1, t2, mask = _model_batch(batch=1, seed=4)
    main, aux = model(t1, t2, mask=mask, aux_generator=_model_gens())
    assert main.shape == (1, 2, SIZE, SIZE) and torch.isfinite(main).all()
    if ictpd_mode != "off":
        assert "ictpd" in aux["innovation_losses"]
        assert "i2_pred" in aux["innovation_stats"]
    if ecsr_mode != "off":
        assert "ecsr" in aux["innovation_losses"]
        assert "ecsr" in aux["teacher_losses"]
        assert "e2_student" in aux["innovation_stats"]
    for value in list(aux["innovation_losses"].values()) + list(
        aux["teacher_losses"].values()
    ) + list(aux["innovation_stats"].values()):
        assert torch.isfinite(torch.as_tensor(value, dtype=torch.float32))
    loss = main.mean()
    for term in aux["innovation_losses"].values():
        loss = loss + term
    loss.backward()
    assert _grad_sum(model.encoder) > 0.0


def test_v2_invalid_modes_and_shapes_rejected():
    with pytest.raises(ValueError):
        ICTPDV2(mode="bogus")
    with pytest.raises(ValueError):
        ICTPDV2(scales=(96,))
    with pytest.raises(ValueError):
        PredictScaleV2(95, mode="v2_full")
    with pytest.raises(ValueError):
        PredictScaleV2(96, mode="bogus")
    with pytest.raises(ValueError):
        ECSRV2(mode="bogus")
    d1, d2, main, mask = _ecsr_batch(batch=1, seed=0)
    with pytest.raises(ValueError):
        ECSRV2(mode="v2_full")(d1, d2, main, mask, None, mode="bogus")
    model = ICTPDV2(mode="v2_no_pred")
    inputs = _ictpd_inputs(batch=1, size=64, seed=0, grad=False)
    with pytest.raises(RuntimeError):
        _call_ictpd(model, inputs, "v2_full")
    with pytest.raises(ValueError):
        _call_ictpd(model, inputs, "bogus")
    # forward rejects feature lists with fewer than three levels
    with pytest.raises(ValueError):
        _call_ictpd(
            model,
            {**inputs, "p1": inputs["p1"][:2]},
            "v2_no_pred",
        )
