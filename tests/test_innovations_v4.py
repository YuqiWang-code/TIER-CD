"""CPU tests for the Run4 ICTPD v4 route-supervision module."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from models.innovations.common import cell_targets, wmean
from models.innovations.ictpd import _match_size
from models.innovations.ictpd_v2 import pair_errors
from models.innovations.ictpd_v3 import reliability
from models.innovations.ictpd_v4 import (
    ALGORITHM_VERSION,
    DIAG_SCALAR_KEYS,
    DIAG_SERIES_KEYS,
    MODES,
    STAGES,
    STAT_KEYS,
    ICTPDV4,
    needs_bank,
    validate_center_stats,
)


# --------------------------------------------------------------------------- helpers


def _valid_stats(
    stage2_active=True,
    stage3_active=True,
    b=0.0,
    tau=1.0,
    dataset="synthetic",
):
    def entry(active):
        if active:
            return {"mu0": 0.1, "mu1": 0.5, "b": b, "tau": tau, "active": True}
        return {"mu0": 0.5, "mu1": 0.1, "b": b, "tau": tau, "active": False}

    return {
        "algorithm_version": ALGORITHM_VERSION,
        "dataset": dataset,
        "split": "test",
        "seed": 0,
        "y_stable": 0.05,
        "y_changed": 0.5,
        "scales": {
            "stage2": entry(stage2_active),
            "stage3": entry(stage3_active),
        },
    }


def _feature_list(batch, channels, sizes, seed=0, requires_grad=False):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for c, (h, w) in zip(channels, sizes):
        t = torch.randn(batch, c, h, w, generator=gen)
        if requires_grad:
            t.requires_grad_(True)
        out.append(t)
    return out


def _sign_model(scales=(4, 8), k=2):
    return ICTPDV4(scales=scales, k=k, mode="v4_sign")


def _sign_features(sizes_p, channels_p=(4, 4, 8, 8), batch=1, seed=0, requires_grad=False):
    p1 = _feature_list(batch, channels_p, sizes_p, seed=seed + 1, requires_grad=requires_grad)
    p2 = _feature_list(batch, channels_p, sizes_p, seed=seed + 2, requires_grad=requires_grad)
    return p1, p2


class _TeacherBatch:
    pass


def _teacher_batch(
    batch=2,
    seed=0,
    requires_grad=False,
    with_ev=True,
    with_aug=True,
    with_t=True,
):
    """Tiny teacher-mode inputs: 32x32 frames, 4x4/2x2 c=4/8 cell grids."""
    gen = torch.Generator().manual_seed(seed)
    data = _TeacherBatch()
    t1 = torch.randn(batch, 3, 32, 32, generator=gen)
    t2 = torch.randn(batch, 3, 32, 32, generator=gen)
    if requires_grad:
        t1.requires_grad_(True)
        t2.requires_grad_(True)
    data.t1, data.t2 = t1, t2

    p_sizes = [(8, 8), (4, 4), (2, 2), (1, 1)]
    data.p1 = _feature_list(
        batch, (4, 4, 8, 8), p_sizes, seed=seed + 1, requires_grad=requires_grad
    )
    data.p2 = _feature_list(
        batch, (4, 4, 8, 8), p_sizes, seed=seed + 2, requires_grad=requires_grad
    )

    ev_sizes = [(8, 8), (4, 4), (2, 2)]
    data.ev1 = None
    data.ev2 = None
    data.g1 = None
    data.g2 = None
    if with_ev:
        data.ev1 = _feature_list(
            batch, (4, 4, 8), ev_sizes, seed=seed + 3, requires_grad=requires_grad
        )
        data.ev2 = _feature_list(
            batch, (4, 4, 8), ev_sizes, seed=seed + 4, requires_grad=requires_grad
        )
    if with_aug:
        data.g1 = _feature_list(
            batch, (4, 4, 8), ev_sizes, seed=seed + 5, requires_grad=requires_grad
        )
        data.g2 = _feature_list(
            batch, (4, 4, 8), ev_sizes, seed=seed + 6, requires_grad=requires_grad
        )

    raw_mask = torch.randint(0, 3, (batch, 8, 8), generator=gen)
    data.mask = torch.where(
        raw_mask == 2, torch.full_like(raw_mask, 255), raw_mask
    ).to(torch.long)
    data.main = torch.randn(batch, 2, 8, 8, generator=gen)
    if requires_grad:
        data.main.requires_grad_(True)
    return data


def _teacher_gates(batch=2, seed=0, requires_grad=False):
    gen = torch.Generator().manual_seed(seed)
    gates = [2, 3]
    g2 = torch.randn(batch, 1, 4, 4, generator=gen)
    g3 = torch.randn(batch, 1, 2, 2, generator=gen)
    if requires_grad:
        g2.requires_grad_(True)
        g3.requires_grad_(True)
    return [g2, g3]


def _feature_inputs_requiring_grad(data):
    leaves = [data.t1, data.t2, data.main]
    for name in ("p1", "p2", "ev1", "ev2", "g1", "g2"):
        value = getattr(data, name)
        if value is not None:
            leaves.extend(value)
    return [x for x in leaves if x is not None and x.requires_grad]


def _expected_teacher_loss(model, mode, data):
    """Independent v3-style recomputation of the teacher loss."""
    with torch.no_grad():
        targets = model._prototype_targets(data.t1.detach(), data.t2.detach())
        terms = []
        for s in range(2):
            p1s = data.p1[s + 1].detach()
            size = tuple(p1s.shape[-2:])
            y, v = cell_targets(data.mask, size)
            soft = v * (1.0 - y)
            q1, q2 = [_match_size(q, size) for q in targets[s]]
            e1 = data.ev1[s + 1].detach().float().chunk(2, 1)[0]
            e2 = data.ev2[s + 1].detach().float().chunk(2, 1)[0]
            predict = model.scales[s].predict
            se_c, ce_c, _ex_c = pair_errors(predict, e1, e2, q1, q2)
            if mode == "v4_no_interv":
                self_kl = wmean(se_c, v)
                cross_kl = wmean(ce_c, soft)
            else:
                a1 = data.g1[s + 1].detach().float().chunk(2, 1)[0]
                a2 = data.g2[s + 1].detach().float().chunk(2, 1)[0]
                se_a, ce_a, _ex_a = pair_errors(predict, a1, a2, q1, q2)
                self_kl = 0.5 * (wmean(se_c, v) + wmean(se_a, v))
                cross_kl = 0.5 * (wmean(ce_c, soft) + wmean(ce_a, soft))
            terms.append(0.5 * (self_kl + cross_kl))
        return 0.5 * (terms[0] + terms[1])


@pytest.fixture(scope="module")
def teacher_model():
    torch.manual_seed(11)
    model = ICTPDV4(scales=(4, 8), k=3, mode="v4_full", stats=_valid_stats())
    model.load_bank(
        {
            "bank2": torch.randn(3, 32),
            "bank3": torch.randn(3, 96),
            "meta": {"synthetic": True},
        }
    )
    model.eval()
    return model


# --------------------------------------------------------------------------- stats / modes


def test_needs_bank_and_modes():
    assert MODES == ("v4_full", "v4_no_interv", "v4_sign")
    assert needs_bank("v4_full") is True
    assert needs_bank("v4_no_interv") is True
    assert needs_bank("v4_sign") is False
    with pytest.raises(ValueError):
        needs_bank("v3_full")
    with pytest.raises(ValueError):
        ICTPDV4(scales=(4, 8), k=2, mode="nope")


def test_validate_center_stats_accepts_payload():
    norm = validate_center_stats(_valid_stats())
    assert set(norm) == {"stage2", "stage3"}
    assert norm["stage2"]["active"] is True
    assert norm["stage3"]["tau"] == 1.0
    assert norm["stage2"]["b"] == 0.0

    json_path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "experiments"
        / "v1_tier"
        / "Run4_ictpd_v4_center_stats.json"
    )
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        actual = validate_center_stats(payload)
        assert set(actual) == {"stage2", "stage3"}
        for stage in STAGES:
            assert isinstance(actual[stage]["active"], bool)
            assert actual[stage]["active"] == (actual[stage]["mu1"] > actual[stage]["mu0"])
    else:
        pytest.skip("Run4 stats asset not present in this checkout")


def _bad_stats_cases():
    base = _valid_stats()
    cases = {}

    def add(name, fn):
        payload = copy.deepcopy(base)
        payload = fn(payload)
        cases[name] = payload

    # non-dict payloads
    cases["none_payload"] = None
    cases["list_payload"] = [base]
    cases["str_payload"] = "not-a-dict"

    add("missing_version", lambda p: {k: v for k, v in p.items() if k != "algorithm_version"})
    add("wrong_version", lambda p: {**p, "algorithm_version": "ictpd-v3-stats-1"})
    add("missing_dataset", lambda p: {k: v for k, v in p.items() if k != "dataset"})
    add("empty_dataset", lambda p: {**p, "dataset": "   "})
    add("nonstring_dataset", lambda p: {**p, "dataset": 123})
    add("missing_scales", lambda p: {k: v for k, v in p.items() if k != "scales"})
    add("scales_list", lambda p: {**p, "scales": []})
    add("scales_empty", lambda p: {**p, "scales": {}})
    add("missing_stage2", lambda p: {**p, "scales": {"stage3": p["scales"]["stage3"]}})
    add("missing_stage3", lambda p: {**p, "scales": {"stage2": p["scales"]["stage2"]}})
    add("stage2_not_dict", lambda p: {**p, "scales": {**p["scales"], "stage2": None}})
    for key in ("mu0", "mu1", "b", "tau"):
        add(
            f"stage2_missing_{key}",
            lambda p, key=key: {
                **p,
                "scales": {
                    **p["scales"],
                    "stage2": {k2: v2 for k2, v2 in p["scales"]["stage2"].items() if k2 != key},
                },
            },
        )
        for bad_name, bad_value in (
            ("nan", float("nan")),
            ("inf", float("inf")),
            ("neginf", float("-inf")),
            ("str", "0.1"),
            ("bool", True),
            ("none", None),
        ):
            add(
                f"stage2_{key}_{bad_name}",
                lambda p, key=key, bad_value=bad_value: {
                    **p,
                    "scales": {
                        **p["scales"],
                        "stage2": {**p["scales"]["stage2"], key: bad_value},
                    },
                },
            )
    add(
        "tau_zero",
        lambda p: {
            **p,
            "scales": {
                **p["scales"],
                "stage2": {**p["scales"]["stage2"], "tau": 0.0},
            },
        },
    )
    add(
        "tau_negative",
        lambda p: {
            **p,
            "scales": {
                **p["scales"],
                "stage2": {**p["scales"]["stage2"], "tau": -0.5},
            },
        },
    )
    for bad_name, bad_value in (("none", None), ("int0", 0), ("int1", 1), ("str", "true")):
        add(
            f"stage2_active_{bad_name}",
            lambda p, bad_value=bad_value: {
                **p,
                "scales": {
                    **p["scales"],
                    "stage2": {**p["scales"]["stage2"], "active": bad_value},
                },
            },
        )
    add(
        "active_false_but_mu1_gt_mu0",
        lambda p: {
            **p,
            "scales": {
                **p["scales"],
                "stage2": {**p["scales"]["stage2"], "active": False},
            },
        },
    )
    add(
        "active_true_but_mu1_lt_mu0",
        lambda p: {
            **p,
            "scales": {
                **p["scales"],
                "stage2": {
                    **p["scales"]["stage2"],
                    "mu0": 0.5,
                    "mu1": 0.1,
                    "active": True,
                },
            },
        },
    )
    add(
        "active_true_but_mu1_eq_mu0",
        lambda p: {
            **p,
            "scales": {
                **p["scales"],
                "stage2": {
                    **p["scales"]["stage2"],
                    "mu0": 0.2,
                    "mu1": 0.2,
                    "active": True,
                },
            },
        },
    )
    return cases


@pytest.mark.parametrize("case_name", list(_bad_stats_cases().keys()))
def test_validate_center_stats_rejects_invalid(case_name):
    payload = _bad_stats_cases()[case_name]
    with pytest.raises(ValueError):
        validate_center_stats(payload)


def test_invalid_stats_constructor_and_sign_ignores_stats():
    with pytest.raises(ValueError):
        ICTPDV4(scales=(4, 8), k=2, mode="v4_full", stats={"bad": 1})

    model = _sign_model()
    # v4_sign ignores stats: None, valid and invalid payloads are all silent.
    model.set_center_stats(None)
    model.set_center_stats({"not": "valid"})
    ICTPDV4(scales=(4, 8), k=2, mode="v4_sign", stats=None)
    ICTPDV4(scales=(4, 8), k=2, mode="v4_sign", stats={"garbage": True})

    # No reference/bank/predictor parameters at all.
    state = model.state_dict()
    assert not any("reference" in key for key in state)
    assert not any("bank" in key for key in state)
    assert not any("predict" in key for key in state)
    assert sum(p.numel() for p in model.parameters()) == 0
    assert model.load_bank({"bank2": torch.zeros(2, 32), "bank3": torch.zeros(2, 96)}) is None
    meta = model.init_from_student({"not": "an encoder"}, {"bank2": torch.zeros(2, 32)})
    assert isinstance(meta, dict)
    assert meta["source"] == "none"


def test_missing_stats_and_sign_mode_without_teacher_support():
    model = ICTPDV4(scales=(4, 8), k=2, mode="v4_full", stats=None)
    with pytest.raises(RuntimeError, match="centre stats"):
        model.forward(None, None, None, None, None, None, None, None, None, None, None)
    with pytest.raises(RuntimeError, match="centre stats"):
        model.diagnose_batch(None, None, None, None, None, None, None, None, None, None, None)

    sign_model = _sign_model()
    with pytest.raises(RuntimeError, match="reference"):
        sign_model.forward(
            None, None, None, None, None, None, None, None, None, None, None, mode="v4_full"
        )
    with pytest.raises(RuntimeError, match="reference"):
        sign_model.diagnose_batch(
            None, None, None, None, None, None, None, None, None, None, None, mode="v4_no_interv"
        )


# --------------------------------------------------------------------------- teacher modes


def test_v4_full_formula_stats_and_grad_rules(teacher_model):
    teacher_model.set_center_stats(_valid_stats(b=0.0, tau=0.5))
    teacher_model.zero_grad(set_to_none=True)
    data = _teacher_batch(batch=2, seed=7, requires_grad=True)
    gates = _teacher_gates(batch=2, seed=17, requires_grad=True)
    expected_teacher = _expected_teacher_loss(teacher_model, "v4_full", data)

    student_loss, teacher_loss, stats = teacher_model.forward(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        data.g1,
        data.g2,
        gates,
        data.mask,
        data.main,
    )

    assert teacher_loss is not None
    assert torch.isfinite(student_loss) and torch.isfinite(teacher_loss)
    assert student_loss.requires_grad and teacher_loss.requires_grad
    assert set(stats) == set(STAT_KEYS)
    assert len(stats) == 15
    for key, value in stats.items():
        assert torch.is_tensor(value) and value.ndim == 0
        assert torch.isfinite(value).all(), key
    assert stats["i4_pos_cells_n"].dtype == torch.long
    assert stats["i4_neg_cells_n"].dtype == torch.long
    assert torch.allclose(stats["i4_route"], student_loss.detach().float())
    assert torch.allclose(stats["i4_teacher"], teacher_loss.detach().float())
    assert torch.allclose(teacher_loss.detach(), expected_teacher.float(), atol=1e-5, rtol=1e-5)
    assert int(stats["i4_pos_cells_n"]) + int(stats["i4_neg_cells_n"]) > 0
    assert stats["i4_pos_weight"] > 0 or stats["i4_neg_weight"] > 0

    # ---- student loss reaches only the router gates
    student_loss.backward(retain_graph=True)
    for gate in gates:
        assert gate.grad is not None
        assert torch.isfinite(gate.grad).all()
    assert gates[0].grad.abs().sum() > 0 or gates[1].grad.abs().sum() > 0
    for leaf in _feature_inputs_requiring_grad(data):
        assert leaf.grad is None
    predictor_params = [
        p for head in teacher_model.scales for p in head.predict.parameters()
    ]
    assert predictor_params
    for p in predictor_params:
        assert p.grad is None
    for p in teacher_model.reference.parameters():
        assert p.grad is None
    assert teacher_model.bank2.grad is None and teacher_model.bank3.grad is None

    # ---- teacher loss reaches only the prototype predictor
    teacher_model.zero_grad(set_to_none=True)
    for gate in gates:
        gate.grad = None
    teacher_loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in predictor_params
    )
    for p in predictor_params:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    for gate in gates:
        assert gate.grad is None
    for leaf in _feature_inputs_requiring_grad(data):
        assert leaf.grad is None
    for p in teacher_model.reference.parameters():
        assert p.grad is None
    assert teacher_model.bank2.grad is None and teacher_model.bank3.grad is None


def test_v4_no_interv_ignores_aug_and_matches_v3_formula(teacher_model):
    teacher_model.set_center_stats(_valid_stats(b=0.2, tau=1.0))
    teacher_model.zero_grad(set_to_none=True)
    data = _teacher_batch(batch=1, seed=13, requires_grad=False, with_aug=True)
    gates = _teacher_gates(batch=1, seed=19, requires_grad=False)

    s_aug, t_aug, st_aug = teacher_model.forward(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        data.g1,
        data.g2,
        gates,
        data.mask,
        data.main,
        mode="v4_no_interv",
    )
    s_none, t_none, st_none = teacher_model.forward(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        None,
        None,
        gates,
        data.mask,
        data.main,
        mode="v4_no_interv",
    )
    assert torch.isfinite(s_aug) and torch.isfinite(t_aug)
    assert torch.allclose(s_aug, s_none)
    assert torch.allclose(t_aug, t_none)
    for key in STAT_KEYS:
        assert torch.allclose(st_aug[key], st_none[key])

    expected = _expected_teacher_loss(teacher_model, "v4_no_interv", data)
    assert torch.allclose(t_aug.detach(), expected.float(), atol=1e-5, rtol=1e-5)

    # Diagnose in no-interv mode also ignores g1/g2.
    diag = teacher_model.diagnose_batch(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        None,
        None,
        gates,
        data.mask,
        data.main,
        mode="v4_no_interv",
    )
    assert set(diag) == {"scalars", "series"}
    for stage in STAGES:
        assert set(diag["scalars"][stage]) == set(DIAG_SCALAR_KEYS)
        assert set(diag["series"][stage]) == set(DIAG_SERIES_KEYS)

    # v4_full requires the augmented evidence.
    with pytest.raises(ValueError, match="g1 and g2"):
        teacher_model.forward(
            data.t1,
            data.t2,
            data.p1,
            data.p2,
            data.ev1,
            data.ev2,
            None,
            None,
            gates,
            data.mask,
            data.main,
            mode="v4_full",
        )


def test_inactive_scale_pauses_both_supervisions(teacher_model):
    teacher_model.set_center_stats(
        _valid_stats(stage2_active=True, stage3_active=False, b=0.0, tau=0.5)
    )
    teacher_model.zero_grad(set_to_none=True)
    data = _teacher_batch(batch=2, seed=21, requires_grad=True)
    gates = _teacher_gates(batch=2, seed=23, requires_grad=True)
    student_loss, teacher_loss, stats = teacher_model.forward(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        data.g1,
        data.g2,
        gates,
        data.mask,
        data.main,
    )
    assert torch.isfinite(student_loss) and torch.isfinite(teacher_loss)
    assert set(stats) == set(STAT_KEYS)
    for key, value in stats.items():
        assert torch.isfinite(value).all(), key

    student_loss.backward(retain_graph=True)
    assert gates[0].grad is not None and gates[0].grad.abs().sum() > 0
    assert gates[1].grad is None
    assert int(stats["i4_pos_cells_n"]) + int(stats["i4_neg_cells_n"]) <= 2 * 4 * 4

    teacher_model.zero_grad(set_to_none=True)
    for gate in gates:
        gate.grad = None
    teacher_loss.backward()
    params2 = list(teacher_model.scales[0].predict.parameters())
    params3 = list(teacher_model.scales[1].predict.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params2)
    for p in params3:
        assert p.grad is None
    for gate in gates:
        assert gate.grad is None


def test_all_scales_inactive_returns_connected_zero(teacher_model):
    teacher_model.set_center_stats(
        _valid_stats(stage2_active=False, stage3_active=False, b=0.0, tau=0.5)
    )
    teacher_model.zero_grad(set_to_none=True)
    data = _teacher_batch(batch=1, seed=22, requires_grad=True, with_aug=False)
    gates = _teacher_gates(batch=1, seed=24, requires_grad=True)
    student_loss, teacher_loss, stats = teacher_model.forward(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        None,
        None,
        gates,
        data.mask,
        data.main,
    )
    assert teacher_loss is not None
    assert float(student_loss.detach()) == 0.0
    assert float(teacher_loss.detach()) == 0.0
    assert student_loss.requires_grad and teacher_loss.requires_grad
    assert set(stats) == set(STAT_KEYS)
    for key, value in stats.items():
        assert torch.isfinite(value).all(), key
    assert float(stats["i4_route"]) == 0.0
    assert float(stats["i4_teacher"]) == 0.0
    assert int(stats["i4_pos_cells_n"]) == 0 and int(stats["i4_neg_cells_n"]) == 0
    assert float(stats["i4_pos_weight"]) == 0.0 and float(stats["i4_neg_weight"]) == 0.0
    for key in (
        "i4_pos_loss",
        "i4_neg_loss",
        "i4_g_pos_mean",
        "i4_g_neg_mean",
        "i4_g_mean",
        "i4_g_abs_mean",
        "i4_g_positive_fraction",
    ):
        assert float(stats[key]) == 0.0, key

    student_loss.backward(retain_graph=True)
    for gate in gates:
        assert gate.grad is not None
        assert torch.isfinite(gate.grad).all()
        assert torch.all(gate.grad == 0)

    teacher_model.zero_grad(set_to_none=True)
    for gate in gates:
        gate.grad = None
    teacher_loss.backward()
    predictor_params = [
        p for head in teacher_model.scales for p in head.predict.parameters()
    ]
    for p in predictor_params:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert torch.all(p.grad == 0)
    for gate in gates:
        assert gate.grad is None


def test_teacher_diagnose_batch_contract(teacher_model):
    b, tau = 0.1, 0.6
    teacher_model.set_center_stats(_valid_stats(b=b, tau=tau))
    data = _teacher_batch(batch=1, seed=31, requires_grad=False, with_aug=True)
    gates = _teacher_gates(batch=1, seed=33, requires_grad=False)

    teacher_model.train()
    teacher_model.reference.eval()
    flags_before = [(m, m.training) for m in teacher_model.modules()]
    rng_before = torch.get_rng_state().clone()
    diag = teacher_model.diagnose_batch(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        data.g1,
        data.g2,
        gates,
        data.mask,
        data.main,
    )
    assert torch.equal(rng_before, torch.get_rng_state())
    assert all(m.training == flag for m, flag in flags_before)
    assert teacher_model.training is True
    assert teacher_model.reference.training is False
    teacher_model.eval()

    assert set(diag) == {"scalars", "series"}
    for stage in STAGES:
        scalars = diag["scalars"][stage]
        series = diag["series"][stage]
        assert set(scalars) == set(DIAG_SCALAR_KEYS)
        assert len(scalars) == 21
        assert set(series) == set(DIAG_SERIES_KEYS)
        assert len(series) == 12
        for key, value in scalars.items():
            assert torch.is_tensor(value)
            assert value.ndim == 0
            assert value.device.type == "cpu"
            assert torch.isfinite(value).all(), key
            if key.endswith("_n"):
                assert value.dtype == torch.long
            else:
                assert value.dtype == torch.float32
        n_valid = int(scalars["valid_cells_n"])
        assert n_valid > 0
        for key, value in series.items():
            assert torch.is_tensor(value)
            assert value.ndim == 1
            assert value.numel() == n_valid
            assert value.device.type == "cpu"
            assert value.is_contiguous()
            if key == "group":
                assert value.dtype == torch.int8
            elif key in ("gt_stable", "gt_changed"):
                assert value.dtype == torch.bool
            else:
                assert value.dtype == torch.float32
                assert torch.isfinite(value).all(), key
        assert float(series["v"].min()) > 0.0
        assert not torch.all(series["excess_clean"] == 0)
        expected_t = torch.tanh((series["excess_clean"] - b) / tau)
        assert torch.allclose(series["t"], expected_t, atol=1e-6)
        pos = (series["t"] > 0) & (series["a"] > 0)
        neg = (series["t"] < 0) & (series["a"] > 0)
        assert torch.equal(series["group"][pos], torch.ones_like(series["group"][pos]))
        assert torch.equal(series["group"][neg], -torch.ones_like(series["group"][neg]))
        assert torch.all(series["group"][~(pos | neg)] == 0)
        assert torch.equal(series["gt_stable"], series["y"] <= 0.05)
        assert torch.equal(series["gt_changed"], series["y"] >= 0.5)
        assert int(scalars["pos_group_n"]) == int(pos.sum())
        assert int(scalars["neg_group_n"]) == int(neg.sum())
        assert int(scalars["gt_stable_n"]) == int((series["y"] <= 0.05).sum())
        assert int(scalars["gt_changed_n"]) == int((series["y"] >= 0.5).sum())

    # Diagnose does not alter training-mode flags or consume RNG.
    diag2 = teacher_model.diagnose_batch(
        data.t1,
        data.t2,
        data.p1,
        data.p2,
        data.ev1,
        data.ev2,
        data.g1,
        data.g2,
        gates,
        data.mask,
        data.main,
    )
    for stage in STAGES:
        for key in DIAG_SCALAR_KEYS:
            assert torch.equal(diag["scalars"][stage][key], diag2["scalars"][stage][key])
        for key in DIAG_SERIES_KEYS:
            assert torch.equal(diag["series"][stage][key], diag2["series"][stage][key])


# --------------------------------------------------------------------------- v4_sign


def _handcrafted_sign():
    model = _sign_model()
    p_sizes = [(2, 2), (2, 2), (1, 1), (1, 1)]
    p1, p2 = _sign_features(p_sizes, batch=1, seed=1, requires_grad=True)
    mask = torch.tensor([[[1, 1], [1, 0]]], dtype=torch.long)
    margins = torch.tensor([[[1.0, -1.0], [-1.0, 1.0]]])
    main = torch.stack([torch.zeros_like(margins), margins], dim=1).requires_grad_(True)
    gates = [
        torch.tensor([[[[0.0, -0.5], [-0.5, 0.5]]]], requires_grad=True),
        torch.tensor([[[[0.0]]]], requires_grad=True),
    ]
    return model, p1, p2, mask, main, gates


def test_sign_handcrafted_formula_and_grads():
    model, p1, p2, mask, main, gates = _handcrafted_sign()
    student_loss, teacher_loss, stats = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert teacher_loss is None
    assert torch.isfinite(student_loss)
    assert torch.allclose(student_loss.detach(), torch.tensor(0.75), atol=1e-6)

    assert set(stats) == set(STAT_KEYS)
    for key, value in stats.items():
        assert torch.is_tensor(value) and value.ndim == 0
        assert torch.isfinite(value).all(), key
    expected = {
        "i4_route": 0.75,
        "i4_pos_loss": 0.75,
        "i4_neg_loss": 1.0,
        "i4_pos_weight": 2.25,
        "i4_neg_weight": 1.0,
        "i4_pos_mass": 2.25,
        "i4_neg_mass": 1.0,
        "i4_pos_cells_n": 3.0,
        "i4_neg_cells_n": 1.0,
        "i4_g_pos_mean": -1.0 / 3.0,
        "i4_g_neg_mean": 0.5,
        "i4_g_mean": -0.1,
        "i4_g_abs_mean": 0.3,
        "i4_g_positive_fraction": 0.2,
        "i4_teacher": 0.0,
    }
    for key, value in expected.items():
        assert torch.allclose(stats[key].float(), torch.tensor(value), atol=1e-6), key
    assert stats["i4_pos_cells_n"].dtype == torch.long
    assert stats["i4_neg_cells_n"].dtype == torch.long

    student_loss.backward()
    assert torch.allclose(
        gates[0].grad,
        torch.tensor([[[[0.0, -0.125], [-0.125, 0.25]]]]),
        atol=1e-6,
    )
    assert torch.allclose(gates[1].grad, torch.tensor([[[[-0.5]]]]), atol=1e-6)
    # Positive-target cells push g up; negative-target cells push g down.
    assert gates[0].grad[0, 0, 0, 1] < 0 and gates[0].grad[0, 0, 1, 0] < 0
    assert gates[0].grad[0, 0, 1, 1] > 0
    assert gates[1].grad[0, 0, 0, 0] < 0
    for tensor in (*p1, *p2, main):
        assert tensor.grad is None

    # Explicitly increasing g on an enhance cell lowers the loss.
    model2, p1b, p2b, maskb, mainb, gatesb = _handcrafted_sign()
    loss_low, _, _ = model2.forward(
        None, None, p1b, p2b, None, None, None, None, gatesb, maskb, mainb
    )
    with torch.no_grad():
        gates_high = [
            torch.tensor([[[[0.0, 0.5], [0.5, 0.5]]]]),
            torch.tensor([[[[0.5]]]]),
        ]
    loss_high, _, _ = model2.forward(
        None, None, p1b, p2b, None, None, None, None, gates_high, maskb, mainb
    )
    assert float(loss_high.detach()) < float(loss_low.detach())


def test_sign_diagnose_batch_exact_definitions():
    model = _sign_model()
    p_sizes = [(2, 2), (2, 2), (1, 1), (1, 1)]
    p1, p2 = _sign_features(p_sizes, batch=1, seed=2)
    mask = torch.tensor([[[1, 1], [1, 0]]], dtype=torch.long)
    margins = torch.tensor([[[1.0, -1.0], [-1.0, 1.0]]])
    main = torch.stack([torch.zeros_like(margins), margins], dim=1)
    gates = [
        torch.tensor([[[[0.2, 0.3], [-0.1, -0.4]]]]),
        torch.tensor([[[[0.0]]]]),
    ]
    diag = model.diagnose_batch(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert set(diag) == {"scalars", "series"}
    assert set(diag["scalars"]) == {"stage2", "stage3"}
    assert set(diag["series"]) == {"stage2", "stage3"}

    s2 = diag["scalars"]["stage2"]
    s3 = diag["scalars"]["stage3"]
    assert set(s2) == set(DIAG_SCALAR_KEYS)
    assert set(s3) == set(DIAG_SCALAR_KEYS)
    assert set(diag["series"]["stage2"]) == set(DIAG_SERIES_KEYS)
    assert set(diag["series"]["stage3"]) == set(DIAG_SERIES_KEYS)

    expected_s2 = {
        "valid_cells_n": 4,
        "gt_stable_n": 1,
        "gt_changed_n": 3,
        "pos_group_n": 2,
        "neg_group_n": 1,
        "pos_weight_sum": 2.0,
        "neg_weight_sum": 1.0,
        "pos_mass": 2.0,
        "neg_mass": 1.0,
        "g_mean": 0.0,
        "g_abs_mean": 0.25,
        "g_positive_fraction": 0.5,
        "g_mean_stable": -0.4,
        "g_mean_changed": 0.4 / 3.0,
        "g_gap": 0.4 / 3.0 + 0.4,
        "excess_clean_mean_stable": 0.0,
        "excess_clean_mean_changed": 0.0,
        "coverage_pos": 0.5,
        "coverage_neg": 1.0,
        "stable_fp_n": 1,
        "stable_fp_coverage_neg": 1.0,
    }
    expected_s3 = {
        "valid_cells_n": 1,
        "gt_stable_n": 0,
        "gt_changed_n": 1,
        "pos_group_n": 1,
        "neg_group_n": 0,
        "pos_weight_sum": 0.25,
        "neg_weight_sum": 0.0,
        "pos_mass": 0.25,
        "neg_mass": 0.0,
        "g_mean": 0.0,
        "g_abs_mean": 0.0,
        "g_positive_fraction": 0.0,
        "g_mean_stable": 0.0,
        "g_mean_changed": 0.0,
        "g_gap": 0.0,
        "excess_clean_mean_stable": 0.0,
        "excess_clean_mean_changed": 0.0,
        "coverage_pos": 0.0,
        "coverage_neg": 0.0,
        "stable_fp_n": 0,
        "stable_fp_coverage_neg": 0.0,
    }
    for key, value in expected_s2.items():
        assert torch.allclose(s2[key].float(), torch.tensor(float(value)), atol=1e-6), key
    for key, value in expected_s3.items():
        assert torch.allclose(s3[key].float(), torch.tensor(float(value)), atol=1e-6), key
    assert s2["valid_cells_n"].dtype == torch.long

    ser2 = diag["series"]["stage2"]
    ser3 = diag["series"]["stage3"]
    expected_series2 = {
        "g": [0.2, 0.3, -0.1, -0.4],
        "t": [0.0, 1.0, 1.0, -1.0],
        "y": [1.0, 1.0, 1.0, 0.0],
        "v": [1.0, 1.0, 1.0, 1.0],
        "f": [0.0, 0.0, 0.0, 1.0],
        "n": [0.0, 1.0, 1.0, 0.0],
        "w": [1.0, 1.0, 1.0, 1.0],
        "a": [0.0, 1.0, 1.0, 1.0],
        "group": [0, 1, 1, -1],
        "gt_stable": [False, False, False, True],
        "gt_changed": [True, True, True, False],
        "excess_clean": [0.0, 0.0, 0.0, 0.0],
    }
    expected_series3 = {
        "g": [0.0],
        "t": [1.0],
        "y": [0.75],
        "v": [1.0],
        "f": [0.25],
        "n": [0.5],
        "w": [1.0],
        "a": [0.25],
        "group": [1],
        "gt_stable": [False],
        "gt_changed": [True],
        "excess_clean": [0.0],
    }
    for key, values in expected_series2.items():
        ref = torch.tensor(values)
        if key in ("gt_stable", "gt_changed"):
            ref = ref.to(torch.bool)
        if key == "group":
            ref = ref.to(torch.int8)
        else:
            ref = ref.to(torch.float32)
        assert torch.equal(ser2[key], ref), key
    for key, values in expected_series3.items():
        ref = torch.tensor(values)
        if key in ("gt_stable", "gt_changed"):
            ref = ref.to(torch.bool)
        if key == "group":
            ref = ref.to(torch.int8)
        else:
            ref = ref.to(torch.float32)
        assert torch.equal(ser3[key], ref), key
    assert ser2["group"].dtype == torch.int8
    assert ser2["gt_stable"].dtype == torch.bool
    assert ser2["gt_changed"].dtype == torch.bool
    for key in ser2:
        assert ser2[key].device.type == "cpu"
        assert ser2[key].is_contiguous()
    for tensor in list(ser2.values()) + list(ser3.values()):
        assert not tensor.requires_grad


def _edge_sign_inputs(mask, main, gate2, gate3, p_sizes=None, seed=0):
    if p_sizes is None:
        s2 = tuple(mask.shape[-2:])
        s3 = (max(1, s2[0] // 2), max(1, s2[1] // 2))
        p_sizes = [s2, s2, s3, s3]
    p1, p2 = _sign_features(p_sizes, batch=1, seed=seed)
    gates = [gate2, gate3]
    return p1, p2, gates


def test_sign_edge_masks_no_nan_and_empty_groups():
    model = _sign_model()
    p_sizes = [(2, 2), (2, 2), (1, 1), (1, 1)]

    # all background and predicted background -> f = n = 0 -> no groups
    mask = torch.zeros(1, 2, 2, dtype=torch.long)
    main = torch.zeros(1, 2, 2, 2)
    main[:, 1] = -1.0
    main.requires_grad_(True)
    g2 = torch.zeros(1, 1, 2, 2, requires_grad=True)
    g3 = torch.zeros(1, 1, 1, 1, requires_grad=True)
    p1, p2, gates = _edge_sign_inputs(mask, main, g2, g3, p_sizes=p_sizes, seed=3)
    student, teacher, stats = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert teacher is None
    assert float(student.detach()) == 0.0
    assert student.requires_grad
    for key, value in stats.items():
        assert torch.isfinite(value).all(), key
    assert float(stats["i4_route"]) == 0.0
    assert int(stats["i4_pos_cells_n"]) + int(stats["i4_neg_cells_n"]) == 0
    assert int(stats["i4_pos_cells_n"]) == 0
    assert float(stats["i4_pos_weight"]) == 0.0
    student.backward()
    assert torch.all(g2.grad == 0) and torch.all(g3.grad == 0)
    assert main.grad is None

    diag = model.diagnose_batch(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert int(diag["scalars"]["stage2"]["valid_cells_n"]) == 4
    assert int(diag["scalars"]["stage2"]["gt_stable_n"]) == 4
    assert int(diag["scalars"]["stage2"]["gt_changed_n"]) == 0
    assert int(diag["scalars"]["stage2"]["stable_fp_n"]) == 0
    assert diag["series"]["stage2"]["group"].numel() == 4
    assert torch.all(diag["series"]["stage2"]["group"] == 0)
    assert torch.all(diag["series"]["stage2"]["t"] == 0)
    assert torch.all(diag["series"]["stage2"]["a"] == 0)

    # all change and predicted background -> FN everywhere, only enhance group
    mask = torch.ones(1, 2, 2, dtype=torch.long)
    main = torch.zeros(1, 2, 2, 2)
    main[:, 1] = -1.0
    g2 = torch.zeros(1, 1, 2, 2, requires_grad=True)
    g3 = torch.zeros(1, 1, 1, 1, requires_grad=True)
    p1, p2, gates = _edge_sign_inputs(mask, main, g2, g3, p_sizes=p_sizes, seed=4)
    student, _, stats = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert torch.isfinite(student)
    assert float(student.detach()) > 0.0
    for key, value in stats.items():
        assert torch.isfinite(value).all(), key
    assert int(stats["i4_neg_cells_n"]) == 0
    assert float(stats["i4_neg_weight"]) == 0.0
    assert float(stats["i4_neg_loss"]) == 0.0
    assert int(stats["i4_pos_cells_n"]) == 5  # 4 stage-2 cells + 1 stage-3 cell
    assert float(stats["i4_pos_loss"]) == pytest.approx(0.5, abs=1e-6)
    assert float(stats["i4_neg_mass"]) == 0.0
    student.backward()
    assert torch.all(torch.isfinite(g2.grad)) and torch.all(g2.grad <= 0)
    assert torch.all(torch.isfinite(g3.grad)) and torch.all(g3.grad < 0)

    # every pixel ignored (mask == 255)
    mask = torch.full((1, 2, 2), 255, dtype=torch.long)
    main = torch.zeros(1, 2, 2, 2)
    main[:, 1] = 1.0
    g2 = torch.zeros(1, 1, 2, 2, requires_grad=True)
    g3 = torch.zeros(1, 1, 1, 1, requires_grad=True)
    p1, p2, gates = _edge_sign_inputs(mask, main, g2, g3, p_sizes=p_sizes, seed=5)
    student, teacher, stats = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert teacher is None and float(student.detach()) == 0.0
    for key, value in stats.items():
        assert torch.isfinite(value).all(), key
        assert float(value) == 0.0, key
    diag = model.diagnose_batch(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    for stage in STAGES:
        assert int(diag["scalars"][stage]["valid_cells_n"]) == 0
        for key, value in diag["scalars"][stage].items():
            assert torch.isfinite(value).all(), key
            assert float(value) == 0.0, key
        assert set(diag["series"][stage]) == set(DIAG_SERIES_KEYS)
        for key, value in diag["series"][stage].items():
            assert value.numel() == 0 and value.ndim == 1 and value.is_contiguous()
        assert diag["series"][stage]["group"].dtype == torch.int8
        assert diag["series"][stage]["gt_stable"].dtype == torch.bool
        assert diag["series"][stage]["gt_changed"].dtype == torch.bool

    # tiny 1x1 grid and batch size 1
    p_tiny = [(1, 1), (1, 1), (1, 1), (1, 1)]
    mask_tiny = torch.zeros(1, 1, 1, dtype=torch.long)
    main_tiny = torch.zeros(1, 2, 1, 1)
    main_tiny[:, 1] = -1.0
    g2 = torch.zeros(1, 1, 1, 1, requires_grad=True)
    g3 = torch.zeros(1, 1, 1, 1, requires_grad=True)
    p1, p2, gates = _edge_sign_inputs(
        mask_tiny, main_tiny, g2, g3, p_sizes=p_tiny, seed=6
    )
    student, teacher, stats = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask_tiny, main_tiny
    )
    assert teacher is None and float(student.detach()) == 0.0
    assert torch.isfinite(student)
    for key, value in stats.items():
        assert torch.isfinite(value).all(), key
    diag = model.diagnose_batch(
        None, None, p1, p2, None, None, None, None, gates, mask_tiny, main_tiny
    )
    assert int(diag["scalars"]["stage2"]["valid_cells_n"]) == 1
    assert diag["series"]["stage2"]["v"].numel() == 1


def test_sign_router_gate_errors_and_missing_inputs():
    model = _sign_model()
    p_sizes = [(2, 2), (2, 2), (1, 1), (1, 1)]
    p1, p2 = _sign_features(p_sizes, batch=1, seed=7)
    mask = torch.zeros(1, 2, 2, dtype=torch.long)
    main = torch.zeros(1, 2, 2, 2)
    good2 = torch.zeros(1, 1, 2, 2)
    good3 = torch.zeros(1, 1, 1, 1)

    for bad_gates, match in (
        (None, "router_g"),
        ([good2], "router_g"),
        ([good2, None], "router_g"),
        ([None, good3], "router_g"),
        ([good2, "not a tensor"], "tensor"),
        ([torch.zeros(1, 1, 2, 3), good3], "shape"),
        ([good2, torch.zeros(1, 1, 2, 2)], "shape"),
    ):
        with pytest.raises(ValueError, match=match):
            model.forward(
                None, None, p1, p2, None, None, None, None, bad_gates, mask, main
            )
        with pytest.raises(ValueError, match=match):
            model.diagnose_batch(
                None, None, p1, p2, None, None, None, None, bad_gates, mask, main
            )

    with pytest.raises(ValueError, match="main"):
        model.forward(
            None, None, p1, p2, None, None, None, None, [good2, good3], mask, None
        )
    with pytest.raises(ValueError, match="main"):
        model.forward(
            None,
            None,
            p1,
            p2,
            None,
            None,
            None,
            None,
            [good2, good3],
            mask,
            torch.zeros(1, 2, 3, 3),
        )
    with pytest.raises(ValueError, match="p1"):
        model.forward(
            None, None, None, p2, None, None, None, None, [good2, good3], mask, main
        )
    with pytest.raises(ValueError, match="p1"):
        model.forward(
            None,
            None,
            [p1[0], p1[1]],
            p2,
            None,
            None,
            None,
            None,
            [good2, good3],
            mask,
            main,
        )


def test_sign_empty_scale_keeps_empty_groups_graph_connected_zero():
    model = _sign_model()
    p_sizes = [(2, 2), (2, 2), (1, 1), (1, 1)]
    p1, p2 = _sign_features(p_sizes, batch=1, seed=8)
    # Stage2 cells: TP (0,0), FN (0,1), FP (1,0), TN (1,1).
    # Stage3 pooled f = n = 1/4 -> no direction group on stage3.
    mask = torch.tensor([[[1, 1], [0, 0]]], dtype=torch.long)
    margins = torch.tensor([[[1.0, -1.0], [1.0, -1.0]]])
    main = torch.stack([torch.zeros_like(margins), margins], dim=1)
    gates = [
        torch.zeros(1, 1, 2, 2, requires_grad=True),
        torch.zeros(1, 1, 1, 1, requires_grad=True),
    ]
    student_loss, teacher_loss, stats = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert teacher_loss is None
    # Only stage2 produced a nonempty group term; scale2 = mean(0.5, 0.5).
    assert torch.allclose(student_loss.detach(), torch.tensor(0.5), atol=1e-6)
    assert int(stats["i4_pos_cells_n"]) == 1
    assert int(stats["i4_neg_cells_n"]) == 1
    assert torch.allclose(stats["i4_pos_loss"], torch.tensor(0.5), atol=1e-6)
    assert torch.allclose(stats["i4_neg_loss"], torch.tensor(0.5), atol=1e-6)
    student_loss.backward()
    assert gates[0].grad is not None and gates[0].grad.abs().sum() > 0
    assert gates[1].grad is not None
    assert torch.isfinite(gates[1].grad).all()
    assert torch.all(gates[1].grad == 0)


def test_sign_determinism_and_production_grid_256():
    model = _sign_model(scales=(96, 160), k=4)
    gen = torch.Generator().manual_seed(101)
    p_sizes = [(64, 64), (32, 32), (16, 16), (8, 8)]
    p1 = _feature_list(1, (96, 96, 160, 160), p_sizes, seed=102)
    p2 = _feature_list(1, (96, 96, 160, 160), p_sizes, seed=103)
    mask = torch.randint(0, 2, (1, 256, 256), generator=gen).to(torch.long)
    main = torch.randn(1, 2, 256, 256, generator=gen)
    gates = [
        torch.randn(1, 1, 32, 32, generator=gen),
        torch.randn(1, 1, 16, 16, generator=gen),
    ]

    out1 = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    out2 = model.forward(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    student1, teacher1, stats1 = out1
    student2, teacher2, stats2 = out2
    assert teacher1 is None and teacher2 is None
    assert torch.isfinite(student1)
    assert torch.equal(student1.detach(), student2.detach())
    assert set(stats1) == set(STAT_KEYS)
    for key in STAT_KEYS:
        assert torch.isfinite(stats1[key]).all(), key
        assert torch.equal(stats1[key], stats2[key]), key
    assert int(stats1["i4_pos_cells_n"]) + int(stats1["i4_neg_cells_n"]) > 0

    diag1 = model.diagnose_batch(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    diag2 = model.diagnose_batch(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    assert set(diag1) == {"scalars", "series"}
    assert int(diag1["scalars"]["stage2"]["valid_cells_n"]) == 32 * 32
    assert int(diag1["scalars"]["stage3"]["valid_cells_n"]) == 16 * 16
    for stage, n_cells, n_series in (("stage2", 32 * 32, 32 * 32), ("stage3", 16 * 16, 16 * 16)):
        scalars = diag1["scalars"][stage]
        assert set(scalars) == set(DIAG_SCALAR_KEYS)
        assert set(diag1["series"][stage]) == set(DIAG_SERIES_KEYS)
        assert int(scalars["valid_cells_n"]) == n_cells
        for value in scalars.values():
            assert value.ndim == 0 and torch.isfinite(value).all()
        for value in diag1["series"][stage].values():
            assert value.ndim == 1 and value.numel() == n_series
            if value.dtype != torch.int8 and value.dtype != torch.bool:
                assert torch.isfinite(value).all()
        for key in DIAG_SCALAR_KEYS:
            assert torch.equal(diag1["scalars"][stage][key], diag2["scalars"][stage][key])
        for key in DIAG_SERIES_KEYS:
            assert torch.equal(diag1["series"][stage][key], diag2["series"][stage][key])
        # sign mode: excess_clean zeros, t = sign(n - f)
        assert torch.all(diag1["series"][stage]["excess_clean"] == 0)
        expected_t = torch.sign(
            diag1["series"][stage]["n"] - diag1["series"][stage]["f"]
        )
        assert torch.equal(diag1["series"][stage]["t"], expected_t)


def test_sign_batch_one_diagnose_and_coverage_definitions():
    model = _sign_model(scales=(4, 8), k=2)
    gen = torch.Generator().manual_seed(55)
    batch = 1
    p_sizes = [(8, 8), (4, 4), (2, 2), (1, 1)]
    p1, p2 = _sign_features(p_sizes, batch=batch, seed=56)
    raw = torch.randint(0, 3, (batch, 8, 8), generator=gen)
    mask = torch.where(raw == 2, torch.full_like(raw, 255), raw).to(torch.long)
    main = torch.randn(batch, 2, 8, 8, generator=gen)
    gates = [
        torch.randn(batch, 1, 4, 4, generator=gen),
        torch.randn(batch, 1, 2, 2, generator=gen),
    ]
    diag = model.diagnose_batch(
        None, None, p1, p2, None, None, None, None, gates, mask, main
    )
    for stage in STAGES:
        scalars = diag["scalars"][stage]
        series = diag["series"][stage]
        length = series["g"].numel()
        assert int(scalars["valid_cells_n"]) == length
        if length == 0:
            continue
        pos = (series["t"] > 0) & (series["a"] > 0)
        neg = (series["t"] < 0) & (series["a"] > 0)
        valid = series["v"] > 0
        stable = valid & (series["y"] <= 0.05)
        changed = valid & (series["y"] >= 0.5)
        stable_fp = stable & (series["f"] > series["n"])

        def frac(cond, subset):
            return (
                torch.tensor(0.0)
                if int(subset.sum()) == 0
                else cond[subset].float().mean()
            )

        assert int(scalars["pos_group_n"]) == int(pos.sum())
        assert int(scalars["neg_group_n"]) == int(neg.sum())
        assert int(scalars["gt_stable_n"]) == int(stable.sum())
        assert int(scalars["gt_changed_n"]) == int(changed.sum())
        assert int(scalars["stable_fp_n"]) == int(stable_fp.sum())
        assert torch.allclose(
            scalars["coverage_pos"], frac(series["g"] > 0, pos), atol=1e-6
        )
        assert torch.allclose(
            scalars["coverage_neg"], frac(series["g"] < 0, neg), atol=1e-6
        )
        assert torch.allclose(
            scalars["stable_fp_coverage_neg"],
            frac(series["g"] < 0, stable_fp),
            atol=1e-6,
        )
        assert torch.allclose(
            scalars["pos_weight_sum"], series["a"][pos].sum(), atol=1e-5
        )
        assert torch.allclose(
            scalars["neg_weight_sum"], series["a"][neg].sum(), atol=1e-5
        )
        assert torch.allclose(
            scalars["g_positive_fraction"],
            frac(series["g"] > 0, torch.ones_like(valid)),
            atol=1e-6,
        )
        assert torch.allclose(
            scalars["g_mean"], series["g"].mean(), atol=1e-6
        )
        assert torch.allclose(
            scalars["g_abs_mean"], series["g"].abs().mean(), atol=1e-6
        )
