"""Tests for the ECSR v3 continuous reliability-gated repair teacher (E3 family).

Covers: label-free raw gate, GT verification / structural candidate restriction,
denominator floor / present-class averaging / degenerate masks, coherent CF and
v3_nocf teacher formula, teacher/main gradient isolation, v3_weight (w=1 control),
v3_match count/weight-multiset preservation and determinism, diagnose_batch
contract/coherence/state preservation, and strict state_dict roundtrip.
"""

import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from models.innovations.common import wmean
from models.innovations.ecsr import ECSR, real_structure
from models.innovations.ecsr_v2 import ECSRV2, coherent_cf, teacher_cost
from models.innovations.ecsr_v3 import (
    ECSR_V3_MODES,
    MODES,
    ECSRV3,
    match_weights,
    raw_action_gate,
    reliability_weights,
    student_terms,
    verified_teacher_selection,
)

H = W = 16
APPROX = {"rel": 1e-4, "abs": 1e-5}

REQUIRED_STATS = {
    "e3_teacher",
    "e3_cf",
    "e3_student",
    "e3_l_add",
    "e3_l_remove",
    "e3_add_n",
    "e3_remove_n",
    "e3_raw_acc_add_n",
    "e3_raw_acc_remove_n",
    "e3_raw_acc_add_correct_n",
    "e3_raw_acc_remove_correct_n",
    "e3_sel_add_n",
    "e3_sel_remove_n",
    "e3_w_add_sum",
    "e3_w_remove_sum",
    "e3_denom_add",
    "e3_denom_remove",
    "e3_cov_effective",
    "e3_struct_fixed_n",
    "e3_damage_n",
    "e3_correct_n",
    "e3_teacher_add_n",
    "e3_teacher_remove_n",
    "e3_keep_mean",
    "e3_add_mean",
    "e3_remove_mean",
    "e3_raw_precision_add",
    "e3_raw_precision_remove",
    "e3_raw_precision",
    "e3_fg_damage",
    "e3_bg_damage",
    "e3_net_gain",
    "e3_margin_add_pos",
    "e3_margin_rem_neg",
}

SERIES_KEYS = {
    "p",
    "margin",
    "P",
    "Y",
    "V",
    "fn",
    "fp",
    "add",
    "rem",
    "correct",
    "q_keep",
    "q_add",
    "q_rem",
    "s_add",
    "s_remove",
    "w_add",
    "w_remove",
    "teacher_w_add",
    "teacher_w_remove",
    "gate_raw_add",
    "gate_raw_remove",
    "teacher_sel_add",
    "teacher_sel_remove",
    "sel_add",
    "sel_remove",
    "cf_edited",
    "p_cf",
    "P_cf",
    "raw_acc_add",
    "raw_acc_remove",
    "raw_acc_add_correct",
    "raw_acc_add_damage",
    "raw_acc_remove_correct",
    "raw_acc_remove_damage",
    "legacy_gate_add",
    "legacy_gate_remove",
    "valid_flat_index",
    "image_index",
    "logits_softmax",
}


def _batch(batch=1, seed=0, require_grad=False, vary=False, ignore=True):
    mask = torch.zeros(batch, H, W, dtype=torch.long)
    if ignore:
        mask[:, 0:2, 0:2] = 255
    mask[:, 10:13, 10:13] = 1
    margin = torch.full((batch, 1, H, W), -4.0)
    margin[:, :, 13:16, 13:16] = 4.0
    if vary:
        margin[:, :, 10:13, 10:13] = torch.linspace(-0.6, -3.4, 9).view(3, 3)
        margin[:, :, 13:16, 13:16] = torch.linspace(0.6, 3.4, 9).view(3, 3)
    main = torch.cat([-0.5 * margin, 0.5 * margin], dim=1)
    gen = torch.Generator().manual_seed(seed)
    d1 = torch.randn(batch, 64, H, W, generator=gen)
    d2 = torch.randn(batch, 96, H // 2, W // 2, generator=gen)
    if require_grad:
        d1 = d1.requires_grad_(True)
        d2 = d2.requires_grad_(True)
        main = main.requires_grad_(True)
    return d1, d2, main, mask


def _model(mode, seed=0):
    torch.manual_seed(seed)
    return ECSRV3(mode)


def _bias_teacher(model, bias):
    with torch.no_grad():
        model.teacher[-1].bias.copy_(
            torch.tensor(bias, dtype=model.teacher[-1].bias.dtype)
        )


def _call(model, d1, d2, main, mask, mode=None, gen_seed=0, match_seed=22):
    return model(
        d1,
        d2,
        main,
        mask,
        generator=torch.Generator().manual_seed(gen_seed),
        mode=mode,
        match_generator=torch.Generator().manual_seed(match_seed),
    )


def _diag(model, d1, d2, main, mask, mode=None, gen_seed=0, match_seed=22):
    return model.diagnose_batch(
        d1,
        d2,
        main,
        mask,
        generator=torch.Generator().manual_seed(gen_seed),
        mode=mode,
        match_generator=torch.Generator().manual_seed(match_seed),
    )


def _assert_all_stats_finite(stats, prefix="e3_"):
    assert isinstance(stats, dict)
    for key, value in stats.items():
        assert key.startswith(prefix), key
        assert isinstance(value, torch.Tensor), key
        assert value.numel() == 1, key
        assert torch.isfinite(value).all(), key


def test_exports_constructor_and_signatures():
    assert MODES == ("v3_full", "v3_weight", "v3_match", "v3_nocf")
    assert ECSR_V3_MODES == MODES
    model = ECSRV3()
    assert isinstance(model, ECSR)
    assert model.mode == "v3_full"
    assert ECSRV3("v3_match").mode == "v3_match"
    with pytest.raises(ValueError):
        ECSRV3("nope")
    assert set(ECSRV3().state_dict()) == set(ECSRV2().state_dict())

    params = [
        "self",
        "d1",
        "d2",
        "main",
        "mask",
        "generator",
        "mode",
        "match_generator",
    ]
    assert list(inspect.signature(ECSRV3.forward).parameters) == params
    assert list(inspect.signature(ECSRV3.diagnose_batch).parameters) == params

    d1, d2, main, mask = _batch(1, 4)
    with pytest.raises(ValueError):
        ECSRV3().forward(d1, d2, main, mask, mode="bogus")
    with pytest.raises(ValueError):
        ECSRV3().diagnose_batch(d1, d2, main, mask, mode="bogus")


def test_raw_action_gate_formula_ties_and_label_free():
    P = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.bool).view(1, 1, 1, 8)
    cols = [
        [0.10, 0.70, 0.20],  # add beats keep and remove -> accepted add
        [0.10, 0.45, 0.45],  # add/remove tie -> both rejected
        [0.40, 0.50, 0.10],  # add > keep, add > remove -> accepted add
        [0.50, 0.50, 0.00],  # s_add == 0 -> rejected
        [0.10, 0.20, 0.70],  # P=1, remove > keep and > add -> accepted remove
        [0.10, 0.45, 0.45],  # P=1, tie -> rejected
        [0.50, 0.00, 0.50],  # P=1, s_remove == 0 -> rejected
        [0.05, 0.90, 0.05],  # P=1, add wins but cannot add a predicted FG pixel
    ]
    q = torch.tensor(cols, dtype=torch.float32).view(1, 8, 3).permute(0, 2, 1)
    q = q.view(1, 3, 1, 8)
    s_add, s_remove, gate_add, gate_remove = raw_action_gate(q, P)
    assert torch.allclose(
        s_add.view(-1),
        torch.tensor([0.60, 0.35, 0.10, 0.00, 0.10, 0.35, -0.50, 0.85]),
        atol=1e-6,
    )
    assert torch.allclose(
        s_remove.view(-1),
        torch.tensor([0.10, 0.35, -0.30, -0.50, 0.60, 0.35, 0.00, 0.00]),
        atol=1e-6,
    )
    assert gate_add.view(-1).tolist() == [True, False, True, False, False, False, False, False]
    assert gate_remove.view(-1).tolist() == [False, False, False, False, True, False, False, False]
    # The helper reads only q and P: no mask/GT argument exists.
    assert list(inspect.signature(raw_action_gate).parameters) == ["q", "P"]


def test_verified_selection_and_reliability_weights():
    add = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool).view(1, 1, 1, 8)
    rem = torch.tensor([0, 0, 0, 0, 1, 1, 1, 0], dtype=torch.bool).view(1, 1, 1, 8)
    gate_add = torch.tensor([1, 0, 1, 0, 1, 0, 0, 0], dtype=torch.bool).view(1, 1, 1, 8)
    gate_rem = torch.tensor([0, 0, 0, 0, 1, 1, 0, 1], dtype=torch.bool).view(1, 1, 1, 8)
    Y = torch.tensor([1, 0, 1, 1, 1, 0, 0, 1], dtype=torch.bool).view(1, 1, 1, 8)
    sel_add, sel_rem = verified_teacher_selection(add, rem, gate_add, gate_rem, Y)
    # add pixel0/2: Add + gate + GT=1 -> selected. add pixel1: GT=0 rejects add.
    # rem pixel4: removal would change GT=1 label (GT-change) -> rejected.
    # rem pixel5: GT=0 -> selected. rem pixel6 gate false; rem pixel7 not structural.
    assert sel_add.view(-1).tolist() == [True, False, True, False, False, False, False, False]
    assert sel_rem.view(-1).tolist() == [False, False, False, False, False, True, False, False]
    assert int((sel_add & ~Y).sum()) == 0
    assert int((sel_rem & Y).sum()) == 0
    assert int((sel_add & ~add).sum()) == 0
    assert int((sel_rem & ~rem).sum()) == 0

    s_add = torch.tensor([0.7, 0.4, -0.2, 0.5, 0.3, 0.1, 0.0, 0.9]).view(1, 1, 1, 8)
    s_remove = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.25, -0.3, 0.7]).view(1, 1, 1, 8)
    s_add.requires_grad_(True)
    s_remove.requires_grad_(True)
    w_add, w_remove = reliability_weights(s_add, s_remove, sel_add, sel_rem)
    assert not w_add.requires_grad and not w_remove.requires_grad
    expected_add = torch.zeros_like(s_add)
    expected_add[sel_add] = torch.tensor([0.7, 0.0])  # pixel2 s=-0.2 -> relu -> 0
    expected_rem = torch.zeros_like(s_remove)
    expected_rem[sel_rem] = torch.tensor([0.25])
    assert torch.allclose(w_add, expected_add, atol=1e-6)
    assert torch.allclose(w_remove, expected_rem, atol=1e-6)
    # relu semantics everywhere; negative/zero s never produce positive weight.
    allw_add, allw_rem = reliability_weights(
        s_add, s_remove, torch.ones_like(sel_add), torch.ones_like(sel_rem)
    )
    assert torch.allclose(allw_add, s_add.detach().clamp_min(0.0), atol=1e-6)
    assert torch.allclose(allw_rem, s_remove.detach().clamp_min(0.0), atol=1e-6)
    assert torch.equal(allw_add[s_add.detach() <= 0], torch.zeros(int((s_add.detach() <= 0).sum())))
    assert allw_add.max() <= 1.0 and allw_rem.max() <= 1.0


@pytest.mark.parametrize("mode", MODES)
def test_forward_stats_contract_and_identities(mode):
    model = _model(mode, 0)
    d1, d2, main, mask = _batch(2, 4, require_grad=True, vary=True)
    student, teacher, stats = _call(model, d1, d2, main, mask)
    assert student.ndim == 0 and student.requires_grad and torch.isfinite(student)
    if mode == "v3_weight":
        assert teacher is None
    else:
        assert teacher is not None and teacher.ndim == 0
        assert teacher.requires_grad and torch.isfinite(teacher)
    _assert_all_stats_finite(stats)
    assert REQUIRED_STATS <= set(stats)
    for key, value in stats.items():
        if key.endswith("_n"):
            assert not value.is_floating_point(), key
        else:
            assert value.is_floating_point(), key
        assert not value.requires_grad, key

    margin = main[:, 1:2].float() - main[:, 0:1].float()
    p = margin.detach().sigmoid()
    P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
    add_n = int(add.sum())
    rem_n = int(rem.sum())
    assert int(stats["e3_add_n"]) == add_n
    assert int(stats["e3_remove_n"]) == rem_n
    assert add_n > 0 and rem_n > 0

    present = int(stats["e3_present_classes"])
    assert present == int(add_n > 0) + int(rem_n > 0)
    assert float(stats["e3_student"]) == pytest.approx(
        (float(stats["e3_l_add"]) + float(stats["e3_l_remove"])) / max(present, 1),
        rel=1e-5,
        abs=1e-6,
    )

    sel_add_n = int(stats["e3_sel_add_n"])
    sel_rem_n = int(stats["e3_sel_remove_n"])
    teacher_add_n = int(stats["e3_teacher_add_n"])
    teacher_rem_n = int(stats["e3_teacher_remove_n"])
    assert 0 <= sel_add_n <= add_n and 0 <= sel_rem_n <= rem_n
    assert 0 <= teacher_add_n <= add_n and 0 <= teacher_rem_n <= rem_n
    w_sum_add = float(stats["e3_w_add_sum"])
    w_sum_rem = float(stats["e3_w_remove_sum"])
    assert 0.0 <= w_sum_add <= sel_add_n + 1e-4
    assert 0.0 <= w_sum_rem <= sel_rem_n + 1e-4
    assert float(stats["e3_denom_add"]) == pytest.approx(
        max(w_sum_add, 0.1 * add_n, 1.0), rel=1e-5, abs=1e-5
    )
    assert float(stats["e3_denom_remove"]) == pytest.approx(
        max(w_sum_rem, 0.1 * rem_n, 1.0), rel=1e-5, abs=1e-5
    )
    assert float(stats["e3_cov_effective"]) == pytest.approx(
        (w_sum_add + w_sum_rem) / max(add_n + rem_n, 1), abs=1e-5
    )
    assert 0.0 <= float(stats["e3_cov_effective"]) <= 1.0
    assert int(stats["e3_struct_fixed_n"]) == sel_add_n + sel_rem_n

    # Raw accepted actions / GT correctness / damage on all valid pixels.
    ra_add = int(stats["e3_raw_acc_add_n"])
    ra_rem = int(stats["e3_raw_acc_remove_n"])
    rc_add = int(stats["e3_raw_acc_add_correct_n"])
    rc_rem = int(stats["e3_raw_acc_remove_correct_n"])
    rd_add = int(stats["e3_raw_acc_add_damage_n"])
    rd_rem = int(stats["e3_raw_acc_remove_damage_n"])
    assert ra_add == rc_add + rd_add
    assert ra_rem == rc_rem + rd_rem
    assert rd_add + rd_rem == int(stats["e3_damage_n"])
    raw_fixed = rc_add + rc_rem
    assert raw_fixed == int(stats["e3_raw_fixed_n"])
    assert float(stats["e3_net_gain"]) == pytest.approx(raw_fixed - (rd_add + rd_rem), abs=1e-4)
    assert float(stats["e3_raw_precision_add"]) == pytest.approx(rc_add / max(ra_add, 1), abs=1e-5)
    assert float(stats["e3_raw_precision_remove"]) == pytest.approx(rc_rem / max(ra_rem, 1), abs=1e-5)
    assert float(stats["e3_raw_precision"]) == pytest.approx(
        raw_fixed / max(ra_add + ra_rem, 1), abs=1e-5
    )
    correct_n = int(correct.sum())
    correct_fg = int((correct & P).sum())
    correct_bg = int((correct & ~P).sum())
    assert int(stats["e3_correct_n"]) == correct_n
    assert int(stats["e3_correct_fg_n"]) == correct_fg
    assert int(stats["e3_correct_bg_n"]) == correct_bg
    assert correct_fg + correct_bg == correct_n
    assert float(stats["e3_fg_damage_n"]) == rd_rem
    assert float(stats["e3_bg_damage_n"]) == rd_add
    assert float(stats["e3_fg_damage"]) == pytest.approx(rd_rem / max(correct_fg, 1), abs=1e-5)
    assert float(stats["e3_bg_damage"]) == pytest.approx(rd_add / max(correct_bg, 1), abs=1e-5)
    assert float(stats["e3_margin_add_pos"]) == pytest.approx(
        float((margin.detach() * add.float()).sum()) / max(add_n, 1), abs=1e-4
    )
    assert float(stats["e3_margin_rem_neg"]) == pytest.approx(
        float((margin.detach() * rem.float()).sum()) / max(rem_n, 1), abs=1e-4
    )

    if mode == "v3_weight":
        assert float(stats["e3_teacher"]) == 0.0
        assert float(stats["e3_cf"]) == 0.0
        assert float(stats["e3_keep_edit"]) == 0.0
        assert float(stats["e3_cf_edit_n"]) == 0.0
        assert ra_add == 0 and ra_rem == 0 and rc_add == 0 and rc_rem == 0
        assert rd_add == 0 and rd_rem == 0
        assert float(stats["e3_raw_precision"]) == 0.0
        assert float(stats["e3_raw_precision_add"]) == 0.0
        assert float(stats["e3_raw_precision_remove"]) == 0.0
        assert float(stats["e3_net_gain"]) == 0.0
        assert sel_add_n == add_n and sel_rem_n == rem_n
        assert w_sum_add == pytest.approx(add_n, abs=1e-5)
        assert w_sum_rem == pytest.approx(rem_n, abs=1e-5)
        assert teacher_add_n == 0 and teacher_rem_n == 0
        assert float(stats["e3_keep_mean"]) == 0.0
        assert float(stats["e3_add_mean"]) == 0.0
        assert float(stats["e3_remove_mean"]) == 0.0
        exp_la = float((F.softplus(-margin.detach()) * add.float()).sum()) / max(add_n, 1)
        exp_lr = float((F.softplus(margin.detach()) * rem.float()).sum()) / max(rem_n, 1)
        assert float(stats["e3_l_add"]) == pytest.approx(exp_la, rel=1e-5, abs=1e-6)
        assert float(stats["e3_l_remove"]) == pytest.approx(exp_lr, rel=1e-5, abs=1e-6)
        assert float(stats["e3_student"]) == pytest.approx(
            (exp_la + exp_lr) / max(present, 1), rel=1e-5, abs=1e-6
        )
    else:
        assert float(stats["e3_teacher"]) == pytest.approx(float(teacher.detach()), abs=1e-6)
        assert float(
            stats["e3_keep_mean"] + stats["e3_add_mean"] + stats["e3_remove_mean"]
        ) == pytest.approx(1.0, abs=1e-4)
        assert sel_add_n == teacher_add_n and sel_rem_n == teacher_rem_n
        if mode == "v3_nocf":
            assert float(stats["e3_cf"]) == 0.0
            assert float(stats["e3_keep_edit"]) == 0.0
            assert float(stats["e3_cf_edit_n"]) == 0.0
        else:
            assert float(stats["e3_cf_edit_n"]) > 0
            assert float(stats["e3_cf"]) > 0
        assert float(stats["e3_keep_mean"]) >= 0.0
        assert float(stats["e3_add_mean"]) >= 0.0
        assert float(stats["e3_remove_mean"]) >= 0.0


def test_teacher_formula_nocf_and_coherent_cf():
    full = _model("v3_full", 0)
    match = _model("v3_match", 0)
    nocf = _model("v3_nocf", 0)
    for other in (match, nocf):
        assert all(torch.equal(a, b) for a, b in zip(full.parameters(), other.parameters()))
    d1, d2, main, mask = _batch(2, 4, vary=True)
    _, t_full, st_full = _call(full, d1, d2, main, mask, gen_seed=11)
    _, t_match, st_match = _call(match, d1, d2, main, mask, gen_seed=11)
    _, t_nocf, st_nocf = _call(nocf, d1, d2, main, mask, gen_seed=11)

    margin = main[:, 1:2].float() - main[:, 0:1].float()
    p = margin.detach().sigmoid()
    P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
    logits = full.repair(d1.detach(), d2.detach(), p, P)
    real = teacher_cost(logits, add, rem, correct, P)
    p_cf, P_cf, edited = coherent_cf(
        p, P, Y, add, rem, torch.Generator().manual_seed(11)
    )
    # coherent CF invariants
    assert not p_cf.requires_grad and not P_cf.requires_grad
    assert torch.isfinite(p_cf).all()
    assert int((edited & ~(add | rem)).sum()) == 0
    assert int(edited.sum()) > 0
    assert torch.equal(p_cf[~edited], p[~edited])
    assert torch.equal(P_cf[~edited], P[~edited])
    assert torch.equal(P_cf > 0.5, p_cf > 0.5)
    assert torch.equal(P_cf[edited], Y[edited])
    ey = edited & Y
    en = edited & ~Y
    if ey.any():
        assert float(p_cf[ey].min()) >= 0.5001 - 1e-5
    if en.any():
        assert float(p_cf[en].max()) <= 0.5 + 1e-6

    logits_cf = full.repair(d1.detach(), d2.detach(), p_cf, P_cf)
    cf = teacher_cost(
        logits_cf, add & ~edited, rem & ~edited, correct | edited, P_cf
    )
    keep_edit = wmean(
        -F.log_softmax(logits_cf.float(), 1)[:, 0:1], edited.float()
    )
    expected_full = 0.5 * (real + cf) + 0.5 * keep_edit
    assert float(t_full.detach()) == pytest.approx(float(expected_full.detach()), rel=1e-5, abs=1e-5)
    assert float(st_full["e3_teacher"]) == pytest.approx(float(expected_full.detach()), rel=1e-5, abs=1e-5)
    assert float(st_full["e3_cf"]) == pytest.approx(float(cf.detach()), rel=1e-5, abs=1e-5)
    assert float(st_full["e3_keep_edit"]) == pytest.approx(float(keep_edit.detach()), rel=1e-5, abs=1e-5)
    assert float(st_full["e3_cf_edit_n"]) == float(edited.sum())

    # v3_nocf: teacher_cost(real only), no coherent CF / keep_edit terms.
    expected_nocf = teacher_cost(logits, add, rem, correct, P)
    assert float(t_nocf.detach()) == pytest.approx(float(expected_nocf.detach()), rel=1e-5, abs=1e-5)
    assert float(st_nocf["e3_cf"]) == 0.0
    assert float(st_nocf["e3_keep_edit"]) == 0.0
    assert float(st_nocf["e3_cf_edit_n"]) == 0.0
    assert abs(float(t_full.detach()) - float(t_nocf.detach())) > 1e-4
    assert float(st_full["e3_cf"]) > 0.0

    # v3_match shares the teacher branch / teacher loss with v3_full.
    assert torch.equal(t_full.detach(), t_match.detach())
    assert float(st_match["e3_cf"]) == pytest.approx(float(st_full["e3_cf"]), abs=1e-6)
    assert float(st_match["e3_cf_edit_n"]) == float(st_full["e3_cf_edit_n"])


@pytest.mark.parametrize(
    "mode,expected_calls",
    [("v3_full", 2), ("v3_match", 2), ("v3_nocf", 1), ("v3_weight", 0)],
)
def test_repair_call_counts_and_detached_inputs(mode, expected_calls, monkeypatch):
    model = _model(mode, 0)
    calls = []
    orig_repair = model.repair

    def wrapped(d1, d2, p, P):
        calls.append(
            (
                d1.detach().clone(),
                d2.detach().clone(),
                p.detach().clone(),
                P.detach().clone(),
                d1.requires_grad,
                d2.requires_grad,
                p.requires_grad,
                P.requires_grad,
            )
        )
        return orig_repair(d1, d2, p, P)

    monkeypatch.setattr(model, "repair", wrapped)
    d1, d2, main, mask = _batch(2, 4, require_grad=True, vary=True)
    _call(model, d1, d2, main, mask, gen_seed=3)
    assert len(calls) == expected_calls
    for call in calls:
        assert call[4:] == (False, False, False, False)
        assert torch.equal(call[0], d1.detach())
        assert torch.equal(call[1], d2.detach())
    if expected_calls:
        margin = main[:, 1:2].float() - main[:, 0:1].float()
        p = margin.detach().sigmoid()
        P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
        assert torch.equal(calls[0][2], p)
        assert torch.equal(calls[0][3], P)
    if expected_calls == 2:
        p_cf, P_cf, edited = coherent_cf(
            p, P, Y, add, rem, torch.Generator().manual_seed(3)
        )
        assert torch.equal(calls[1][2], p_cf)
        assert torch.equal(calls[1][3], P_cf)


@pytest.mark.parametrize("mode", ["v3_full", "v3_nocf", "v3_match"])
def test_teacher_and_main_gradient_isolation(mode):
    model = _model(mode, 0)
    d1, d2, main, mask = _batch(2, 5, require_grad=True, vary=True)
    student, teacher, _ = _call(model, d1, d2, main, mask)
    assert teacher is not None and teacher.requires_grad
    teacher.backward()
    # Teacher loss must not reach encoder/decoder/proj/main, but updates repair heads.
    assert d1.grad is None and d2.grad is None and main.grad is None
    params = list(model.parameters())
    assert len(params) > 0
    for p in params:
        assert p.grad is not None, "all repair submodule params should receive teacher grad"
        assert torch.isfinite(p.grad).all()
    assert any(float(p.grad.abs().sum()) > 0 for p in params)

    model.zero_grad(set_to_none=True)
    d1b, d2b, mainb, maskb = _batch(2, 5, require_grad=True, vary=True)
    student_b, teacher_b, _ = _call(model, d1b, d2b, mainb, maskb)
    assert student_b.requires_grad and teacher_b is not None
    student_b.backward()
    assert mainb.grad is not None and torch.isfinite(mainb.grad).all()
    assert float(mainb.grad.abs().sum()) > 0
    assert d1b.grad is None and d2b.grad is None
    # Student uses only main margin with detached weights; repair head untouched.
    assert all(p.grad is None for p in model.parameters())


def test_weight_mode_and_gradient_isolation(monkeypatch):
    model = _model("v3_weight", 0)
    calls = []
    orig_repair = model.repair

    def wrapped(*args):
        calls.append(1)
        return orig_repair(*args)

    monkeypatch.setattr(model, "repair", wrapped)
    d1, d2, main, mask = _batch(2, 4, require_grad=True, vary=True)
    student, teacher, stats = _call(model, d1, d2, main, mask)
    assert calls == []
    assert teacher is None
    assert student.requires_grad and torch.isfinite(student)
    _assert_all_stats_finite(stats)

    margin = main[:, 1:2].float() - main[:, 0:1].float()
    p = margin.detach().sigmoid()
    P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
    add_n = float(add.sum())
    rem_n = float(rem.sum())
    assert add_n > 0 and rem_n > 0
    exp_la = float((F.softplus(-margin.detach()) * add.float()).sum()) / max(add_n, 1.0)
    exp_lr = float((F.softplus(margin.detach()) * rem.float()).sum()) / max(rem_n, 1.0)
    present = int(add_n > 0) + int(rem_n > 0)
    assert float(stats["e3_l_add"]) == pytest.approx(exp_la, rel=1e-5, abs=1e-6)
    assert float(stats["e3_l_remove"]) == pytest.approx(exp_lr, rel=1e-5, abs=1e-6)
    assert float(stats["e3_student"]) == pytest.approx(
        (exp_la + exp_lr) / max(present, 1), rel=1e-5, abs=1e-6
    )
    assert float(stats["e3_add_n"]) == add_n
    assert float(stats["e3_remove_n"]) == rem_n
    assert float(stats["e3_sel_add_n"]) == add_n
    assert float(stats["e3_sel_remove_n"]) == rem_n
    assert float(stats["e3_w_add_sum"]) == pytest.approx(add_n, abs=1e-5)
    assert float(stats["e3_w_remove_sum"]) == pytest.approx(rem_n, abs=1e-5)
    assert float(stats["e3_teacher_add_n"]) == 0.0
    assert float(stats["e3_teacher_remove_n"]) == 0.0
    assert float(stats["e3_raw_acc_add_n"]) == 0.0
    assert float(stats["e3_raw_acc_remove_n"]) == 0.0
    assert float(stats["e3_damage_n"]) == 0.0
    assert float(stats["e3_net_gain"]) == 0.0
    assert float(stats["e3_fg_damage"]) == 0.0
    assert float(stats["e3_bg_damage"]) == 0.0
    assert float(stats["e3_teacher"]) == 0.0
    assert float(stats["e3_cf"]) == 0.0
    assert float(stats["e3_keep_edit"]) == 0.0

    # diagnose_batch still works and exposes w=1 on all structural candidates.
    diag = _diag(model, d1.detach(), d2.detach(), main.detach(), mask)
    s = diag["series"]
    assert torch.equal(s["sel_add"], s["add"])
    assert torch.equal(s["sel_remove"], s["rem"])
    assert torch.equal(s["w_add"], s["add"])
    assert torch.equal(s["w_remove"], s["rem"])
    assert torch.equal(s["teacher_w_add"], torch.zeros_like(s["teacher_w_add"]))
    assert torch.equal(s["p_cf"], s["p"])
    assert torch.equal(s["P_cf"], s["P"])
    assert bool((s["cf_edited"] == 0).all())
    assert bool((s["q_keep"] == 0).all()) and bool((s["q_add"] == 0).all())
    assert bool((s["logits_softmax"] == 0).all())

    student.backward()
    assert main.grad is not None and torch.isfinite(main.grad).all()
    assert float(main.grad.abs().sum()) > 0
    assert d1.grad is None and d2.grad is None
    assert all(p.grad is None for p in model.parameters())


def test_student_terms_denominators_and_present_classes():
    # All-empty: graph-connected finite zero, denominators clamped to 1.
    margin = torch.zeros(1, 1, 2, 2, requires_grad=True)
    zero_b = torch.zeros(1, 1, 2, 2, dtype=torch.bool)
    zero_w = torch.zeros(1, 1, 2, 2)
    out = student_terms(margin, zero_b, zero_b, zero_b, zero_b, zero_w, zero_w)
    assert float(out["l_add"].detach()) == 0.0 and float(out["l_remove"].detach()) == 0.0
    assert float(out["student"].detach()) == 0.0
    assert float(out["denom_add"].detach()) == 1.0 and float(out["denom_remove"].detach()) == 1.0
    assert float(out["present_classes"].detach()) == 0.0
    out["student"].backward()
    assert margin.grad is not None and torch.isfinite(margin.grad).all()
    assert float(margin.grad.abs().sum()) == 0.0

    # Case A: few candidates / tiny weight -> clamped denominator = 1.
    margin = torch.tensor([[[[-2.0, -0.5]]]])
    add = torch.tensor([[[[True, True]]]])
    rem = torch.zeros_like(add)
    sel_add = torch.tensor([[[[True, False]]]])
    w_add = torch.tensor([[[[0.05, 0.0]]]])
    w_rem = torch.zeros_like(w_add)
    out = student_terms(margin, add, rem, sel_add, rem, w_add, w_rem)
    exp = 0.05 * F.softplus(torch.tensor(2.0))
    assert float(out["denom_add"]) == pytest.approx(1.0)
    assert float(out["denom_remove"]) == 1.0
    assert float(out["l_add"]) == pytest.approx(float(exp), rel=1e-5, abs=1e-6)
    assert float(out["l_remove"]) == 0.0
    assert float(out["present_classes"]) == 1.0
    assert float(out["student"]) == pytest.approx(float(exp), rel=1e-5, abs=1e-6)

    # Case B: weight sum dominates the floor.
    n = 20
    margin = torch.linspace(-2.0, 2.0, n).view(1, 1, 1, n).requires_grad_(True)
    add = torch.ones(1, 1, 1, n, dtype=torch.bool)
    rem = torch.zeros_like(add)
    sel_add = torch.zeros_like(add)
    sel_add[..., :5] = True
    w_add = torch.zeros(1, 1, 1, n)
    w_add[..., :5] = 0.5
    w_add.requires_grad_(True)
    w_rem = torch.zeros_like(w_add)
    out = student_terms(margin, add, rem, sel_add, rem, w_add, w_rem)
    num = float((0.5 * F.softplus(-margin.detach()[..., :5])).sum())
    assert float(out["w_sum_add"].detach()) == pytest.approx(2.5)
    assert float(out["denom_add"].detach()) == pytest.approx(2.5)
    assert float(out["l_add"].detach()) == pytest.approx(num / 2.5, rel=1e-5, abs=1e-6)
    assert float(out["present_classes"].detach()) == 1.0
    assert float(out["student"].detach()) == pytest.approx(num / 2.5, rel=1e-5, abs=1e-6)
    out["student"].backward()
    assert w_add.grad is None  # weights are detached
    assert margin.grad is not None and torch.isfinite(margin.grad).all()

    # Case C: 0.1*N floor dominates.
    n = 40
    margin = torch.linspace(-1.0, 1.0, n).view(1, 1, 1, n)
    add = torch.ones(1, 1, 1, n, dtype=torch.bool)
    rem = torch.zeros_like(add)
    sel_add = torch.zeros_like(add)
    sel_add[..., :1] = True
    w_add = torch.zeros(1, 1, 1, n)
    w_add[..., :1] = 0.5
    w_rem = torch.zeros_like(w_add)
    out = student_terms(margin, add, rem, sel_add, rem, w_add, w_rem)
    num = float(0.5 * F.softplus(-margin[..., :1]).sum())
    assert float(out["w_sum_add"]) == pytest.approx(0.5)
    assert float(out["denom_add"]) == pytest.approx(4.0)  # 0.1 * 40
    assert float(out["l_add"]) == pytest.approx(num / 4.0, rel=1e-5, abs=1e-6)
    assert float(out["present_classes"]) == 1.0

    # Per-class averaging only over classes having structural candidates.
    margin = torch.tensor([[[[-1.0, 0.5, -2.0, 1.5]]]])
    add = torch.tensor([[[[True, True, False, False]]]])
    rem = torch.tensor([[[[False, False, True, True]]]])
    sel_add = torch.tensor([[[[True, False, False, False]]]])
    sel_rem = torch.tensor([[[[False, False, True, False]]]])
    w_add = torch.tensor([[[[0.8, 0.0, 0.0, 0.0]]]])
    w_rem = torch.tensor([[[[0.0, 0.0, 0.6, 0.0]]]])
    out = student_terms(margin, add, rem, sel_add, sel_rem, w_add, w_rem)
    exp_la = float(0.8 * F.softplus(-margin[0, 0, 0, 0]))
    exp_lr = float(0.6 * F.softplus(margin[0, 0, 0, 2]))
    assert float(out["l_add"]) == pytest.approx(exp_la, rel=1e-5, abs=1e-6)
    assert float(out["l_remove"]) == pytest.approx(exp_lr, rel=1e-5, abs=1e-6)
    assert float(out["present_classes"]) == 2.0
    assert float(out["student"]) == pytest.approx((exp_la + exp_lr) / 2.0, rel=1e-5, abs=1e-6)

    # add present but no selected candidate; remove present and selected -> /2.
    sel_add0 = torch.zeros_like(add)
    w_add0 = torch.zeros_like(w_add)
    out = student_terms(margin, add, rem, sel_add0, sel_rem, w_add0, w_rem)
    assert float(out["l_add"]) == 0.0
    assert float(out["l_remove"]) == pytest.approx(exp_lr, rel=1e-5, abs=1e-6)
    assert float(out["present_classes"]) == 2.0
    assert float(out["student"]) == pytest.approx(exp_lr / 2.0, rel=1e-5, abs=1e-6)

    # Only remove present -> present_classes=1, no division by 2.
    out = student_terms(margin, rem * 0, rem, sel_add0, sel_rem, w_add0, w_rem)
    assert float(out["present_classes"]) == 1.0
    assert float(out["student"]) == pytest.approx(exp_lr, rel=1e-5, abs=1e-6)

    # Only add present -> present_classes=1.
    out = student_terms(margin, add, rem * 0, sel_add, sel_rem * 0, w_add, w_rem * 0)
    assert float(out["present_classes"]) == 1.0
    assert float(out["student"]) == pytest.approx(exp_la, rel=1e-5, abs=1e-6)


def _degenerate_cases():
    d1, d2, main, mask_std = _batch(1, 4)
    margin = main[:, 1:2].float() - main[:, 0:1].float()
    cases = {}
    cases["empty"] = (d1, d2, main, torch.full_like(mask_std, 255))
    cases["all_bg_fp"] = (d1, d2, main, torch.zeros_like(mask_std))
    main_neg = torch.cat(
        [torch.full((1, 1, H, W), 2.0), torch.full((1, 1, H, W), -2.0)], dim=1
    )
    cases["all_bg_no_fp"] = (d1, d2, main_neg, torch.zeros_like(mask_std))
    cases["all_fg_fn"] = (d1, d2, main, torch.ones_like(mask_std))
    mask_correct = (margin > 0).long()
    cases["fully_correct"] = (d1, d2, main, mask_correct)
    return cases


@pytest.mark.parametrize("mode", MODES)
def test_degenerate_masks_all_modes_finite(mode):
    model = _model(mode, 0)
    for name, (d1, d2, main, mask) in _degenerate_cases().items():
        student, teacher, stats = _call(model, d1, d2, main, mask)
        assert torch.isfinite(student), (mode, name)
        assert (teacher is None) == (mode == "v3_weight"), (mode, name)
        if teacher is not None:
            assert torch.isfinite(teacher), (mode, name)
            assert teacher.requires_grad, (mode, name)
        _assert_all_stats_finite(stats)
        p = (main[:, 1:2].float() - main[:, 0:1].float()).detach().sigmoid()
        P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
        add_n = int(add.sum())
        rem_n = int(rem.sum())
        assert int(stats["e3_add_n"]) == add_n, (mode, name)
        assert int(stats["e3_remove_n"]) == rem_n, (mode, name)
        assert int(stats["e3_present_classes"]) == int(add_n > 0) + int(rem_n > 0)
        if name in ("empty", "all_bg_no_fp", "fully_correct"):
            assert add_n == 0 and rem_n == 0, (mode, name)
            assert float(stats["e3_student"]) == 0.0, (mode, name)
            assert float(stats["e3_l_add"]) == 0.0 and float(stats["e3_l_remove"]) == 0.0
            assert float(stats["e3_denom_add"]) == 1.0
            assert float(stats["e3_denom_remove"]) == 1.0
        if name == "all_bg_fp":
            assert add_n == 0 and rem_n > 0
            assert int(stats["e3_present_classes"]) == 1
        if name == "all_fg_fn":
            assert add_n > 0 and rem_n == 0
            assert int(stats["e3_present_classes"]) == 1
        if mode == "v3_weight" and name in ("empty", "all_bg_no_fp", "fully_correct"):
            assert float(stats["e3_teacher"]) == 0.0
        if mode != "v3_weight" and name == "empty":
            assert float(stats["e3_teacher"]) == 0.0  # no kept/added/removed groups


@pytest.mark.parametrize("mode", MODES)
def test_empty_mask_backward_finite(mode):
    model = _model(mode, 0)
    d1, d2, main, mask = _batch(1, 4, require_grad=True)
    mask = torch.full_like(mask, 255)
    student, teacher, stats = _call(model, d1, d2, main, mask)
    assert torch.isfinite(student)
    assert float(student.detach()) == 0.0
    assert student.requires_grad
    _assert_all_stats_finite(stats)
    if mode == "v3_weight":
        assert teacher is None
    else:
        assert teacher is not None and teacher.requires_grad and torch.isfinite(teacher)
    student.backward()
    assert main.grad is not None and torch.isfinite(main.grad).all()
    assert float(main.grad.abs().sum()) == 0.0
    assert d1.grad is None and d2.grad is None
    assert all(p.grad is None for p in model.parameters())

    if mode != "v3_weight":
        model2 = _model(mode, 0)
        d1b, d2b, mainb, maskb = _batch(1, 4, require_grad=True)
        maskb = torch.full_like(maskb, 255)
        _, tb, stb = _call(model2, d1b, d2b, mainb, maskb)
        assert tb is not None and tb.requires_grad and torch.isfinite(tb)
        _assert_all_stats_finite(stb)
        tb.backward()
        assert d1b.grad is None and d2b.grad is None and mainb.grad is None
        for p in model2.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_match_weights_helper_preserves_counts_and_weights():
    add = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
    add[0, 0, 0, 0:3] = True
    add[0, 0, 1, 0:3] = True
    add[1, 0, 2, 1:4] = True
    rem = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
    rem[0, 0, 2, 0:2] = True
    rem[1, 0, 3, 0:4] = True
    sal = torch.zeros_like(add)
    sal[0, 0, 0, 0] = True
    sal[0, 0, 1, 2] = True
    sal[1, 0, 2, 1] = True
    srm = torch.zeros_like(rem)
    srm[0, 0, 2, 1] = True
    srm[1, 0, 3, 0] = True
    srm[1, 0, 3, 2] = True
    wa = torch.zeros(2, 1, 4, 4)
    wa[0, 0, 0, 0] = 0.3
    wa[0, 0, 1, 2] = 0.8
    wa[1, 0, 2, 1] = 0.5
    wr = torch.zeros(2, 1, 4, 4)
    wr[0, 0, 2, 1] = 0.4
    wr[1, 0, 3, 0] = 0.2
    wr[1, 0, 3, 2] = 0.9

    am, rm, wam, wrm = match_weights(
        add, rem, sal, srm, wa, wr, torch.Generator().manual_seed(7)
    )
    assert am.shape == add.shape and am.dtype == torch.bool
    assert rm.shape == rem.shape and rm.dtype == torch.bool
    assert int((am & ~add).sum()) == 0
    assert int((rm & ~rem).sum()) == 0
    for i in range(2):
        assert int(am[i].sum()) == int(sal[i].sum())
        assert int(rm[i].sum()) == int(srm[i].sum())
        if am[i].any():
            assert torch.allclose(
                wam[i][am[i]].sort().values, wa[i][sal[i]].sort().values, atol=1e-6
            )
        if rm[i].any():
            assert torch.allclose(
                wrm[i][rm[i]].sort().values, wr[i][srm[i]].sort().values, atol=1e-6
            )
        assert torch.equal(wam[i][~am[i]], torch.zeros_like(wam[i][~am[i]]))
        assert torch.equal(wrm[i][~rm[i]], torch.zeros_like(wrm[i][~rm[i]]))

    am2, rm2, wam2, wrm2 = match_weights(
        add, rem, sal, srm, wa, wr, torch.Generator().manual_seed(7)
    )
    assert torch.equal(am, am2) and torch.equal(rm, rm2)
    assert torch.equal(wam, wam2) and torch.equal(wrm, wrm2)
    am3, rm3, wam3, wrm3 = match_weights(
        add, rem, sal, srm, wa, wr, torch.Generator().manual_seed(8)
    )
    assert not (
        torch.equal(am, am3)
        and torch.equal(rm, rm3)
        and torch.equal(wam, wam3)
        and torch.equal(wrm, wrm3)
    )

    # k = 0 class stays empty; k = all candidates selects all and permutes weights.
    all_add = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    none_rem = torch.zeros_like(all_add)
    all_sel = all_add.clone()
    none_sel = torch.zeros_like(all_add)
    w_all = torch.tensor([[[[0.4, 0.9], [0.1, 0.7]]]])
    w_none = torch.zeros_like(w_all)
    am, rm, wam, wrm = match_weights(
        all_add, none_rem, all_sel, none_sel, w_all, w_none,
        torch.Generator().manual_seed(1),
    )
    assert bool(am.all())
    assert bool((rm == 0).all()) and bool((wrm == 0).all())
    assert torch.allclose(
        wam.flatten().sort().values, w_all.flatten().sort().values, atol=1e-6
    )


def test_match_forward_preserves_per_image_and_class_and_determinism():
    full = _model("v3_full", 0)
    match = _model("v3_match", 0)
    assert all(torch.equal(a, b) for a, b in zip(full.parameters(), match.parameters()))
    d1, d2, main, mask = _batch(3, 4, vary=True)
    sf, tf, stf = _call(full, d1, d2, main, mask, gen_seed=0, match_seed=22)
    sm, tm, stm = _call(match, d1, d2, main, mask, gen_seed=0, match_seed=22)
    _, tm3, stm3 = _call(match, d1, d2, main, mask, gen_seed=0, match_seed=23)

    # Same teacher / teacher loss / raw gate counts; weight multiset sums/denoms saved.
    assert torch.equal(tf.detach(), tm.detach())
    assert torch.equal(tm.detach(), tm3.detach())
    for key in (
        "e3_raw_acc_add_n",
        "e3_raw_acc_remove_n",
        "e3_raw_acc_add_correct_n",
        "e3_raw_acc_remove_correct_n",
        "e3_raw_acc_add_damage_n",
        "e3_raw_acc_remove_damage_n",
        "e3_teacher_add_n",
        "e3_teacher_remove_n",
        "e3_sel_add_n",
        "e3_sel_remove_n",
        "e3_struct_fixed_n",
        "e3_cf_edit_n",
        "e3_add_n",
        "e3_remove_n",
    ):
        assert float(stf[key]) == float(stm[key]), key
    for key in (
        "e3_w_add_sum",
        "e3_w_remove_sum",
        "e3_denom_add",
        "e3_denom_remove",
        "e3_cov_effective",
        "e3_cf",
        "e3_keep_edit",
    ):
        assert float(stf[key]) == pytest.approx(float(stm[key]), abs=1e-5), key
    assert abs(float(sf.detach()) - float(sm.detach())) > 1e-4
    assert abs(float(sm.detach()) - float(stm3["e3_student"])) > 1e-5

    df = _diag(full, d1, d2, main, mask)
    dm = _diag(match, d1, d2, main, mask)
    dm2 = _diag(match, d1, d2, main, mask)
    dm3 = _diag(match, d1, d2, main, mask, match_seed=23)
    srf, srm = df["series"], dm["series"]
    for name in (
        "add", "rem", "P", "Y", "V", "fn", "fp",
        "q_keep", "q_add", "q_rem", "s_add", "s_remove",
        "gate_raw_add", "gate_raw_remove", "teacher_sel_add", "teacher_sel_remove",
    ):
        assert torch.equal(srf[name], srm[name]), name
    assert torch.equal(srm["teacher_sel_add"], srm["teacher_sel_add"])
    assert torch.equal(srf["sel_add"], srf["teacher_sel_add"])
    assert torch.equal(srf["sel_remove"], srf["teacher_sel_remove"])
    # Match selection is drawn from structural candidates of the same class.
    assert int(((srm["sel_add"] > 0) & (srm["add"] == 0)).sum()) == 0
    assert int(((srm["sel_remove"] > 0) & (srm["rem"] == 0)).sum()) == 0
    assert bool((srm["w_add"][srm["sel_add"] == 0] == 0).all())
    assert bool((srm["w_remove"][srm["sel_remove"] == 0] == 0).all())
    assert float(srm["w_add"].sum()) == pytest.approx(float(srf["w_add"].sum()), abs=1e-5)
    assert float(srm["w_remove"].sum()) == pytest.approx(float(srf["w_remove"].sum()), abs=1e-5)
    img = srm["image_index"]
    for i in range(3):
        mi = img == i
        for sel_name, w_name in (("sel_add", "w_add"), ("sel_remove", "w_remove")):
            tsel = (srm["teacher_" + sel_name] > 0) & mi
            selm = (srm[sel_name] > 0) & mi
            self_ = (srf[sel_name] > 0) & mi
            assert int(selm.sum()) == int(tsel.sum()) == int(self_.sum()), (i, sel_name)
            assert torch.allclose(
                srm[w_name][selm].sort().values,
                srf[w_name][self_].sort().values,
                atol=1e-6,
            )
    # Determinism with manifest match_generator seed; changes with another seed.
    for name in ("sel_add", "sel_remove", "w_add", "w_remove", "teacher_sel_add", "teacher_sel_remove"):
        assert torch.equal(dm2["series"][name], srm[name]), name
    assert dm2["scalars"]["e3_student"] == pytest.approx(dm["scalars"]["e3_student"], abs=1e-7)
    assert abs(dm3["scalars"]["e3_student"] - dm["scalars"]["e3_student"]) > 1e-6


def test_raw_gate_ignores_gt_labels_in_forward():
    model = _model("v3_full", 0)
    d1, d2, main, mask1 = _batch(2, 4, vary=True)
    mask2 = torch.where(mask1 == 255, torch.full_like(mask1, 255), 1 - mask1)
    diag1 = _diag(model, d1, d2, main, mask1)
    diag2 = _diag(model, d1, d2, main, mask2)
    s1, s2 = diag1["series"], diag2["series"]
    # Same ignore mask -> same valid pixel order and same structural evidence.
    assert torch.equal(s1["Y"], 1.0 - s2["Y"])
    for name in (
        "margin", "p", "P", "q_keep", "q_add", "q_rem", "s_add", "s_remove",
        "gate_raw_add", "gate_raw_remove", "raw_acc_add", "raw_acc_remove",
        "legacy_gate_add", "legacy_gate_remove",
    ):
        assert torch.equal(s1[name], s2[name]), name
    for key in (
        "e3_raw_acc_add_n",
        "e3_raw_acc_remove_n",
    ):
        assert diag1["scalars"][key] == diag2["scalars"][key], key
    # GT-verified selection does react to the flipped labels.
    assert not torch.equal(s1["sel_add"], s2["sel_add"])
    assert int(s1["sel_add"].sum()) == int(
        ((s1["add"] > 0) & (s1["gate_raw_add"] > 0) & (s1["Y"] > 0)).sum()
    )
    assert bool(((s2["sel_add"] > 0) & (s2["Y"] == 0)).sum() == 0)
    assert bool(((s2["sel_remove"] > 0) & (s2["Y"] > 0)).sum() == 0)
    # Raw gate algebra on series, independent of Y.
    P = s1["P"] > 0.5
    sa = s1["q_add"] - s1["q_keep"]
    sr = s1["q_rem"] - s1["q_keep"]
    assert torch.allclose(sa, s1["s_add"], atol=1e-6)
    assert torch.allclose(sr, s1["s_remove"], atol=1e-6)
    assert torch.equal(
        s1["gate_raw_add"],
        ((~P) & (sa > 0) & (sa > sr)).float(),
    )
    assert torch.equal(
        s1["gate_raw_remove"],
        (P & (sr > 0) & (sr > sa)).float(),
    )
    assert torch.equal(s1["raw_acc_add"], s1["gate_raw_add"])
    assert torch.equal(s1["raw_acc_remove"], s1["gate_raw_remove"])


def test_add_biased_teacher_raw_precision_and_damage():
    model = _model("v3_full", 0)
    _bias_teacher(model, [0, 8, 0])
    d1, d2, main, mask = _batch(1, 4, vary=False)
    diag = _diag(model, d1, d2, main, mask)
    sc, sr = diag["scalars"], diag["series"]
    assert int(sc["e3_add_n"]) == 9 and int(sc["e3_remove_n"]) == 9
    assert int(sc["e3_raw_acc_add_n"]) == 243
    assert int(sc["e3_raw_acc_add_correct_n"]) == 9
    assert int(sc["e3_raw_acc_add_damage_n"]) == 234
    assert int(sc["e3_raw_acc_remove_n"]) == 0
    assert int(sc["e3_raw_acc_remove_correct_n"]) == 0
    assert int(sc["e3_raw_acc_remove_damage_n"]) == 0
    assert sc["e3_raw_precision"] == pytest.approx(9.0 / 243.0, rel=1e-4, abs=1e-5)
    assert sc["e3_raw_precision_add"] == pytest.approx(9.0 / 243.0, rel=1e-4, abs=1e-5)
    assert sc["e3_raw_precision_remove"] == 0.0
    assert sc["e3_fg_damage"] == 0.0
    assert sc["e3_bg_damage"] == pytest.approx(1.0, abs=1e-5)
    assert sc["e3_net_gain"] == pytest.approx(9.0 - 234.0, abs=1e-4)
    assert int(sc["e3_teacher_add_n"]) == 9 and int(sc["e3_teacher_remove_n"]) == 0
    assert int(sc["e3_sel_add_n"]) == 9 and int(sc["e3_sel_remove_n"]) == 0
    assert sc["e3_present_classes"] == 2.0
    assert sc["e3_l_remove"] == 0.0
    assert sc["e3_student"] == pytest.approx(sc["e3_l_add"] / 2.0, rel=1e-5, abs=1e-6)
    assert sc["e3_w_add_sum"] > 0
    assert sc["e3_denom_add"] == pytest.approx(
        max(sc["e3_w_add_sum"], 0.9, 1.0), abs=1e-5
    )
    # GT verification keeps only correct-label structural Add candidates; raw
    # accepted statistics still expose the 234 damaged background pixels.
    assert bool(((sr["sel_add"] > 0) & (sr["Y"] < 0.5)).sum() == 0)
    assert bool(((sr["sel_add"] > 0) & (sr["add"] < 0.5)).sum() == 0)
    assert int(sr["sel_add"].sum()) == 9
    assert int((sr["raw_acc_add"] * (1 - sr["Y"])).sum()) == 234
    assert int((sr["raw_acc_add"] * sr["Y"]).sum()) == 9
    assert bool((sr["sel_remove"] == 0).all())
    assert bool((sr["w_add"][sr["sel_add"] == 0] == 0).all())


def test_remove_biased_teacher_gt_verification_and_fg_damage():
    model = _model("v3_full", 0)
    _bias_teacher(model, [0, 0, 8])
    mask = torch.zeros(1, H, W, dtype=torch.long)
    mask[:, 4:10, 4:10] = 1  # correct large TP region (36 px)
    margin = torch.full((1, 1, H, W), -4.0)
    margin[:, :, 4:10, 4:10] = 4.0
    margin[:, :, 13:16, 13:16] = 4.0  # FP island (9 px)
    main = torch.cat([-0.5 * margin, 0.5 * margin], dim=1)
    gen = torch.Generator().manual_seed(4)
    d1 = torch.randn(1, 64, H, W, generator=gen)
    d2 = torch.randn(1, 96, H // 2, W // 2, generator=gen)
    diag = _diag(model, d1, d2, main, mask)
    sc, sr = diag["scalars"], diag["series"]
    assert int(sc["e3_add_n"]) == 0 and int(sc["e3_remove_n"]) == 9
    assert int(sc["e3_raw_acc_remove_n"]) == 45
    assert int(sc["e3_raw_acc_remove_correct_n"]) == 9
    assert int(sc["e3_raw_acc_remove_damage_n"]) == 36
    assert int(sc["e3_raw_acc_add_n"]) == 0
    assert sc["e3_raw_precision_remove"] == pytest.approx(9.0 / 45.0, rel=1e-4, abs=1e-5)
    assert sc["e3_raw_precision"] == pytest.approx(9.0 / 45.0, rel=1e-4, abs=1e-5)
    assert sc["e3_fg_damage"] == pytest.approx(36.0 / 36.0, abs=1e-5)
    assert sc["e3_bg_damage"] == 0.0
    assert sc["e3_net_gain"] == pytest.approx(9.0 - 36.0, abs=1e-4)
    assert int(sc["e3_correct_n"]) == 247
    assert int(sc["e3_correct_fg_n"]) == 36
    assert int(sc["e3_correct_bg_n"]) == 211
    assert int(sc["e3_teacher_remove_n"]) == 9
    assert int(sc["e3_teacher_add_n"]) == 0
    assert int(sc["e3_sel_remove_n"]) == 9 and int(sc["e3_sel_add_n"]) == 0
    assert sc["e3_present_classes"] == 1.0
    assert sc["e3_l_add"] == 0.0
    assert sc["e3_student"] == pytest.approx(sc["e3_l_remove"], rel=1e-5, abs=1e-6)
    # The 36 correct-FG pixels accepted by the Remove-biased raw gate are
    # excluded from the distilled Remove set (no removal on GT-change).
    assert int((sr["raw_acc_remove"] * sr["Y"]).sum()) == 36
    assert int((sr["raw_acc_remove"] * (1 - sr["Y"])).sum()) == 9
    assert int((sr["sel_remove"] * sr["Y"]).sum()) == 0
    assert bool(((sr["sel_remove"] > 0) & (sr["rem"] < 0.5)).sum() == 0)
    assert int((sr["sel_remove"] * (1 - sr["Y"])).sum()) == 9
    assert bool((sr["sel_add"] == 0).all())


@pytest.mark.parametrize("mode", MODES)
def test_diagnose_batch_contract_and_series_algebra(mode):
    model = _model(mode, 0)
    d1, d2, main, mask = _batch(2, 4, vary=True)
    out = _diag(model, d1, d2, main, mask)
    assert set(out.keys()) == {"scalars", "series"}
    scalars, series = out["scalars"], out["series"]
    assert isinstance(scalars, dict) and isinstance(series, dict)
    for key, value in scalars.items():
        assert isinstance(value, float), key
        assert math.isfinite(value), key
    assert REQUIRED_STATS <= set(scalars)
    for key in ("e3_valid_n", "e3_batch_size", "e3_height", "e3_width", "e3_series_len"):
        assert key in scalars and isinstance(scalars[key], float)
    assert set(series) == SERIES_KEYS
    N = int(scalars["e3_valid_n"])
    assert N == int((mask != 255).sum()) and N > 0
    assert scalars["e3_valid_n"] == float(N)
    assert scalars["e3_batch_size"] == 2.0
    assert scalars["e3_height"] == float(H) and scalars["e3_width"] == float(W)
    for key, value in series.items():
        assert isinstance(value, torch.Tensor), key
        assert value.dtype == torch.float32 and value.device.type == "cpu", key
        assert value.ndim == 1 and not value.requires_grad, key
        assert torch.isfinite(value).all(), key
        if key == "logits_softmax":
            assert value.shape == (3 * N,), key
        else:
            assert value.shape == (N,), key

    # Forward stats match diagnose scalars (fresh generator seeds).
    _, teacher_loss, fwd_stats = _call(model, d1, d2, main, mask)
    assert set(scalars) == set(fwd_stats) | {
        "e3_valid_n", "e3_batch_size", "e3_height", "e3_width", "e3_series_len"
    }
    for key, value in fwd_stats.items():
        assert scalars[key] == pytest.approx(float(value), rel=1e-6, abs=1e-6), key
    if mode == "v3_weight":
        assert teacher_loss is None and scalars["e3_teacher"] == 0.0
    else:
        assert scalars["e3_teacher"] == pytest.approx(float(teacher_loss.detach()), abs=1e-6)

    s = series
    p = s["p"]
    margin = s["margin"]
    assert torch.allclose(p, margin.sigmoid(), atol=1e-6)
    P = s["P"] > 0.5
    Y = s["Y"] > 0.5
    V = s["V"] > 0.5
    add = s["add"] > 0.5
    rem = s["rem"] > 0.5
    fn = s["fn"] > 0.5
    fp = s["fp"] > 0.5
    correct = s["correct"] > 0.5
    assert bool(V.all())
    assert torch.equal(s["P"], (p > 0.5).float())
    assert torch.equal(Y, (s["Y"] > 0.5))
    assert torch.equal(fn, ((~P) & Y & V))
    assert torch.equal(fp, (P & (~Y) & V))
    assert torch.equal(correct, ((P == Y) & V))
    assert int((add & ~fn).sum()) == 0
    assert int((rem & ~fp).sum()) == 0
    assert int((add & rem).sum()) == 0
    assert int((add & P).sum()) == 0
    assert int((rem & ~P).sum()) == 0
    assert s["valid_flat_index"].unique().numel() == N
    assert float(s["image_index"].min()) == 0.0 and float(s["image_index"].max()) <= 1.0

    q_keep, q_add, q_rem = s["q_keep"], s["q_add"], s["q_rem"]
    assert torch.allclose(s["s_add"], q_add - q_keep, atol=1e-6)
    assert torch.allclose(s["s_remove"], q_rem - q_keep, atol=1e-6)
    gate_add = (~P) & (s["s_add"] > 0) & (s["s_add"] > s["s_remove"])
    gate_rem = P & (s["s_remove"] > 0) & (s["s_remove"] > s["s_add"])
    assert torch.equal(s["gate_raw_add"] > 0.5, gate_add)
    assert torch.equal(s["gate_raw_remove"] > 0.5, gate_rem)
    assert torch.equal(s["raw_acc_add"] > 0.5, gate_add & V)
    assert torch.equal(s["raw_acc_remove"] > 0.5, gate_rem & V)
    assert torch.equal(s["raw_acc_add_correct"] > 0.5, gate_add & Y)
    assert torch.equal(s["raw_acc_add_damage"] > 0.5, gate_add & (~Y))
    assert torch.equal(s["raw_acc_remove_correct"] > 0.5, gate_rem & (~Y))
    assert torch.equal(s["raw_acc_remove_damage"] > 0.5, gate_rem & Y)
    # legacy v2 accepted-actions reference is the old q>=0.9 gate
    legacy_add = (~P) & (q_add >= 0.90) & ((q_add - q_keep) >= 0.30) & (q_add > q_rem)
    legacy_rem = P & (q_rem >= 0.90) & ((q_rem - q_keep) >= 0.30) & (q_rem > q_add)
    assert torch.equal(s["legacy_gate_add"] > 0.5, legacy_add)
    assert torch.equal(s["legacy_gate_remove"] > 0.5, legacy_rem)

    if mode == "v3_weight":
        for key in (
            "q_keep", "q_add", "q_rem", "s_add", "s_remove",
            "gate_raw_add", "gate_raw_remove", "teacher_sel_add", "teacher_sel_remove",
            "teacher_w_add", "teacher_w_remove", "cf_edited",
            "raw_acc_add", "raw_acc_remove", "raw_acc_add_correct",
            "raw_acc_add_damage", "raw_acc_remove_correct", "raw_acc_remove_damage",
            "legacy_gate_add", "legacy_gate_remove", "logits_softmax",
        ):
            assert bool((s[key] == 0).all()), key
        assert torch.equal(s["sel_add"] > 0.5, add)
        assert torch.equal(s["sel_remove"] > 0.5, rem)
        assert torch.equal(s["w_add"], s["add"])
        assert torch.equal(s["w_remove"], s["rem"])
        assert torch.equal(s["p_cf"], s["p"])
        assert torch.equal(s["P_cf"], s["P"])
    else:
        assert torch.allclose(q_keep + q_add + q_rem, torch.ones_like(q_keep), atol=1e-5)
        exp_sel_add = add & gate_add & Y
        exp_sel_rem = rem & gate_rem & (~Y)
        assert torch.equal(s["teacher_sel_add"] > 0.5, exp_sel_add)
        assert torch.equal(s["teacher_sel_remove"] > 0.5, exp_sel_rem)
        exp_tw_add = torch.where(
            exp_sel_add, s["s_add"].clamp_min(0.0), torch.zeros_like(s["s_add"])
        )
        exp_tw_rem = torch.where(
            exp_sel_rem, s["s_remove"].clamp_min(0.0), torch.zeros_like(s["s_remove"])
        )
        assert torch.allclose(s["teacher_w_add"], exp_tw_add, atol=1e-6)
        assert torch.allclose(s["teacher_w_remove"], exp_tw_rem, atol=1e-6)
        if mode != "v3_match":
            assert torch.equal(s["sel_add"], s["teacher_sel_add"])
            assert torch.equal(s["sel_remove"], s["teacher_sel_remove"])
            assert torch.equal(s["w_add"], s["teacher_w_add"])
            assert torch.equal(s["w_remove"], s["teacher_w_remove"])
        else:
            assert int((s["sel_add"] > 0.5).sum()) == int(exp_sel_add.sum())
            assert int((s["sel_remove"] > 0.5).sum()) == int(exp_sel_rem.sum())
            assert torch.allclose(
                s["w_add"][s["sel_add"] > 0.5].sort().values,
                s["teacher_w_add"][exp_sel_add].sort().values,
                atol=1e-6,
            )
            assert torch.allclose(
                s["w_remove"][s["sel_remove"] > 0.5].sort().values,
                s["teacher_w_remove"][exp_sel_rem].sort().values,
                atol=1e-6,
            )
        assert torch.equal(s["sel_add"] > 0.5, (s["sel_add"] > 0.5) & add)
        assert torch.equal(s["sel_remove"] > 0.5, (s["sel_remove"] > 0.5) & rem)
        assert bool((s["w_add"][s["sel_add"] == 0] == 0).all())
        assert bool((s["w_remove"][s["sel_remove"] == 0] == 0).all())
        assert bool((s["w_add"][s["sel_add"] > 0.5] > 0).all())
        assert bool((s["w_remove"][s["sel_remove"] > 0.5] > 0).all())
        qstack = torch.stack([q_keep, q_add, q_rem], dim=1).reshape(-1)
        assert torch.allclose(s["logits_softmax"], qstack, atol=1e-6)
        if mode in ("v3_full", "v3_match"):
            ed = s["cf_edited"] > 0.5
            assert int(ed.sum()) == int(scalars["e3_cf_edit_n"]) > 0
            assert int((ed & ~(add | rem)).sum()) == 0
            assert torch.equal(s["p_cf"][~ed], s["p"][~ed])
            assert torch.equal(s["P_cf"][~ed], s["P"][~ed])
            assert torch.equal(s["P_cf"] > 0.5, s["p_cf"] > 0.5)
            assert torch.equal(s["P_cf"][ed] > 0.5, Y[ed])
            ey = ed & Y
            en = ed & (~Y)
            if ey.any():
                assert float(s["p_cf"][ey].min()) >= 0.5001 - 1e-5
            if en.any():
                assert float(s["p_cf"][en].max()) <= 0.5 + 1e-6
        else:
            assert bool((s["cf_edited"] == 0).all())
            assert torch.equal(s["p_cf"], s["p"])
            assert torch.equal(s["P_cf"], s["P"])

    def tsum(x):
        return float(x.sum())

    assert int(scalars["e3_add_n"]) == int(add.sum())
    assert int(scalars["e3_remove_n"]) == int(rem.sum())
    assert scalars["e3_sel_add_n"] == float(((s["sel_add"] > 0.5) & (s["w_add"] > 0)).sum())
    assert scalars["e3_sel_remove_n"] == float(((s["sel_remove"] > 0.5) & (s["w_remove"] > 0)).sum())
    assert scalars["e3_teacher_add_n"] == float((s["teacher_sel_add"] > 0.5).sum())
    assert scalars["e3_teacher_remove_n"] == float((s["teacher_sel_remove"] > 0.5).sum())
    w_sum_add = tsum(s["w_add"])
    w_sum_rem = tsum(s["w_remove"])
    assert scalars["e3_w_add_sum"] == pytest.approx(w_sum_add, abs=1e-5)
    assert scalars["e3_w_remove_sum"] == pytest.approx(w_sum_rem, abs=1e-5)
    add_n = int(add.sum())
    rem_n = int(rem.sum())
    assert scalars["e3_denom_add"] == pytest.approx(max(w_sum_add, 0.1 * add_n, 1.0), abs=1e-5)
    assert scalars["e3_denom_remove"] == pytest.approx(max(w_sum_rem, 0.1 * rem_n, 1.0), abs=1e-5)
    assert scalars["e3_cov_effective"] == pytest.approx(
        (w_sum_add + w_sum_rem) / max(add_n + rem_n, 1), abs=1e-5
    )
    assert scalars["e3_struct_fixed_n"] == scalars["e3_sel_add_n"] + scalars["e3_sel_remove_n"]
    exp_la = tsum(
        s["w_add"] * F.softplus(-s["margin"]) * (s["sel_add"] > 0.5).float()
    ) / scalars["e3_denom_add"]
    exp_lr = tsum(
        s["w_remove"] * F.softplus(s["margin"]) * (s["sel_remove"] > 0.5).float()
    ) / scalars["e3_denom_remove"]
    assert scalars["e3_l_add"] == pytest.approx(exp_la, rel=1e-4, abs=1e-5)
    assert scalars["e3_l_remove"] == pytest.approx(exp_lr, rel=1e-4, abs=1e-5)
    assert scalars["e3_student"] == pytest.approx(
        (scalars["e3_l_add"] + scalars["e3_l_remove"]) / max(scalars["e3_present_classes"], 1),
        rel=1e-5,
        abs=1e-6,
    )
    assert scalars["e3_raw_acc_add_n"] == float((s["raw_acc_add"] > 0.5).sum())
    assert scalars["e3_raw_acc_remove_n"] == float((s["raw_acc_remove"] > 0.5).sum())
    assert scalars["e3_raw_acc_add_correct_n"] == float((s["raw_acc_add_correct"] > 0.5).sum())
    assert scalars["e3_raw_acc_remove_correct_n"] == float((s["raw_acc_remove_correct"] > 0.5).sum())
    assert scalars["e3_raw_acc_add_damage_n"] == float((s["raw_acc_add_damage"] > 0.5).sum())
    assert scalars["e3_raw_acc_remove_damage_n"] == float((s["raw_acc_remove_damage"] > 0.5).sum())
    fixed = float((s["raw_acc_add_correct"] > 0.5).sum() + (s["raw_acc_remove_correct"] > 0.5).sum())
    damaged = float((s["raw_acc_add_damage"] > 0.5).sum() + (s["raw_acc_remove_damage"] > 0.5).sum())
    assert scalars["e3_damage_n"] == damaged
    assert scalars["e3_raw_fixed_n"] == fixed
    assert scalars["e3_net_gain"] == pytest.approx(fixed - damaged, abs=1e-4)
    ra = scalars["e3_raw_acc_add_n"] + scalars["e3_raw_acc_remove_n"]
    assert scalars["e3_raw_precision"] == pytest.approx(fixed / max(ra, 1), abs=1e-5)
    assert scalars["e3_raw_precision_add"] == pytest.approx(
        scalars["e3_raw_acc_add_correct_n"] / max(scalars["e3_raw_acc_add_n"], 1), abs=1e-5
    )
    assert scalars["e3_raw_precision_remove"] == pytest.approx(
        scalars["e3_raw_acc_remove_correct_n"] / max(scalars["e3_raw_acc_remove_n"], 1), abs=1e-5
    )
    assert scalars["e3_correct_n"] == float(correct.sum())
    assert scalars["e3_keep_mean"] == pytest.approx(tsum(q_keep) / max(N, 1), abs=1e-5)
    assert scalars["e3_add_mean"] == pytest.approx(tsum(q_add) / max(N, 1), abs=1e-5)
    assert scalars["e3_remove_mean"] == pytest.approx(tsum(q_rem) / max(N, 1), abs=1e-5)
    if add_n:
        assert scalars["e3_margin_add_pos"] == pytest.approx(
            tsum(s["margin"][add]) / add_n, abs=1e-4
        )
    if rem_n:
        assert scalars["e3_margin_rem_neg"] == pytest.approx(
            tsum(s["margin"][rem]) / rem_n, abs=1e-4
        )


@pytest.mark.parametrize("mode", MODES)
def test_diagnose_batch_state_rng_and_eval_preservation(mode):
    model = _model(mode, 0)
    d1, d2, main, mask = _batch(2, 4, vary=True)
    state_before = {k: v.clone() for k, v in model.state_dict().items()}
    was_training = model.training
    rng_before = torch.random.get_rng_state()
    out = model.diagnose_batch(d1, d2, main, mask, mode=mode)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert model.training == was_training
    assert all(p.grad is None for p in model.parameters())
    for key, value in state_before.items():
        assert torch.equal(model.state_dict()[key], value), key
    # Second no-generator call is deterministic because RNG state is restored.
    out2 = model.diagnose_batch(d1, d2, main, mask, mode=mode)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    for key in SERIES_KEYS:
        assert torch.equal(out["series"][key], out2["series"][key]), key
    for key, value in out["scalars"].items():
        assert out2["scalars"][key] == pytest.approx(value, abs=1e-7), key

    model.eval()
    assert model.training is False
    out_eval = _diag(model, d1, d2, main, mask, mode=mode)
    assert model.training is False
    assert all(p.grad is None for p in model.parameters())
    model.train()
    out_train = _diag(model, d1, d2, main, mask, mode=mode)
    assert model.training is True
    for key in SERIES_KEYS:
        assert torch.equal(out_eval["series"][key], out_train["series"][key]), key
    for key, value in out_eval["scalars"].items():
        assert value == pytest.approx(out_train["scalars"][key], abs=1e-6), key
    for key, value in state_before.items():
        assert torch.equal(model.state_dict()[key], value), key


def test_state_dict_strict_roundtrip_and_bf16():
    m1 = _model("v3_full", 0)
    state = {k: v.clone() for k, v in m1.state_dict().items()}
    m2 = _model("v3_full", 123)
    result = m2.load_state_dict(state, strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []
    d1, d2, main, mask = _batch(2, 4, vary=True)
    s1, t1, st1 = _call(m1, d1, d2, main, mask, gen_seed=5)
    s2, t2, st2 = _call(m2, d1, d2, main, mask, gen_seed=5)
    assert torch.equal(s1.detach(), s2.detach())
    assert torch.equal(t1.detach(), t2.detach())
    for key in st1:
        assert torch.equal(st1[key], st2[key]), key

    # ECSRV3 shares the exact deployment parameter layout with ECSRV2.
    m3 = ECSRV3()
    res2 = m3.load_state_dict(ECSRV2().state_dict(), strict=True)
    assert res2.missing_keys == [] and res2.unexpected_keys == []

    # bf16 main logits (and bf16 decoder inputs) stay finite.
    model = _model("v3_full", 0)
    d1b, d2b, mainb, maskb = _batch(1, 4)
    d1b, d2b, mainb = d1b.bfloat16(), d2b.bfloat16(), mainb.bfloat16()
    sb, tb, stb = _call(model, d1b, d2b, mainb, maskb)
    assert torch.isfinite(sb) and tb is not None and torch.isfinite(tb)
    _assert_all_stats_finite(stb)
    wmodel = _model("v3_weight", 0)
    sw, tw, stw = _call(wmodel, d1b, d2b, mainb, maskb)
    assert tw is None and torch.isfinite(sw)
    _assert_all_stats_finite(stw)


@pytest.mark.parametrize("mode", MODES)
def test_forward_mode_override_teacher_relation_and_determinism(mode):
    model = _model(mode, 0)
    d1, d2, main, mask = _batch(2, 4, vary=True)
    s1, t1, st1 = _call(model, d1, d2, main, mask, mode=None)
    s2, t2, st2 = _call(model, d1, d2, main, mask, mode=mode)
    assert torch.equal(s1.detach(), s2.detach())
    if mode == "v3_weight":
        assert t1 is None and t2 is None
    else:
        assert torch.equal(t1.detach(), t2.detach())
    for key in st1:
        assert torch.equal(st1[key], st2[key]), key
        assert not st1[key].requires_grad, key
    # mode override wins over constructor default
    if mode != "v3_full":
        m_default = _model("v3_full", 0)
        s3, t3, st3 = _call(m_default, d1, d2, main, mask, mode=mode)
        assert torch.equal(s3.detach(), s1.detach())
        if mode == "v3_weight":
            assert t3 is None
        else:
            assert torch.equal(t3.detach(), t1.detach())
