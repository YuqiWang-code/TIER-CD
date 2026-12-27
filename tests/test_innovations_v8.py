"""Run8 training-only objectives: actual margins, counts and detached interventions."""

import math

import pytest
import torch
from torch.nn import functional as F

from models.innovations.common import InnovationStats
from models.innovations.ecsr_v8 import (
    ECSRV8, E8_FIELDS, E8_MODULE_FIELDS, _direction_windows, _interior_targets, summarize_e8_stats,
)
from models.innovations.ictpd_v8 import ICTPDV8, I8_FIELDS, I8_MODULE_FIELDS, summarize_i8_stats


def _gen():
    return torch.Generator().manual_seed(8)


def _main(m):
    return torch.stack((torch.zeros_like(m), m), 1)


def _scale(c, v, n, active=True):
    return dict(C=c[:, None], V=v[:, None], N=n[:, None], active=active)


def _ecsr(m, mask, plus=None, minus=None):
    e = ECSRV8()
    main = _main(m)
    state = e.select(main, mask, generator=_gen())
    views = (main, _main(m if plus is None else plus), _main(m if minus is None else minus))
    loss, stats = e.region_loss(views, mask, state)
    return loss, {**e.select_stats(state), **stats}, state


def test_i8_fuses_raw_evidence_before_rectification_and_skips_invalid_support():
    i = ICTPDV8()
    mask = torch.zeros(1, 2, 4, dtype=torch.long)
    c = torch.tensor([[[0.1, 0.7]]], requires_grad=True)
    v = c.flip(-1)
    n = torch.full_like(c, 0.1)
    evidence = {"scales": [_scale(c, v, n), _scale(v, c, n)]}
    assert not any(t.any() for t in i.support_maps(mask, evidence))
    evidence["scales"][1]["active"] = False
    pos, neg = i.support_maps(mask, evidence)
    assert not pos.requires_grad and not neg.requires_grad
    torch.testing.assert_close(pos[0, 0, 0], torch.tensor([0.5, 0.2, 0., 0.]))
    torch.testing.assert_close(neg, pos.flip(-1))
    mask[:, :, 2:] = 255
    pos, neg = i.support_maps(mask, evidence)
    torch.testing.assert_close(pos[:, :, :, :2], torch.full((1, 1, 2, 2), 0.5))
    assert not pos[:, :, :, 2:].any() and not neg.any()


def test_i8_partial_exclusion_and_one_sided_gradient():
    i = ICTPDV8()
    mask = torch.ones(1, 3, 6, dtype=torch.long)
    m = torch.zeros_like(mask, dtype=torch.float, requires_grad=True)
    z = torch.zeros_like(m)
    v = torch.zeros_like(m)
    v[0, 1, 1:5] = torch.tensor([0.8, 0.6, 0.4, 0.2])
    evidence = {"scales": [_scale(z, v.requires_grad_(), z)]}
    selected = torch.zeros(1, 4, 3, 6, dtype=torch.bool)
    expected, _ = i.student_loss(_main(m), mask, evidence)
    empty, _ = i.student_loss(_main(m), mask, evidence, selected=selected)
    torch.testing.assert_close(expected, empty)
    selected[0, 0, 1, 1:3] = True
    loss, stats = i.student_loss(_main(m), mask, evidence, selected=selected)
    assert stats["i8_fn_z_before"] == 2
    assert stats["i8_fn_z"].item() == pytest.approx(1.3)
    assert stats["i8_fn_eta"] == 0.5 and stats["i8_fp_eta"] == 0
    assert stats["joint_fn_overlap_n"] == 2 and stats["joint_fn_remaining_overlap_n"] == 0
    assert stats["i8_fn_remaining_n"] == 2
    assert loss.item() == pytest.approx(0.6 / (4 * 1.3) * math.log(2))
    loss.backward()
    assert v.grad is None
    assert torch.count_nonzero(m.grad) == 2
    torch.testing.assert_close(m.grad[0, 1, 3:5], torch.tensor([-0.4, -0.2]) / (8 * 1.3))
    torch.testing.assert_close(m.grad.abs().sum(), stats["i8_fn_margin_grad_sum"])
    selected[:, 0] = True
    for data in (evidence, {"scales": []}):
        m.grad = None
        loss, _ = i.student_loss(_main(m), mask, data, selected=selected if data is evidence else None)
        loss.backward()
        assert loss.item() == 0 and not m.grad.any()


def test_i8_directional_cap_preserves_weaker_side_and_excludes_near_false_positives():
    i = ICTPDV8()
    mask = torch.zeros(1, 16, 16, dtype=torch.long)
    mask[:, 1:4, 1:4] = 1
    mask[0, 15, 15] = 255
    margin = torch.where(mask == 1, 2., -2.)
    margin[0, 2, 2] = 0
    margin[0, 4, 1] = 1
    margin[0, 10, 0] = math.log(4)
    margin[0, 15, 15] = 1
    margin.requires_grad_()
    c = (mask == 0).float() * 0.1
    v = (mask == 1).float() * 0.48
    loss, st = i.student_loss(_main(margin), mask, {"scales": [_scale(c, v, torch.zeros_like(v))]})
    loss.backward()
    for key, expected in (("fn_pre_grad_sum", 0.12), ("fp_pre_grad_sum", 0.04),
                          ("fn_margin_grad_sum", 0.08), ("fp_margin_grad_sum", 0.04)):
        assert st["i8_" + key].item() == pytest.approx(expected)
    assert torch.count_nonzero(margin.grad) == 2
    assert margin.grad[0, 2, 2].item() == pytest.approx(-0.08)
    assert margin.grad[0, 10, 0].item() == pytest.approx(0.04)


def test_i8_floor_prevents_weak_evidence_from_becoming_full_strength():
    i = ICTPDV8()
    stats = InnovationStats()
    for n in (1, 16):
        mask = torch.zeros(1, 4, 4, dtype=torch.long)
        m = torch.full_like(mask, -1., dtype=torch.float)
        m.view(-1)[:n] = 2
        z = torch.zeros_like(m)
        _, batch = i.student_loss(_main(m), mask, {"scales": [_scale(z + 0.1, z, z, active=n > 1)]})
        assert batch["i8_fp_z"] == max(1, n / 4)
        stats.update(batch)
    pooled = summarize_i8_stats(stats)
    assert pooled["i8_fp_positive_fraction"] == pytest.approx(16 / 17)
    assert pooled["i8_fp_residual_mass_fraction"] == pytest.approx(1)
    assert pooled["i8_fn_positive_fraction"] is None
    assert set(pooled) <= set(I8_FIELDS)


def test_e8_sqrt_mass_and_refill_after_overlapping_picks():
    counts = torch.zeros(3, 2, 16)
    counts[0, 0, :8], counts[0, 1, 8:] = 1, 16
    counts[1, 0, 0], counts[1, 1, 8:] = 64, 8
    counts[2, :, :8] = torch.arange(8., 0., -1.)
    picked, quota, mass = _direction_windows(counts, torch.zeros(3, 16, dtype=torch.bool), _gen())
    torch.testing.assert_close(mass[0], torch.tensor([8., 32.]))
    assert quota.tolist() == [[2, 6], [2, 6], [4, 4]]
    assert picked[:, :8].sum(1).tolist() == [2, 1, 8]
    assert picked.sum(1).tolist() == [8, 8, 8]


def test_e8_isolated_reserve_and_reference_direction_windows():
    e = ECSRV8()
    mask = torch.zeros(1, 64, 128, dtype=torch.long)
    mask[:, :, :64] = 1
    mask[:, 3:6, 116:119] = 1
    miss = _main(torch.zeros_like(mask).float())
    state = e.select(miss, mask, generator=_gen())
    assert state["reserved"][0, 0, 7]
    assert state["selected"][0, :, 3:6, 116:119].sum() == 9
    assert state["win_sel"][0, 0].sum() == 8 and state["quota"][0, :2].sum() == 7
    # The candidate now fixes the missed building but introduces an FP in the same FN window.
    candidate = _main(mask.float() + F.one_hot(torch.tensor(112), num_classes=128).float())
    own = e.on_windows(candidate, mask, state)
    assert not own["selected"].any()
    assert not own["sqrt_mass"][:, :2].any() and state["sqrt_mass"][:, :2].sum() > 0
    assert torch.equal(own["intervention_region"], state["intervention_region"])
    loss, _ = e.region_loss((candidate, candidate, candidate), mask, own)
    assert loss == 0


def test_e8_bidirectional_costs_merging_and_negative_net_veto():
    mask = torch.zeros(1, 17, 22, dtype=torch.long)
    mask[:, 5, :12] = 1
    m = torch.full_like(mask, -2., dtype=torch.float)
    m[:, 5, :2] = 2
    plus, minus = m.clone(), m.clone()
    plus[:, 5, 2:12] = 2
    minus[:, 5, 2:12] = 2
    plus[:, 8, 17:19] = 2  # two damaged TN in the halo, vetoing all plus awards
    minus[:, 5, :2] = -2   # two damaged TP. q_fn = 8/12
    m.requires_grad_()
    plus.requires_grad_()
    minus.requires_grad_()
    loss, st, _ = _ecsr(m, mask, plus, minus)
    assert set(st) == set(E8_MODULE_FIELDS)
    assert st["e8_fn_plus_flip_positive_u_n"] == 10
    assert st["e8_fp_plus_harm_n"] == st["e8_fn_minus_harm_n"] == 2
    assert st["e8_fn_plus_vetoed_n"] == 10 and st["e8_fn_minus_vetoed_n"] == 0
    assert st["e8_fn_plus_reward_sum"] == 0
    assert st["e8_fn_minus_reward_sum"].item() == pytest.approx(10 * 8 / 12)
    assert st["e8_fn_plus_rewarded_n"] == 0 and st["e8_fn_minus_rewarded_n"] == 10
    assert st["e8_fn_flip_any_n"] == st["e8_fn_rewarded_n"] == 10
    assert st["e8_fn_reward_sum"].item() == pytest.approx(10 * 8 / 12)
    assert st["e8_fn_mass"].item() == pytest.approx(math.sqrt(10) * (1 + 0.5 * 8 / 12))
    assert st["e8_tn_n"] == st["e8_tp_n"] == 2
    loss.backward()
    assert plus.grad is None and minus.grad is None
    torch.testing.assert_close(m.grad.abs().sum(), st["e8_fix_grad_sum"] + st["e8_keep_grad_sum"])
    pooled = InnovationStats()
    pooled.update(st)
    out = summarize_e8_stats(pooled)
    assert set(out) == set(E8_FIELDS)
    assert out["e8_fn_flip_safe_fraction"] == 1 and out["e8_fp_flip_safe_fraction"] is None
    assert out["e8_protect_grad_share"] > 0


def test_e8_boundary_degree_and_opposite_gradients_without_wraparound():
    mask = torch.full((1, 4, 8), 255, dtype=torch.long)
    mask[0, 0, 0:3] = torch.tensor([1, 0, 1])
    mask[0, 0, -1] = 0
    m = torch.zeros_like(mask, dtype=torch.float)
    m[0, 0, 1] = -0.25
    m.requires_grad_()
    loss, st, _ = _ecsr(m, mask)
    # Two anchors share one weak TN, alpha=1/2 for each.
    assert st["e8_boundary_pairs_n"] == 2
    assert st["e8_boundary_neighbours_n"] == 1
    expected = 0.5 * (0.875 * math.log(2) + 0.125 * math.log1p(math.exp(0.75)))
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert m.grad[0, 0, 1] > 0 and m.grad[0, 0, -1] == 0
    assert not m.grad[mask == 255].any()
    assert m.grad.sum().item() == pytest.approx(-0.5 * 0.875 * 0.5)
    torch.testing.assert_close(m.grad.abs().sum(), st["e8_fix_grad_sum"])


def test_e8_damaged_weak_neighbour_protected_once_even_with_two_windows_and_two_views():
    mask = torch.zeros(1, 16, 32, dtype=torch.long)
    mask[0, 4, 15:17] = 1
    m = torch.full_like(mask, -2., dtype=torch.float)
    m[0, 5, 16] = -0.2
    replay = m.clone()
    replay[0, 5, 16] = 1
    m.requires_grad_()
    loss, st, _ = _ecsr(m, mask, replay, replay)
    assert st["e8_boundary_pairs_n"] == 0 and st["e8_tn_n"] == 1
    assert st["e8_interv_win_n"] == 2
    assert st["e8_fp_plus_harm_n"] == st["e8_fp_minus_harm_n"] == 2
    loss.backward()
    assert m.grad[0, 5, 16].item() == pytest.approx(0.125 * torch.sigmoid(torch.tensor(-0.2)).item())


@pytest.mark.parametrize("distance", [2, 3, 4, 5])
def test_e8_outer_fp_pair_margin_gradients_stop_at_four_pixels(distance):
    mask = torch.zeros(1, 16, 16, dtype=torch.long)
    mask[0, 5, 5 + distance] = 1
    m = torch.full_like(mask, -2., dtype=torch.float)
    m[0, 5, 5], m[0, 5, 5 + distance] = 0.2, 0.3
    m.requires_grad_()
    loss, st, _ = _ecsr(m, mask)
    assert st["e8_boundary_pairs_1px_n"] == 0
    assert st["e8_boundary_pairs_2_4px_n"] == int(distance <= 4)
    assert st["e8_fp_2_4px_sel_n"] == st["e8_fp_2_4px_paired_n"] == int(distance <= 4)
    mix = 0.25 if distance <= 4 else 0.
    point, delta = torch.tensor(0.2), torch.tensor(0.9)
    expected = 0.5 * ((1 - mix) * F.softplus(point) + mix * F.softplus(delta))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    pair_grad = 0.5 * mix * delta.sigmoid()
    torch.testing.assert_close(m.grad[0, 5, 5], 0.5 * (1 - mix) * point.sigmoid() + pair_grad)
    torch.testing.assert_close(m.grad[0, 5, 5 + distance], -pair_grad)
    torch.testing.assert_close(m.grad.abs().sum(), st["e8_fix_grad_sum"])


def test_e8_long_pair_can_start_at_one_pixel_from_gt():
    mask = torch.zeros(1, 16, 16, dtype=torch.long)
    mask[0, 6, 6:8] = 1
    m = torch.full_like(mask, -2., dtype=torch.float)
    m[0, 6, 5:8] = torch.tensor([0.3, 2., 0.2])
    _, st, _ = _ecsr(m, mask)
    # The weak TP is two pixels away but the FP itself touches the GT.
    assert st["e8_boundary_pairs_2_4px_n"] == 1
    assert st["e8_fp_2_4px_sel_n"] == st["e8_fp_2_4px_paired_n"] == 0


def test_e8_joint_degree_and_outer_choice_by_distance_margin_then_offset():
    mask = torch.zeros(1, 16, 16, dtype=torch.long)
    mask[0, 5, 5] = 1
    m = torch.full_like(mask, -2., dtype=torch.float)
    m[0, 5, 5] = 0
    m[0, 5, 4] = -0.2  # valid unit-distance TN
    m[0, 3, 4] = m[0, 3, 6] = -0.4
    m[0, 5, 3] = -0.1
    m[0, 5, 2] = -0.9
    m[0, 4, 7] = -0.95
    plus = m.clone()
    plus[0, 4, 7] = 1  # strongest ring-2 TN is already protected
    m.requires_grad_()
    loss, st, _ = _ecsr(m, mask, plus)
    assert st["e8_boundary_pairs_1px_n"] == st["e8_boundary_pairs_2_4px_n"] == 1
    assert st["e8_boundary_neighbours_n"] == 2
    loss.backward()
    # The two chosen references share one anchor, each with alpha=1/2.
    torch.testing.assert_close(m.grad[0, 5, 4], 0.0625 * torch.sigmoid(torch.tensor(0.8)))
    torch.testing.assert_close(m.grad[0, 3, 4], 0.0625 * torch.sigmoid(torch.tensor(0.6)))
    assert m.grad[0, 3, 6] == m.grad[0, 5, 3] == m.grad[0, 5, 2] == 0
    torch.testing.assert_close(m.grad[0, 4, 7], 0.125 * torch.sigmoid(torch.tensor(-0.95)))


def test_e8_interior_steps_change_mix_without_gradients_to_seed():
    mask = torch.ones(1, 5, 16, dtype=torch.long)
    m = torch.full_like(mask, -2., dtype=torch.float)
    m[0, 2, 1] = 2
    m.requires_grad_()
    loss, st, _ = _ecsr(m, mask)
    assert st["e8_interior_1_4_supported_n"] == 14
    assert st["e8_interior_5_8_supported_n"] == 12
    assert st["e8_interior_supported_n"] == 26
    loss.backward()
    assert m.grad[0, 2, 1] == 0
    for distance, mix in ((4, 0.25), (5, 0.125), (8, 0.125), (9, 0.)):
        # One 16x16 window containing 79 errors and a single TP clipped to one.
        expected = -0.5 / 79 * ((1 - mix) * torch.tensor(2.).sigmoid() + mix * torch.tensor(3.).sigmoid())
        torch.testing.assert_close(m.grad[0, 2, 1 + distance], expected)
    torch.testing.assert_close(m.grad.abs().sum(), st["e8_fix_grad_sum"])


@pytest.mark.parametrize("barrier", [0, 255])
def test_e8_first_arrival_mean_does_not_cross_background_or_ignore(barrier):
    mask = torch.ones(1, 5, 12, dtype=torch.long)
    mask[:, :, 7] = barrier
    m = torch.zeros_like(mask, dtype=torch.float)
    m[0, 2, 1], m[0, 2, 5] = 0.4, 0.8
    main = _main(m)
    state = ECSRV8().select(main, mask, generator=_gen())
    target, mix, _, _ = _interior_targets(m, state["y"], state["pred"], state["selected"][:, 0])
    torch.testing.assert_close(target[0, 2, 2:5], torch.tensor([0.4, 0.6, 0.8]))
    assert not mix[:, :, 8:].any() and not target[:, :, 8:].any()


def test_e8_fp_pair_and_interior_detached_clipped_support():
    mask = torch.ones(1, 12, 12, dtype=torch.long)
    mask[0, 0, 0] = 0
    m = torch.full_like(mask, 2., dtype=torch.float)
    m[0, 0, 0] = 0.1
    m[0, 0, 1] = 0.3
    m[0, 6, 6] = -1
    m.requires_grad_()
    loss, st, _ = _ecsr(m, mask)
    assert st["e8_boundary_pairs_n"] == 1 and st["e8_interior_supported_n"] == 1
    loss.backward()
    assert torch.count_nonzero(m.grad) == 3
    assert m.grad[0, 0, 0] > 0 and m.grad[0, 0, 1] < 0
    expected = -0.5 * (0.75 * torch.sigmoid(torch.tensor(1.)) + 0.25 * torch.sigmoid(torch.tensor(2.)))
    torch.testing.assert_close(m.grad[0, 6, 6], expected)
    torch.testing.assert_close(m.grad.abs().sum(), st["e8_fix_grad_sum"])


def test_v8_partial_overlap_and_gradient_accounting_across_images():
    # More candidate windows than slots in both directions, including clipped border cells.
    gen = _gen()
    mask = torch.zeros(3, 67, 83, dtype=torch.long)
    mask[:, 2:65, :34] = 1
    mask[:, :2] = 255
    m, plus, minus = (torch.randn(mask.shape, generator=gen) for _ in range(3))
    m.requires_grad_()
    loss, st, state = _ecsr(m, mask, plus, minus)
    grad, = torch.autograd.grad(loss, m)
    torch.testing.assert_close(grad.abs().sum(), st["e8_fix_grad_sum"] + st["e8_keep_grad_sum"])
    assert not grad[mask == 255].any()
    evidence = {"scales": [_scale((mask == 0).float(), (mask == 1).float(), torch.zeros_like(m))]}
    loss, st = ICTPDV8().student_loss(_main(m), mask, evidence, selected=state["selected"])
    loss.backward()
    assert not m.grad[state["selected"].any(dim=1)].any()
    for g, idx in (("fn", 0), ("fp", 3)):
        area = state["groups"][:, idx]
        assert 0 < st[f"i8_{g}_remaining_n"] < area.sum()
        torch.testing.assert_close(m.grad[area].abs().sum(), st[f"i8_{g}_margin_grad_sum"])


@pytest.mark.parametrize("gt,margin", [(0, -2.), (1, -2.), (0, 2.), (255, 2.)])
def test_e8_no_context_uses_point_loss_or_connected_zero(gt, margin):
    mask = torch.full((1, 16, 16), gt, dtype=torch.long)
    m = torch.full_like(mask, margin, dtype=torch.float, requires_grad=True)
    loss, st, _ = _ecsr(m, mask)
    assert st["e8_interior_supported_n"] == st["e8_boundary_pairs_n"] == 0
    wrong = gt != 255 and (margin > 0) != bool(gt)
    assert loss.item() == pytest.approx(0.5 * math.log1p(math.exp(2)) if wrong else 0.)
    loss.backward()
    assert bool(m.grad.abs().sum() > 0) == wrong


def test_v8_all_shares_one_selection_and_detaches_replays_and_teacher(monkeypatch):
    from models.model import TIERBaseline, deploy_state_dict

    torch.manual_seed(18)
    model = TIERBaseline(pretrained=False, encoder_weights=None, tfm_mode="diff_mean",
                         ictpd_mode="v8_full", ecsr_mode="v8_full").train()
    model.ictpd.init_from_student(model.encoder.state_dict(), {
        "bank2": torch.randn(16, 32), "bank3": torch.randn(16, 96),
    })
    model.ictpd.q90.fill_(1)
    model.ictpd.ref_valid.fill_(1)
    model.ictpd.begin_epoch(10)
    t1, t2 = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 4:16, 4:12] = 1
    calls, selections = [], []
    original = model.ecsr.select

    def count(*args, **kwargs):
        result = original(*args, **kwargs)
        selections.append(result)
        return result

    monkeypatch.setattr(model.ecsr, "select", count)
    hook = model.head.register_forward_hook(lambda _m, _i, x: calls.append(x.requires_grad))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, aux = model(t1, t2, mask, {"ecsr_sel": _gen(), "ictpd_view": _gen()})
    hook.remove()
    assert len(selections) == 1 and calls == [True, False, False]
    assert model.tfm[1].bn.num_batches_tracked == 1
    stats = aux["innovation_stats"]
    assert set(stats) == set(I8_MODULE_FIELDS + E8_MODULE_FIELDS)
    # At 32x32 all four windows fit. E takes every error and I has zero residual.
    assert stats["i8_student"] == 0
    assert stats["joint_fn_remaining_overlap_n"] == stats["joint_fp_remaining_overlap_n"] == 0
    shared = model.proj[0][0].weight
    teacher = aux["teacher_losses"]["ictpd"]
    assert torch.autograd.grad(teacher, shared, retain_graph=True, allow_unused=True)[0] is None
    for name in ("ictpd", "ecsr"):
        grad = torch.autograd.grad(aux["innovation_losses"][name], shared, retain_graph=True)[0]
        assert torch.isfinite(grad).all()
    deploy = TIERBaseline(pretrained=False, encoder_weights=None, tfm_mode="diff_mean").eval()
    deploy.load_state_dict(deploy_state_dict(model.state_dict()), strict=True)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(deploy(t1, t2), model(t1, t2), atol=1e-6, rtol=0)
