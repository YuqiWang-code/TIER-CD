"""Numerical contracts for the paired Run7 training-only losses."""

import math

import pytest
import torch
from torch.nn import functional as F

from models.innovations.common import InnovationStats
from models.innovations.ecsr_v7 import ECSRV7, E7_FIELDS
from models.innovations.ictpd_v7 import ICTPDV7, I7_FIELDS, summarize_i7_stats
from models.model import TIERBaseline, deploy_state_dict


def _main(m):
    return torch.stack((torch.zeros_like(m), m), 1)


def _scale(a, b, c=1.0, active=True):
    return {
        "C": c * (1 - a) * (1 - b), "V": c * a * b, "N": c * (a - b).abs(),
        "active": active,
    }


def _gen(seed=32):
    return torch.Generator().manual_seed(seed)


def test_conflicts_precede_interpolation_and_skip_inactive_reference():
    model = ICTPDV7()
    mask = torch.ones(1, 2, 4, dtype=torch.long)
    a = torch.tensor([[[[0.1, 0.9]]]], requires_grad=True)
    b = torch.tensor([[[[0.2, 0.8]]]])
    evidence = {"scales": [_scale(a, b, 0.8), _scale(a, a, active=False)]}
    fg, bg = model.conflict_maps(mask, evidence)
    expected = F.interpolate(torch.tensor([[[[0.48, 0.0]]]]), (2, 4), mode="bilinear", align_corners=False)
    torch.testing.assert_close(fg, expected)
    torch.testing.assert_close(bg, expected.flip(-1))
    assert not fg.requires_grad
    # A partially interpolated valid cell must retain its full strength.
    mask[:, :, 2:] = 255
    fg, bg = model.conflict_maps(mask, evidence)
    torch.testing.assert_close(fg[:, :, :, :2], torch.full((1, 1, 2, 2), 0.48))
    assert not fg[:, :, :, 2:].any() and not bg.any()
    zero = torch.zeros(1, 1, 1, 1)
    disagrees = {"scales": [_scale(zero, 1 - zero)]}
    assert not any(t.any() for t in model.conflict_maps(mask, disagrees))


def test_i7_normalization_boundary_ignore_and_margin_gradients():
    model = ICTPDV7()
    mask = torch.zeros(1, 16, 16, dtype=torch.long)
    mask[:, 1:4, 1:4] = 1
    mask[:, 15, 15] = 255
    m = torch.where(mask == 1, 2.0, -2.0)
    m[0, 2, 2] = -2  # interior FN
    m[0, 1, 2] = 0  # edge FN
    m[0, 2, 1] = 0.25  # weak TP
    m[0, 4, 2] = 1  # near FP, excluded
    m[0, 10, 5] = 2  # far FP
    m[0, 8, 4] = -0.5  # weak TN
    m[0, 15, 15] = 3
    m.requires_grad_()
    a = (mask == 0).float()[:, None]
    evidence = {"scales": [_scale(a, a)]}
    loss, stats = model.student_loss(_main(m), mask, evidence)
    sp = lambda x: math.log1p(math.exp(x))
    expected = 0.5 * ((2 * sp(2) + sp(0) + sp(-0.25)) / 4 + (2 * sp(2) + sp(-0.5)) / 3)
    assert loss.item() == pytest.approx(expected)
    assert stats["i7_H1_mass"] == 4 and stats["i7_H0_mass"] == 3
    loss.backward()
    for name, i, j in (
        ("fn_interior", 2, 2), ("fn_edge", 1, 2), ("weak_tp", 2, 1),
        ("fp_far", 10, 5), ("weak_tn", 8, 4),
    ):
        assert stats[f"i7_{name}_abs_margin_grad_sum"] == pytest.approx(m.grad[0, i, j].abs().item())
    assert m.grad[0, 4, 2] == 0 and m.grad[0, 15, 15] == 0


def test_i7_no_reference_equal_loss_and_empty_direction():
    model = ICTPDV7()
    mask = torch.zeros(1, 8, 8, dtype=torch.long)
    m = torch.zeros_like(mask, dtype=torch.float, requires_grad=True)
    loss, stats = model.student_loss(_main(m), mask, {"scales": []})
    assert stats["i7_no_reference_n"] == 1 and stats["i7_H1_empty"] == 1
    assert loss.item() == pytest.approx(0.5 * math.log(2))
    loss.backward()
    assert torch.all(m.grad > 0)


def test_i7_pixel_rates_pool_across_uneven_batches():
    model = ICTPDV7()
    stats = InnovationStats()
    assert summarize_i7_stats(stats) == {}
    mask = torch.zeros(1, 10, 10, dtype=torch.long)
    for n, active in ((1, True), (99, False)):
        margin = torch.full_like(mask, -2, dtype=torch.float)
        margin.view(-1)[:n] = 1
        a = torch.ones(1, 1, 1, 1)
        evidence = {"scales": [_scale(a, a, c=0.5, active=active)]}
        _, batch = model.student_loss(_main(margin), mask, evidence)
        stats.update(batch)
    result = summarize_i7_stats(stats)
    assert result["i7_fp_far_n"] == 100
    assert result["i7_fp_far_boost_fraction"] == pytest.approx(0.01)
    assert result["i7_fp_far_boost_mean"] == pytest.approx(0.005)
    assert result["i7_fn_interior_boost_fraction"] is None
    assert result["i7_fn_interior_boost_mean"] is None


def test_e7_reserves_isolated_fn_merges_and_refills_windows():
    model = ECSRV7()
    mask = torch.zeros(1, 64, 128, dtype=torch.long)
    mask[:, :, :64] = 1
    mask[:, 3:6, 116:119] = 1
    # The isolated patch should survive competition with 16 dense FN windows.
    state = model.select(_main(torch.zeros_like(mask).float()), mask, generator=_gen())
    assert state["reserved"][0, 0, 7]
    assert state["selected"].sum(1)[0, 3:6, 116:119].sum() == 9
    assert state["win_sel"][:, 0].sum() == 8
    assert state["win_sel"][:, 2].sum() == 0
    assert state["quota"][0, :2].sum() == 7
    # Both subgroups prefer the same windows. Refill must use the total FN count.
    mask.zero_()
    m = torch.full_like(mask, -1.0, dtype=torch.float)
    for col in range(8):
        size = 13 - col
        mask[0, 1:1+size, 16*col+1:16*col+1+size] = 1
        m[0, 1, 16*col+1] = 1
    state = model.select(_main(m), mask, generator=_gen())
    assert not state["reserved"].any()
    assert state["win_sel"][0, 0, 0].sum() == 8
    assert state["selected"].sum() == (mask == 1).sum() - 8
    assert torch.equal(state["groups"].sum(1), (mask == 1) & (m <= 0))


def test_e7_no_change_image_fp_and_empty_batches():
    model = ECSRV7()
    mask = torch.zeros(1, 32, 32, dtype=torch.long)
    mask[:, :16] = 255
    for val in (2.0, -2.0):
        main = _main(torch.full_like(mask, val, dtype=torch.float)).requires_grad_()
        s = model.select(main, mask, generator=_gen())
        loss, stats = model.region_loss((main, main, main), mask, s)
        loss.backward()
        assert not main.grad[:, :, :16].any()
        assert stats["e7_fn_empty"] == 1
        if val > 0:
            assert s["selected"][:, 3].sum() == 512 and loss.item() > 0
            assert main.grad[:, 1, 16:].min() > 0
        else:
            assert loss.item() == 0 and not main.grad.any()


def test_e7_sqrt_weight_repair_union_and_sparse_protection_denominator():
    model = ECSRV7()
    mask = torch.zeros(1, 16, 32, dtype=torch.long)
    mask[0, :10, :10] = 1
    mask[0, :2, 16:18] = 1
    mask[0, 12, 1] = 1
    m = torch.full((1, 16, 32), -1.0)
    m[:, :, 16:] = -2
    m[0, 12, 1] = 1  # TP
    m[0, 14, 1] = 1  # FP
    plus, minus = m.clone(), m.clone()
    plus[0, :2, 16:18] = 3
    minus[0, :2, 16:18] = 3  # repair counted once
    minus[0, 14, 1] = -1
    minus[0, 12, 1] = -1  # TP lost
    plus[0, 15, 1] = 1  # TN lost
    views = tuple(_main(v).requires_grad_() for v in (m, plus, minus))
    s = model.select(views[0], mask, generator=_gen())
    assert s["intervention_win"].sum() == 2  # shared FN/FP window
    loss, stats = model.region_loss(views, mask, s)
    assert stats["e7_fn_mass"] == pytest.approx(13)  # 100/sqrt(100) + 1.5*4/sqrt(4)
    assert stats["e7_fp_mass"] == pytest.approx(1.5)
    assert stats["e7_fn_flip_any_n"] == 4 and stats["e7_fp_flip_minus_n"] == 1
    assert stats["e7_tp_flip_minus_n"] == 1 and stats["e7_tn_flip_plus_n"] == 1
    sp = lambda x: math.log1p(math.exp(x))
    fix = 0.5 * ((10 * sp(1) + 3 * sp(2)) / 13 + sp(1))
    keep = 0.5 * (sp(-1) / 13 + sp(-1) / 1.5)
    assert loss.item() == pytest.approx(fix + 0.25 * keep)
    loss.backward()
    assert views[0].grad[0, 1, 12, 1] < 0 and views[0].grad[0, 1, 15, 1] > 0
    assert views[1].grad is None and views[2].grad is None


def test_all_single_bn_update_detached_replays_teacher_isolation_and_deploy():
    torch.manual_seed(37)
    model = TIERBaseline(
        pretrained=False, encoder_weights=None, tfm_mode="diff_mean",
        ictpd_mode="v7_full", ecsr_mode="v7_full",
    ).train()
    model.ictpd.init_from_student(model.encoder.state_dict(), {
        "bank2": torch.randn(16, 32), "bank3": torch.randn(16, 96),
    })
    model.ictpd.q90.fill_(1)
    model.ictpd.ref_valid.fill_(1)
    model.ictpd.begin_epoch(10)
    t1, t2 = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 4:16, 4:12] = 1
    gens = {"ecsr_sel": _gen(1), "ictpd_view": _gen(2)}
    calls = []
    hook = model.head.register_forward_hook(lambda _m, _i, x: calls.append(x.requires_grad))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, aux = model(t1, t2, mask, gens)
    hook.remove()
    assert calls == [True, False, False]
    assert model.tfm[1].bn.num_batches_tracked == 1
    stats = aux["innovation_stats"]
    assert set(stats) == set(I7_FIELDS + E7_FIELDS)
    assert stats["joint_fn_n"] == stats["e7_fn_n"]
    assert stats["joint_fp_n"] == stats["e7_fp_far_sel_n"]
    shared = model.proj[0][0].weight
    teacher = aux["teacher_losses"]["ictpd"]
    assert torch.autograd.grad(teacher, shared, allow_unused=True)[0] is None
    for name in ("ictpd", "ecsr"):
        grad = torch.autograd.grad(aux["innovation_losses"][name], shared, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    deploy = TIERBaseline(pretrained=False, encoder_weights=None, tfm_mode="diff_mean").eval()
    deploy.load_state_dict(deploy_state_dict(model.state_dict()), strict=True)
    model.eval()
    with torch.no_grad():
        normal = model(t1, t2)
        torch.testing.assert_close(deploy(t1, t2), normal, atol=1e-6, rtol=0)
        torch.testing.assert_close(model(t2, t1), normal, atol=1e-6, rtol=0)


@pytest.mark.parametrize("i,e", [("v7_full", "v6_full"), ("v5_full", "v7_full")])
def test_v7_forbids_mixed_versions(i, e):
    with pytest.raises(ValueError, match="Run7"):
        TIERBaseline(pretrained=False, tfm_mode="diff_mean", ictpd_mode=i, ecsr_mode=e)
