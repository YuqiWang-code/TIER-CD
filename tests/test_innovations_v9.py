"""Run9 training-only allocation and differentiation on the normal prediction."""

import pytest
import torch

from models.innovations.common import InnovationStats
from models.innovations.ecsr import dilate
from models.innovations.ecsr_v8 import ECSRV8
from models.innovations.ecsr_v9 import (
    ECSRV9, E9_FIELDS, E9_MODULE_FIELDS, _references, summarize_e9_stats,
)
from models.innovations.ictpd_v8 import ICTPDV8
from models.innovations.ictpd_v9 import ICTPDV9, I9_FIELDS, I9_MODULE_FIELDS, summarize_i9_stats


def _gen():
    return torch.Generator().manual_seed(9)


def _main(margin):
    return torch.stack((torch.zeros_like(margin), margin), 1)


def _evidence(v, c=None):
    z = torch.zeros_like(v)
    return {"scales": [dict(C=(z if c is None else c)[:, None], V=v[:, None], N=z[:, None], active=True)]}


def _first_window(m, mask):
    """Use a fixed left window for each direction, with its real four-pixel halo."""
    main = _main(m)
    state = ECSRV9().select(main, mask, generator=_gen())
    state["win_sel"].zero_()
    state["win_sel"][:, :, 0, 0] = True
    state["reserved"].zero_()
    state["intervention_win"] = state["win_sel"].any(1)
    window = torch.zeros_like(mask, dtype=torch.bool)
    window[:, :16, :16] = True
    state["intervention_region"] = dilate(window[:, None], 4)[:, 0] & state["valid"]
    return ECSRV9.on_windows(main, mask, state)


def test_i9_hand_calculation_and_detached_support():
    # A single direction halves the coefficient. Z=1 and g=(.04,.04,.02).
    mask = torch.ones(1, 3, 5, dtype=torch.long)
    m = torch.ones_like(mask, dtype=torch.float)
    m[0, 1, 1:4] = torch.tensor([0., -1., -2.])
    v = torch.zeros_like(m)
    expected = torch.tensor([0.04, 0.04, 0.02])
    v[0, 1, 1:4] = 4 * expected / (-m[0, 1, 1:4]).sigmoid()
    evidence = _evidence(v.requires_grad_())
    main = _main(m.requires_grad_())
    loss, stats, owned, delta = ICTPDV9().student_loss(main, mask, evidence)
    old, _ = ICTPDV8().student_loss(main, mask, evidence)
    torch.testing.assert_close(loss, old + delta)
    assert not owned.requires_grad and owned.sum() == 3 and not owned[:, 1].any()
    assert stats["i9_fn_transfer_sum"].item() == pytest.approx(0.02)
    assert stats["i9_fn_eta"] == 0.5 and stats["i9_fp_eta"] == 0
    updated = torch.tensor([0.06, 0.03, 0.01])
    for i, band in enumerate(("critical", "middle", "deep")):
        p = f"i9_fn_{band}_"
        assert stats[p + "support_n"] == 1
        torch.testing.assert_close(stats[p + "grad_before_sum"], expected[i])
        torch.testing.assert_close(stats[p + "grad_after_sum"], updated[i])
    diff, = torch.autograd.grad(delta, m, retain_graph=True)
    torch.testing.assert_close(diff[0, 1, 1:4], expected - updated)
    loss.backward()
    torch.testing.assert_close(m.grad[0, 1, 1:4], -updated)
    assert not m.grad[~owned.any(1)].any() and v.grad is None
    pool = InnovationStats()
    pool.update(stats)
    out = summarize_i9_stats(pool)
    assert set(out) <= set(I9_FIELDS)
    assert out["i9_fn_transfer_fraction"] == pytest.approx(0.2)
    assert out["i9_fp_no_receiver_fraction"] == 1 and out["i9_fp_transfer_fraction"] is None


def test_i9_never_pools_across_images_or_directions():
    mask = torch.zeros(2, 9, 16, dtype=torch.long)
    mask[:, 1:4, 1:4] = 1
    m = torch.where(mask == 1, 2., -2.)
    m[:, 2, 2] = torch.tensor([0., -2.])
    m[:, 7, 14] = torch.tensor([2., 0.1])
    evidence = _evidence((mask == 1).float(), (mask == 0).float())
    main = _main(m.requires_grad_())
    loss, stats, owned, delta = ICTPDV9().student_loss(main, mask, evidence)
    old, _ = ICTPDV8().student_loss(main, mask, evidence)
    assert owned.sum() == 4 and delta == 0 and torch.equal(loss, old)
    assert stats["i9_fn_no_receiver_images_n"] == stats["i9_fp_no_receiver_images_n"] == 1
    assert not torch.autograd.grad(delta, m)[0].any()
    selected = torch.zeros_like(mask[:, None].expand(-1, 4, -1, -1), dtype=torch.bool)
    selected[:, 0, 2, 2] = True
    selected[:, 3, 7, 14] = True
    for maps, selection in ((evidence, selected), ({"scales": []}, None)):
        loss, stats, owned, delta = ICTPDV9().student_loss(_main(m), mask, maps, selected=selection)
        assert not owned.any() and loss == delta == 0
        assert not torch.autograd.grad(loss, m)[0].any()


def test_e9_interior_only_moves_point_gradient_and_i_owns_positive_support():
    mask = torch.ones(1, 16, 32, dtype=torch.long)
    m = torch.ones_like(mask, dtype=torch.float)
    m[0, 5, 5], m[0, 5, 21] = -1., 0.
    state = _first_window(m, mask)
    selected = state["selected"].clone()
    main = _main(m.requires_grad_())
    views = (main, main.detach(), main.detach())
    old, _ = ECSRV8().region_loss(views, mask, state)
    e = ECSRV9()
    details = {}
    loss, stats, delta = e.region_loss(views, mask, state, details=details)
    q = 0.125 * torch.tensor(1.).sigmoid()
    torch.testing.assert_close(loss, old + delta)
    assert stats["e9_interior_supported_n"] == 1 and stats["e9_fn_added_n"] == 1
    assert stats["e9_fn_added_outside_n"] == 1 and stats["e9_fn_donor_n"] == 1
    torch.testing.assert_close(details["q"][0, 0], q)
    grad, = torch.autograd.grad(loss, m, retain_graph=True)
    # The original 1/4 structure term and the seed gradient are unchanged.
    expected = -0.5 * (0.5 * torch.tensor(1.).sigmoid() + 0.25 * torch.tensor(2.).sigmoid())
    torch.testing.assert_close(grad[0, 5, 5], expected)
    torch.testing.assert_close(grad[0, 5, 21], -q)
    assert torch.count_nonzero(grad) == 2
    torch.testing.assert_close(grad.abs().sum(), stats["e9_fix_grad_sum"])
    _, ist, owned, _ = ICTPDV9().student_loss(main, mask, _evidence(torch.ones_like(m)), selected=selected)
    assert ist["joint_fn_overlap_n"] == 1 and ist["joint_fn_remaining_overlap_n"] == 0
    assert ist["i9_fn_remaining_px_n"] == 1
    joint, stats, delta = e.region_loss(views, mask, state, i_owned=owned, details=details)
    assert torch.equal(selected, state["selected"]) and torch.equal(joint, old) and delta == 0
    assert stats["e9_fn_excluded_images_n"] == stats["e9_fn_excluded_n"] == 1
    assert details["excluded"][0, 5, 21] and not details["added"].any()
    torch.testing.assert_close(stats["e9_fn_unrestricted_transfer_sum"], q)
    assert stats["e9_fn_transfer_sum"] == 0


@pytest.mark.parametrize("margin,reward", [(1., False), (0.999, False), (1., True)])
def test_e9_near_fp_weak_tp_discount_and_full_retention_of_critical_or_rewarded(margin, reward):
    mask = torch.zeros(1, 16, 32, dtype=torch.long)
    mask[0, 6, (5, 21, 22)] = 1
    m = torch.where(mask == 0, -2., 2.)
    m[0, 5, 5], m[0, 6, 5] = margin, 0.5
    m[0, 5, 21], m[0, 6, 21] = 0.8, 0.2
    state = _first_window(m, mask)
    _, h = _references(m, state)
    # Adjacent strong and weak TPs give h0=1 and a discount factor of 0.2.
    assert h[0, 1, 5, 21].item() == pytest.approx(0.2)
    assert h[0, 1, 5, 24].item() == pytest.approx(0.5)
    plus = m.clone()
    if reward:
        plus[0, 5, 5] = -2
    views = (_main(m.requires_grad_()), _main(plus.requires_grad_()), _main(m.detach()))
    old, _ = ECSRV8().region_loss(views, mask, state)
    details = {}
    loss, stats, delta = ECSRV9().region_loss(views, mask, state, details=details)
    original, = torch.autograd.grad(old, m)
    loss.backward()
    assert plus.grad is None and stats["e9_boundary_pairs_1px_n"] == 1
    assert stats["e9_fp_candidate_n"] == 1
    if margin < 1 or reward:
        assert not details["added"].any() and delta == 0
        assert torch.equal(old, loss) and torch.equal(original, m.grad)
    else:
        # q=A < D/4. No change at the paired weak TP, no gradient to references.
        q = 0.1 * torch.tensor(0.8).sigmoid()
        torch.testing.assert_close(details["q"][0, 1], q)
        assert stats["e9_fp_1px_added_n"] == stats["e9_fp_weak_tp_neighbours_n"] == 1
        expected = original.clone()
        expected[0, 5, 5] -= q
        expected[0, 5, 21] += q
        torch.testing.assert_close(m.grad, expected)
    torch.testing.assert_close(m.grad.abs().sum(), stats["e9_fix_grad_sum"])


@pytest.mark.parametrize("barrier", [0, 255])
def test_e9_full_references_do_not_cross_gaps_or_spend_reserved_points(barrier):
    mask = torch.ones(1, 5, 48, dtype=torch.long)
    mask[:, :, 25] = barrier
    m = torch.full_like(mask, -0.5, dtype=torch.float)
    m[0, 2, 20] = 0.8
    state = _first_window(m, mask)
    state["reserved"][:, 0, 0] = True
    (target, mix, local, outer), h = _references(m, state)
    assert not target[:, :, 25:].any() and not h[:, 0, :, 25:].any()
    assert mix[0, 2, 15] == 0.125 and mix[0, 2, 16] == 0
    assert local == 0 and outer == 12
    torch.testing.assert_close(h[0, 0, 2, 15:17], torch.tensor([0.4, 0.8]))
    views = (_main(m.requires_grad_()), _main(m.detach()), _main(m.detach()))
    loss, stats, delta = ECSRV9().region_loss(views, mask, state)
    old, _ = ECSRV8().region_loss(views, mask, state)
    assert stats["e9_fn_candidate_n"] > 0 and stats["e9_fn_eligible_n"] == 0
    assert stats["e9_fn_reserved_errors_n"] > 0 and delta == 0
    assert torch.equal(loss, old)
    loss.backward()
    assert not m.grad[:, :, 16:].any()


@pytest.mark.parametrize("gt,margin", [(1, -0.3), (0, 0.3), (255, 0.3), (1, 2.)])
def test_e9_no_reference_reproduces_original_loss_and_gradients(gt, margin):
    mask = torch.full((2, 16, 32), gt, dtype=torch.long)
    m = torch.full_like(mask, margin, dtype=torch.float, requires_grad=True)
    state = _first_window(m, mask)
    main = _main(m)
    views = main, main.detach(), main.detach()
    old, _ = ECSRV8().region_loss(views, mask, state)
    loss, stats, delta = ECSRV9().region_loss(views, mask, state)
    assert stats["e9_fn_added_n"] == stats["e9_fp_added_n"] == 0
    assert delta == 0 and torch.equal(loss, old)
    grad, = torch.autograd.grad(loss, m, retain_graph=True)
    orig, = torch.autograd.grad(old, m)
    assert torch.equal(grad, orig)


def test_joint_conservation_exclusion_and_gradients_with_partial_border_windows():
    gen = _gen()
    mask = torch.zeros(3, 67, 99, dtype=torch.long)
    mask[:, 2:65, :47] = 1
    mask[:, :2] = 255
    m = torch.randn(mask.shape, generator=gen) * 2
    main = _main(m.requires_grad_())
    e = ECSRV9()
    state = e.select(main, mask, generator=gen)
    views = main, main.detach(), main.detach()
    v = (mask == 1).float()
    v[:, :, ::2] = 0
    evidence = _evidence(v, (mask == 0).float())
    loss_i, si, owned, di = ICTPDV9().student_loss(main, mask, evidence, selected=state["selected"])
    details = {}
    loss_e, se, de = e.region_loss(views, mask, state, i_owned=owned, details=details)
    assert not (owned & details["added"]).any()
    assert not (details["added"] & state["selected"].any(1, keepdim=True)).any()
    assert not (owned & state["selected"].any(1, keepdim=True)).any()
    assert se["e9_fn_excluded_n"] > 0
    assert se["e9_fn_excluded_n"] == se["e9_fn_unrestricted_added_n"] - se["e9_fn_added_n"]
    assert not any(x.requires_grad for x in details.values())
    pooled = InnovationStats()
    pooled.update({**e.select_stats(state), **se})
    assert set(pooled.as_dict()) == set(E9_MODULE_FIELDS)
    assert set(summarize_e9_stats(pooled)) == set(E9_FIELDS)
    old_i, _ = ICTPDV8().student_loss(main, mask, evidence, selected=state["selected"])
    old_e, _ = ECSRV8().region_loss(views, mask, state)
    for new, old, delta in ((loss_i, old_i, di), (loss_e, old_e, de)):
        torch.testing.assert_close(new, old + delta)
        g9, g8, change = [torch.autograd.grad(x, m, retain_graph=True)[0] for x in (new, old, delta)]
        torch.testing.assert_close(g9, g8 + change)
        assert not g9[mask == 255].any()
        for label in (0, 1):
            region = mask == label
            assert (change * region).abs().sum() > 0
            torch.testing.assert_close((g9.abs() * region).sum((1, 2)), (g8.abs() * region).sum((1, 2)))
    for group in ("fn", "fp"):
        assert si[f"i9_{group}_transfer_sum"] > 0 and se[f"e9_{group}_transfer_sum"] > 0


@pytest.mark.parametrize("active", [False, True])
def test_all_selects_once_and_passes_ownership_only_after_teacher_warmup(monkeypatch, active):
    from models.model import TIERBaseline

    torch.manual_seed(30)
    model = TIERBaseline(pretrained=False, encoder_weights=None, tfm_mode="diff_mean",
                         ictpd_mode="v9_full", ecsr_mode="v9_full").train()
    model.ictpd.init_from_student(model.encoder.state_dict(), {
        "bank2": torch.randn(16, 32), "bank3": torch.randn(16, 96),
    })
    model.ictpd.q90.fill_(1)
    model.ictpd.ref_valid.fill_(1)
    model.ictpd.begin_epoch(10 if active else 5)
    t1, t2 = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 4:16, 4:12] = 1
    calls, selections, ownership = [], [], []
    select, region = model.ecsr.select, model.ecsr.region_loss

    def store_selection(*args, **kwargs):
        result = select(*args, **kwargs)
        selections.append(result)
        return result

    def store_ownership(*args, **kwargs):
        ownership.append(kwargs.get("i_owned"))
        return region(*args, **kwargs)

    monkeypatch.setattr(model.ecsr, "select", store_selection)
    monkeypatch.setattr(model.ecsr, "region_loss", store_ownership)
    model.head.register_forward_hook(lambda _m, _i, x: calls.append(x.requires_grad))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, aux = model(t1, t2, mask, {"ecsr_sel": _gen(), "ictpd_view": _gen()}, evidence_active=active)
    assert len(selections) == len(ownership) == 1 and calls == [True, False, False]
    assert model.tfm[1].bn.num_batches_tracked == 1
    assert (ownership[0] is not None) == active
    assert ("ictpd" in aux["innovation_deltas"]) == active
    if active:
        assert set(aux["innovation_stats"]) == set(I9_MODULE_FIELDS + E9_MODULE_FIELDS)
    shared = model.head.weight
    teacher = aux["teacher_losses"]["ictpd"]
    assert teacher.requires_grad
    assert torch.autograd.grad(teacher, shared, retain_graph=True, allow_unused=True)[0] is None
    for delta in aux["innovation_deltas"].values():
        grad = torch.autograd.grad(delta, shared, retain_graph=True)[0]
        assert torch.isfinite(grad).all()
