"""CPU unit tests for ECSR (``models/innovations/ecsr.py``), spec section 8.3.

Every case is a small synthetic GT/P pair that isolates one failure mode, so the
structural selectors, the counterfactual edit, the reliable-distillation gate
and the gradient routing can be checked exactly rather than statistically.
"""

import inspect

import pytest
import torch

from models.innovations.ecsr import (
    ECSR,
    action_targets,
    balanced_action,
    cf_edit,
    closing,
    dilate,
    erode,
    error_weight_control,
    opening,
    real_structure,
    soft_repair,
)

H = W = 256

REQUIRED_STATS = {
    "ecsr_action",
    "ecsr_cf",
    "ecsr_kd",
    "ecsr_fixed_rate",
    "ecsr_damage_rate",
    "ecsr_fn_n",
    "ecsr_fp_n",
    "ecsr_add_n",
    "ecsr_remove_n",
    "ecsr_reliable_add_n",
    "ecsr_reliable_remove_n",
    "ecsr_correct_n",
    "ecsr_fixed_n",
    "ecsr_damaged_n",
}


# --------------------------------------------------------------------------- helpers


def _mask(boxes, border=0):
    """GT mask (1, H, W) int64 with foreground ``boxes`` and an optional 255 border."""
    m = torch.zeros(1, H, W, dtype=torch.long)
    for r0, r1, c0, c1 in boxes:
        m[:, r0:r1, c0:c1] = 1
    if border:
        m[:, :border] = 255
        m[:, -border:] = 255
        m[:, :, :border] = 255
        m[:, :, -border:] = 255
    return m


def _prob(boxes):
    """Class-1 probability field (1, 1, H, W) that is 1 inside ``boxes``."""
    p = torch.zeros(1, 1, H, W)
    for r0, r1, c0, c1 in boxes:
        p[:, :, r0:r1, c0:c1] = 1.0
    return p


def _main(p, scale=10.0):
    """Two-class logits whose class-1 probability keeps the sign pattern of ``p``."""
    margin = scale * (2.0 * p - 1.0)
    return torch.cat([-0.5 * margin, 0.5 * margin], dim=1)


def _structure(p, mask):
    """Run ``real_structure`` and assert the invariants that must always hold."""
    P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
    for t in (P, Y, V, fn, fp, add, rem, correct):
        assert t.dtype == torch.bool
    assert torch.equal(P, p > 0.5)
    assert int((add & ~fn).sum()) == 0  # add tile is a strict subset of FN
    assert int((rem & ~fp).sum()) == 0  # remove tile is a strict subset of FP
    assert int((add & rem).sum()) == 0  # mutually exclusive
    assert int((add & ~V).sum()) == 0 and int((rem & ~V).sum()) == 0
    assert int((fn & fp).sum()) == 0 and int((fn & ~Y).sum()) == 0 and int((fp & Y).sum()) == 0
    assert int((correct & ~V).sum()) == 0
    return P, Y, V, fn, fp, add, rem, correct


def _case(b=1, miss=6):
    """GT 40x40 square with a ``miss``-wide L strip missing from the prediction."""
    masks, probs = [], []
    for _ in range(b):
        m = torch.zeros(H, W, dtype=torch.long)
        m[96:136, 96:136] = 1
        p = torch.zeros(1, H, W)
        p[:, 96:136, 96:136] = 1.0
        p[:, 96 : 96 + miss, 96:136] = 0.0
        p[:, 96 + miss : 136, 96 : 96 + miss] = 0.0
        masks.append(m)
        probs.append(p)
    return torch.stack(masks), torch.stack(probs)


def _batch(b=1, miss=6):
    """``(d1, d2, main, mask)`` for a forward pass; S contains Add errors only."""
    mask, p = _case(b, miss)
    torch.manual_seed(0)
    d1 = torch.randn(b, 64, 64, 64)
    d2 = torch.randn(b, 96, 32, 32)
    return d1, d2, _main(p), mask


def _bias_teacher(model, bias):
    """Force the teacher's action bias (its random features stay untouched)."""
    with torch.no_grad():
        model.teacher[-1].bias.copy_(torch.tensor(bias, dtype=model.teacher[-1].bias.dtype))


# --------------------------------------------------------------------------- morphology


def test_morphology_outside_image_is_background():
    ones = torch.ones(1, 1, 16, 16, dtype=torch.bool)
    e = erode(ones, 2)
    # a foreground pixel whose pooling window leaves the image cannot stay foreground
    assert not e[0, 0, :2, :].any() and not e[0, 0, -2:, :].any()
    assert not e[0, 0, :, :2].any() and not e[0, 0, :, -2:].any()
    assert e[0, 0, 2:14, 2:14].all()

    single = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
    single[0, 0, 8, 8] = True
    d = dilate(single, 1)
    assert int(d.sum()) == 9 and d[0, 0, 7:10, 7:10].all()
    # dilation of an empty mask stays empty (no border artifacts)
    assert int(dilate(torch.zeros(1, 1, 16, 16, dtype=torch.bool), 4).sum()) == 0


def test_morphology_closing_fills_and_opening_removes():
    block = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
    block[:, :, 8:24, 8:24] = True
    block[:, :, 14:18, 14:18] = False  # 4x4 hole, r=2 closing must fill it
    assert closing(block, 2)[:, :, 14:18, 14:18].all()

    island = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
    island[:, :, 10:12, 10:12] = True  # 2x2 island, r=2 opening must remove it
    assert int(opening(island, 2).sum()) == 0


# --------------------------------------------------------------------------- selectors


def test_structure_small_missed_object():
    mask = _mask([(120, 124, 120, 124)])  # 4x4 object the main model misses
    *_, fn, fp, add, rem, correct = _structure(_prob([]), mask)
    assert int(fn.sum()) == 16 and int(fp.sum()) == 0
    # thinner than opening(Y, 2) -> the whole small object is a structural Add
    assert torch.equal(add, fn) and int(add.sum()) == 16
    assert int(rem.sum()) == 0 and int(correct.sum()) == (H * W - 16)


def test_structure_hole():
    mask = _mask([(100, 140, 100, 140)])
    p = _prob([(100, 140, 100, 140)])
    p[:, :, 118:124, 118:124] = 0.0  # 6x6 hole inside the object
    *_, fn, fp, add, rem, correct = _structure(p, mask)
    assert int(fn.sum()) == 36 and int(fp.sum()) == 0
    assert torch.equal(add, fn)  # every hole pixel has local evidence (dilation/closing)
    assert int(rem.sum()) == 0


def test_structure_boundary_dilation():
    mask = _mask([(100, 140, 100, 140)])
    *_, fn, fp, add, rem, correct = _structure(_prob([(98, 142, 98, 142)]), mask)
    assert int(fp.sum()) == 44 * 44 - 40 * 40  # 2px spill ring
    assert torch.equal(rem, fp) and int(add.sum()) == 0
    assert rem[0, 0, 99, 120] and not rem[0, 0, 120, 120]


def test_structure_small_island():
    *_, fn, fp, add, rem, correct = _structure(_prob([(30, 33, 30, 33)]), _mask([]))
    assert int(fp.sum()) == 9  # 3x3 phantom island far from any GT
    assert torch.equal(rem, fp) and int(add.sum()) == 0


def test_structure_fully_correct_no_change_all_foreground():
    mask = _mask([(100, 140, 100, 140)])
    P, Y, V, fn, fp, add, rem, correct = _structure(_prob([(100, 140, 100, 140)]), mask)
    assert int(fn.sum()) == 0 and int(fp.sum()) == 0
    assert int(add.sum()) == 0 and int(rem.sum()) == 0
    assert torch.equal(correct, V)  # everything valid is correct

    P, Y, V, fn, fp, add, rem, correct = _structure(_prob([]), _mask([]))
    assert int(fn.sum()) == 0 and int(fp.sum()) == 0 and int(add.sum()) == 0
    assert int(correct.sum()) == H * W

    P, Y, V, fn, fp, add, rem, correct = _structure(
        torch.ones(1, 1, H, W), torch.ones(1, H, W, dtype=torch.long)
    )
    assert int(fn.sum()) == 0 and int(fp.sum()) == 0 and int(add.sum()) == 0
    assert int(correct.sum()) == H * W


def test_structure_ignore_border_is_excluded():
    mask = _mask([(12, 16, 120, 124), (100, 104, 100, 104)], border=10)
    P, Y, V, fn, fp, add, rem, correct = _structure(_prob([]), mask)
    assert int(V.sum()) == (H - 20) * (W - 20)
    assert int(fn.sum()) == 32  # both small objects are raw FN
    # only the object at least 8 px away from the ignore band becomes an Add
    assert int(add.sum()) == 16
    assert int(add[0, 0, 12:16, 120:124].sum()) == 0
    assert add[0, 0, 100:104, 100:104].all()
    assert not add[0, 0, 12:16, 120:124].any()


def test_structure_probability_tie_is_background():
    p = torch.full((1, 1, 8, 8), 0.5)
    P = real_structure(p, torch.zeros(1, 8, 8, dtype=torch.long))[0]
    assert not P.any()  # p > 0.5 matches the two-class argmax tie-break


def test_action_targets_mapping():
    add = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    rem = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    correct = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    add[0, 0, 1, 1] = True
    rem[0, 0, 2, 2] = True
    correct[0, 0, 0, 0] = True
    correct[0, 0, 3, 3] = True

    target = action_targets(add, rem, correct)
    assert target.dtype == torch.long and target.shape == (1, 4, 4)
    assert target[0, 1, 1].item() == 1  # Add
    assert target[0, 2, 2].item() == 2  # Remove
    assert target[0, 0, 0].item() == 0 and target[0, 3, 3].item() == 0  # Keep
    assert target[0, 0, 1].item() == 255  # else ignore

    # documented tie-break: Remove wins over Add, Add wins over Keep
    add2 = add.clone()
    add2[0, 0, 2, 2] = True
    assert action_targets(add2, rem, correct)[0, 2, 2].item() == 2
    keep2 = correct.clone()
    keep2[0, 0, 1, 1] = True
    assert action_targets(add, rem, keep2)[0, 1, 1].item() == 1


def test_soft_repair_actions():
    P = torch.tensor([[[[True, False]]]])  # (B, 1, H, W) bool, as produced by real_structure
    keep = torch.zeros(1, 3, 1, 2)
    keep[:, 0] = 1.0
    assert torch.equal(soft_repair(keep, P), P.float())  # Keep is the identity

    add = torch.zeros(1, 3, 1, 2)
    add[:, 1] = 1.0
    assert torch.equal(soft_repair(add, P), torch.ones_like(P.float()))  # Add fills BG only

    drop = torch.zeros(1, 3, 1, 2)
    drop[:, 2] = 1.0
    assert torch.equal(soft_repair(drop, P), torch.zeros_like(P.float()))  # Remove clears FG

    q = torch.zeros(1, 3, 1, 2)
    q[0, 0] = torch.tensor([[0.0, 0.2]])  # Keep
    q[0, 1] = torch.tensor([[0.7, 0.3]])  # Add
    q[0, 2] = torch.tensor([[0.3, 0.5]])  # Remove
    sr = soft_repair(q, P)
    assert sr.shape == P.shape
    assert sr[0, 0, 0, 0].item() == pytest.approx(0.7, abs=1e-6)  # foreground -> 1 - q_rem
    assert sr[0, 0, 0, 1].item() == pytest.approx(0.3, abs=1e-6)  # background -> q_add
    assert bool(((sr >= 0) & (sr <= 1)).all())


def test_balanced_action_class_balance():
    logits = torch.zeros(1, 3, 2, 2)
    logits[:, 1] = 2.0
    logp = torch.log_softmax(torch.tensor([0.0, 2.0, 0.0]), 0)
    target = torch.zeros(1, 2, 2, dtype=torch.long)
    target[0, 0, 0] = 1
    target[0, 0, 1] = 1  # two Add pixels, two Keep pixels
    expected = (-logp[0] - logp[1]) / 2
    assert float(balanced_action(logits, target)) == pytest.approx(float(expected), rel=1e-5)

    # only Keep present: absent classes must not dilute the mean
    only_keep = torch.zeros(1, 2, 2, dtype=torch.long)
    assert float(balanced_action(logits, only_keep)) == pytest.approx(float(-logp[0]), rel=1e-5)

    # nothing to supervise: exactly zero but still attached to the graph (DDP-safe)
    logits.requires_grad_(True)
    zero = balanced_action(logits, torch.full((1, 2, 2), 255, dtype=torch.long))
    assert float(zero.detach()) == 0.0 and zero.requires_grad


def test_error_weight_control_behaviour():
    mask, p = _case()
    far = _main(p, scale=10.0)  # main margin wrong by ~10 on every structural error
    near = _main(p, scale=0.05)  # same S (same sign pattern), margin close to correct
    # the selector depends only on the sign of the margin, so S is identical
    p_far = (far[:, 1:2] - far[:, 0:1]).detach().sigmoid()
    p_near = (near[:, 1:2] - near[:, 0:1]).detach().sigmoid()
    assert torch.equal(real_structure(p_far, mask)[5], real_structure(p_near, mask)[5])

    far_loss = error_weight_control(far, mask)
    near_loss = error_weight_control(near, mask)
    assert torch.isfinite(far_loss) and torch.isfinite(near_loss)
    assert float(near_loss) < 0.1 * float(far_loss)

    # a margin that already matches the GT leaves S empty -> exactly zero
    Y = (mask == 1).unsqueeze(1).float()
    assert float(error_weight_control(_main(Y), mask)) == 0.0
    assert float(error_weight_control(far, torch.full((1, H, W), 255, dtype=torch.long))) == 0.0

    live = far.clone().requires_grad_(True)
    error_weight_control(live, mask).backward()
    assert live.grad is not None and torch.isfinite(live.grad).all()
    assert float(live.grad.abs().sum()) > 0


def test_cf_edit_only_touches_real_s():
    P = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    Y = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    add = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    add[:, :, 8:24, 8:24] = True
    Y[add] = True  # Add tiles are GT foreground
    rem = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
    rem[:, :, 40:48, 40:56] = True
    P[rem] = True  # Remove tiles are predicted foreground

    P_cf, edited = cf_edit(P, Y, add, rem, torch.Generator().manual_seed(0))
    assert edited.dtype == torch.bool and int(edited.sum()) > 0
    assert int((edited & ~(add | rem)).sum()) == 0  # never edits outside the real S
    assert torch.equal(P_cf[edited], Y[edited])  # repaired pixels take the GT value
    assert torch.equal(P_cf[~edited], P[~edited])  # everything else is untouched
    # deterministic for the same generator seed
    P_cf2, edited2 = cf_edit(P, Y, add, rem, torch.Generator().manual_seed(0))
    assert torch.equal(edited, edited2) and torch.equal(P_cf, P_cf2)


# --------------------------------------------------------------------------- forward


@pytest.mark.parametrize("b", [1, 3])
def test_forward_shapes_and_stats(b):
    d1, d2, main, mask = _batch(b)
    assert d1.shape == (b, 64, 64, 64) and d2.shape == (b, 96, 32, 32)
    assert main.shape == (b, 2, H, W)
    model = ECSR()
    loss, stats = model(d1, d2, main, mask, torch.Generator().manual_seed(0), mode="full")

    assert loss.shape == torch.Size([]) and torch.isfinite(loss)
    assert set(stats) == REQUIRED_STATS
    for key, value in stats.items():
        assert value.numel() == 1 and torch.isfinite(value.float()), key
        if key.endswith("_n"):
            assert not value.dtype.is_floating_point, key

    fn_n, fp_n = int(stats["ecsr_fn_n"]), int(stats["ecsr_fp_n"])
    add_n, rem_n = int(stats["ecsr_add_n"]), int(stats["ecsr_remove_n"])
    assert fn_n > 0 and fp_n == 0 and add_n > 0
    assert add_n <= fn_n and rem_n <= fp_n
    assert int(stats["ecsr_reliable_add_n"]) <= add_n
    assert int(stats["ecsr_reliable_remove_n"]) <= rem_n
    assert int(stats["ecsr_fixed_n"]) <= add_n + rem_n
    assert int(stats["ecsr_correct_n"]) <= H * W * b
    assert int(stats["ecsr_damaged_n"]) <= int(stats["ecsr_correct_n"])
    assert 0.0 <= float(stats["ecsr_fixed_rate"]) <= 1.0
    assert 0.0 <= float(stats["ecsr_damage_rate"]) <= 1.0
    if add_n + rem_n > 0:
        assert float(stats["ecsr_fixed_rate"]) == pytest.approx(
            int(stats["ecsr_fixed_n"]) / (add_n + rem_n), rel=1e-5
        )
    if int(stats["ecsr_correct_n"]) > 0:
        assert float(stats["ecsr_damage_rate"]) == pytest.approx(
            int(stats["ecsr_damaged_n"]) / int(stats["ecsr_correct_n"]), rel=1e-5
        )


def test_forward_total_is_weighted_composition():
    d1, d2, main, mask = _batch(1)
    loss, stats = ECSR()(d1, d2, main, mask, torch.Generator().manual_seed(3), mode="full")
    expected = 0.5 * float(stats["ecsr_action"]) + 0.2 * float(stats["ecsr_cf"]) + float(
        stats["ecsr_kd"]
    )
    assert float(loss.detach()) == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_forward_cf_uses_real_branch_and_no_gt_selector():
    d1, d2, main, mask = _batch(1)
    model = ECSR()
    assert list(inspect.signature(ECSR.repair).parameters) == ["self", "d1", "d2", "p", "P"]

    real_repair = model.repair
    calls = []

    def recorder(*args):
        calls.append(args)
        return real_repair(*args)

    model.repair = recorder
    model(d1, d2, main, mask, torch.Generator().manual_seed(11), mode="full")
    assert len(calls) == 2  # real branch + counterfactual branch, same teacher

    (r_d1, r_d2, p_in, P_in), (c_d1, c_d2, p_cf, P_cf) = calls
    assert r_d1 is c_d1 and r_d2 is c_d2  # same features, same parameters
    expected_p = (main[:, 1:2].float() - main[:, 0:1].float()).sigmoid()
    assert torch.equal(p_in, expected_p) and torch.equal(p_cf, p_in)
    assert not p_in.requires_grad and not P_in.requires_grad  # prediction fields detached
    assert P_in.dtype == torch.bool and torch.equal(P_in, expected_p > 0.5)
    assert not torch.equal(P_in.long(), (mask == 1).unsqueeze(1).long())  # real errors exist

    P, Y, V, fn, fp, add, rem, correct = real_structure(expected_p, mask)
    edited = P_cf != P
    assert int(edited.sum()) > 0
    assert int((edited & ~(add | rem)).sum()) == 0  # CF edits only the real S
    assert torch.equal(P_cf[edited], Y[edited])
    assert torch.equal(P_cf[~edited], P[~edited])

    # edited pixels become Keep territory and never Add/Remove; supervision set unchanged
    target_cf = action_targets(add & ~edited, rem & ~edited, correct | edited)
    assert target_cf[edited[:, 0]].eq(0).all()
    assert torch.equal(target_cf == 255, action_targets(add, rem, correct) == 255)


def test_forward_no_cf_skips_counterfactual():
    d1, d2, main, mask = _batch(1)
    model = ECSR()
    real_repair = model.repair
    calls = []

    def recorder(*args):
        calls.append(args)
        return real_repair(*args)

    model.repair = recorder
    seed = 11
    loss_nc, stats_nc = model(d1, d2, main, mask, torch.Generator().manual_seed(seed), mode="no_cf")
    assert len(calls) == 1  # real P branch only
    assert float(stats_nc["ecsr_cf"]) == 0.0
    assert torch.isfinite(loss_nc)

    loss_f, stats_f = ECSR()(d1, d2, main, mask, torch.Generator().manual_seed(seed), mode="full")
    # the counterfactual branch changes the action CE whenever a real stem is edited
    assert float(stats_f["ecsr_cf"]) > 0
    assert int(stats_f["ecsr_add_n"]) > 0
    assert float(stats_f["ecsr_action"]) != float(stats_nc["ecsr_action"])
    assert float(loss_f.detach()) == pytest.approx(
        0.5 * float(stats_f["ecsr_action"])
        + 0.2 * float(stats_f["ecsr_cf"])
        + float(stats_f["ecsr_kd"]),
        rel=1e-5,
        abs=1e-6,
    )


def test_forward_main_gradient_only_through_kd():
    d1, d2, main, mask = _batch(1)

    # Keep-biased teacher: no pixel can pass the 0.7/0.3 gate -> KD is inert
    keep_model = ECSR()
    _bias_teacher(keep_model, [50.0, 0.0, 0.0])
    main_k = main.clone().requires_grad_(True)
    d1_k = d1.clone().requires_grad_(True)
    d2_k = d2.clone().requires_grad_(True)
    loss_k, stats_k = keep_model(
        d1_k, d2_k, main_k, mask, torch.Generator().manual_seed(5), mode="full"
    )
    loss_k.backward()
    assert float(stats_k["ecsr_kd"]) == 0.0
    assert int(stats_k["ecsr_reliable_add_n"]) == 0
    assert int(stats_k["ecsr_reliable_remove_n"]) == 0
    assert main_k.grad is not None and float(main_k.grad.abs().sum()) == 0.0
    # the action branch still reaches d1/d2 and every teacher parameter
    assert d1_k.grad is not None and float(d1_k.grad.abs().sum()) > 0
    assert d2_k.grad is not None and float(d2_k.grad.abs().sum()) > 0
    for name, param in keep_model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name

    # Add-biased teacher: reliable Add pixels exist -> KD supervises the main logits
    add_model = ECSR()
    _bias_teacher(add_model, [0.0, 8.0, 0.0])
    main_a = main.clone().requires_grad_(True)
    loss_a, stats_a = add_model(d1, d2, main_a, mask, torch.Generator().manual_seed(5), mode="full")
    loss_a.backward()
    assert int(stats_a["ecsr_reliable_add_n"]) > 0
    assert float(stats_a["ecsr_kd"]) > 0
    assert main_a.grad is not None and float(main_a.grad.abs().sum()) > 0
    # KD target is detached: only the live margin receives gradient (no teacher leak)
    assert not stats_a["ecsr_kd"].requires_grad


def test_forward_empty_sets_keeps_graph():
    d1, d2, main, _ = _batch(1)
    model = ECSR()
    d1 = d1.clone().requires_grad_(True)
    d2 = d2.clone().requires_grad_(True)
    main = main.clone().requires_grad_(True)
    all_ignore = torch.full((1, H, W), 255, dtype=torch.long)
    loss, stats = model(d1, d2, main, all_ignore, torch.Generator().manual_seed(1), mode="full")

    assert float(loss.detach()) == 0.0 and loss.requires_grad  # zero, but a graph node
    for key, value in stats.items():
        assert float(value) == 0.0, key
    loss.backward()
    assert d1.grad is not None and torch.isfinite(d1.grad).all()  # DDP: params stay used
    assert d2.grad is not None and torch.isfinite(d2.grad).all()
    assert main.grad is not None and float(main.grad.abs().sum()) == 0.0
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_forward_fully_correct_has_no_structural_terms():
    d1, d2, _, _ = _batch(1)
    mask, p = _case(1, miss=0)  # prediction == GT
    loss, stats = ECSR()(
        d1, d2, _main(p), mask, torch.Generator().manual_seed(2), mode="full"
    )
    assert int(stats["ecsr_add_n"]) == 0 and int(stats["ecsr_remove_n"]) == 0
    assert float(stats["ecsr_cf"]) == 0.0  # P_cf == P -> consistency target is 0
    assert float(stats["ecsr_kd"]) == 0.0
    assert float(stats["ecsr_fixed_rate"]) == 0.0
    assert torch.isfinite(loss)
    # only the Keep classification term is left
    assert float(loss.detach()) == pytest.approx(0.5 * float(stats["ecsr_action"]), rel=1e-5)


def test_forward_is_deterministic():
    d1, d2, main, mask = _batch(2)
    model = ECSR()
    loss_a, stats_a = model(d1, d2, main, mask, torch.Generator().manual_seed(4), mode="full")
    loss_b, stats_b = model(d1, d2, main, mask, torch.Generator().manual_seed(4), mode="full")
    assert torch.equal(loss_a, loss_b)
    assert all(torch.equal(stats_a[k], stats_b[k]) for k in stats_a)


def test_forward_accepts_bf16_main_and_features():
    d1, d2, main, mask = _batch(1)
    model = ECSR()
    loss, stats = model(
        d1,
        d2,
        main.bfloat16(),
        mask,
        torch.Generator().manual_seed(2),
        mode="full",
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v.float()).all() for v in stats.values())

    loss, _ = model(
        d1.bfloat16(),
        d2.bfloat16(),
        main.bfloat16(),
        mask,
        torch.Generator().manual_seed(2),
        mode="full",
    )
    assert torch.isfinite(loss)


def test_forward_rejects_unknown_mode():
    d1, d2, main, mask = _batch(1)
    with pytest.raises(ValueError):
        ECSR()(d1, d2, main, mask, None, mode="weight")
