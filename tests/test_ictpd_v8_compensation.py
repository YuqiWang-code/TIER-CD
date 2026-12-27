"""Run8 residual evidence normalization, directional balance and margin gradients."""

import math

import pytest
import torch

from models.innovations.ictpd_v8 import ICTPDV8


def _student(model, m, mask, c, v, selected):
    main = torch.stack((torch.zeros_like(m), m), dim=1)
    evidence = {"scales": [dict(C=c[:, None], V=v[:, None], N=torch.zeros_like(c[:, None]), active=True)]}
    return model.student_loss(main, mask, evidence, selected=selected)


def test_residual_floor_counts_all_unselected_errors_including_no_support():
    model = ICTPDV8()
    mask = torch.zeros(1, 4, 4, dtype=torch.long)
    m = torch.full_like(mask, math.log(3), dtype=torch.float, requires_grad=True)
    c, v = torch.zeros_like(m), torch.zeros_like(m)
    c[:, :2] = 0.1
    selected = torch.zeros(1, 4, 4, 4, dtype=torch.bool)
    selected[:, 3, 0] = True
    loss, stats = _student(model, m, mask, c, v, selected)
    assert stats["i8_fn_empty_batch_fraction"] == 1 and stats["i8_fn_depleted_batch_fraction"] == 0
    assert stats["i8_fp_empty_batch_fraction"] == stats["i8_fp_depleted_batch_fraction"] == 0
    assert stats["i8_fp_remaining_px_n"] == 12
    assert stats["i8_fp_remaining_n"] == 4
    assert stats["i8_fp_z_before"] == 4
    assert stats["i8_fp_z"] == 3
    assert stats["i8_fp_uncompensated_margin_grad_sum"].item() == pytest.approx(0.4 * 0.75 / 16)
    assert stats["i8_fp_margin_grad_sum"].item() == pytest.approx(0.4 * 0.75 / 12)
    loss.backward()
    assert torch.count_nonzero(m.grad) == 4
    torch.testing.assert_close(m.grad[:, 1], torch.full((1, 4), 0.1 * 0.75 / 12))

    # Removing the final supported errors cannot transfer weight to the remaining zeros.
    m.grad = None
    selected[:, 3, 1] = True
    loss, stats = _student(model, m, mask, c, v, selected)
    assert stats["i8_fp_remaining_px_n"] == 8 and stats["i8_fp_remaining_n"] == 0
    assert stats["i8_fp_z"] == 2 and stats["i8_fp_eta"] == 0
    assert stats["i8_fp_empty_batch_fraction"] == stats["i8_fp_depleted_batch_fraction"] == 1
    loss.backward()
    assert loss.item() == 0 and not m.grad.any()


def test_compensation_rebalances_both_directions_after_the_stronger_side_switches():
    model = ICTPDV8()
    mask = torch.zeros(2, 4, 5, dtype=torch.long)
    mask[0] = 1
    m = torch.zeros_like(mask, dtype=torch.float)
    m[1, 0, 0] = math.log(3)
    m.requires_grad_()
    c, v = (mask == 0).float() * 0.4, (mask == 1).float()
    selected = torch.zeros(2, 4, 4, 5, dtype=torch.bool)
    single, first = _student(model, m, mask, c, v, None)
    empty, second = _student(model, m, mask, c, v, selected)
    torch.testing.assert_close(single, empty, rtol=0, atol=0)
    for g in ("fn", "fp"):
        assert first[f"i8_{g}_z_before"] == second[f"i8_{g}_z"]
        assert first[f"i8_{g}_margin_grad_sum"] == second[f"i8_{g}_margin_grad_sum"]

    selected[0, 0, 1, 1:4] = True
    loss, stats = _student(model, m, mask, c, v, selected)
    assert stats["i8_fn_z_before"] == 6 and stats["i8_fn_z"] == 4.5
    assert stats["i8_fp_z_before"] == stats["i8_fp_z"] == 1
    # FN gradient goes from 1/8 to 1/6 before balancing. FP stays at 0.15.
    assert stats["i8_fn_uncompensated_margin_grad_sum"].item() == pytest.approx(1 / 8)
    assert stats["i8_fp_uncompensated_margin_grad_sum"].item() == pytest.approx((1 / 8 + 0.15) / 2)
    loss.backward()
    assert torch.count_nonzero(m.grad) == 4
    assert m.grad[0, 2, 1:4].sum().item() == pytest.approx(-(1 / 6 + 0.15) / 2)
    assert m.grad[1, 0, 0].item() == pytest.approx(0.15)
    for index, g in enumerate(("fn", "fp")):
        torch.testing.assert_close(m.grad[index].abs().sum(), stats[f"i8_{g}_margin_grad_sum"])
