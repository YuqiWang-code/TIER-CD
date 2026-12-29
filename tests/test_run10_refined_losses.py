"""Run10 sparse foreground support and off-boundary protection."""

import pytest
import torch

from models.build import build_model
from models.data.dataset import MEAN, STD
from models.innovations.ecsr_v10 import ecsr_loss, interior_masks, protection_masks, protection_loss
from models.innovations.ictpd_v10 import (
    foreground_mean, ictpd_loss, make_views, region_masks, sample_pairs, sparse_evidence_loss,
)


def test_four_pairs_include_positive_cells_and_thin_foreground():
    mask = torch.zeros(16, 8, 8, dtype=torch.long)
    mask[3, :4, :4] = 1
    mask[5, 2, :] = 1
    mask[7] = 255
    before = torch.random.get_rng_state()
    indices, stats = sample_pairs(mask, 4, torch.Generator().manual_seed(42))
    assert indices[:2].tolist() == [3, 5]
    assert indices.unique().numel() == 4 and stats["i10_sample_n"] == 4
    assert stats["i10_pool_pos_n"] == stats["i10_sample_pos_n"] == 2
    assert stats["i10_pool_no_p_pos_n"] == stats["i10_sample_no_p_pos_n"] == 1
    assert torch.equal(torch.random.get_rng_state(), before)
    mask[3].zero_()
    assert 5 in sample_pairs(mask, 4, torch.Generator().manual_seed(13))[0]
    mask.zero_()
    ids, stats = sample_pairs(mask, 4, torch.Generator().manual_seed(13))
    assert stats["i10_sample_pos_n"] == 0
    assert torch.equal(ids, torch.randperm(16, generator=torch.Generator().manual_seed(13))[:4])


def test_channel_gains_and_smooth_local_shadow_share_the_same_source():
    mean, std = [torch.as_tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD)]
    t1 = ((.5 - mean) / std).expand(16, 3, 32, 32)
    a, other, ap, ids, stats = make_views(t1, t1, torch.Generator().manual_seed(42))
    assert torch.equal(a, other) and torch.equal(ids, torch.arange(16))
    rgb = ap * std + mean
    assert 0 < stats["i10_spectral_delta"] <= .05
    assert (rgb[:, 0] != rgb[:, 1]).any()
    shadow = rgb.amax((2, 3)) - rgb.amin((2, 3)) > 1e-5
    assert 0 < stats["i10_shadow_n"] < 16
    assert shadow.all(1).sum() == stats["i10_shadow_n"]
    assert not shadow.any(1).logical_xor(shadow.all(1)).any()
    assert stats["i10_clip_fraction"] == 0


def test_sparse_averaging_ignores_background_and_ignored_pixels():
    y = torch.zeros(1, 4, 8, dtype=torch.long)
    y[:, 0, 0] = 255
    y[:, 1, :2] = 1
    y[:, :, 4:] = 1
    pos, neg = region_masks(y)
    assert pos.tolist() == [[[False, True]]] and not neg.any()
    margin = torch.full_like(y, -100., dtype=torch.float32)
    margin[:, 1, :2] = torch.tensor([-1., 1.])
    margin.requires_grad_()
    s = foreground_mean(margin, y == 1)
    assert s[0, 0, 0] == 0
    n = torch.full_like(s, .5, requires_grad=True)
    loss, stats = sparse_evidence_loss(s, torch.ones_like(s), n, ~pos)
    assert loss.item() == pytest.approx((1 + 2.5 + .75) / 4)
    assert stats["i10_q_n"] == stats["i10_active_q_n"] == 1
    assert stats["i10_q_gap_hit_n"] == 0
    loss.backward()
    assert margin.grad[0, 1, :2].tolist() == [-.25, -.25]
    assert torch.count_nonzero(margin.grad) == 2
    assert n.grad.tolist() == [[[.125, 0.]]]


def test_sparse_ictpd_uses_one_encoder_call_and_no_detail_path():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cfg = dict(architecture="C10", ictpd_mode="v10_full")
        model = build_model(cfg, pretrained=False).train()
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
        calls = []
        hook = model.encoder.register_forward_hook(lambda module, xs, out: calls.append(len(xs[0])))
        images = torch.randn(2, 6, 3, 64, 64)
        mask = torch.zeros(6, 64, 64, dtype=torch.long)
        mask[3, 1, 1] = 1
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, stats = ictpd_loss(model, *images, mask, torch.Generator().manual_seed(42))
        hook.remove()
        assert calls == [12]
        assert stats["i10_pos_n"] == 0 and stats["i10_neg_n"] > 0
        assert stats["i10_q_n"] == stats["i10_q_pixels_n"] == 1
        assert stats["i10_loss_q"] == .875 and loss.dtype == torch.float32
        assert loss.item() == pytest.approx((1 + .5) / 4 + .25 * .875)
        loss.backward()
        assert model.head.bias.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.detail.parameters())
        mask.fill_(255)
        zero, empty = ictpd_loss(model, *images, mask, torch.Generator().manual_seed(42))
        assert zero.requires_grad and zero == 0 and empty["i10_q_n"] == 0
    finally:
        torch.set_num_threads(threads)


def test_protection_covers_correct_non_boundary_points_including_background_ties():
    y = torch.zeros(2, 8, 8, dtype=torch.long)
    y[0, :, :4] = 1
    y[0, 0, 1] = 255
    b = torch.where(y == 1, .75, -.5)
    b[0, 2, 1], b[0, 2, 6], b[0, 2, 7] = -1, 1, 0
    b[0, 6, 2], b[0, 6, 7] = 2, -2
    b.requires_grad_()
    r = torch.zeros_like(b)
    r[0, 1, 1], r[0, 2, 7] = -.5, .25
    r[0, 6, 2], r[0, 6, 7] = -.9, .9
    r[1] = 2
    r.requires_grad_()
    pos, neg = protection_masks(b, interior_masks(y), torch.tensor([True, False]))
    assert pos.sum() == 22 and neg.sum() == 23
    assert not pos[0, 0, 1] and not pos[0, 2, 1] and not neg[0, 2, 6]
    assert not (pos | neg)[:, :, 3:5].any() and not neg[1].any()
    guard, stats = protection_loss(b, r, pos, neg)
    assert stats["e10_protect_active_n"] == 2
    assert guard.item() == pytest.approx(.5 * (.5 / 22 + .25 / 23))
    guard.backward()
    assert b.grad is None and r.grad[0, 1, 1] < 0 and r.grad[0, 2, 7] > 0
    assert torch.count_nonzero(r.grad) == 2
    total, rows = ecsr_loss(b, r, y)
    assert rows["e10_loss_protect"] == guard
    assert total.item() == pytest.approx(
        .5 * (rows["e10_loss_pair"] + rows["e10_loss_side"]).item()
        + .1 * rows["e10_loss_flat"].item() + .25 * guard.item())
