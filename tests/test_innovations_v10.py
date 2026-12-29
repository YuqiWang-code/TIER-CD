"""Run10 deployment equivalence, gradients and hand-calculated regional/edge losses."""

from io import BytesIO

import pytest
import torch

from models.build import build_deploy_model, build_model, load_deploy_model, load_model
from models.data.dataset import MEAN, STD
from models.innovations.common import InnovationStats
from models.innovations.ecsr_v10 import E10_FIELDS, ecsr_loss, flat_masks, summarize_e10_stats
from models.innovations.ictpd_v10 import (
    I10_FIELDS, block_mean, evidence_loss, make_views, photometric, region_masks,
    summarize_i10_stats, triplet_scores,
)
from models.model import LocalCorrespondence, count_parameters, zero_mean_detail


ALL = dict(architecture="C10", tfm_mode="diff_mean", ictpd_mode="v10_full", ecsr_mode="v10_full")


@pytest.fixture(scope="module", autouse=True)
def deterministic_cpu():
    previous = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(previous)


@torch.no_grad()
def test_c10_preserves_c1_initialization_and_nonzero_deploy():
    torch.manual_seed(42)
    c1 = build_model({"tfm_mode": "diff_mean"}, pretrained=False).eval()
    rng = torch.random.get_rng_state()
    torch.manual_seed(42)
    full = build_model(ALL, pretrained=False).eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert count_parameters(c1) == 2894018
    assert count_parameters(full) == 2925610
    branches = (full.match8, full.match16, full.context, full.detail)
    assert [count_parameters(m) for m in branches] == [3680, 8976, 16352, 2584]
    assert all(branch.out.weight.count_nonzero() == 0 for branch in branches)
    for key, value in c1.state_dict().items():
        assert torch.equal(value, full.state_dict()[key]), key
    t1, t2 = torch.randn(2, 1, 3, 64, 64)
    assert torch.equal(full(t1, t2), c1(t1, t2))

    for branch in branches:
        branch.out.weight.normal_(std=0.05)
    main, b, r = full.forward_c10(t1, t2)
    assert r.abs().max() > 0.001
    assert torch.equal(main, full(t2, t1))
    torch.testing.assert_close(main[:, 1] - main[:, 0], b + r)
    assert block_mean(r).abs().max() < 1e-6
    torch.testing.assert_close(block_mean(main[:, 1] - main[:, 0]), block_mean(b))
    checkpoint = BytesIO()
    torch.save({"args": ALL, "model": full.state_dict()}, checkpoint)
    checkpoint.seek(0)
    restored, _ = load_model(checkpoint, device="cpu")
    checkpoint.seek(0)
    deploy, _ = load_deploy_model(checkpoint, device="cpu")
    assert restored.architecture == deploy.architecture == "C10"
    assert deploy.ictpd_mode == deploy.ecsr_mode == "off"
    assert set(deploy.state_dict()) == set(full.state_dict())
    assert torch.equal(main, restored.eval()(t1, t2))
    assert torch.equal(main, deploy.eval()(t1, t2))


def test_local_matches_include_diagonals_ignore_padding_and_do_not_wrap():
    # Orthogonal center vectors. Only the forward match finds its counterpart.
    x = torch.zeros(1, 2, 3, 4)
    y = torch.zeros_like(x)
    x[:, 0] = 2
    y[:, 1] = 3
    y[0, :, 1, 1] = torch.tensor([4., 0.])
    evidence = LocalCorrespondence.scores(x, y)
    torch.testing.assert_close(evidence[0, :, 0, 0], torch.tensor([0., .5, .5, 1.]))
    torch.testing.assert_close(evidence[0, :, 1, 1], torch.tensor([1., 1., 0., 0.]))
    assert not evidence[0, :, 0, -1].any()
    assert torch.equal(evidence, LocalCorrespondence.scores(y, x))
    opposite = LocalCorrespondence.scores(x, -x)
    assert (opposite[:, :2] == -1).all() and not opposite[:, 2:].any()


def test_local_matches_stay_finite_at_zero_and_train_both_projections():
    x = torch.zeros(1, 4, 4, 4, dtype=torch.bfloat16, requires_grad=True)
    y = torch.ones_like(x)
    scores = LocalCorrespondence.scores(x, y)
    assert scores.dtype == torch.float32 and not scores.any()
    scores.sum().backward()
    assert torch.isfinite(x.grad).all()
    model = build_deploy_model(ALL).train()
    with torch.no_grad():
        for branch in (model.match8, model.match16, model.context):
            branch.out.weight.normal_(std=.03)
    a, b = torch.randn(2, 2, 3, 64, 64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, margin, _ = model.forward_c10(a, b)
    margin.square().mean().backward()
    for branch in (model.match8, model.match16, model.context):
        for param in branch.parameters():
            assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


@pytest.mark.parametrize("cfg", [
    dict(architecture="C1", ictpd_mode="v10_full"),
    dict(architecture="C10", ecsr_mode="v9_full"),
    dict(architecture="C10", tfm_mode="concat"),
    dict(architecture="C10", router_mode="v3"),
])
def test_c10_requires_symmetric_graph_and_matching_losses(cfg):
    with pytest.raises(ValueError):
        build_model(cfg, pretrained=False)


def test_detail_projection_is_invariant_to_block_offsets():
    h = torch.randn(2, 8, 12, requires_grad=True)
    offsets = torch.randn(2, 2, 1, 3, 1).expand(-1, -1, 4, -1, 4).reshape_as(h)
    r = zero_mean_detail(h)
    torch.testing.assert_close(r, zero_mean_detail(h + offsets))
    torch.testing.assert_close(zero_mean_detail(offsets), torch.zeros_like(h), atol=1e-6, rtol=0)
    (r * torch.randn_like(r)).sum().backward()
    assert block_mean(h.grad).abs().max() < 1e-6


def test_i10_region_coverage_ignore_and_four_pixel_halo():
    mask = torch.zeros(4, 8, 16, dtype=torch.long)
    mask[0, :3, :4] = 1
    mask[1] = mask[0]
    mask[1, 0, 0] = 0
    mask[2, 0, 0] = 1
    mask[3, 6, 15] = 255
    pos, neg = region_masks(mask)
    assert pos.sum() == 1 and pos[0, 0, 0]
    assert torch.equal(neg[0], torch.tensor([[False, False, True, True]] * 2))
    assert not neg[2, 1, 1] and neg[2, 1, 2]
    assert neg[3].sum() == 7 and not neg[3, 1, 3]
    mask[0, 3, 0] = 255
    assert not region_masks(mask)[0].any()


def test_i10_weak_view_gap_and_empty_class_shares():
    s, sp, n = (torch.tensor([v], requires_grad=True) for v in (1.6, 0.7, 0.4))
    yes, no = torch.tensor([True]), torch.tensor([False])
    loss, stats = evidence_loss(s, sp, n, yes, no)
    assert loss.item() == pytest.approx((0.3 + 1.7 + 0.5 * 1.4) / 4)
    loss.backward()
    assert s.grad.item() == 0 and sp.grad.item() == -0.5
    assert n.grad.item() == 0.125  # L0 only. The gap uses stop-gradient.
    assert stats["i10_gap_hit_n"] == 0
    s, sp, n = (torch.tensor([-3.], requires_grad=True) for _ in range(3))
    loss, _ = evidence_loss(s, sp, n, yes, no)
    loss.backward()
    assert s.grad.item() < 0 and sp.grad.item() < 0 and n.grad.item() == 0
    s, sp, n = (torch.tensor([v], requires_grad=True) for v in (-2., 1., -1.))
    loss, _ = evidence_loss(s, sp, n, no, yes)
    loss.backward()
    assert loss.item() == 0.5 and s.grad.item() == 0 and sp.grad.item() == 0.25
    empty, _ = evidence_loss(s, sp, n, no, no)
    assert empty.item() == 0 and empty.requires_grad
    assert not any(g.any() for g in torch.autograd.grad(empty, (s, sp, n)))


def test_i10_photometry_in_rgb_and_independent_sampling():
    mean, std = [torch.as_tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD)]
    rgb = torch.tensor([0., 0.5, 1.]).reshape(1, 3, 1, 1)
    ap, stats = photometric((rgb - mean) / std, 1.10, 0.04)
    expected = torch.tensor([0.04, 0.59, 1.]).reshape_as(rgb)
    torch.testing.assert_close(ap * std + mean, expected)
    assert stats["i10_clip_fraction"].item() == pytest.approx(1 / 3)
    assert stats["i10_perturbation"].item() == pytest.approx(0.13 / 3)
    t1, t2 = torch.randn(2, 16, 3, 8, 8)
    rng = torch.random.get_rng_state()
    a, b, ap, ids, _ = make_views(t1, t2, torch.Generator().manual_seed(42), count=4)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert ids.unique().numel() == 4
    assert torch.equal(a + b, t1[ids] + t2[ids])
    assert not torch.equal(a, ap)
    assert torch.equal(ap, make_views(t1, t2, torch.Generator().manual_seed(42), count=4)[2])
    assert torch.equal(make_views(t1, t2, torch.Generator())[3], torch.arange(16))


def test_e10_per_image_edges_crossing_cells_and_side_correction():
    mask = torch.zeros(3, 8, 8, dtype=torch.long)
    mask[0, :, :4] = 1
    mask[1, 1, 1] = 1
    b = torch.zeros_like(mask, dtype=torch.float32)
    b[0, :, :4] = 3
    b[0, :, 4:] = 0.5
    r = torch.zeros_like(b, requires_grad=True)
    loss, stats = ecsr_loss(b.requires_grad_(), r, mask)
    assert stats["e10_edges_n"] == 12 and stats["e10_cross_edges_n"] == 8
    assert stats["e10_images_n"] == 2
    assert stats["e10_loss_pair"] == 1
    assert stats["e10_loss_side"] == 0.875
    assert loss.item() == 0.9375
    loss.backward()
    assert b.grad is None
    assert (r.grad[0, :, 4] > 0).all() and not r.grad[0, :, :4].any()
    assert r.grad[1, 1, 1] < 0 and r.grad[1, 0, 1] > 0 and not r.grad[2].any()
    mask[1, 0, 1] = 255
    assert ecsr_loss(b, r, mask)[1]["e10_edges_n"] == 11
    pos, neg = flat_masks(mask)
    assert pos[0].sum() == 24 and neg[0].sum() == 24
    assert not pos[1].any() and not neg[1, :4, :4].any()


@pytest.mark.parametrize("label", [0, 1, 255])
def test_e10_flat_only_and_all_ignore(label):
    mask = torch.full((1, 4, 4), label)
    b = torch.randn(1, 4, 4)
    r = torch.tensor([1., -1.] * 8).reshape_as(b).requires_grad_()
    loss, stats = ecsr_loss(b, r, mask)
    assert stats["e10_edges_n"] == stats["e10_images_n"] == 0
    assert stats["e10_flat_pos_n"] == (16 if label == 1 else 0)
    assert stats["e10_flat_neg_n"] == (16 if label == 0 else 0)
    assert loss.item() == pytest.approx(0. if label == 255 else 0.05)
    loss.backward()
    assert torch.isfinite(r.grad).all()
    assert r.grad.abs().sum().item() == pytest.approx(0. if label == 255 else 0.05)


def test_i10_reuses_encoder_and_matches_separate_eval_pairs():
    model = build_deploy_model(ALL).eval()
    a, b, ap = torch.randn(3, 2, 3, 64, 64)
    batches = []
    handle = model.encoder.register_forward_hook(lambda m, x, out: batches.append(len(x[0])))
    scores = triplet_scores(model, a, b, ap)
    handle.remove()
    assert batches == [6]
    for s, (left, right) in zip(scores, ((a, b), (ap, b), (a, ap))):
        torch.testing.assert_close(s, block_mean(model.forward_c10(left, right)[1]))


def test_c10_bf16_auxiliary_gradient_routing_bn_and_statistics():
    torch.manual_seed(42)
    model = build_model(ALL, pretrained=False).train()
    baseline = build_deploy_model(ALL).train()
    with torch.no_grad():
        model.context.out.weight.normal_(std=0.01)
        model.detail.out.weight.normal_(std=0.01)
    baseline.load_state_dict(model.state_dict(), strict=True)
    t1, t2 = torch.randn(2, 4, 3, 64, 64)
    mask = torch.zeros(4, 64, 64, dtype=torch.long)
    mask[:, :32] = 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        main_b, inactive = baseline(t1, t2, innovation_active=False)
        rng = torch.random.get_rng_state()
        main, aux = model(t1, t2, mask, {"ictpd_view": torch.Generator().manual_seed(9)})
    assert torch.equal(rng, torch.random.get_rng_state())
    assert torch.equal(main_b, main) and not inactive["innovation_losses"]
    assert main.dtype == aux["b"].dtype == aux["r"].dtype == torch.float32
    assert all(m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    for key, value in baseline.named_buffers():
        assert torch.equal(value, model.get_buffer(key)), key
    params = dict(model.named_parameters())
    for name, loss in aux["innovation_losses"].items():
        assert loss.dtype == torch.float32
        grads = torch.autograd.grad(loss, tuple(params.values()), retain_graph=True, allow_unused=True)
        direct = {k for k, g in zip(params, grads) if g is not None and g.abs().sum() > 0}
        if name == "ictpd":
            assert "head.weight" in direct and any(k.startswith("encoder.") for k in direct)
            assert not any(k.startswith("detail.") for k in direct)
        else:
            assert "detail.out.weight" in direct and all(k.startswith("detail.") for k in direct)
    loss = main.square().mean() + 0.02 * sum(aux["innovation_losses"].values())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    stats = InnovationStats()
    stats.update(aux["innovation_stats"])
    out = {**summarize_i10_stats(stats), **summarize_e10_stats(stats)}
    assert set(out) == set(I10_FIELDS) | set(E10_FIELDS)
    assert out["i10_pos_n"] > 0 and out["i10_neg_n"] > 0
    assert out["e10_cross_fraction"] == 1
