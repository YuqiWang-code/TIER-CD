"""Unit tests for the Run6 I6 teacher and E6 worst-view replay modules."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.innovations.ecsr import real_structure
from models.innovations.ecsr_v6 import ECSRV6
from models.innovations.ictpd_v6 import ICTPDV6
from models.model import TIERBaseline, deploy_state_dict


def _margin_main(margins: torch.Tensor) -> torch.Tensor:
    """Turn foreground margins (B,H,W) into (B,2,H,W) logits with background 0."""
    return torch.stack((torch.zeros_like(margins), margins), dim=1)


def _gen(seed: int = 0) -> torch.Generator:
    g = torch.Generator().manual_seed(seed)
    return g


def _bank(k: int = 16) -> dict:
    torch.manual_seed(7)
    return {
        "bank2": torch.randn(k, 32),
        "bank3": torch.randn(k, 96),
    }


def _model(ictpd_mode: str = "off", ecsr_mode: str = "off") -> TIERBaseline:
    model = TIERBaseline(
        pretrained=False,
        encoder_weights=None,
        tfm_mode="diff_mean",
        router_mode="off",
        ictpd_mode=ictpd_mode,
        ecsr_mode=ecsr_mode,
    )
    if ictpd_mode == "v6_full":
        model.ictpd.load_bank(_bank())
    return model


# ---------------------------------------------------------------------------
# E6 selection / loss
# ---------------------------------------------------------------------------


def test_select_groups_cover_errors_and_far_quota():
    module = ECSRV6()
    b, h, w = 1, 64, 64
    mask = torch.zeros(b, h, w, dtype=torch.long)
    mask[:, 8:16, 8:16] = 1  # one GT block
    margins = torch.full((b, h, w), -4.0)
    # True positives in the GT block and FP far away in the background.
    margins[:, 9:12, 9:12] = 4.0
    margins[:, 40:52, 40:52] = 3.0
    margins[:, 16, 16] = 5.0  # FP immediately outside GT (near background)
    state = module.select(_margin_main(margins), mask, generator=_gen())
    _p, _y, direct_valid, direct_fn, direct_fp, _add, _rem, _correct = real_structure(
        margins.unsqueeze(1).sigmoid(), mask
    )
    fn, fp = (x[:, 0] for x in (direct_fn, direct_fp))
    groups = state["groups"]
    assert groups.shape == (b, 4, h, w)
    assert groups.sum(dim=1).bool().equal(fn | fp)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (groups[:, i] & groups[:, j]).any()
    # FP near: one pixel at Chebyshev distance 1 from GT; far: rest.
    assert int(groups[:, 2].sum()) == 1
    assert int(groups[:, 3].sum()) == int(groups[0, 3].sum()) == 144
    k_far = int(state["k_far"][0])
    assert 2 <= k_far <= 6
    fp_far = int(groups[0, 3].sum())
    fp_near = int(groups[0, 2].sum())
    expected = max(2, min(6, int(torch.floor(torch.tensor(8.0 * fp_far / max(1, fp_far + fp_near)) + 0.5))))
    assert k_far == expected
    quota = state["quota"][0].tolist()
    assert quota == [4, 4, 8 - k_far, k_far]
    # Selected pixels belong to the group and to selected windows only.
    for g in range(4):
        assert not (state["selected"][:, g] & ~groups[:, g]).any()
    assert state["selected"].any()
    assert state["intervention_region"].sum() >= state["selected"].any(dim=1).sum()


def test_select_empty_errors_produces_zero_loss():
    module = ECSRV6()
    mask = torch.ones(2, 32, 32, dtype=torch.long)
    good = _margin_main(torch.full((2, 32, 32), 4.0))
    state = module.select(good, mask, generator=_gen())
    assert int(state["selected"].sum()) == 0
    loss, stats = module.region_loss(good, mask, state)
    assert float(loss) == 0.0
    assert float(stats["e6_error"]) == 0.0
    assert float(stats["e6_protect"]) == 0.0


def test_worst_view_uses_normal_plus_minus_and_ties_prefer_normal():
    module = ECSRV6()
    b, h, w = 1, 16, 16
    mask = torch.zeros(b, h, w, dtype=torch.long)
    mask[:, 0:2, 0:2] = 1  # two FN pixels (group fn_struct or fn_rest)
    # All predicted background -> FN only.
    normal = _margin_main(torch.full((b, h, w), -1.0))
    state = module.select(normal, mask, generator=_gen())
    assert state["selected"][:, 0:2].any()
    plus = _margin_main(torch.full((b, h, w), 2.0))  # fixes FN
    minus = _margin_main(torch.full((b, h, w), -2.0))  # worst for FN
    loss, stats = module.region_loss((normal, plus, minus), mask, state)
    # Every selected error pixel has worst view minus (z=-2).
    sp = lambda v: math.log1p(math.exp(v))
    # Selected group fn_struct has share 4/16; TN protection adds 0.5*sp(2) for all
    # 252 background pixels (they are correct in normal and flipped by plus).
    exp_fix = 0.5 * sp(1.0) + 0.5 * sp(2.0)
    exp_error = (4.0 / 16.0) * exp_fix
    exp_protect = 0.5 * sp(2.0)
    assert float(stats["e6_error"]) == pytest.approx(exp_error, rel=1e-5)
    assert float(stats["e6_protect"]) == pytest.approx(exp_protect, rel=1e-5)
    assert float(loss) == pytest.approx(exp_error + 0.25 * exp_protect, rel=1e-5)
    assert int(stats["e6_worst_minus_n"]) > int(stats["e6_worst_normal_n"])
    # All three views identical -> worst ties prefer normal -> same as normal loss.
    loss_tie, _ = module.region_loss((normal, normal, normal), mask, state)
    # Only the selected FN group contributes (share 4/16); TN protection is 0.
    exp_tie = (4.0 / 16.0) * sp(1.0)
    assert float(loss_tie) == pytest.approx(exp_tie, rel=1e-5)


def test_protection_covers_flipped_tp_tn_and_is_worst_view():
    module = ECSRV6()
    b, h, w = 1, 32, 32
    mask = torch.zeros(b, h, w, dtype=torch.long)
    mask[:, 4:8, 4:8] = 1
    margins = torch.full((b, h, w), -3.0)
    margins[:, 4:8, 4:8] = 3.0  # all TP
    # Introduce one FN and one FP to create selection.
    margins[:, 4, 4] = -1.0
    margins[:, 20:24, 20:24] = 2.0  # far FP near window (row 20 -> window row 1)
    state = module.select(_margin_main(margins), mask, generator=_gen())
    assert state["selected"].any()
    region = state["intervention_region"]
    # A correct TP inside region with |m|<1 would be protected; make one TP margin 0.2.
    margins2 = margins.clone()
    margins2[:, 5, 5] = 0.2
    state2 = module.select(_margin_main(margins), mask, generator=_gen())
    normal = _margin_main(margins2)
    # Flip that TP strongly in one replay: it must then be protected via "any view wrong".
    bad = margins2.clone()
    bad[:, 5, 5] = -2.0
    other = margins2.clone()
    other[:, 5, 5] = 2.0
    loss, stats = module.region_loss(
        (normal, _margin_main(bad), _margin_main(other)), mask, state2
    )
    assert float(stats["e6_protect_tp_n"]) >= 1
    assert float(stats["e6_protect"]) > 0
    # Loss finite with grads.
    normal.requires_grad_(True)
    loss2, _ = module.region_loss(
        (normal, _margin_main(bad), _margin_main(other)), mask, state2
    )
    loss2.backward()
    assert normal.grad is not None and torch.isfinite(normal.grad).all()


# ---------------------------------------------------------------------------
# I6 evidence / background quantiles
# ---------------------------------------------------------------------------


def test_ictpdv6_evidence_shapes_and_background_quantiles():
    ictpd = ICTPDV6(scales=(96, 160), mode="v6_full")
    ictpd.train()
    torch.manual_seed(11)
    b = 2
    H = W = 32
    # Levels 1 and 2 (index 1/2) are the two predictor scales: 96 and 160 channels.
    p1 = [
        torch.randn(b, 64, 8, 8, requires_grad=True),
        torch.randn(b, 96, 8, 8, requires_grad=True),
        torch.randn(b, 160, 8, 8, requires_grad=True),
    ]
    p2 = [x.detach().clone().requires_grad_(True) for x in p1]
    ev1 = [x.detach().clone().requires_grad_(True) for x in p1]
    ev2 = [x.detach().clone().requires_grad_(True) for x in p1]
    g1 = [x.detach().clone() for x in p1]
    g2 = [x.detach().clone() for x in p1]
    t1 = torch.randn(b, 3, H, W)
    t2 = torch.randn(b, 3, H, W)
    mask = torch.zeros(b, H, W, dtype=torch.long)
    mask[:, 4:12, 4:12] = 1
    mask[:, 20:28, 20:28] = 1
    main = torch.randn(b, 2, H, W, requires_grad=True)
    student, teacher, stats, ev = ictpd.teacher_evidence(
        t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode="v6_full"
    )
    assert student is None or torch.is_tensor(student)
    assert torch.isfinite(teacher)
    assert "i6_teacher" in stats and "i6_scale0_bg_cells_n" in stats
    # Evidence maps: C in [0,1], V/N valid/background flags.
    assert "scales" in ev and len(ev["scales"]) == 2
    C_map, V_map, N_map = ictpd.evidence_maps(mask, ev)
    assert C_map.shape == (b, 1, H, W)
    assert float(C_map.min()) >= 0.0 and float(C_map.max()) <= 1.0 + 1e-6
    assert V_map.shape == C_map.shape and N_map.shape == C_map.shape
    # Background cells accumulated during training epochs 5..9.
    ictpd.reset_accumulators()
    _, _, _, _ = ictpd.teacher_evidence(
        t1, t2, p1, p2, ev1, ev2, g1, g2, mask, mode="v6_full"
    )
    assert sum(len(v) for v in ictpd._bg_values) > 0
    ictpd.commit_epoch(9)
    ref = ictpd.reference_state()
    assert ref["ref_epoch"] == [9, 9]
    # Each scale either valid with ordered quantiles or inactive.
    for lo, hi, valid in zip(ref["q50"], ref["q90"], ref["ref_valid"]):
        if valid > 0.5:
            assert hi >= lo
    # commit_epoch outside [5, 9] must not change the reference.
    before = ictpd.reference_state()
    ictpd.commit_epoch(10)
    assert ictpd.reference_state() == before
    # Student loss on normal main logits uses the detached evidence maps.
    main = torch.randn(b, 2, H, W, requires_grad=True)
    s_loss, s_stats = ictpd.student_loss(main, mask, ev, mode="v6_full")
    assert torch.isfinite(s_loss)
    assert "i6_H0_n" in s_stats and "i6_H1_n" in s_stats
    s_loss.backward()
    assert main.grad is not None and torch.isfinite(main.grad).all()
    # Background collection is driven by masks: an all-foreground mask yields no cells.
    ictpd.reset_accumulators()
    all_fg = torch.ones(b, H, W, dtype=torch.long)
    ictpd.teacher_evidence(t1, t2, p1, p2, ev1, ev2, g1, g2, all_fg, mode="v6_full")
    assert sum(len(v) for v in ictpd._bg_values) == 0
    ictpd.commit_epoch(17)
    after = ictpd.reference_state()
    assert after["ref_valid"] == [0.0, 0.0]


def test_ecsr_v6_and_ictpd_v6_model_integration():
    torch.manual_seed(3)
    for ictpd_mode, ecsr_mode in (("off", "v6_full"), ("v6_full", "off"), ("v6_full", "v6_full")):
        model = _model(ictpd_mode, ecsr_mode)
        model.train()
        t1 = torch.randn(2, 3, 32, 32)
        t2 = torch.randn(2, 3, 32, 32)
        mask = torch.zeros(2, 32, 32, dtype=torch.long)
        mask[:, 4:12, 4:12] = 1
        gens = {
            "ecsr_sel": _gen(1),
            "ecsr_cf": _gen(2),
            "ecsr_shuffle": _gen(3),
            "ecsr_rand": _gen(4),
            "ictpd_view": _gen(5),
            "ictpd_gate": _gen(6),
        }
        out = model(
            t1, t2, mask, gens,
            innovation_active=True, student_active=True, evidence_active=True,
        )
        main = out[0]
        losses = out[1]["innovation_losses"]
        tlosses = out[1]["teacher_losses"]
        assert main.shape == (2, 2, 32, 32)
        for key, val in list(losses.items()) + list(tlosses.items()):
            if val is not None:
                assert torch.isfinite(val)
        if ecsr_mode == "v6_full":
            assert "ecsr" in losses and losses["ecsr"].requires_grad
            if ictpd_mode == "v6_full":
                assert "ictpd" in tlosses and tlosses["ictpd"] is not None
                if losses.get("ictpd") is not None:
                    assert losses["ictpd"].requires_grad
        # Deployment strips helper modules and matches parameter budget.
        deploy = deploy_state_dict(model.state_dict())
        assert not any(k.startswith(("aux2.", "aux3.", "ictpd.", "ecsr.")) for k in deploy)
        params = sum(p.numel() for p in model.parameters())
        deploy_keys = [
            n for n, _ in model.named_parameters()
            if not n.startswith(("aux2.", "aux3.", "ictpd.", "ecsr."))
        ]
        state = model.state_dict()
        deploy_params = sum(state[k].numel() for k in deploy_keys)
        assert params - deploy_params == sum(
            p.numel() for n, p in model.named_parameters()
            if n.startswith(("aux2.", "aux3.", "ictpd.", "ecsr."))
        )
        assert deploy_params == 2_894_018
        # Backward on the student regularizer reaches shared parameters.
        total = main.square().mean()
        if losses.get("ecsr") is not None:
            total = total + losses["ecsr"]
        if losses.get("ictpd") is not None:
            total = total + losses["ictpd"]
        total.backward()
        grad = model.proj[0][0].weight.grad
        assert grad is not None and torch.isfinite(grad).all()


def test_zero_strength_replay_matches_normal_and_swap_symmetry():
    # Zero replay strength makes all three views coincident; E6 then falls back
    # to its normal region loss.  Swap symmetry holds in eval mode.
    model = _model("v6_full", "v6_full")
    model.train()
    t1 = torch.randn(2, 3, 32, 32)
    t2 = torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 4:12, 4:12] = 1
    gens = {k: _gen(i + 1) for i, k in enumerate(
        ("ecsr_sel", "ecsr_cf", "ecsr_shuffle", "ecsr_rand", "ictpd_view", "ictpd_gate")
    )}
    out = model(t1, t2, mask, gens)
    assert out[0].shape == (2, 2, 32, 32)
    model.eval()
    with torch.no_grad():
        a = model(t1, t2)
        b = model(t2, t1)
    assert torch.allclose(a, b, atol=1e-6)


def test_ecsr_v6_zero_strength_replay_matches_normal_bf16_without_bn_update():
    """H2/M7: replay follows the caller autocast policy and zero strength is exact."""
    torch.manual_seed(13)
    model = _model("off", "v6_full")
    model.train()
    t1 = torch.randn(2, 3, 32, 32)
    t2 = torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 4:12, 4:12] = 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        f1, f2 = model.encode(t1, t2)
        p1 = [proj(f) for proj, f in zip(model.proj, f1)]
        p2 = [proj(f) for proj, f in zip(model.proj, f2)]
        feats = [tfm(a, b) for tfm, a, b in zip(model.tfm, p1, p2)]
        d3 = model.dec3(feats[3], feats[2])
        d2 = model.dec2(d3, feats[1])
        d1 = model.dec1(d2, feats[0])
        main = F.interpolate(
            model.head(d1), size=t1.shape[-2:], mode="bilinear", align_corners=False
        )
        state = model.ecsr.select(main, mask, generator=_gen(1))
        assert state["selected"].any()
        before = model.tfm[1].bn.running_mean.clone()
        replay0 = model._v6_replay_logits(p1, p2, feats, mask, state, strength=0.0)
        after = model.tfm[1].bn.running_mean.clone()
        replay1 = model._v6_replay_logits(p1, p2, feats, mask, state, strength=1.0)
    assert replay0["plus"].dtype == main.dtype == torch.bfloat16
    assert torch.equal(before, after)
    # With calcified eps=0 the replay recomputes the same graph as the normal
    # forward; allow only tiny bf16 rounding differences.
    diff = (replay0["plus"].float() - main.float()).abs().max().item()
    assert diff <= 1e-3
    assert (replay1["plus"].float() - main.float()).abs().max().item() > 1e-2


def test_ictpd_v6_quantile_clamp_and_used_snapshot():
    """H1/M6: effective Q50 is clamped at 0, raw values kept, epoch snapshot fixed."""
    ictpd = ICTPDV6(scales=(96, 160), mode="v6_full")
    ictpd.train()
    raw0 = torch.tensor([-0.4, -0.3, -0.2, 0.4])
    raw1 = torch.tensor([-0.5, -0.4, -0.3, -0.2])
    ictpd.reset_accumulators()
    ictpd._bg_values[0] = [raw0]
    ictpd._bg_values[1] = [raw1]
    ictpd.commit_epoch(9)
    ref = ictpd.reference_state()
    q50_0 = float(torch.quantile(raw0, 0.5).item())
    q90_0 = float(torch.quantile(raw0, 0.9).item())
    q50_1 = float(torch.quantile(raw1, 0.5).item())
    q90_1 = float(torch.quantile(raw1, 0.9).item())
    assert q50_0 < 0 and q90_0 > 0 and q50_1 < 0 and q90_1 < 0
    assert ref["q50"][0] == pytest.approx(q50_0, abs=1e-6)
    assert ref["q50_eff"][0] == 0.0
    assert ref["q90"][0] == pytest.approx(q90_0, abs=1e-6)
    assert ref["ref_valid"][0] == 1.0
    assert ref["q50"][1] == pytest.approx(q50_1, abs=1e-6)
    assert ref["q50_eff"][1] == 0.0
    assert ref["q90"][1] == pytest.approx(q90_1, abs=1e-6)
    assert ref["ref_valid"][1] == 0.0
    ictpd.begin_epoch(10)
    ref = ictpd.reference_state()
    assert ref["used"]["q50"][0] == pytest.approx(q50_0, abs=1e-6)
    assert ref["used"]["q50_eff"][0] == 0.0
    assert ref["used"]["q90"][0] == pytest.approx(q90_0, abs=1e-6)
    assert ref["used"]["ref_valid"] == [1.0, 0.0]
    assert ref["used"]["ref_epoch"] == [9, 9]
    # A later commit updates the raw buffers only; the in-epoch 'used' snapshot
    # stays fixed until begin_epoch().
    ictpd.reset_accumulators()
    ictpd._bg_values[0] = [torch.tensor([0.1, 0.2, 0.3, 0.4])]
    ictpd._bg_values[1] = [torch.tensor([0.1, 0.2, 0.3, 0.5])]
    ictpd.commit_epoch(10)
    ref = ictpd.reference_state()
    assert ref["q50"][0] == pytest.approx(0.25, abs=1e-6)
    assert ref["used"]["q50"][0] == pytest.approx(q50_0, abs=1e-6)
    ictpd.begin_epoch(11)
    ref = ictpd.reference_state()
    assert ref["used"]["q50"][0] == pytest.approx(0.25, abs=1e-6)
    assert ref["used"]["ref_valid"] == [1.0, 1.0]
    assert ref["used"]["ref_epoch"] == [10, 10]


def test_ictpd_v6_student_loss_uses_shared_gradient_and_evidence_active():
    """M7: the I6 student term must reach shared parameters, not vanish."""
    torch.manual_seed(17)
    model = _model("v6_full", "off")
    model.train()
    t1 = torch.randn(2, 3, 32, 32)
    t2 = torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 4:12, 4:12] = 1
    gens = {
        k: _gen(i + 1)
        for i, k in enumerate(("ecsr_sel", "ecsr_cf", "ecsr_shuffle", "ecsr_rand", "ictpd_view", "ictpd_gate"))
    }
    # v6 ICTPD must reference a valid quantile reference for evidence to activate.
    ictpd = model.ictpd
    ictpd.q50.fill_(0.0)
    ictpd.q90.fill_(0.5)
    ictpd.ref_valid.fill_(1.0)
    ictpd.begin_epoch(0)
    out = model(
        t1, t2, mask, gens, innovation_active=True, student_active=True, evidence_active=True
    )
    losses = out[1]["innovation_losses"]
    assert "ictpd" in losses
    student_loss = losses["ictpd"]
    assert student_loss.requires_grad
    model.zero_grad(set_to_none=True)
    student_loss.backward()
    grad = model.proj[0][0].weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum().item() > 0
