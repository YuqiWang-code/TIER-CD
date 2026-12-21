"""CPU tests for Run5 innovation modules: ECSR v5 (region + interventions) and ICTPD v5."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.innovations.common import pulse_schedule
from models.innovations.ecsr_v5 import (
    GROUP_NAMES,
    INTERVENTION_STRENGTH,
    MAX_WINDOWS,
    MODES,
    PROTECT_RADIUS,
    PROTECT_WEIGHT,
    WINDOW_SIZE,
    ECSRV5,
    windows_to_feature,
)
from models.innovations.ictpd_v5 import (
    ALGORITHM_VERSION,
    ICTPDV5,
    MODES as ICTPD_V5_MODES,
    needs_bank,
    percentile_rank,
)
from models.model import TIERBaseline, deploy_state_dict, AUX_PREFIXES


# --------------------------------------------------------------------------- helpers


def margin_main(margin: torch.Tensor) -> torch.Tensor:
    """Build (B, 2, H, W) logits whose logit1 - logit0 equals ``margin``."""
    z = torch.zeros_like(margin)
    return torch.stack((z - 0.5 * margin, z + 0.5 * margin), dim=1)


def make_mask(y: torch.Tensor, ignore: torch.Tensor | None = None) -> torch.Tensor:
    mask = torch.zeros_like(y, dtype=torch.long)
    mask[y] = 1
    if ignore is not None:
        mask[ignore] = 255
    return mask


def select_state(ecsr: ECSRV5, main: torch.Tensor, mask: torch.Tensor, mode: str, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    rgen = torch.Generator().manual_seed(seed + 1000)
    return ecsr.select(main, mask, mode=mode, generator=gen, random_generator=rgen)


# --------------------------------------------------------------------------- selection


def test_group_partition_windows_and_protection():
    ecsr = ECSRV5("v5_region")
    h = w = 64
    margin = torch.full((1, h, w), -5.0)
    y = torch.zeros(1, h, w, dtype=torch.bool)
    # One 2x2 FN block (window count 4) plus four isolated FN pixels -> five structural
    # FN windows, only four of which may be selected.
    y[:, 8:10, 8:10] = True
    margin[:, 8:10, 8:10] = -2.0
    fn_px = [(8, 24), (24, 8), (24, 40), (40, 40)]
    for r, c in fn_px:
        y[:, r, c] = True
        margin[:, r, c] = -2.0
    # Large FN block in one window -> non-structural FN (rest).
    y[:, 40:47, 0:7] = True
    margin[:, 40:47, 0:7] = -3.0
    # Two isolated FP pixels (structural FP).
    for r, c in [(8, 56), (24, 56)]:
        margin[:, r, c] = 2.0
    # Large FP block -> non-structural FP.
    margin[:, 40:47, 24:31] = 3.0
    # Ignore region with arbitrary margin.
    ignore = torch.zeros(1, h, w, dtype=torch.bool)
    ignore[:, 0:8, 40:48] = True
    # Correct background near the (0,0) FN block with |margin| < 1 -> protect_bg.
    ring = torch.zeros(1, h, w, dtype=torch.bool)
    ring[:, 4:14, 4:14] = True
    ring &= ~y
    margin[ring] = -0.5
    mask = make_mask(y, ignore)
    main = margin_main(margin)

    state = select_state(ecsr, main, mask, "v5_region")
    groups = state["groups"]
    valid = mask.reshape(-1) != 255
    y_true = (mask == 1).reshape(-1)
    margin_true = margin.reshape(-1)
    fn_ref = valid & y_true & (margin_true <= 0)
    fp_ref = valid & ~y_true & (margin_true > 0)

    flat = groups.reshape(1, 4, -1)
    # Pairwise disjoint.
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (flat[:, i] & flat[:, j]).any()
    # Union equals all valid errors and covers both FN/FP groups.
    assert torch.equal(flat.any(dim=1)[0], fn_ref | fp_ref)
    assert torch.equal(flat[:, 0:2].any(dim=1)[0], fn_ref)
    assert torch.equal(flat[:, 2:4].any(dim=1)[0], fp_ref)
    # All four groups non-empty in this construction.
    assert all(int(groups[:, gi].sum()) > 0 for gi in range(4))

    # Ignore pixels never selected/grouped.
    ig_flat = ignore.reshape(-1)
    assert not (flat & ig_flat.unsqueeze(0).unsqueeze(1)).any()

    # At most MAX_WINDOWS selected per (image, group), and only non-empty windows.
    win_sel = state["win_sel"]
    assert int(win_sel[:, 0].sum()) == MAX_WINDOWS
    assert int(win_sel[:, :, 4:, :].sum()) == 0
    for gi in range(4):
        sel_px = state["selected"][:, gi]
        assert torch.equal(sel_px, groups[:, gi] & sel_px)
    # Top-k: the smallest selected window count is not below any unselected window count.
    counts = state["counts"][0, 0]
    selected_counts = counts[state["win_sel"][0, 0]]
    unselected_counts = counts[~state["win_sel"][0, 0]]
    assert int(selected_counts.min()) >= int(unselected_counts.max())

    # Protection neighborhood: radius 4 (Chebyshev / 9x9) around selected FN/FP pixels,
    # limited to currently-correct pixels with |margin| < 1.
    assert PROTECT_RADIUS == 4
    assert int(state["protect_bg"].sum()) == 96
    assert int(state["protect_fg"].sum()) == 0
    assert not (state["protect_bg"] & state["protect_fg"]).any()
    assert not (state["protect_bg"] & state["y"]).any()
    assert not (state["protect_fg"] & ~state["y"]).any()


def test_selection_determinism_and_random_control():
    ecsr = ECSRV5("v5_region")
    margin = torch.full((1, 64, 64), -4.0)
    y = torch.zeros(1, 64, 64, dtype=torch.bool)
    # Equal-count windows to force deterministic tie-breaking by the seeded generator.
    for r, c in [(2, 2), (2, 20), (20, 2), (20, 20), (40, 40)]:
        y[:, r, c] = True
        margin[:, r, c] = -2.0
    mask = make_mask(y)
    main = margin_main(margin)
    s0 = select_state(ecsr, main, mask, "v5_region", seed=7)
    s1 = select_state(ecsr, main, mask, "v5_region", seed=7)
    assert torch.equal(s0["selected"], s1["selected"])
    assert torch.equal(s0["win_sel"], s1["win_sel"])
    assert torch.equal(s0["intervention_win"], s1["intervention_win"])

    sr = select_state(ecsr, main, mask, "v5_random", seed=7)
    assert torch.equal(sr["selected"], s0["selected"])
    assert int(sr["intervention_win"].sum()) == int(s0["intervention_win"].sum())
    # Random placement should not coincide with the deterministic error windows here.
    assert not torch.equal(sr["intervention_win"], s0["intervention_win"])


# --------------------------------------------------------------------------- region loss


def test_region_loss_exact_with_protection():
    ecsr = ECSRV5("v5_region")
    margin = torch.full((1, 16, 16), -0.5)
    y = torch.zeros(1, 16, 16, dtype=torch.bool)
    y[:, 8, 8] = True
    margin[:, 8, 8] = -2.0
    mask = make_mask(y)
    main = margin_main(margin)
    state = select_state(ecsr, main, mask, "v5_region")
    assert int(state["protect_bg"].sum()) == 80
    loss, stats = ecsr.region_loss(main, mask, state)
    l_err = F.softplus(torch.tensor(2.0))
    l_prot = F.softplus(torch.tensor(-0.5))
    # Fixed equal-weight slots: one of four error groups is populated
    # (1/2 for the direction, 1/2 within the direction) and only the
    # correct-background protection side is populated (1/2).
    expected = l_err / 4.0 + PROTECT_WEIGHT * (l_prot / 2.0)
    assert torch.allclose(loss, expected, atol=1e-6)
    assert torch.allclose(stats["e5_error"], l_err / 4.0, atol=1e-6)
    assert torch.allclose(stats["e5_protect"], l_prot / 2.0, atol=1e-6)
    assert torch.allclose(stats["e5_area"], expected, atol=1e-6)

    # v5_noprotect: same selection but no protection term.
    ecsr_np = ECSRV5("v5_noprotect")
    state_np = select_state(ecsr_np, main, mask, "v5_noprotect")
    loss_np, stats_np = ecsr_np.region_loss(main, mask, state_np)
    assert torch.allclose(loss_np, l_err / 4.0, atol=1e-6)
    assert float(stats_np["e5_protect"]) == 0.0

    # FP protection: center is FP, neighbours are correct foreground.
    y2 = torch.zeros(1, 16, 16, dtype=torch.bool)
    margin2 = torch.full((1, 16, 16), -5.0)
    # Correct foreground block rows/cols 2..13 with margin +0.5, one FP at its centre.
    y2[:, 2:14, 2:14] = True
    margin2[:, 2:14, 2:14] = 0.5
    y2[:, 8, 8] = False
    margin2[:, 8, 8] = 2.0
    mask2 = make_mask(y2)
    main2 = margin_main(margin2)
    st2 = select_state(ecsr, main2, mask2, "v5_region")
    assert int(st2["protect_fg"].sum()) == 80
    loss2, _ = ecsr.region_loss(main2, mask2, st2)
    expected2 = l_err / 4.0 + PROTECT_WEIGHT * (l_prot / 2.0)
    assert torch.allclose(loss2, expected2, atol=1e-6)


def test_region_loss_window_normalization_and_empty_groups():
    ecsr = ECSRV5("v5_noprotect")
    # Two isolated FN pixels in two different windows: equal per-window loss.
    margin = torch.full((1, 32, 32), -6.0)
    y = torch.zeros(1, 32, 32, dtype=torch.bool)
    y[:, 2, 2] = True
    y[:, 18, 2] = True
    margin[:, 2, 2] = -2.0
    margin[:, 18, 2] = -2.0
    mask = make_mask(y)
    main = margin_main(margin)
    state = select_state(ecsr, main, mask, "v5_noprotect")
    loss, _ = ecsr.region_loss(main, mask, state)
    # Both pixels belong to the FN "remaining error" group: the four
    # fixed slots (FN/FP directions x structural/remaining) each carry
    # equal weight, so this single populated group contributes 1/4.
    assert torch.allclose(loss, F.softplus(torch.tensor(2.0)) / 4.0, atol=1e-6)

    # Constant per-window evidence cannot change the window-normalized loss.
    q = torch.full((1, 32, 32), 0.7)
    loss_q, _ = ecsr.region_loss(main, mask, state, evidence={"q_fn": q, "q_fp": q})
    assert torch.allclose(loss_q, loss, atol=1e-6)

    # Within one window the evidence varies the weighted mean across error pixels.
    margin3 = torch.full((1, 32, 32), -6.0)
    y3 = torch.zeros(1, 32, 32, dtype=torch.bool)
    y3[:, 4, 4] = True
    y3[:, 4, 5] = True
    margin3[:, 4, 4] = -2.0
    margin3[:, 4, 5] = -1.0
    mask3 = make_mask(y3)
    main3 = margin_main(margin3)
    st3 = select_state(ecsr, main3, mask3, "v5_noprotect")
    q3 = torch.zeros(1, 32, 32)
    q3[:, 4, 4] = 0.0
    q3[:, 4, 5] = 0.8
    loss3, stats3 = ecsr.region_loss(main3, mask3, st3, evidence={"q_fn": q3, "q_fp": q3})
    l_a = F.softplus(torch.tensor(2.0))
    l_b = F.softplus(torch.tensor(1.0))
    w_a, w_b = 0.5, 1.3
    expected3 = (w_a * l_a + w_b * l_b) / (w_a + w_b) / 4.0
    assert torch.allclose(loss3, expected3, atol=1e-6)
    assert torch.allclose(stats3["e5_q_mean"], torch.tensor((w_a - 0.5 + w_b - 0.5) / 2.0), atol=1e-6)

    # Shuffling evidence within the selected group preserves the per-window weight sum.
    qs = torch.linspace(0.05, 0.95, 32 * 32).view(1, 32, 32)
    loss_qs, stats_qs = ecsr.region_loss(main3, mask3, st3, evidence={"q_fn": qs, "q_fp": qs})
    shuf_gen = torch.Generator().manual_seed(5)
    loss_shuf, stats_shuf = ecsr.region_loss(
        main3, mask3, st3, evidence={"q_fn": qs, "q_fp": qs}, shuffle_generator=shuf_gen
    )
    assert torch.isfinite(loss_shuf)
    assert torch.allclose(stats_shuf["e5_q_mean"], stats_qs["e5_q_mean"], atol=1e-6)
    assert torch.isfinite(loss_qs)

    # No errors at all -> zero loss, still connected to the graph.
    main_ok = margin_main(torch.full((1, 32, 32), -6.0))
    mask_ok = torch.zeros(1, 32, 32, dtype=torch.long)
    main_ok.requires_grad_(True)
    st_ok = select_state(ecsr, main_ok, mask_ok, "v5_noprotect")
    loss_ok, stats_ok = ecsr.region_loss(main_ok, mask_ok, st_ok)
    assert float(loss_ok.detach()) == 0.0
    assert loss_ok.requires_grad
    loss_ok.backward()
    assert torch.equal(main_ok.grad, torch.zeros_like(main_ok))

    # All ignore -> zero loss and no crash.
    mask_ig = torch.full((1, 32, 32), 255, dtype=torch.long)
    st_ig = select_state(ecsr, main, mask_ig, "v5_noprotect")
    loss_ig, _ = ecsr.region_loss(main, mask_ig, st_ig)
    assert float(loss_ig) == 0.0


def test_windows_to_feature_and_diagnose_contract():
    win = torch.zeros(1, 4, 4, dtype=torch.bool)
    win[0, 1, 2] = True
    feat = windows_to_feature(win, (32, 32), torch.float32)
    assert feat.shape == (1, 1, 32, 32)
    assert float(feat.sum()) == 8 * 8
    # Every pixel in the selected 8x8 feature cell is set.
    assert torch.equal(feat[0, 0, 8:16, 16:24], torch.ones(8, 8))
    assert float(feat[0, 0].sum()) == 64.0

    ecsr = ECSRV5("v5_evidence")
    margin = torch.full((1, 32, 32), -4.0)
    y = torch.zeros(1, 32, 32, dtype=torch.bool)
    y[:, 5, 5] = True
    margin[:, 5, 5] = -2.0
    margin[:, 20, 20] = 2.0
    mask = make_mask(y)
    q = torch.full((1, 32, 32), 0.4)
    out = ecsr.diagnose_batch(
        None, None, margin_main(margin), mask,
        generator=torch.Generator().manual_seed(3), mode="v5_evidence",
        evidence={"q_fn": q, "q_fp": q},
    )
    assert set(out) == {"scalars", "series"}
    s = out["series"]
    n_valid = int((mask != 255).sum())
    assert int(s["flat_idx"].shape[0]) == n_valid
    assert int(out["scalars"]["e5_valid_px_n"]) == n_valid
    assert int(out["scalars"]["e5_selected_px_n"]) == int(s["selected"].sum())
    # group ids are -1 for correct pixels and 0..3 for errors; selected implies errored.
    assert s["group_id"].min() >= -1 and s["group_id"].max() <= 3
    errored = s["group_id"] >= 0
    assert ((s["selected"].bool()) <= errored).all()
    # Evidence q is present for all valid cells; groups 0 (fn_struct) and 2 (fp_struct)
    # both occur for the isolated FN/FP pixels in this construction.
    assert torch.allclose(s["q"], torch.full_like(s["q"], 0.4), atol=1e-6)
    present = set(int(v) for v in s["group_id"][errored].tolist())
    assert 0 in present and 2 in present
    assert set(GROUP_NAMES) == {"fn_struct", "fn_rest", "fp_struct", "fp_rest"}


# --------------------------------------------------------------------------- ICTPD v5


class _FakeTargets:
    def __init__(self, q1a, q2a, q1b, q2b):
        self.targets = [(q1a, q2a), (q1b, q2b)]


def _feature_tuple(batch=1, sizes=((16, 16), (8, 8), (4, 4)), channels=(64, 96, 160), seed=0, scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, c, h, w, generator=gen) * scale
        for c, (h, w) in zip(channels, sizes)
    ]


def test_percentile_rank_and_needs_bank():
    vals = torch.tensor([[1.0, 2.0, 2.0, 3.0, 100.0]])
    valid = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
    ranks = percentile_rank(vals, valid)
    expected = torch.tensor([[0.0, 0.5, 0.5, 1.0, 0.0]])
    assert torch.allclose(ranks, expected, atol=1e-6)
    # Single valid cell -> 0.5; none -> 0.
    assert float(percentile_rank(torch.tensor([[5.0]]), torch.tensor([[1.0]]))) == 0.5
    assert float(percentile_rank(torch.tensor([[5.0]]), torch.tensor([[0.0]]))) == 0.0
    assert needs_bank("v5_full") is True and needs_bank("v5_shuffle") is True
    with pytest.raises(ValueError):
        needs_bank("v4_full")
    with pytest.raises(ValueError):
        ICTPDV5(mode="bogus")


def test_ictpd_v5_evidence_and_modes():
    torch.manual_seed(0)
    model = ICTPDV5(scales=(96, 160), k=4, mode="v5_full")
    model.eval()
    k = 4
    q1a = torch.softmax(torch.randn(1, k, 8, 8), dim=1)
    q2a = torch.softmax(torch.randn(1, k, 8, 8), dim=1)
    q1b = torch.softmax(torch.randn(1, k, 4, 4), dim=1)
    q2b = torch.softmax(torch.randn(1, k, 4, 4), dim=1)
    model._prototype_targets = lambda t1, t2: [(q1a, q2a), (q1b, q2b)]
    p1 = _feature_tuple(seed=1)
    p2 = _feature_tuple(seed=2)
    for t in p1 + p2:
        t.requires_grad_(True)
    ev1 = _feature_tuple(seed=3, scale=0.5)
    ev2 = _feature_tuple(seed=4, scale=0.5)
    g1_diff = _feature_tuple(seed=5, scale=1.0)
    g2_diff = _feature_tuple(seed=6, scale=1.0)
    t1 = torch.randn(1, 3, 64, 64)
    t2 = torch.randn(1, 3, 64, 64)
    mask = torch.zeros(1, 64, 64, dtype=torch.long)
    mask[:, 10:30, 10:30] = 1

    torch.manual_seed(11)
    anchor, tloss, stats, ev_full = model(
        t1, t2, p1, p2, ev1, ev2, g1_diff, g2_diff, None, mask, None,
        mode="v5_full", return_evidence=True,
    )
    assert float(anchor.detach()) == 0.0 and anchor.requires_grad
    assert torch.isfinite(tloss) and tloss.requires_grad
    assert ev_full["shuffle"] is False and ev_full["mode"] == "v5_full"
    assert ev_full["q_fn"].shape == (1, 1, 64, 64) and ev_full["q_fp"].shape == (1, 1, 64, 64)
    assert float(ev_full["q_fn"].min()) >= 0.0 and float(ev_full["q_fn"].max()) <= 1.0
    assert float(ev_full["q_fp"].min()) >= 0.0 and float(ev_full["q_fp"].max()) <= 1.0
    # An all-ignore mask carries no evidence at all.
    mask_ig = torch.full((1, 64, 64), 255, dtype=torch.long)
    _, _, _, ev_ig = model(
        t1, t2, p1, p2, ev1, ev2, g1_diff, g2_diff, None, mask_ig, None,
        mode="v5_full", return_evidence=True,
    )
    assert float(ev_ig["q_fn"].abs().sum()) == 0.0
    assert float(ev_ig["q_fp"].abs().sum()) == 0.0

    # No-intervention: same views as clean, h == 0 and g1/g2 optional.
    _, _, stats_ni, ev_ni = model(
        t1, t2, p1, p2, ev1, ev2, None, None, None, mask, None,
        mode="v5_no_interv", return_evidence=True,
    )
    assert float(stats_ni["i5_scale0_h_mean"]) == 0.0
    assert float(stats_ni["i5_scale1_h_mean"]) == 0.0
    # With identical clean/perturbed views the h==0 evidence matches no-intervention.
    _, _, _, ev_same = model(
        t1, t2, p1, p2, ev1, ev2, ev1, ev2, None, mask, None,
        mode="v5_full", return_evidence=True,
    )
    assert torch.allclose(ev_same["q_fn"], ev_ni["q_fn"], atol=1e-5)
    assert torch.allclose(ev_same["q_fp"], ev_ni["q_fp"], atol=1e-5)
    # Perturbed views raise sensitivity h and change the evidence relative to clean views.
    q_fn_clean = ev_ni["q_fn"]
    assert float(stats["i5_scale0_h_mean"]) > 0.0
    assert not torch.allclose(ev_full["q_fn"], q_fn_clean)
    assert not torch.allclose(ev_full["q_fp"], ev_ni["q_fp"])

    # Shuffle only changes the evidence flag; teacher evidence values stay identical.
    _, _, _, ev_shuf = model(
        t1, t2, p1, p2, ev1, ev2, g1_diff, g2_diff, None, mask, None,
        mode="v5_shuffle", return_evidence=True,
    )
    assert ev_shuf["shuffle"] is True and ev_shuf["mode"] == "v5_shuffle"
    assert torch.allclose(ev_shuf["q_fn"], ev_full["q_fn"])
    assert torch.allclose(ev_shuf["q_fp"], ev_full["q_fp"])

    # Determinism.
    _, _, _, ev_full2 = model(
        t1, t2, p1, p2, ev1, ev2, g1_diff, g2_diff, None, mask, None,
        mode="v5_full", return_evidence=True,
    )
    assert torch.allclose(ev_full2["q_fn"], ev_full["q_fn"])
    assert torch.allclose(ev_full2["q_fp"], ev_full["q_fp"])

    # Predictor receives gradient from the teacher loss.
    tloss.backward()
    grads = [p.grad for p in model.scales.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)

    # Invalid mode / shape.
    with pytest.raises(ValueError):
        model.teacher_evidence(t1, t2, p1, p2, ev1, ev2, None, None, mask, mode="bogus")
    bad_p1 = _feature_tuple(seed=1, channels=(64, 97, 160))
    with pytest.raises(ValueError):
        model.teacher_evidence(t1, t2, bad_p1, p2, ev1, ev2, g1_diff, g2_diff, mask, mode="v5_full")


# --------------------------------------------------------------------------- model integration


def _synthetic_bank(k=16):
    b2 = torch.randn(k, 32)
    b3 = torch.randn(k, 96)
    return {"bank2": b2, "bank3": b3, "meta": {"synthetic": True}}


def _build_model(ictpd_mode="off", ecsr_mode="off", seed=0):
    torch.manual_seed(seed)
    model = TIERBaseline(
        encoder_weights=None, pretrained=False, tfm_mode="diff_mean",
        ictpd_mode=ictpd_mode, ecsr_mode=ecsr_mode, router_mode="off",
        num_classes=2, deep_supervision=False, joint_encode=False,
    )
    if ictpd_mode.startswith("v5_"):
        model.ictpd.load_bank(_synthetic_bank())
    return model


def _gens(seed=0):
    names = ("ictpd_view", "ictpd_gate", "ecsr_cf", "ecsr_gate", "ecsr_sel", "ecsr_rand", "ecsr_shuffle")
    return {n: torch.Generator().manual_seed(seed + i) for i, n in enumerate(names)}


@pytest.mark.parametrize(
    "name,ictpd,ecsr,evidence_active",
    [
        ("B", "off", "off", False),
        ("P", "off", "v4_point", False),
        ("R", "off", "v5_region", False),
        ("E5", "off", "v5_full", False),
        ("I5_early", "v5_full", "v5_evidence", False),
        ("I5", "v5_full", "v5_evidence", True),
        ("R_NOPROTECT", "off", "v5_noprotect", False),
        ("E5_RANDOM", "off", "v5_random", False),
        ("I5_SHUFFLE", "v5_shuffle", "v5_evidence", True),
        ("I5_NOINTERV", "v5_no_interv", "v5_evidence", False),
        ("I5_E5", "v5_full", "v5_joint", True),
    ],
)
def test_model_v5_arms_forward_backward(name, ictpd, ecsr, evidence_active):
    model = _build_model(ictpd, ecsr, seed=0)
    model.train()
    deploy_params = sum(
        p.numel() for n, p in model.named_parameters() if not n.startswith(("aux2.", "aux3.", "ictpd.", "ecsr."))
    )
    assert deploy_params == 2_894_018
    deploy = deploy_state_dict(model.state_dict())
    assert not any(k.startswith(("ictpd.", "ecsr.", "aux2.", "aux3.")) for k in deploy)

    torch.manual_seed(3)
    t1 = torch.randn(2, 3, 32, 32)
    t2 = torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 8:20, 8:20] = 1
    out = model(
        t1, t2, mask=mask, aux_generator=_gens(0),
        innovation_active=True, student_active=True, evidence_active=evidence_active,
    )
    if ictpd == "off" and ecsr == "off":
        assert torch.is_tensor(out) and out.shape == (2, 2, 32, 32)
        loss = F.cross_entropy(out, mask.clamp(max=1))
    else:
        main, aux = out
        assert main.shape == (2, 2, 32, 32)
        assert "innovation_losses" in aux and "teacher_losses" in aux
        total = None
        for key, val in aux["innovation_losses"].items():
            if key == "ictpd":
                assert float(val.detach()) == 0.0
                continue
            assert torch.isfinite(val), f"{name}: non-finite {key}"
            total = val * 0.05 if total is None else total + val * 0.05
        for key, val in aux["teacher_losses"].items():
            if val is None:
                continue
            assert torch.isfinite(val), f"{name}: non-finite teacher {key}"
            total = val if total is None else total + val
        if ictpd != "off" and ictpd != "v5_no_interv":
            assert ictpd.startswith("v5_") and "ictpd" in aux["teacher_losses"]
        if ecsr.startswith("v5_"):
            assert "ecsr" in aux["innovation_losses"]
        main_loss = F.cross_entropy(main, mask.clamp(max=1))
        total = main_loss if total is None else total + main_loss
        loss = total
    assert torch.isfinite(loss)
    loss.backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"{name}: non-finite grad {n}"
    # Encoder must receive gradient through the main branch.
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.encoder.parameters())


def test_model_rejects_invalid_v5_combinations():
    with pytest.raises(ValueError):
        TIERBaseline(encoder_weights=None, pretrained=False, ictpd_mode="off", ecsr_mode="v5_evidence")
    with pytest.raises(ValueError):
        TIERBaseline(encoder_weights=None, pretrained=False, ictpd_mode="v5_full", ecsr_mode="v5_joint", router_mode="v3")
    with pytest.raises(ValueError):
        TIERBaseline(encoder_weights=None, pretrained=False, ictpd_mode="off", ecsr_mode="v5_region", router_mode="v3")


def test_e5_replay_zero_strength_matches_normal_and_bn_not_touched():
    torch.manual_seed(0)
    model = _build_model("off", "v5_full", seed=0)
    model.train()
    with torch.no_grad():
        model.head.bias.copy_(torch.tensor([2.0, -2.0]))
    t1 = torch.randn(2, 3, 32, 32)
    t2 = torch.randn(2, 3, 32, 32)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 8:20, 8:20] = 1

    f1, f2 = model.encode(t1, t2)
    p1 = [proj(f) for proj, f in zip(model.proj, f1)]
    p2 = [proj(f) for proj, f in zip(model.proj, f2)]
    feats = [tfm(a, b) for tfm, a, b in zip(model.tfm, p1, p2)]
    d3 = model.dec3(feats[3], feats[2])
    d2 = model.dec2(d3, feats[1])
    d1 = model.dec1(d2, feats[0])
    main = F.interpolate(model.head(d1), size=t1.shape[-2:], mode="bilinear", align_corners=False)
    state = model.ecsr.select(
        main.float(), mask, mode="v5_full",
        generator=torch.Generator().manual_seed(42),
        random_generator=torch.Generator().manual_seed(43),
    )
    assert int(state["selected"].sum()) > 0
    normal_area, _ = model.ecsr.region_loss(main.float(), mask, state)

    before = {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}
    gens = {
        "ecsr_cf": torch.Generator().manual_seed(1),
        "ecsr_sel": torch.Generator().manual_seed(42),
        "ecsr_rand": torch.Generator().manual_seed(43),
    }
    loss0, stats0 = model._ecsr_v5_e5(p1, p2, feats, main, mask, gens, strength=0.0)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k].detach()) for k in before), "replay updated BN running stats"
    assert torch.allclose(loss0, normal_area, atol=1e-5)
    assert float(stats0["e5_loss"]) == pytest.approx(float(loss0.detach()), abs=1e-5)

    # Nonzero strength changes the replayed features/loss with the same selection.
    gens2 = {
        "ecsr_cf": torch.Generator().manual_seed(1),
        "ecsr_sel": torch.Generator().manual_seed(42),
        "ecsr_rand": torch.Generator().manual_seed(43),
    }
    loss02, _ = model._ecsr_v5_e5(p1, p2, feats, main, mask, gens2, strength=INTERVENTION_STRENGTH)
    assert torch.isfinite(loss02)
    assert not torch.allclose(loss02, loss0, atol=1e-7)


def test_model_eval_symmetry_and_pulse_schedule():
    model = _build_model("off", "v5_region", seed=0)
    model.eval()
    torch.manual_seed(5)
    t1 = torch.randn(1, 3, 32, 32)
    t2 = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        a = model(t1, t2)
        b = model(t2, t1)
    assert torch.allclose(a, b, atol=1e-4), "expected T1/T2 swap symmetry in eval"
    # Pulse schedule: zero outside [5, 60), 5-epoch ramp, decay after epoch 30.
    assert pulse_schedule(4, 5, 5, 30, 60) == 0.0
    assert pulse_schedule(5, 5, 5, 30, 60) == pytest.approx(0.2)
    assert pulse_schedule(9, 5, 5, 30, 60) == pytest.approx(1.0)
    assert pulse_schedule(10, 5, 5, 30, 60) == pytest.approx(1.0)
    assert pulse_schedule(30, 5, 5, 30, 60) == pytest.approx(1.0)
    assert pulse_schedule(35, 5, 5, 30, 60) == pytest.approx(25 / 30)
    assert pulse_schedule(60, 5, 5, 30, 60) == 0.0


def test_module_metadata_contracts():
    assert set(MODES) == {"v5_region", "v5_noprotect", "v5_evidence", "v5_full", "v5_random", "v5_joint"}
    assert set(ICTPD_V5_MODES) == {"v5_full", "v5_no_interv", "v5_shuffle"}
    assert ALGORITHM_VERSION == "ictpd-v5-evidence-1"
    assert INTERVENTION_STRENGTH == 0.20 and PROTECT_WEIGHT == 0.25
    assert len(AUX_PREFIXES) >= 4
