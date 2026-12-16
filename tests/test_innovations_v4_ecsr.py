"""Tests for ECSR v4 (Run4 E4): neighbour-protected pair supervision, no teacher.

Covers: interface contract (no parameters, ignored extras), radius-4 neighbour
selection (max TN for Add, min TP for Remove, centre/outside exclusion),
counterfactual U formula, mode selection (v4_point / v4_pair / v4_full),
per-direction normalisation and empty-direction handling, ignore/safe regions,
gradients, degenerate masks, batch > 1, 256x256 production grid, determinism,
and the diagnose_batch contract (series keys/dtypes + scalar agreement).
"""

import math
import time

import pytest
import torch

from models.innovations.ecsr import real_structure
from models.innovations.ecsr_v4 import (
    DELTA,
    MODES,
    RADIUS,
    ECSRV4,
    counterfactual_benefit,
    neighbor_pooling,
    pair_ranking_loss,
    point_loss,
)

STATS_KEYS = {
    "e4_student",
    "e4_l_add",
    "e4_l_remove",
    "e4_add_n",
    "e4_remove_n",
    "e4_pair_add_n",
    "e4_pair_remove_n",
    "e4_point_add_n",
    "e4_point_remove_n",
    "e4_no_neighbor_add_n",
    "e4_no_neighbor_remove_n",
    "e4_u_gt0_n",
    "e4_u_le0_n",
    "e4_pair_selected_frac",
    "e4_fn_total",
    "e4_fp_total",
    "e4_add_cov",
    "e4_remove_cov",
    "e4_neighbor_cov_add",
    "e4_neighbor_cov_remove",
    "e4_pair_sep_mean_u_le0",
    "e4_pair_sep_mean_u_gt0",
    "e4_pair_sep_positive_frac",
    "e4_u_mean",
    "e4_m_add_mean",
    "e4_m_remove_mean",
}
COUNT_KEYS = {
    "e4_add_n",
    "e4_remove_n",
    "e4_pair_add_n",
    "e4_pair_remove_n",
    "e4_point_add_n",
    "e4_point_remove_n",
    "e4_no_neighbor_add_n",
    "e4_no_neighbor_remove_n",
    "e4_u_gt0_n",
    "e4_u_le0_n",
    "e4_fn_total",
    "e4_fp_total",
}
SERIES_KEYS = {
    "img_idx",
    "flat_idx",
    "y",
    "margin",
    "add",
    "remove",
    "neighbor_valid",
    "neighbor_flat_idx",
    "neighbor_margin",
    "u",
    "pair_sep",
    "use_pair",
    "selected_loss",
}
SCALAR_KEYS = STATS_KEYS | {"valid_pixels_n", "neighbor_error_n"}
SERIES_DTYPES = {
    "img_idx": torch.int32,
    "flat_idx": torch.int64,
    "y": torch.float32,
    "margin": torch.float32,
    "add": torch.bool,
    "remove": torch.bool,
    "neighbor_valid": torch.bool,
    "neighbor_flat_idx": torch.int64,
    "neighbor_margin": torch.float32,
    "u": torch.float32,
    "pair_sep": torch.float32,
    "use_pair": torch.bool,
    "selected_loss": torch.float32,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_main(margin):
    """Build [B, 2, H, W] logits with logit0 = 0 and logit1 = margin."""
    return torch.cat([torch.zeros_like(margin), margin], dim=1)


def _sp(x):
    if x > 0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _point(m, y):
    return _sp(-(2.0 * y - 1.0) * m)


def _pair(mi, mj, s):
    return _sp(DELTA - s * (mi - mj))


def _u(mi, yi, mj, yj, s, delta=DELTA):
    return (_point(mi, yi) + _point(mj, yj)) - (
        _point(mi + s * delta, yi) + _point(mj + s * delta, yj)
    )


def single_add_case(
    centre_margin,
    neighbour_margin,
    default_margin=-6.0,
    size=16,
    centre=(8, 8),
    neighbour=(9, 9),
    extra=None,
):
    """Mask with a single isolated GT foreground pixel (single structural Add if predicted BG)."""
    mask = torch.zeros(1, size, size, dtype=torch.long)
    mask[0, centre[0], centre[1]] = 1
    margin = torch.full((1, 1, size, size), default_margin)
    margin[0, 0, centre[0], centre[1]] = centre_margin
    if neighbour is not None:
        margin[0, 0, neighbour[0], neighbour[1]] = neighbour_margin
    if extra:
        for (r, c), v in extra.items():
            margin[0, 0, r, c] = v
    return make_main(margin), mask


def single_remove_case(
    fp_margin,
    block_min_margin,
    block_other_margin=5.0,
    outside_margin=0.05,
    default_margin=-6.0,
    size=16,
    fp_pos=(8, 8),
    block_min_pos=(10, 10),
    outside_pos=(14, 14),
):
    """5x5 GT foreground block plus one isolated FP (single structural Remove)."""
    mask = torch.zeros(1, size, size, dtype=torch.long)
    mask[0, 10:15, 10:15] = 1
    margin = torch.full((1, 1, size, size), default_margin)
    margin[0, 0, 10:15, 10:15] = block_other_margin
    margin[0, 0, block_min_pos[0], block_min_pos[1]] = block_min_margin
    margin[0, 0, outside_pos[0], outside_pos[1]] = outside_margin
    margin[0, 0, fp_pos[0], fp_pos[1]] = fp_margin
    return make_main(margin), mask


def mixed_case(batch=1, seed=0, size=24):
    """Deterministic case with one Add (U<=0) and one Remove (U<=0) per image plus ignore."""
    assert size >= 24
    gen = torch.Generator().manual_seed(seed)
    mask = torch.zeros(batch, size, size, dtype=torch.long)
    mask[:, 0:2, 22:24] = 255  # ignore patch; dilated safe zone stays off the errors below
    mask[:, 14:19, 14:19] = 1  # GT foreground block (TP candidates)
    mask[:, 8, 8] = 1  # isolated GT foreground island -> Add if predicted BG
    noise = torch.rand((batch, 1, size, size), generator=gen)
    margin = torch.full((batch, 1, size, size), -3.0) + 0.5 * noise
    block = torch.zeros((batch, 1, size, size), dtype=torch.bool)
    block[:, :, 14:19, 14:19] = True
    margin = torch.where(
        block, torch.full_like(margin, 2.0) + 0.5 * noise, margin
    )
    # Controlled margins: Add at (8,8) with hardest TN at (9,9), both near boundary (U <= 0).
    margin[:, :, 8, 8] = -0.1
    margin[:, :, 9, 9] = -0.1
    # Controlled Remove FP at (10,17), hardest TP inside its window at (14,14) (U <= 0).
    margin[:, :, 10, 17] = 0.15
    margin[:, :, 14, 14] = 0.1
    return make_main(margin), mask


def find_pixel(diag, flat_idx, img_idx=0):
    s = diag["series"]
    sel = (s["img_idx"] == img_idx) & (s["flat_idx"] == flat_idx)
    idx = sel.nonzero(as_tuple=False).flatten()
    assert idx.numel() == 1, (flat_idx, img_idx)
    i = int(idx.item())
    return {k: v[i] for k, v in s.items()}


def run_forward(main, mask, mode="v4_full"):
    mod = ECSRV4(mode)
    loss, teacher_loss, stats = mod(None, None, main, mask, mode=mode)
    assert teacher_loss is None
    return float(loss.detach()), stats


def run_diag(main, mask, mode="v4_full"):
    return ECSRV4(mode).diagnose_batch(None, None, main, mask, mode=mode)


def check_stats_finite(stats):
    assert set(stats.keys()) == STATS_KEYS
    for k, v in stats.items():
        assert torch.is_tensor(v) and v.numel() == 1, k
        assert v.requires_grad is False
        val = float(v.detach().float().item())
        assert math.isfinite(val), (k, val)


# ---------------------------------------------------------------------------
# Independent brute-force reference (loops over pixels / windows)
# ---------------------------------------------------------------------------


def ref_forward(margin, mask, mode):
    """Brute-force reference matching the registered semantics (small tensors only)."""
    margin = margin.detach().float()
    B, _, H, W = margin.shape
    p = margin.sigmoid()
    P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)
    # real_structure returns (B,1,H,W) maps; verify predicate consistency
    assert torch.equal(fn, (~P) & Y & V)
    assert torch.equal(fp, P & (~Y) & V)
    P2, Y2, V2 = P[:, 0], Y[:, 0], V[:, 0]
    add2, rem2, fn2, fp2 = add[:, 0], rem[:, 0], fn[:, 0], fp[:, 0]
    m2 = margin[:, 0]
    cand_bg = V2 & (~Y2) & (~P2)
    cand_fg = V2 & Y2 & P2

    rows = []
    add_losses, rem_losses = [], []
    pair_add_n = pair_rem_n = point_add_n = point_rem_n = 0
    no_nb_add_n = no_nb_rem_n = 0
    u_gt0 = u_le0 = 0
    sep_le0_vals, sep_gt0_vals, u_vals = [], [], []
    m_add_vals, m_rem_vals = [], []
    sep_pos_n = 0

    for b in range(B):
        for i in range(H):
            for j in range(W):
                if not bool(V2[b, i, j]):
                    continue
                y = 1.0 if bool(Y2[b, i, j]) else 0.0
                mi = float(m2[b, i, j])
                is_add = bool(add2[b, i, j])
                is_rem = bool(rem2[b, i, j])
                nb_valid = False
                nb_idx = 0
                nb_margin = 0.0
                u_val = 0.0
                sep_val = 0.0
                use_pair = False
                sel_loss = 0.0
                if is_add:
                    best_m, best_idx = None, None
                    for di in range(-RADIUS, RADIUS + 1):
                        for dj in range(-RADIUS, RADIUS + 1):
                            if di == 0 and dj == 0:
                                continue
                            ii, jj = i + di, j + dj
                            if 0 <= ii < H and 0 <= jj < W and bool(cand_bg[b, ii, jj]):
                                mm = float(m2[b, ii, jj])
                                if best_m is None or mm > best_m:
                                    best_m, best_idx = mm, ii * W + jj
                    has = best_idx is not None
                    if has:
                        nb_valid, nb_idx, nb_margin = True, best_idx, best_m
                        u_val = _u(mi, 1.0, best_m, 0.0, 1.0)
                        sep_val = mi - best_m
                        u_vals.append(u_val)
                        if u_val <= 0:
                            u_le0 += 1
                            sep_le0_vals.append(sep_val)
                        else:
                            u_gt0 += 1
                            sep_gt0_vals.append(sep_val)
                        if sep_val > 0:
                            sep_pos_n += 1
                    else:
                        no_nb_add_n += 1
                    use_pair = bool(
                        has
                        and (
                            mode == "v4_pair"
                            or (mode == "v4_full" and u_val <= 0)
                        )
                    )
                    if use_pair:
                        sel_loss = _pair(mi, best_m, 1.0)
                        pair_add_n += 1
                    else:
                        sel_loss = _point(mi, 1.0)
                        point_add_n += 1
                    add_losses.append(sel_loss)
                    m_add_vals.append(mi)
                elif is_rem:
                    best_m, best_idx = None, None
                    for di in range(-RADIUS, RADIUS + 1):
                        for dj in range(-RADIUS, RADIUS + 1):
                            if di == 0 and dj == 0:
                                continue
                            ii, jj = i + di, j + dj
                            if 0 <= ii < H and 0 <= jj < W and bool(cand_fg[b, ii, jj]):
                                mm = float(m2[b, ii, jj])
                                if best_m is None or mm < best_m:
                                    best_m, best_idx = mm, ii * W + jj
                    has = best_idx is not None
                    if has:
                        nb_valid, nb_idx, nb_margin = True, best_idx, best_m
                        u_val = _u(mi, 0.0, best_m, 1.0, -1.0)
                        sep_val = -(mi - best_m)
                        u_vals.append(u_val)
                        if u_val <= 0:
                            u_le0 += 1
                            sep_le0_vals.append(sep_val)
                        else:
                            u_gt0 += 1
                            sep_gt0_vals.append(sep_val)
                        if sep_val > 0:
                            sep_pos_n += 1
                    else:
                        no_nb_rem_n += 1
                    use_pair = bool(
                        has
                        and (
                            mode == "v4_pair"
                            or (mode == "v4_full" and u_val <= 0)
                        )
                    )
                    if use_pair:
                        sel_loss = _pair(mi, best_m, -1.0)
                        pair_rem_n += 1
                    else:
                        sel_loss = _point(mi, 0.0)
                        point_rem_n += 1
                    rem_losses.append(sel_loss)
                    m_rem_vals.append(mi)

                rows.append(
                    {
                        "img_idx": b,
                        "flat_idx": i * W + j,
                        "y": y,
                        "margin": mi,
                        "add": is_add,
                        "remove": is_rem,
                        "neighbor_valid": nb_valid,
                        "neighbor_flat_idx": nb_idx,
                        "neighbor_margin": nb_margin,
                        "u": u_val,
                        "pair_sep": sep_val,
                        "use_pair": use_pair,
                        "selected_loss": sel_loss,
                    }
                )

    def mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    add_n, rem_n = len(add_losses), len(rem_losses)
    l_add = mean(add_losses)
    l_rem = mean(rem_losses)
    present = (1.0 if add_n > 0 else 0.0) + (1.0 if rem_n > 0 else 0.0)
    student = (l_add + l_rem) / max(present, 1.0)
    fn_total = int(fn2.sum().item())
    fp_total = int(fp2.sum().item())
    nb_errors = add_n - no_nb_add_n + rem_n - no_nb_rem_n
    paired_add_n = add_n - no_nb_add_n
    paired_rem_n = rem_n - no_nb_rem_n
    stats = {
        "e4_student": student,
        "e4_l_add": l_add,
        "e4_l_remove": l_rem,
        "e4_add_n": add_n,
        "e4_remove_n": rem_n,
        "e4_pair_add_n": pair_add_n,
        "e4_pair_remove_n": pair_rem_n,
        "e4_point_add_n": point_add_n,
        "e4_point_remove_n": point_rem_n,
        "e4_no_neighbor_add_n": no_nb_add_n,
        "e4_no_neighbor_remove_n": no_nb_rem_n,
        "e4_u_gt0_n": u_gt0,
        "e4_u_le0_n": u_le0,
        "e4_pair_selected_frac": u_le0 / max(nb_errors, 1),
        "e4_fn_total": fn_total,
        "e4_fp_total": fp_total,
        "e4_add_cov": add_n / max(fn_total, 1),
        "e4_remove_cov": rem_n / max(fp_total, 1),
        "e4_neighbor_cov_add": paired_add_n / max(add_n, 1),
        "e4_neighbor_cov_remove": paired_rem_n / max(rem_n, 1),
        "e4_pair_sep_mean_u_le0": mean(sep_le0_vals),
        "e4_pair_sep_mean_u_gt0": mean(sep_gt0_vals),
        "e4_pair_sep_positive_frac": sep_pos_n / max(nb_errors, 1),
        "e4_u_mean": mean(u_vals),
        "e4_m_add_mean": mean(m_add_vals),
        "e4_m_remove_mean": mean(m_rem_vals),
    }
    return stats, rows


def rows_to_series(rows):
    out = {
        "img_idx": torch.tensor([r["img_idx"] for r in rows], dtype=torch.int32),
        "flat_idx": torch.tensor([r["flat_idx"] for r in rows], dtype=torch.int64),
        "y": torch.tensor([r["y"] for r in rows], dtype=torch.float32),
        "margin": torch.tensor([r["margin"] for r in rows], dtype=torch.float32),
        "add": torch.tensor([r["add"] for r in rows], dtype=torch.bool),
        "remove": torch.tensor([r["remove"] for r in rows], dtype=torch.bool),
        "neighbor_valid": torch.tensor([r["neighbor_valid"] for r in rows], dtype=torch.bool),
        "neighbor_flat_idx": torch.tensor(
            [r["neighbor_flat_idx"] for r in rows], dtype=torch.int64
        ),
        "neighbor_margin": torch.tensor(
            [r["neighbor_margin"] for r in rows], dtype=torch.float32
        ),
        "u": torch.tensor([r["u"] for r in rows], dtype=torch.float32),
        "pair_sep": torch.tensor([r["pair_sep"] for r in rows], dtype=torch.float32),
        "use_pair": torch.tensor([r["use_pair"] for r in rows], dtype=torch.bool),
        "selected_loss": torch.tensor(
            [r["selected_loss"] for r in rows], dtype=torch.float32
        ),
    }
    return out


def assert_stats_close(got, exp, atol=1e-5, rtol=1e-4):
    assert set(got.keys()) == STATS_KEYS
    assert set(exp.keys()) == STATS_KEYS
    for k in STATS_KEYS:
        gv = float(got[k].detach().float().item()) if torch.is_tensor(got[k]) else float(got[k])
        assert math.isfinite(gv), k
        if k in COUNT_KEYS:
            assert gv == float(exp[k]), (k, gv, exp[k])
        else:
            assert gv == pytest.approx(float(exp[k]), abs=atol, rel=rtol), (k, gv, exp[k])


def assert_series_close(got, exp, atol=1e-5, rtol=1e-4):
    assert set(got.keys()) == SERIES_KEYS
    assert set(exp.keys()) == SERIES_KEYS
    for k in SERIES_KEYS:
        g, e = got[k], exp[k]
        assert g.shape == e.shape, k
        if g.dtype == torch.bool:
            assert torch.equal(g, e), k
        elif g.dtype.is_floating_point:
            assert torch.allclose(g.float(), e.float(), atol=atol, rtol=rtol), k
        else:
            assert torch.equal(g.long(), e.long()), k


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_contract_modes_params_and_ignored_inputs():
    assert MODES == ("v4_full", "v4_point", "v4_pair")
    assert DELTA == 0.5 and RADIUS == 4
    mod = ECSRV4()
    assert mod.mode == "v4_full"
    assert list(mod.parameters()) == []
    assert list(mod.buffers()) == []
    assert mod.state_dict() == {}
    with pytest.raises(ValueError):
        ECSRV4("v3_full")
    main, mask = mixed_case(batch=1)
    with pytest.raises(ValueError):
        mod(None, None, main, mask, mode="bad")
    with pytest.raises(ValueError):
        mod.diagnose_batch(None, None, main, mask, mode="bad")

    # d1/d2 and generators are accepted and ignored.
    mod = ECSRV4("v4_pair")
    l0, t0, s0 = mod(None, None, main, mask, generator=None, match_generator=None)
    gen = torch.Generator().manual_seed(7)
    d1 = torch.randn(1, 32, 32, 32, generator=torch.Generator().manual_seed(1))
    d2 = torch.randn(1, 16, 16, 16, generator=torch.Generator().manual_seed(2))
    l1, t1, s1 = mod(
        d1, d2, main, mask, generator=gen, mode="v4_pair", match_generator=gen
    )
    assert t0 is None and t1 is None
    assert torch.equal(l0, l1)
    for k in STATS_KEYS:
        assert torch.equal(s0[k], s1[k])
    diag_a = mod.diagnose_batch(None, None, main, mask, mode="v4_pair")
    diag_b = mod.diagnose_batch(d1, d2, main, mask, generator=gen, mode="v4_pair")
    for k in SERIES_KEYS:
        assert torch.equal(diag_a["series"][k], diag_b["series"][k])
    assert diag_a["scalars"] == diag_b["scalars"]

    # No randomness / RNG state untouched.
    rng = torch.random.get_rng_state()
    mod(None, None, main, mask)
    mod.diagnose_batch(None, None, main, mask)
    assert torch.equal(rng, torch.random.get_rng_state())
    # eval/train mode untouched by diagnose.
    mod.train()
    mod.diagnose_batch(None, None, main, mask)
    assert mod.training is True
    mod.eval()
    mod.diagnose_batch(None, None, main, mask)
    assert mod.training is False


def test_add_neighbor_selection_radius_centre_and_outside():
    # Add at (8,8). Candidate at Chebyshev distance 4 (4,4) must be eligible and
    # chosen over higher-margin candidates just outside radius 4.
    main, mask = single_add_case(
        centre_margin=-1.0,
        neighbour_margin=-0.5,
        default_margin=-6.0,
        extra={(4, 4): -0.15, (8, 13): -0.01, (3, 8): -0.02, (8, 3): -0.03},
    )
    diag = run_diag(main, mask, "v4_pair")
    # Verify only one structural Add at (8,8) exists.
    s = diag["series"]
    assert int(s["add"].sum().item()) == 1
    row = find_pixel(diag, 8 * 16 + 8)
    assert bool(row["add"]) and not bool(row["remove"])
    assert bool(row["neighbor_valid"])
    assert int(row["neighbor_flat_idx"].item()) == 4 * 16 + 4
    assert float(row["neighbor_margin"].item()) == pytest.approx(-0.15, abs=1e-6)
    assert float(row["pair_sep"].item()) == pytest.approx(-1.0 - (-0.15), abs=1e-6)
    assert float(row["u"].item()) == pytest.approx(
        _u(-1.0, 1.0, -0.15, 0.0, 1.0), abs=2e-5
    )
    # outside radius candidate (8,13) has margin -0.01 but is not chosen
    assert int(row["neighbor_flat_idx"].item()) != 8 * 16 + 13

    # Centre exclusion: centre margin -0.01 is higher than neighbour -0.2, but the
    # centre is an Add pixel (Y=1, P=0), so it can never be its own correct-BG neighbour.
    main2, mask2 = single_add_case(-0.01, -0.2, default_margin=-6.0)
    diag2 = run_diag(main2, mask2, "v4_pair")
    row2 = find_pixel(diag2, 8 * 16 + 8)
    assert bool(row2["neighbor_valid"])
    assert int(row2["neighbor_flat_idx"].item()) == 9 * 16 + 9
    assert int(row2["neighbor_flat_idx"].item()) != 8 * 16 + 8
    assert float(row2["neighbor_margin"].item()) == pytest.approx(-0.2, abs=1e-6)


def test_remove_neighbor_selection_min_tp_radius_and_centre():
    # Remove FP at (8,8) margin 0.8; 5x5 FG block has margins, min inside window at
    # (10,10)=0.6, lower margin at (14,14)=0.05 is outside radius 4 and ignored.
    main, mask = single_remove_case(
        fp_margin=0.8,
        block_min_margin=0.6,
        block_other_margin=5.0,
        outside_margin=0.05,
    )
    diag = run_diag(main, mask, "v4_pair")
    s = diag["series"]
    assert int(s["remove"].sum().item()) == 1
    assert int(s["add"].sum().item()) == 0
    row = find_pixel(diag, 8 * 16 + 8)
    assert bool(row["remove"]) and not bool(row["add"])
    assert bool(row["neighbor_valid"])
    assert int(row["neighbor_flat_idx"].item()) == 10 * 16 + 10
    assert float(row["neighbor_margin"].item()) == pytest.approx(0.6, abs=1e-6)
    assert float(row["pair_sep"].item()) == pytest.approx(-(0.8 - 0.6), abs=1e-6)
    assert float(row["u"].item()) == pytest.approx(
        _u(0.8, 0.0, 0.6, 1.0, -1.0), abs=2e-5
    )
    assert int(row["neighbor_flat_idx"].item()) != 8 * 16 + 8
    assert int(row["neighbor_flat_idx"].item()) != 14 * 16 + 14

    # Min-margin TP tie / selection determinism: two equal-margin candidates.
    main3, mask3 = single_remove_case(
        fp_margin=0.8,
        block_min_margin=0.6,
        block_other_margin=5.0,
        outside_margin=0.05,
        block_min_pos=(10, 11),
    )
    # Set a second equal-margin candidate inside the window.
    m3 = main3[:, 1:2].clone()
    m3[0, 0, 10, 10] = 0.6
    r_a = run_diag(make_main(m3), mask3, "v4_pair")
    r_b = run_diag(make_main(m3), mask3, "v4_pair")
    row_a = find_pixel(r_a, 8 * 16 + 8)
    row_b = find_pixel(r_b, 8 * 16 + 8)
    assert int(row_a["neighbor_flat_idx"].item()) == int(row_b["neighbor_flat_idx"].item())
    assert int(row_a["neighbor_flat_idx"].item()) in (10 * 16 + 10, 10 * 16 + 11)
    assert float(row_a["neighbor_margin"].item()) == pytest.approx(0.6, abs=1e-6)


def test_counterfactual_u_formula_numeric():
    # Add: mi=-1, mj=-0.5, s=+1, delta=0.5
    mi, mj = -1.0, -0.5
    expected = (
        math.log1p(math.exp(1.0)) + math.log1p(math.exp(-0.5))
    ) - (
        math.log1p(math.exp(0.5)) + math.log1p(math.exp(0.0))
    )
    got = counterfactual_benefit(
        torch.tensor(mi), torch.tensor(1.0), torch.tensor(mj), torch.tensor(0.0), 1.0
    )
    assert float(got.item()) == pytest.approx(expected, abs=1e-6)

    # Remove: mi=1, mj=0.5, s=-1, delta=0.5
    mi2, mj2 = 1.0, 0.5
    expected2 = (
        math.log1p(math.exp(1.0)) + math.log1p(math.exp(-0.5))
    ) - (
        math.log1p(math.exp(0.5)) + math.log1p(math.exp(0.0))
    )
    got2 = counterfactual_benefit(
        torch.tensor(mi2), torch.tensor(0.0), torch.tensor(mj2), torch.tensor(1.0), -1.0
    )
    assert float(got2.item()) == pytest.approx(expected2, abs=1e-6)

    # End-to-end through diagnose series with a known simple Add pair.
    main, mask = single_add_case(-1.0, -0.5, default_margin=-6.0)
    diag = run_diag(main, mask, "v4_pair")
    row = find_pixel(diag, 8 * 16 + 8)
    assert float(row["neighbor_margin"].item()) == pytest.approx(-0.5, abs=1e-6)
    assert float(row["u"].item()) == pytest.approx(expected, abs=2e-5)
    # point_loss / pair_ranking_loss helper values
    assert float(point_loss(torch.tensor(-1.0), 1.0).item()) == pytest.approx(
        math.log1p(math.exp(1.0)), abs=1e-6
    )
    assert float(point_loss(torch.tensor(1.0), 0.0).item()) == pytest.approx(
        math.log1p(math.exp(1.0)), abs=1e-6
    )
    assert float(pair_ranking_loss(torch.tensor(-1.0), torch.tensor(-0.5), 1.0).item()) == pytest.approx(
        _pair(-1.0, -0.5, 1.0), abs=1e-6
    )


def test_mode_selection_add_u_le0_and_u_gt0():
    # --- Add with U <= 0: mi=-0.1, mj=-0.1 (hardest TN near boundary) ---
    mi, mj = -0.1, -0.1
    main, mask = single_add_case(mi, mj, default_margin=-6.0)
    u_exp = _u(mi, 1.0, mj, 0.0, 1.0)
    assert u_exp < 0
    point_exp = _point(mi, 1.0)
    pair_exp = _pair(mi, mj, 1.0)
    assert point_exp != pytest.approx(pair_exp, abs=1e-3)

    loss, stats = run_forward(main, mask, "v4_point")
    assert loss == pytest.approx(point_exp, abs=1e-5)
    assert int(stats["e4_pair_add_n"]) == 0 and int(stats["e4_point_add_n"]) == 1
    assert int(stats["e4_u_le0_n"]) == 1 and int(stats["e4_u_gt0_n"]) == 0
    assert float(stats["e4_pair_selected_frac"]) == pytest.approx(1.0)
    assert int(stats["e4_no_neighbor_add_n"]) == 0
    assert int(stats["e4_no_neighbor_remove_n"]) == 0
    diag = run_diag(main, mask, "v4_point")
    row = find_pixel(diag, 8 * 16 + 8)
    assert not bool(row["use_pair"])
    assert float(row["u"]) == pytest.approx(u_exp, abs=2e-5)

    loss, stats = run_forward(main, mask, "v4_pair")
    assert loss == pytest.approx(pair_exp, abs=1e-5)
    assert int(stats["e4_pair_add_n"]) == 1 and int(stats["e4_point_add_n"]) == 0
    assert bool(find_pixel(run_diag(main, mask, "v4_pair"), 8 * 16 + 8)["use_pair"])

    loss, stats = run_forward(main, mask, "v4_full")
    assert loss == pytest.approx(pair_exp, abs=1e-5)
    assert int(stats["e4_pair_add_n"]) == 1 and int(stats["e4_point_add_n"]) == 0
    row = find_pixel(run_diag(main, mask, "v4_full"), 8 * 16 + 8)
    assert bool(row["use_pair"])
    assert float(row["pair_sep"]) == pytest.approx(0.0, abs=1e-6)

    # --- Add with U > 0: mi=-2, mj=-5 ---
    mi2, mj2 = -2.0, -5.0
    main2, mask2 = single_add_case(mi2, mj2, default_margin=-6.0)
    u_exp2 = _u(mi2, 1.0, mj2, 0.0, 1.0)
    assert u_exp2 > 0
    point_exp2 = _point(mi2, 1.0)
    pair_exp2 = _pair(mi2, mj2, 1.0)
    assert point_exp2 != pytest.approx(pair_exp2, abs=1e-3)

    loss, stats = run_forward(main2, mask2, "v4_full")
    assert loss == pytest.approx(point_exp2, abs=1e-5)
    assert int(stats["e4_pair_add_n"]) == 0 and int(stats["e4_point_add_n"]) == 1
    assert int(stats["e4_u_gt0_n"]) == 1 and int(stats["e4_u_le0_n"]) == 0
    assert float(stats["e4_pair_selected_frac"]) == pytest.approx(0.0)
    assert float(stats["e4_pair_sep_mean_u_gt0"]) == pytest.approx(
        mi2 - mj2, abs=1e-5
    )
    assert float(stats["e4_pair_sep_mean_u_le0"]) == pytest.approx(0.0)
    assert float(stats["e4_pair_sep_positive_frac"]) == pytest.approx(1.0)
    diag = run_diag(main2, mask2, "v4_full")
    row = find_pixel(diag, 8 * 16 + 8)
    assert bool(row["neighbor_valid"]) and not bool(row["use_pair"])
    assert float(row["u"]) == pytest.approx(u_exp2, abs=2e-5)
    assert float(row["selected_loss"]) == pytest.approx(point_exp2, abs=1e-5)
    assert float(row["neighbor_margin"]) == pytest.approx(mj2, abs=1e-6)

    loss, stats = run_forward(main2, mask2, "v4_pair")
    assert loss == pytest.approx(pair_exp2, abs=1e-5)
    assert int(stats["e4_pair_add_n"]) == 1 and int(stats["e4_point_add_n"]) == 0
    assert int(stats["e4_u_gt0_n"]) == 1
    assert float(stats["e4_pair_selected_frac"]) == pytest.approx(0.0)
    row = find_pixel(run_diag(main2, mask2, "v4_pair"), 8 * 16 + 8)
    assert bool(row["use_pair"])
    assert float(row["selected_loss"]) == pytest.approx(pair_exp2, abs=1e-5)


def test_mode_selection_remove_u_le0_and_u_gt0():
    # --- Remove with U <= 0: FP 0.1, min TP 0.1 ---
    main, mask = single_remove_case(0.1, 0.1, block_other_margin=5.0, outside_margin=0.05)
    mi, mj = 0.1, 0.1
    u_exp = _u(mi, 0.0, mj, 1.0, -1.0)
    assert u_exp < 0
    point_exp = _point(mi, 0.0)
    pair_exp = _pair(mi, mj, -1.0)
    assert point_exp != pytest.approx(pair_exp, abs=1e-3)

    loss, stats = run_forward(main, mask, "v4_full")
    assert loss == pytest.approx(pair_exp, abs=1e-5)
    assert int(stats["e4_remove_n"]) == 1
    assert int(stats["e4_pair_remove_n"]) == 1 and int(stats["e4_point_remove_n"]) == 0
    assert int(stats["e4_u_le0_n"]) == 1 and int(stats["e4_u_gt0_n"]) == 0
    row = find_pixel(run_diag(main, mask, "v4_full"), 8 * 16 + 8)
    assert bool(row["remove"]) and bool(row["use_pair"])
    assert int(row["neighbor_flat_idx"]) == 10 * 16 + 10
    assert float(row["neighbor_margin"]) == pytest.approx(0.1, abs=1e-6)
    assert float(row["pair_sep"]) == pytest.approx(0.0, abs=1e-6)
    assert float(row["u"]) == pytest.approx(u_exp, abs=2e-5)

    loss, stats = run_forward(main, mask, "v4_point")
    assert loss == pytest.approx(point_exp, abs=1e-5)
    assert int(stats["e4_pair_remove_n"]) == 0 and int(stats["e4_point_remove_n"]) == 1
    loss, stats = run_forward(main, mask, "v4_pair")
    assert loss == pytest.approx(pair_exp, abs=1e-5)
    assert int(stats["e4_pair_remove_n"]) == 1 and int(stats["e4_point_remove_n"]) == 0

    # --- Remove with U > 0: FP 0.8, min TP 0.6 ---
    main2, mask2 = single_remove_case(0.8, 0.6, block_other_margin=5.0, outside_margin=0.05)
    mi2, mj2 = 0.8, 0.6
    u_exp2 = _u(mi2, 0.0, mj2, 1.0, -1.0)
    assert u_exp2 > 0
    point_exp2 = _point(mi2, 0.0)
    pair_exp2 = _pair(mi2, mj2, -1.0)
    assert point_exp2 != pytest.approx(pair_exp2, abs=1e-3)

    loss, stats = run_forward(main2, mask2, "v4_full")
    assert loss == pytest.approx(point_exp2, abs=1e-5)
    assert int(stats["e4_pair_remove_n"]) == 0 and int(stats["e4_point_remove_n"]) == 1
    assert int(stats["e4_u_gt0_n"]) == 1 and int(stats["e4_u_le0_n"]) == 0
    assert float(stats["e4_pair_selected_frac"]) == pytest.approx(0.0)
    assert float(stats["e4_pair_sep_mean_u_gt0"]) == pytest.approx(
        -(mi2 - mj2), abs=1e-5
    )
    assert float(stats["e4_pair_sep_mean_u_le0"]) == pytest.approx(0.0)
    assert float(stats["e4_pair_sep_positive_frac"]) == pytest.approx(0.0)
    diag = run_diag(main2, mask2, "v4_full")
    row = find_pixel(diag, 8 * 16 + 8)
    assert bool(row["neighbor_valid"]) and not bool(row["use_pair"])
    assert float(row["selected_loss"]) == pytest.approx(point_exp2, abs=1e-5)
    assert float(row["u"]) == pytest.approx(u_exp2, abs=2e-5)
    assert float(row["pair_sep"]) == pytest.approx(-(mi2 - mj2), abs=1e-6)

    loss, stats = run_forward(main2, mask2, "v4_pair")
    assert loss == pytest.approx(pair_exp2, abs=1e-5)
    assert int(stats["e4_pair_remove_n"]) == 1 and int(stats["e4_point_remove_n"]) == 0
    assert int(stats["e4_u_gt0_n"]) == 1
    assert float(stats["e4_pair_selected_frac"]) == pytest.approx(0.0)
    row = find_pixel(run_diag(main2, mask2, "v4_pair"), 8 * 16 + 8)
    assert bool(row["use_pair"])


def test_no_neighbor_fallback_to_point_loss():
    # Add at (8,8): fill the whole 9x9 window with predicted foreground (FP) so no
    # correct-background candidate exists; centre is Y=1,P=0 but neighbours P=1.
    size = 16
    mask = torch.zeros(1, size, size, dtype=torch.long)
    mask[0, 8, 8] = 1  # single GT foreground cell; all others background
    margin = torch.full((1, 1, size, size), -6.0)
    margin[0, 0, 4:13, 4:13] = 1.0  # window around centre predicted FG (FP)
    margin[0, 0, 8, 8] = -0.8  # centre FN -> structural Add via dilate(P,4)
    main = make_main(margin)
    diag = run_diag(main, mask, "v4_pair")
    row = find_pixel(diag, 8 * 16 + 8)
    assert bool(row["add"])
    assert not bool(row["neighbor_valid"])
    assert int(row["neighbor_flat_idx"]) == 0
    assert float(row["neighbor_margin"]) == pytest.approx(0.0)
    assert float(row["u"]) == pytest.approx(0.0)
    assert float(row["pair_sep"]) == pytest.approx(0.0)
    assert not bool(row["use_pair"])
    point_exp = _point(-0.8, 1.0)
    assert float(row["selected_loss"]) == pytest.approx(point_exp, abs=1e-5)
    for mode in MODES:
        loss, stats = run_forward(main, mask, mode)
        row = find_pixel(run_diag(main, mask, mode), 8 * 16 + 8)
        assert not bool(row["use_pair"])
        assert float(row["selected_loss"]) == pytest.approx(point_exp, abs=1e-5)
        assert int(stats["e4_no_neighbor_add_n"]) == 1
        assert int(stats["e4_pair_add_n"]) == 0
        assert int(stats["e4_point_add_n"]) == 1
        assert float(stats["e4_neighbor_cov_add"]) == pytest.approx(0.0)
        assert float(stats["e4_pair_selected_frac"]) == pytest.approx(0.0)
        assert float(stats["e4_u_mean"]) == pytest.approx(0.0)

    # Remove with no neighbour: GT foreground everywhere except centre background;
    # window around centre predicted background (FN) so no correct-FG candidate.
    mask2 = torch.ones(1, size, size, dtype=torch.long)
    mask2[0, 8, 8] = 0
    margin2 = torch.full((1, 1, size, size), -6.0)
    margin2[0, 0, 4:13, 4:13] = -1.0  # predicted BG (FN), including all correct-FG candidates
    margin2[0, 0, 8, 8] = 0.9  # centre FP -> structural Remove
    main2 = make_main(margin2)
    diag2 = run_diag(main2, mask2, "v4_full")
    row2 = find_pixel(diag2, 8 * 16 + 8)
    assert bool(row2["remove"]) and not bool(row2["add"])
    assert not bool(row2["neighbor_valid"])
    assert float(row2["selected_loss"]) == pytest.approx(_point(0.9, 0.0), abs=1e-5)
    for mode in MODES:
        loss, stats = run_forward(main2, mask2, mode)
        row = find_pixel(run_diag(main2, mask2, mode), 8 * 16 + 8)
        assert not bool(row["use_pair"])
        assert float(row["selected_loss"]) == pytest.approx(_point(0.9, 0.0), abs=1e-5)
        assert int(stats["e4_no_neighbor_remove_n"]) == 1
        assert int(stats["e4_pair_remove_n"]) == 0
        assert int(stats["e4_point_remove_n"]) == 1
        assert float(stats["e4_neighbor_cov_remove"]) == pytest.approx(0.0)
        assert float(stats["e4_pair_selected_frac"]) == pytest.approx(0.0)


@pytest.mark.parametrize("mode", MODES)
def test_normalization_and_mode_weights(mode):
    # Both directions non-empty: equal-weight mean of the two direction means.
    main, mask = mixed_case(batch=1)
    diag = run_diag(main, mask, mode)
    s, sc = diag["series"], diag["scalars"]
    add_mean = float(s["selected_loss"][s["add"]].mean().item())
    rem_mean = float(s["selected_loss"][s["remove"]].mean().item())
    assert int(s["add"].sum().item()) == 1 and int(s["remove"].sum().item()) == 1
    assert sc["e4_l_add"] == pytest.approx(add_mean, abs=1e-5)
    assert sc["e4_l_remove"] == pytest.approx(rem_mean, abs=1e-5)
    assert sc["e4_student"] == pytest.approx(0.5 * (add_mean + rem_mean), abs=1e-5)
    loss, stats = run_forward(main, mask, mode)
    assert loss == pytest.approx(0.5 * (add_mean + rem_mean), abs=1e-5)
    check_stats_finite(stats)

    # Only Add non-empty.
    main_a, mask_a = single_add_case(-0.1, -0.1)
    loss, stats = run_forward(main_a, mask_a, mode)
    assert int(stats["e4_add_n"]) == 1 and int(stats["e4_remove_n"]) == 0
    assert float(stats["e4_l_remove"]) == pytest.approx(0.0)
    assert float(stats["e4_student"]) == pytest.approx(float(stats["e4_l_add"]), abs=1e-6)
    assert loss == pytest.approx(float(stats["e4_l_add"]), abs=1e-5)
    assert float(stats["e4_m_remove_mean"]) == pytest.approx(0.0)
    assert float(stats["e4_remove_cov"]) == pytest.approx(0.0)

    # Only Remove non-empty.
    main_r, mask_r = single_remove_case(0.1, 0.1)
    loss, stats = run_forward(main_r, mask_r, mode)
    assert int(stats["e4_add_n"]) == 0 and int(stats["e4_remove_n"]) == 1
    assert float(stats["e4_l_add"]) == pytest.approx(0.0)
    assert float(stats["e4_student"]) == pytest.approx(float(stats["e4_l_remove"]), abs=1e-6)
    assert loss == pytest.approx(float(stats["e4_l_remove"]), abs=1e-5)
    assert float(stats["e4_m_add_mean"]) == pytest.approx(0.0)
    assert float(stats["e4_add_cov"]) == pytest.approx(0.0)


def test_empty_directories_return_graph_connected_zero():
    size = 16
    # All-ignore mask: no valid pixels at all.
    mask = torch.full((1, size, size), 255, dtype=torch.long)
    main = make_main(torch.full((1, 1, size, size), 1.3))
    main.requires_grad_(True)
    loss, teacher, stats = ECSRV4()(None, None, main, mask)
    assert teacher is None
    assert torch.is_tensor(loss) and loss.numel() == 1
    assert loss.requires_grad and loss.grad_fn is not None
    assert float(loss.detach().item()) == 0.0
    assert math.isfinite(float(loss.detach().item()))
    loss.backward()
    assert main.grad is not None
    assert torch.isfinite(main.grad).all()
    assert torch.all(main.grad == 0)
    check_stats_finite(stats)
    for v in stats.values():
        assert float(v.item()) == 0.0

    # All-background GT with all-negative margins: no FN/FP at all.
    mask2 = torch.zeros(1, size, size, dtype=torch.long)
    main2 = make_main(torch.full((1, 1, size, size), -2.0))
    main2.requires_grad_(True)
    loss2, _, stats2 = ECSRV4("v4_pair")(None, None, main2, mask2)
    assert float(loss2.detach().item()) == 0.0
    assert loss2.requires_grad and loss2.grad_fn is not None
    loss2.backward()
    assert torch.all(main2.grad == 0)
    assert int(stats2["e4_add_n"]) == 0 and int(stats2["e4_remove_n"]) == 0
    assert int(stats2["e4_fn_total"]) == 0 and int(stats2["e4_fp_total"]) == 0

    # All-change GT with all-positive margins: no errors either.
    mask3 = torch.ones(1, size, size, dtype=torch.long)
    main3 = make_main(torch.full((1, 1, size, size), 2.0))
    main3.requires_grad_(True)
    loss3, _, stats3 = ECSRV4("v4_full")(None, None, main3, mask3)
    assert float(loss3.detach().item()) == 0.0
    assert loss3.requires_grad and loss3.grad_fn is not None
    loss3.backward()
    assert torch.all(main3.grad == 0)
    assert int(stats3["e4_add_n"]) == 0 and int(stats3["e4_remove_n"]) == 0


def test_ignore_and_safe_zone_exclusion():
    size = 24
    mask = torch.zeros(1, size, size, dtype=torch.long)
    mask[0, 10:14, 10:14] = 255  # 4x4 ignore block
    mask[0, 12, 15] = 1  # GT foreground near ignore -> FN but unsafe (distance 2)
    mask[0, 1, 1] = 1  # GT foreground far from ignore -> structural Add
    margin = torch.full((1, 1, size, size), -1.0)
    main = make_main(margin)

    diag = run_diag(main, mask, "v4_pair")
    s, sc = diag["series"], diag["scalars"]
    valid = mask != 255
    n_valid = int(valid.sum().item())
    assert n_valid == size * size - 16
    assert len(s["flat_idx"]) == n_valid
    assert sc["valid_pixels_n"] == float(n_valid)

    # No ignore pixel appears in the series.
    ignored_flat = set((10 + dr) * size + (10 + dc) for dr in range(4) for dc in range(4))
    present_flat = set(s["flat_idx"].tolist())
    assert ignored_flat.isdisjoint(present_flat)

    # Reference masks from real_structure.
    P, Y, V, fn, fp, add, rem, correct = real_structure(margin.sigmoid(), mask)
    assert int(fn.sum().item()) == 2
    assert int(add.sum().item()) == 1
    add_pos = add[0, 0].nonzero(as_tuple=False)
    assert add_pos.tolist() == [[1, 1]]
    assert sc["e4_fn_total"] == 2.0
    assert sc["e4_fp_total"] == 0.0
    assert sc["e4_add_n"] == 1.0
    assert sc["e4_remove_n"] == 0.0
    assert sc["e4_add_cov"] == pytest.approx(0.5)
    assert sc["e4_remove_cov"] == pytest.approx(0.0)

    # Near-ignore FN is valid (in fn_total) but not structural (excluded from add);
    # its E4 selected_loss is zero.
    row_far = find_pixel(diag, 1 * size + 1)
    row_near = find_pixel(diag, 12 * size + 15)
    assert bool(row_far["add"])
    assert not bool(row_near["add"]) and not bool(row_near["remove"])
    assert not bool(row_near["neighbor_valid"])
    assert float(row_near["selected_loss"]) == pytest.approx(0.0)
    assert float(row_far["selected_loss"]) > 0.0
    # Far Add has neighbours (background valid pixels in its window; ignore is >8 away? ignore block at 10..13 is outside window 0..5)
    assert bool(row_far["neighbor_valid"])
    assert int(row_far["neighbor_flat_idx"]) != 1 * size + 1

    # Ignored pixels' flat indices not in series; y only 0/1 and V predicate holds.
    assert set(s["y"].unique().tolist()) <= {0.0, 1.0}
    # build y from mask row-major valid and compare
    y_exp = (mask == 1).float()[0][valid[0]]
    assert torch.equal(s["y"], y_exp)
    # ignore pixels are never neighbours: neighbour_flat_idx not in ignored set
    nz = s["neighbor_flat_idx"][s["neighbor_valid"]]
    assert set(nz.tolist()).isdisjoint(ignored_flat)


def test_gradients_pair_point_and_main_path():
    # v4_full on Add with U <= 0 -> pair loss selected; gradients to i and j only.
    mi, mj = -0.1, -0.1
    main, mask = single_add_case(mi, mj, default_margin=-6.0)
    # main class1 holds margin; class0 is 0.
    main = main.clone().requires_grad_(True)
    loss, _, stats = ECSRV4("v4_full")(None, None, main, mask)
    z = DELTA - (mi - mj)
    dsig = torch.sigmoid(torch.tensor(z, dtype=torch.float32)).item()
    loss.backward()
    g1 = main.grad[0, 1]
    g0 = main.grad[0, 0]
    assert torch.allclose(g0, -g1, atol=1e-6)
    assert g1[8, 8].item() == pytest.approx(-dsig, abs=1e-5)
    assert g1[9, 9].item() == pytest.approx(+dsig, abs=1e-5)
    expected_sparse = torch.zeros_like(g1)
    expected_sparse[8, 8] = -dsig
    expected_sparse[9, 9] = +dsig
    assert torch.allclose(g1, expected_sparse, atol=1e-6)
    assert torch.isfinite(main.grad).all()

    # v4_full on Add with U > 0 -> point loss; gradient only at error pixel i.
    mi2, mj2 = -2.0, -5.0
    main2, mask2 = single_add_case(mi2, mj2, default_margin=-6.0)
    main2 = main2.clone().requires_grad_(True)
    loss2, _, _ = ECSRV4("v4_full")(None, None, main2, mask2)
    loss2.backward()
    g12 = main2.grad[0, 1]
    expected_point_grad = -torch.sigmoid(torch.tensor(-mi2)).item()  # d/dm softplus(-m)
    assert g12[8, 8].item() == pytest.approx(expected_point_grad, abs=1e-5)
    sp2 = torch.zeros_like(g12)
    sp2[8, 8] = expected_point_grad
    assert torch.allclose(g12, sp2, atol=1e-6)

    # v4_pair still uses the pair loss for the U > 0 Add pixel.
    main2b, mask2b = single_add_case(mi2, mj2, default_margin=-6.0)
    main2b = main2b.clone().requires_grad_(True)
    loss2b, _, _ = ECSRV4("v4_pair")(None, None, main2b, mask2b)
    loss2b.backward()
    g1b = main2b.grad[0, 1]
    z2 = DELTA - (mi2 - mj2)
    dsig2 = torch.sigmoid(torch.tensor(z2)).item()
    assert g1b[8, 8].item() == pytest.approx(-dsig2, abs=1e-5)
    assert g1b[9, 9].item() == pytest.approx(+dsig2, abs=1e-5)

    # v4_point never uses the neighbour: gradient only at i, no j gradient.
    main3, mask3 = single_add_case(mi, mj, default_margin=-6.0)
    main3 = main3.clone().requires_grad_(True)
    loss3, _, _ = ECSRV4("v4_point")(None, None, main3, mask3)
    loss3.backward()
    g13 = main3.grad[0, 1]
    pg = -torch.sigmoid(torch.tensor(-mi)).item()
    assert g13[8, 8].item() == pytest.approx(pg, abs=1e-5)
    assert g13[9, 9].item() == pytest.approx(0.0, abs=1e-7)
    sp3 = torch.zeros_like(g13)
    sp3[8, 8] = pg
    assert torch.allclose(g13, sp3, atol=1e-6)

    # Remove pair gradient: loss=softplus(0.5 + mi - mj); d/dm_i=+sig(z), d/dm_j=-sig(z).
    main4, mask4 = single_remove_case(0.1, 0.1, block_other_margin=5.0, outside_margin=0.05)
    main4 = main4.clone().requires_grad_(True)
    loss4, _, stats4 = ECSRV4("v4_full")(None, None, main4, mask4)
    assert int(stats4["e4_pair_remove_n"]) == 1
    loss4.backward()
    g14 = main4.grad[0, 1]
    zr = DELTA + (0.1 - 0.1)
    sigr = torch.sigmoid(torch.tensor(zr)).item()
    assert g14[8, 8].item() == pytest.approx(+sigr, abs=1e-5)
    assert g14[10, 10].item() == pytest.approx(-sigr, abs=1e-5)
    sp4 = torch.zeros_like(g14)
    sp4[8, 8] = +sigr
    sp4[10, 10] = -sigr
    assert torch.allclose(g14, sp4, atol=1e-6)

    # Mixed batch gradients: finite, nonzero, and only through main margin (class0=-class1).
    main5, mask5 = mixed_case(batch=2)
    main5 = main5.clone().requires_grad_(True)
    loss5, _, _ = ECSRV4("v4_full")(None, None, main5, mask5)
    loss5.backward()
    assert main5.grad is not None and torch.isfinite(main5.grad).all()
    assert torch.allclose(main5.grad[:, 0], -main5.grad[:, 1], atol=1e-6)
    assert main5.grad[:, 1].abs().sum().item() > 0.0


@pytest.mark.parametrize("mask_val", [0, 1, 255])
@pytest.mark.parametrize("mval", [-50.0, 0.0, 50.0])
def test_degenerate_masks_finite_and_backward(mask_val, mval):
    size = 16
    mask = torch.full((1, size, size), mask_val, dtype=torch.long)
    base = torch.full((1, 1, size, size), mval)
    for mode in MODES:
        main = make_main(base)
        loss, tl, stats = ECSRV4(mode)(None, None, main, mask)
        assert tl is None
        assert torch.isfinite(loss).all()
        check_stats_finite(stats)
        # diagnose scalars also finite
        diag = ECSRV4(mode).diagnose_batch(None, None, main, mask)
        assert set(diag["scalars"].keys()) == SCALAR_KEYS
        for k, v in diag["scalars"].items():
            assert math.isfinite(v), (k, mask_val, mval, mode)
    main = make_main(base)
    main.requires_grad_(True)
    loss, _, _ = ECSRV4("v4_full")(None, None, main, mask)
    loss.backward()
    assert main.grad is not None and torch.isfinite(main.grad).all()


@pytest.mark.parametrize("mode", MODES)
def test_reference_mixed_batch(mode):
    main, mask = mixed_case(batch=2)
    margin = main[:, 1:2] - main[:, 0:1]
    exp_stats, rows = ref_forward(margin, mask, mode)
    assert exp_stats["e4_add_n"] == 2 and exp_stats["e4_remove_n"] == 2
    assert exp_stats["e4_pair_selected_frac"] == pytest.approx(1.0)
    assert exp_stats["e4_u_le0_n"] == 4 and exp_stats["e4_u_gt0_n"] == 0

    loss, stats = run_forward(main, mask, mode)
    assert_stats_close(stats, exp_stats)
    assert loss == pytest.approx(exp_stats["e4_student"], abs=1e-5)
    diag = run_diag(main, mask, mode)
    assert_stats_close_diag = {
        k: diag["scalars"][k] for k in STATS_KEYS
    }
    assert_stats_close(assert_stats_close_diag, exp_stats)
    assert_series_close(diag["series"], rows_to_series(rows))
    assert diag["scalars"]["valid_pixels_n"] == float(len(rows))
    assert diag["scalars"]["neighbor_error_n"] == float(sum(r["neighbor_valid"] for r in rows))


def _random_case(seed, batch=1, size=16):
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(batch, size, size, generator=g)
    mask = torch.where(
        r < 0.05,
        torch.full((batch, size, size), 255, dtype=torch.long),
        torch.where(
            r > 0.65,
            torch.ones(batch, size, size, dtype=torch.long),
            torch.zeros(batch, size, size, dtype=torch.long),
        ),
    )
    margin = torch.randn(batch, 1, size, size, generator=g) * 2.0
    return make_main(margin), mask


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_random_cases(mode, seed):
    main, mask = _random_case(seed, batch=1, size=16)
    margin = main[:, 1:2] - main[:, 0:1]
    exp_stats, rows = ref_forward(margin, mask, mode)
    loss, stats = run_forward(main, mask, mode)
    assert_stats_close(stats, exp_stats)
    assert loss == pytest.approx(exp_stats["e4_student"], abs=1e-5)
    diag = run_diag(main, mask, mode)
    assert_series_close(diag["series"], rows_to_series(rows))
    diag_stats = {k: diag["scalars"][k] for k in STATS_KEYS}
    assert_stats_close(diag_stats, exp_stats)


def test_diagnose_contract_keys_dtypes_and_values():
    main, mask = mixed_case(batch=2)
    valid = mask != 255
    B, H, W = mask.shape
    N = int(valid.sum().item())

    for mode in MODES:
        mod = ECSRV4(mode)
        diag = mod.diagnose_batch(None, None, main, mask)
        series, scalars = diag["series"], diag["scalars"]
        assert set(series.keys()) == SERIES_KEYS
        assert set(scalars.keys()) == SCALAR_KEYS
        for k, v in scalars.items():
            assert isinstance(v, float) and math.isfinite(v), (k, v)
        for k in SERIES_KEYS:
            t = series[k]
            assert torch.is_tensor(t) and t.dim() == 1 and t.numel() == N, k
            assert t.device.type == "cpu"
            assert t.dtype == SERIES_DTYPES[k], (k, t.dtype)
            assert t.requires_grad is False
            if t.dtype.is_floating_point:
                assert torch.isfinite(t).all(), k

        # Scalars mirror forward stats.
        loss, tl, stats = mod(None, None, main, mask)
        assert tl is None
        check_stats_finite(stats)
        for k in STATS_KEYS:
            assert scalars[k] == pytest.approx(float(stats[k].item()), abs=1e-5, rel=1e-5), k
        assert scalars["valid_pixels_n"] == float(N)
        assert scalars["neighbor_error_n"] == float(series["neighbor_valid"].sum().item())

        # Row-major flattening of valid pixels.
        img_exp = torch.arange(B).view(B, 1, 1).expand(B, H, W)[valid].to(torch.int32)
        flat_exp = torch.arange(H * W).view(1, H, W).expand(B, H, W)[valid].to(torch.int64)
        assert torch.equal(series["img_idx"], img_exp)
        assert torch.equal(series["flat_idx"], flat_exp)
        assert torch.equal(series["y"], (mask == 1).float()[valid])

        # Non-error pixels: zeros / False.
        err = series["add"] | series["remove"]
        assert not (series["add"] & series["remove"]).any()
        assert not series["neighbor_valid"][~err].any()
        assert not series["use_pair"][~err].any()
        for k in ("neighbor_flat_idx", "neighbor_margin", "u", "pair_sep", "selected_loss"):
            assert torch.all(series[k][~err] == 0), k
        # use_pair implies neighbor_valid.
        assert not (series["use_pair"] & ~series["neighbor_valid"]).any()

        # Per-pixel checks against independent brute force over series.
        flat_to_row = {}
        for idx in range(N):
            img = int(series["img_idx"][idx].item())
            fi = int(series["flat_idx"][idx].item())
            flat_to_row[(img, fi)] = idx
        for idx in range(N):
            if not bool(err[idx].item()):
                continue
            img = int(series["img_idx"][idx].item())
            fi = int(series["flat_idx"][idx].item())
            r, c = divmod(fi, W)
            mi = float(series["margin"][idx].item())
            is_add = bool(series["add"][idx].item())
            s_sign = 1.0 if is_add else -1.0
            y_i = 1.0 if is_add else 0.0
            y_j = 0.0 if is_add else 1.0
            # brute force correct candidates in the radius-4 window
            cands = []
            for ii in range(max(0, r - RADIUS), min(H, r + RADIUS + 1)):
                for jj in range(max(0, c - RADIUS), min(W, c + RADIUS + 1)):
                    if ii == r and jj == c:
                        continue
                    key = (img, ii * W + jj)
                    if key not in flat_to_row:
                        continue
                    jidx = flat_to_row[key]
                    yj = float(series["y"][jidx].item())
                    mj = float(series["margin"][jidx].item())
                    if is_add:
                        if yj == 0.0 and mj <= 0.0:
                            cands.append((mj, ii * W + jj))
                    else:
                        if yj == 1.0 and mj > 0.0:
                            cands.append((mj, ii * W + jj))
            has = len(cands) > 0
            assert bool(series["neighbor_valid"][idx].item()) == has
            if has:
                best = max(cands, key=lambda t: t[0]) if is_add else min(cands, key=lambda t: t[0])
                nfi = int(series["neighbor_flat_idx"][idx].item())
                nm = float(series["neighbor_margin"][idx].item())
                assert nfi != fi
                assert (img, nfi) in flat_to_row
                assert nm == pytest.approx(best[0], abs=1e-6)
                assert nfi == best[1]
                # neighbour margin equals neighbour pixel's margin
                jidx = flat_to_row[(img, nfi)]
                assert nm == pytest.approx(float(series["margin"][jidx].item()), abs=1e-6)
                u_exp = _u(mi, y_i, nm, y_j, s_sign)
                assert float(series["u"][idx].item()) == pytest.approx(u_exp, abs=2e-5)
                assert float(series["pair_sep"][idx].item()) == pytest.approx(
                    s_sign * (mi - nm), abs=1e-5
                )
                expect_pair = (
                    mode == "v4_pair"
                    or (mode == "v4_full" and u_exp <= 0)
                )
            else:
                assert float(series["u"][idx].item()) == pytest.approx(0.0)
                assert float(series["pair_sep"][idx].item()) == pytest.approx(0.0)
                expect_pair = False
            assert bool(series["use_pair"][idx].item()) == expect_pair
            if expect_pair:
                sel_exp = _pair(mi, float(series["neighbor_margin"][idx].item()), s_sign)
            else:
                sel_exp = _point(mi, y_i)
            assert float(series["selected_loss"][idx].item()) == pytest.approx(
                sel_exp, abs=2e-5
            )

        # Scalar aggregates derived from series.
        assert scalars["e4_add_n"] == int(series["add"].sum().item())
        assert scalars["e4_remove_n"] == int(series["remove"].sum().item())
        assert scalars["e4_pair_add_n"] == int(
            (series["add"] & series["use_pair"]).sum().item()
        )
        assert scalars["e4_pair_remove_n"] == int(
            (series["remove"] & series["use_pair"]).sum().item()
        )
        assert scalars["e4_point_add_n"] == int(
            (series["add"] & ~series["use_pair"]).sum().item()
        )
        assert scalars["e4_point_remove_n"] == int(
            (series["remove"] & ~series["use_pair"]).sum().item()
        )
        assert scalars["e4_no_neighbor_add_n"] == int(
            (series["add"] & ~series["neighbor_valid"]).sum().item()
        )
        assert scalars["e4_no_neighbor_remove_n"] == int(
            (series["remove"] & ~series["neighbor_valid"]).sum().item()
        )
        nv = series["neighbor_valid"]
        u = series["u"]
        assert scalars["e4_u_le0_n"] == int((nv & (u <= 0)).sum().item())
        assert scalars["e4_u_gt0_n"] == int((nv & (u > 0)).sum().item())
        assert scalars["e4_pair_selected_frac"] == pytest.approx(
            scalars["e4_u_le0_n"] / max(scalars["neighbor_error_n"], 1.0)
        )
        if int(nv.sum().item()) > 0:
            assert scalars["e4_u_mean"] == pytest.approx(
                float(u[nv].mean().item()), abs=1e-5
            )
            assert scalars["e4_pair_sep_mean_u_le0"] == pytest.approx(
                float(series["pair_sep"][nv & (u <= 0)].mean().item())
                if (nv & (u <= 0)).any()
                else 0.0,
                abs=1e-5,
            )
            assert scalars["e4_pair_sep_mean_u_gt0"] == pytest.approx(
                float(series["pair_sep"][nv & (u > 0)].mean().item())
                if (nv & (u > 0)).any()
                else 0.0,
                abs=1e-5,
            )
            assert scalars["e4_pair_sep_positive_frac"] == pytest.approx(
                float(((series["pair_sep"] > 0) & nv).sum().item()) / max(int(nv.sum().item()), 1)
            )
        assert scalars["e4_l_add"] == pytest.approx(
            float(series["selected_loss"][series["add"]].mean().item())
            if series["add"].any()
            else 0.0,
            abs=1e-5,
        )
        assert scalars["e4_l_remove"] == pytest.approx(
            float(series["selected_loss"][series["remove"]].mean().item())
            if series["remove"].any()
            else 0.0,
            abs=1e-5,
        )

        # Determinism.
        diag2 = mod.diagnose_batch(None, None, main, mask)
        assert diag2["scalars"] == scalars
        for k in SERIES_KEYS:
            assert torch.equal(diag2["series"][k], series[k])


def test_batch_statistics_aggregation_and_determinism():
    main, mask = mixed_case(batch=2)
    for mode in MODES:
        mod = ECSRV4(mode)
        l1, _, s1 = mod(None, None, main, mask)
        l2, _, s2 = mod(None, None, main, mask)
        assert torch.equal(l1, l2)
        for k in STATS_KEYS:
            assert torch.equal(s1[k], s2[k]), k
        check_stats_finite(s1)
        assert int(s1["e4_add_n"]) == 2 and int(s1["e4_remove_n"]) == 2
        assert int(s1["e4_fn_total"]) == 2 and int(s1["e4_fp_total"]) == 2
        assert int(s1["e4_no_neighbor_add_n"]) == 0
        assert int(s1["e4_no_neighbor_remove_n"]) == 0
        assert int(s1["e4_u_le0_n"]) == 4 and int(s1["e4_u_gt0_n"]) == 0
        assert float(s1["e4_pair_selected_frac"]) == pytest.approx(1.0)
        assert float(s1["e4_add_cov"]) == pytest.approx(1.0)
        assert float(s1["e4_remove_cov"]) == pytest.approx(1.0)
        assert float(s1["e4_neighbor_cov_add"]) == pytest.approx(1.0)
        assert float(s1["e4_neighbor_cov_remove"]) == pytest.approx(1.0)
        if mode == "v4_point":
            assert int(s1["e4_pair_add_n"]) == 0 and int(s1["e4_pair_remove_n"]) == 0
            assert int(s1["e4_point_add_n"]) == 2 and int(s1["e4_point_remove_n"]) == 2
        elif mode == "v4_pair":
            assert int(s1["e4_pair_add_n"]) == 2 and int(s1["e4_pair_remove_n"]) == 2
            assert int(s1["e4_point_add_n"]) == 0 and int(s1["e4_point_remove_n"]) == 0
        else:
            assert int(s1["e4_pair_add_n"]) == 2 and int(s1["e4_pair_remove_n"]) == 2
            assert int(s1["e4_point_add_n"]) == 0 and int(s1["e4_point_remove_n"]) == 0

        diag = mod.diagnose_batch(None, None, main, mask)
        sc = diag["scalars"]
        assert sc["valid_pixels_n"] == float(2 * (24 * 24 - 4))
        assert sc["neighbor_error_n"] == 4.0
        img = diag["series"]["img_idx"]
        assert set(img.unique().tolist()) == {0, 1}
        assert int((img == 0).sum().item()) == 24 * 24 - 4
        assert int((img == 1).sum().item()) == 24 * 24 - 4


def test_production_grid_256x256():
    size = 256
    g = torch.Generator().manual_seed(123)
    mask = torch.zeros(1, size, size, dtype=torch.long)
    mask[:, 20:80, 30:90] = 1
    mask[:, 150:220, 140:200] = 1
    mask[:, 60:70, 180:200] = 1
    mask[:, 0:16, 0:16] = 255
    margin = torch.randn(1, 1, size, size, generator=g) * 2.0
    main = make_main(margin)
    main.requires_grad_(True)

    mod = ECSRV4("v4_full")
    t0 = time.perf_counter()
    loss, tl, stats = mod(None, None, main, mask)
    assert tl is None
    loss.backward()
    elapsed = time.perf_counter() - t0
    assert torch.isfinite(loss)
    assert main.grad is not None and torch.isfinite(main.grad).all()
    check_stats_finite(stats)
    assert int(stats["e4_add_n"]) + int(stats["e4_remove_n"]) > 0
    assert elapsed < 10.0, f"256x256 forward+backward took {elapsed:.3f}s"

    t1 = time.perf_counter()
    diag = mod.diagnose_batch(None, None, main.detach(), mask)
    elapsed_diag = time.perf_counter() - t1
    valid_n = int((mask != 255).sum().item())
    assert diag["scalars"]["valid_pixels_n"] == float(valid_n)
    for k in SERIES_KEYS:
        assert diag["series"][k].numel() == valid_n
    assert elapsed_diag < 10.0, f"256x256 diagnose took {elapsed_diag:.3f}s"

    for mode in ("v4_point", "v4_pair"):
        with torch.no_grad():
            l, tl, s = mod(None, None, main.detach(), mask, mode=mode)
        assert tl is None and torch.isfinite(l)
        check_stats_finite(s)
