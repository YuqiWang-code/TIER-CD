"""ECSR v4 (Run4, E4): neighbour-protected pair supervision, no repair teacher.

Training-only module with **no trainable parameters**.  It reads real structural
errors of the live main prediction and pairs each one with a correct neighbour
inside a radius-4 (9x9) window, then supervises either a point loss or a pair
ranking loss chosen by a detached local counterfactual benefit.

Modes (``MODES``)
----------------
``v4_full``
    Error pixel with a neighbour and detached ``U <= 0`` uses the pair ranking
    loss; error pixel without a neighbour or ``U > 0`` uses the point loss.
``v4_pair``
    Error pixel with a neighbour always uses the pair ranking loss; otherwise
    the point loss.
``v4_point``
    Every error pixel uses the point loss (same candidates as the other modes;
    neighbour pairing / U are still computed for diagnostics).

Exact definitions (all maps are ``(B, 1, H, W)`` bool or float32 unless noted)
----------------------------------------------------------------------------
``margin = main[:, 1:2].float() - main[:, 0:1].float()``  (logit difference)
``p = margin.detach().sigmoid()``
``P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)`` from
:mod:`models.innovations.ecsr` unchanged.  Note ``real_structure`` defines
``P = p > 0.5`` (margin exactly 0 predicts background), ``Y = mask == 1``,
``V = mask != 255``.  ``add`` is the structural Add subset of ``fn`` (missed
change, ``Y & ~P``) and ``rem`` the structural Remove subset of ``fp`` (false
change, ``~Y & P``); ``safe`` excludes pixels within 8 px of an ignore pixel and
the structural selector requires local evidence.  Both sets are mutually
exclusive and re-used exactly as returned.

Point loss: ``ell(m, y) = softplus(-(2y - 1) * m)``.  For Add ``y = 1`` so
``ell = softplus(-m)``; for Remove ``y = 0`` so ``ell = softplus(m)``.

Neighbour pairing (radius ``DELTA_RADIUS = 4``, i.e. a 9x9 window, centre
excluded):
* Add pixel: correct background candidates ``C_bg = V & ~Y & ~P`` in its 9x9
  window, choose the **maximum** margin neighbour (hardest TN).
* Remove pixel: correct foreground candidates ``C_fg = V & Y & P`` in its 9x9
  window, choose the **minimum** margin neighbour (hardest TP).
Selection uses detached margins and a masked ``max_pool2d`` (``return_indices``
gives the flat spatial index ``y*W + x``); min pooling is max pooling of
``-margin``.  Padding is ``-inf``, so out-of-image lanes never win, and for any
Add/Remove error pixel the centre cannot be in its candidate mask (an Add pixel
is ``Y=1, P=0``; a Remove pixel is ``Y=0, P=1``), so the centre is never
selected.  Ties follow ``max_pool2d``'s deterministic first-maximum choice.  The
selected neighbour index is discrete/stop-grad; the neighbour's **current**
margin is gathered from ``margin`` (gradient flows to both ``m_i`` and ``m_j``).

Counterfactual benefit (fully detached margins, ``delta = DELTA = 0.5``):
    ``s = +1`` for Add (``y_i = 1, y_j = 0``), ``s = -1`` for Remove
    (``y_i = 0, y_j = 1``)
    ``L0 = ell(m_i, y_i) + ell(m_j, y_j)``
    ``L1 = ell(m_i + s*delta, y_i) + ell(m_j + s*delta, y_j)``
    ``U = L0 - L1``
``U`` is computed for every error pixel with a neighbour in every mode (needed
for diagnostics); it is set to 0 where no neighbour exists.

Supervision:
* ``v4_point``: Add -> ``ell(m_i, 1)``; Remove -> ``ell(m_i, 0)``.
* ``v4_pair``: error with neighbour -> ``softplus(0.5 - s * (m_i - m_j))``;
  error without neighbour -> point loss.
* ``v4_full``: error with neighbour and detached ``U <= 0`` -> pair ranking;
  otherwise (no neighbour or ``U > 0``) -> point loss.
The pair gap 0.5 equals ``DELTA``.  All current margins (``m_i`` at the error
pixel and the gathered ``m_j`` at the selected neighbour) are differentiable.

Normalisation: per direction mean of the selected loss over all error pixels of
that direction (only ``add`` / only ``rem``), then equal-weight mean over
non-empty directions:
    ``L_add = sum(selected_add * add) / max(add_n, 1)``
    ``L_remove = sum(selected_remove * rem) / max(remove_n, 1)``
    ``present = (add_n > 0) + (remove_n > 0)``
    ``student_loss = (L_add + L_remove) / max(present, 1)``
An empty direction contributes a graph-connected zero; if both are empty the
result is a graph-connected zero (no NaN).  ``d1``/``d2``, ``generator`` and
``match_generator`` are accepted for interface compatibility only and ignored.

Stats (exact key set; scalar tensors, counts are int64, others float32;
all values are finite and detached)
----------------------------------------------------------------------------
``e4_student``, ``e4_l_add``, ``e4_l_remove`` (student / per-direction losses),
``e4_add_n``/``e4_remove_n`` (structural Add/Remove counts), ``e4_pair_add_n``/
``e4_pair_remove_n`` (error pixels actually using the pair loss, by direction),
``e4_point_add_n``/``e4_point_remove_n`` (error pixels using point loss, by
direction; complements of the pair counts), ``e4_no_neighbor_add_n``/
``e4_no_neighbor_remove_n`` (error pixels without a neighbour, regardless of
mode), ``e4_u_gt0_n``/``e4_u_le0_n`` (error pixels *with a neighbour* across both
directions grouped by detached ``U > 0`` / ``U <= 0``; computed in every mode),
``e4_pair_selected_frac = e4_u_le0_n / max(neighbour_error_n, 1)`` (for
``v4_full`` this equals the pair fraction among paired errors; for
``v4_point``/``v4_pair`` it is still the hypothetical ``U <= 0`` fraction),
``e4_fn_total``/``e4_fp_total`` (valid FN/FP pixel counts), ``e4_add_cov =
e4_add_n / max(fn_total, 1)``, ``e4_remove_cov = e4_remove_n / max(fp_total, 1)``,
``e4_neighbor_cov_add = paired_add_n / max(add_n, 1)`` and
``e4_neighbor_cov_remove = paired_remove_n / max(remove_n, 1)``,
``e4_pair_sep_mean_u_le0``/``e4_pair_sep_mean_u_gt0`` (mean of
``s * (m_i - m_j)`` over neighbour-error pixels grouped by detached ``U <= 0`` /
``U > 0``; 0 if group empty), ``e4_pair_sep_positive_frac`` (fraction of
neighbour-error pixels with ``s * (m_i - m_j) > 0``), ``e4_u_mean`` (mean
detached ``U`` over neighbour-error pixels), ``e4_m_add_mean``/
``e4_m_remove_mean`` (mean margin over Add/Remove pixels).

``diagnose_batch(...)`` runs the same math under ``torch.no_grad()`` and returns
``{"scalars": {...floats...}, "series": {...1-D CPU tensors...}}``.
``scalars`` mirrors every ``e4_*`` forward stat as a Python float plus
``valid_pixels_n`` (number of valid ``V`` pixels) and ``neighbor_error_n``
(number of error pixels with a neighbour).  Series are flattened over valid
pixels ``V`` in row-major ``(b, h, w)`` order (length ``N = V.sum()``):
``img_idx`` (int32 batch image index), ``flat_idx`` (int64 spatial flat index
``y*W + x``), ``y`` (float32 GT 0/1), ``margin`` (float32), ``add``/``remove``
(bool structural error masks), ``neighbor_valid`` (bool; true only for error
pixels with a selected neighbour), ``neighbor_flat_idx`` (int64 spatial index of
the selected neighbour, 0 elsewhere), ``neighbor_margin`` (float32 current
detached margin of that neighbour, 0 elsewhere), ``u`` (float32 detached
counterfactual benefit, 0 elsewhere), ``pair_sep`` (float32 ``s*(m_i-m_j)``, 0
elsewhere), ``use_pair`` (bool: pixel actually supervised by the pair loss in
the requested mode), ``selected_loss`` (float32 per-pixel selected loss, 0 for
non-error pixels).  The module uses no randomness and never modifies global RNG
state, training mode, or parameters/buffers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ecsr import real_structure

MODES = ("v4_full", "v4_point", "v4_pair")
ECSR_V4_MODES = MODES

DELTA = 0.5
RADIUS = 4

__all__ = [
    "ECSRV4",
    "MODES",
    "ECSR_V4_MODES",
    "DELTA",
    "RADIUS",
    "point_loss",
    "pair_ranking_loss",
    "counterfactual_benefit",
    "neighbor_pooling",
    "real_structure",
]


def point_loss(margin, y):
    """``ell(m, y) = softplus(-(2y - 1) * m)``; ``y`` may be a bool/float tensor or scalar."""
    y_f = y.float() if torch.is_tensor(y) else float(y)
    sign = 2.0 * y_f - 1.0
    return F.softplus(-sign * margin)


def pair_ranking_loss(margin_i, margin_j, s):
    """Pair ranking ``softplus(0.5 - s * (m_i - m_j))`` (``s=+1`` Add, ``-1`` Remove)."""
    return F.softplus(DELTA - s * (margin_i - margin_j))


def counterfactual_benefit(m_i, y_i, m_j, y_j, s, delta=DELTA):
    """Detached counterfactual benefit ``U = L0 - L1`` of shifting both margins by ``s*delta``.

    ``L0 = ell(m_i, y_i) + ell(m_j, y_j)`` and
    ``L1 = ell(m_i + s*delta, y_i) + ell(m_j + s*delta, y_j)`` using detached margins.
    """
    m_i = m_i.detach()
    m_j = m_j.detach()
    l0 = point_loss(m_i, y_i) + point_loss(m_j, y_j)
    l1 = point_loss(m_i + s * delta, y_i) + point_loss(m_j + s * delta, y_j)
    return l0 - l1


def _window_max_argmax(score, candidate, radius):
    """Max of ``score`` over a ``(2r+1)x(2r+1)`` window among ``candidate`` pixels.

    ``score`` is already detached; ``candidate`` is a bool mask of the same shape.
    Returns ``(values, flat_indices)`` with flat spatial indices ``y*W + x`` (in
    ``[0, H*W)``) of the first maximum returned by ``max_pool2d``; ``values`` is
    ``-inf`` where the window has no candidate (indices are then arbitrary and
    must be masked by the caller via ``isfinite(values)``).
    """
    masked = score.masked_fill(~candidate, float("-inf"))
    kernel = 2 * radius + 1
    with torch.no_grad():
        values, indices = F.max_pool2d(
            masked, kernel, stride=1, padding=radius, return_indices=True
        )
    return values, indices.long()


def neighbor_pooling(margin, P, Y, V, radius=RADIUS):
    """Hardest correct neighbour in a radius-``radius`` window for Add and Remove.

    Add pixels pair with the maximum-margin correct background
    (``V & ~Y & ~P``); Remove pixels pair with the minimum-margin correct
    foreground (``V & Y & P``).  Selection uses detached margins and is
    stop-grad/discrete.  For any Add/Remove error pixel the centre cannot be in
    its own candidate set, so centre exclusion is automatic.

    Returns a dict with keys ``add_nb_margin`` (max margin, ``-inf`` if no
    candidate), ``add_nb_idx`` (flat spatial index, ``(B,1,H,W)`` int64),
    ``remove_nb_margin`` (min margin, ``+inf`` if no candidate),
    ``remove_nb_idx`` (flat spatial index), all derived from the detached margin.
    """
    m_det = margin.detach().float()
    with torch.no_grad():
        cand_bg = V & (~Y) & (~P)
        cand_fg = V & Y & P
        add_nb_margin, add_nb_idx = _window_max_argmax(m_det, cand_bg, radius)
        neg_min, remove_nb_idx = _window_max_argmax(-m_det, cand_fg, radius)
        # -max(-m) = min(m); no candidate (-inf) maps to +inf.
        remove_nb_margin = torch.where(
            torch.isfinite(neg_min),
            -neg_min,
            torch.full_like(neg_min, float("inf")),
        )
        hw = margin.shape[-2] * margin.shape[-1]
        add_nb_idx = add_nb_idx.clamp_(0, hw - 1)
        remove_nb_idx = remove_nb_idx.clamp_(0, hw - 1)
    return {
        "add_nb_margin": add_nb_margin,
        "add_nb_idx": add_nb_idx,
        "remove_nb_margin": remove_nb_margin,
        "remove_nb_idx": remove_nb_idx,
    }


class ECSRV4(nn.Module):
    """Run4 E4 neighbour-protected pair supervision (training-only, no teacher)."""

    def __init__(self, mode="v4_full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v4 mode: {mode}")
        self.mode = mode

    def _forward_impl(self, main, mask, mode):
        margin = main[:, 1:2].float() - main[:, 0:1].float()
        p = margin.detach().sigmoid()
        P, Y, V, fn, fp, add, rem, correct = real_structure(p, mask)

        nb = neighbor_pooling(margin, P, Y, V, RADIUS)
        add_nb_avail = add & torch.isfinite(nb["add_nb_margin"])
        rem_nb_avail = rem & torch.isfinite(nb["remove_nb_margin"])
        add_no_nb = add & (~add_nb_avail)
        rem_no_nb = rem & (~rem_nb_avail)

        # Gather CURRENT (differentiable) neighbour margins at the selected indices.
        batch, _, height, width = margin.shape
        flat_n = height * width
        margin_flat = margin.reshape(batch, 1, flat_n)
        add_idx = nb["add_nb_idx"].reshape(batch, 1, flat_n)
        rem_idx = nb["remove_nb_idx"].reshape(batch, 1, flat_n)
        add_nb_margin = torch.gather(margin_flat, 2, add_idx).reshape_as(margin)
        rem_nb_margin = torch.gather(margin_flat, 2, rem_idx).reshape_as(margin)

        # Point losses: Add (y_i=1) -> softplus(-m); Remove (y_i=0) -> softplus(m).
        point_add = F.softplus(-margin)
        point_rem = F.softplus(margin)
        # Pair ranking with current margins: Add s=+1, Remove s=-1.
        pair_add = pair_ranking_loss(margin, add_nb_margin, 1.0)
        pair_rem = pair_ranking_loss(margin, rem_nb_margin, -1.0)

        # Detached counterfactual benefit U (0 where no neighbour).
        m_det = margin.detach()
        add_nb_det = add_nb_margin.detach()
        rem_nb_det = rem_nb_margin.detach()
        u_add = counterfactual_benefit(m_det, 1.0, add_nb_det, 0.0, 1.0, DELTA)
        u_rem = counterfactual_benefit(m_det, 0.0, rem_nb_det, 1.0, -1.0, DELTA)
        u_le0_add = u_add <= 0
        u_le0_rem = u_rem <= 0

        if mode == "v4_point":
            pair_add_mask = torch.zeros_like(add)
            pair_rem_mask = torch.zeros_like(rem)
        elif mode == "v4_pair":
            pair_add_mask = add_nb_avail
            pair_rem_mask = rem_nb_avail
        else:  # v4_full
            pair_add_mask = add_nb_avail & u_le0_add
            pair_rem_mask = rem_nb_avail & u_le0_rem
        point_add_mask = add & (~pair_add_mask)
        point_rem_mask = rem & (~pair_rem_mask)

        loss_add = torch.where(pair_add_mask, pair_add, point_add)
        loss_rem = torch.where(pair_rem_mask, pair_rem, point_rem)

        add_n = add.sum()
        rem_n = rem.sum()
        add_n_f = add_n.float().clamp_min(1.0)
        rem_n_f = rem_n.float().clamp_min(1.0)
        l_add = (loss_add * add.float()).sum() / add_n_f
        l_remove = (loss_rem * rem.float()).sum() / rem_n_f
        present = (add_n > 0).float() + (rem_n > 0).float()
        student = (l_add + l_remove) / present.clamp_min(1.0)

        return {
            "margin": margin,
            "P": P,
            "Y": Y,
            "V": V,
            "fn": fn,
            "fp": fp,
            "add": add,
            "rem": rem,
            "correct": correct,
            "add_nb_avail": add_nb_avail,
            "rem_nb_avail": rem_nb_avail,
            "add_no_nb": add_no_nb,
            "rem_no_nb": rem_no_nb,
            "add_nb_margin": add_nb_margin,
            "rem_nb_margin": rem_nb_margin,
            "add_nb_idx": nb["add_nb_idx"],
            "rem_nb_idx": nb["remove_nb_idx"],
            "u_add": u_add,
            "u_rem": u_rem,
            "pair_add_mask": pair_add_mask,
            "pair_rem_mask": pair_rem_mask,
            "point_add_mask": point_add_mask,
            "point_rem_mask": point_rem_mask,
            "loss_add": loss_add,
            "loss_rem": loss_rem,
            "l_add": l_add,
            "l_remove": l_remove,
            "student": student,
        }

    @torch.no_grad()
    def _stats_from_state(self, state):
        margin_d = state["margin"].detach().float()
        add = state["add"]
        rem = state["rem"]
        add_nb = state["add_nb_avail"]
        rem_nb = state["rem_nb_avail"]

        add_n = add.sum()
        rem_n = rem.sum()
        add_n_f = add_n.float().clamp_min(1.0)
        rem_n_f = rem_n.float().clamp_min(1.0)
        pair_add_n = state["pair_add_mask"].sum()
        pair_rem_n = state["pair_rem_mask"].sum()
        point_add_n = state["point_add_mask"].sum()
        point_rem_n = state["point_rem_mask"].sum()
        no_nb_add_n = state["add_no_nb"].sum()
        no_nb_rem_n = state["rem_no_nb"].sum()

        u_add = state["u_add"].detach().float()
        u_rem = state["u_rem"].detach().float()
        u_le0_add = add_nb & (u_add <= 0)
        u_le0_rem = rem_nb & (u_rem <= 0)
        u_gt0_add = add_nb & (u_add > 0)
        u_gt0_rem = rem_nb & (u_rem > 0)
        u_le0_n = u_le0_add.sum() + u_le0_rem.sum()
        u_gt0_n = u_gt0_add.sum() + u_gt0_rem.sum()

        nb_errors_n = add_nb.sum() + rem_nb.sum()
        nb_errors_f = nb_errors_n.float().clamp_min(1.0)
        pair_selected_frac = u_le0_n.float() / nb_errors_f

        # s*(m_i - m_j): Add s=+1, Remove s=-1.
        sep_add = margin_d - state["add_nb_margin"].detach().float()
        sep_rem = -(margin_d - state["rem_nb_margin"].detach().float())

        sep_le0_num = (
            (sep_add * u_le0_add.float()).sum() + (sep_rem * u_le0_rem.float()).sum()
        )
        sep_gt0_num = (
            (sep_add * u_gt0_add.float()).sum() + (sep_rem * u_gt0_rem.float()).sum()
        )
        sep_mean_u_le0 = sep_le0_num / u_le0_n.float().clamp_min(1.0)
        sep_mean_u_gt0 = sep_gt0_num / u_gt0_n.float().clamp_min(1.0)

        sep_pos_n = (add_nb & (sep_add > 0)).sum() + (rem_nb & (sep_rem > 0)).sum()
        sep_pos_frac = sep_pos_n.float() / nb_errors_f

        u_num = (u_add * add_nb.float()).sum() + (u_rem * rem_nb.float()).sum()
        u_mean = u_num / nb_errors_f

        m_add_mean = (margin_d * add.float()).sum() / add_n_f
        m_rem_mean = (margin_d * rem.float()).sum() / rem_n_f

        fn_total = state["fn"].sum()
        fp_total = state["fp"].sum()
        add_cov = add_n.float() / fn_total.float().clamp_min(1.0)
        rem_cov = rem_n.float() / fp_total.float().clamp_min(1.0)
        nb_cov_add = add_nb.sum().float() / add_n_f
        nb_cov_rem = rem_nb.sum().float() / rem_n_f

        stats = {
            "e4_student": state["student"].detach().float(),
            "e4_l_add": state["l_add"].detach().float(),
            "e4_l_remove": state["l_remove"].detach().float(),
            "e4_add_n": add_n,
            "e4_remove_n": rem_n,
            "e4_pair_add_n": pair_add_n,
            "e4_pair_remove_n": pair_rem_n,
            "e4_point_add_n": point_add_n,
            "e4_point_remove_n": point_rem_n,
            "e4_no_neighbor_add_n": no_nb_add_n,
            "e4_no_neighbor_remove_n": no_nb_rem_n,
            "e4_u_gt0_n": u_gt0_n,
            "e4_u_le0_n": u_le0_n,
            "e4_pair_selected_frac": pair_selected_frac,
            "e4_fn_total": fn_total,
            "e4_fp_total": fp_total,
            "e4_add_cov": add_cov,
            "e4_remove_cov": rem_cov,
            "e4_neighbor_cov_add": nb_cov_add,
            "e4_neighbor_cov_remove": nb_cov_rem,
            "e4_pair_sep_mean_u_le0": sep_mean_u_le0,
            "e4_pair_sep_mean_u_gt0": sep_mean_u_gt0,
            "e4_pair_sep_positive_frac": sep_pos_frac,
            "e4_u_mean": u_mean,
            "e4_m_add_mean": m_add_mean,
            "e4_m_remove_mean": m_rem_mean,
        }
        return stats

    def forward(
        self, d1, d2, main, mask, generator=None, mode=None, match_generator=None
    ):
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v4 mode: {mode}")
        state = self._forward_impl(main, mask, mode)
        stats = self._stats_from_state(state)
        return state["student"], None, stats

    def diagnose_batch(
        self, d1, d2, main, mask, generator=None, mode=None, match_generator=None
    ):
        """No-grad diagnostics: ``{"scalars": {...floats...}, "series": {...1-D CPU...}}``."""
        mode = self.mode if mode is None else mode
        if mode not in MODES:
            raise ValueError(f"unknown ECSR v4 mode: {mode}")
        with torch.no_grad():
            state = self._forward_impl(main, mask, mode)
            stats = self._stats_from_state(state)

            V = state["V"]
            valid = V[:, 0]
            valid_cpu = valid.detach().cpu()
            batch, _, height, width = V.shape
            n_valid = int(valid.sum().item())
            device = V.device

            def map3(x):
                return x[:, 0] if (x.dim() == 4 and x.shape[1] == 1) else x

            def flat_f32(x):
                return map3(x).detach().float().cpu()[valid_cpu].reshape(-1).contiguous()

            def flat_bool(x):
                return map3(x).detach().to(torch.bool).cpu()[valid_cpu].reshape(-1).contiguous()

            def flat_i64(x):
                return map3(x).detach().long().cpu()[valid_cpu].reshape(-1).contiguous()

            add = state["add"]
            rem = state["rem"]
            add_nb = state["add_nb_avail"]
            rem_nb = state["rem_nb_avail"]
            zeros = torch.zeros_like(state["margin"])

            add_nb_margin = state["add_nb_margin"].detach().float()
            rem_nb_margin = state["rem_nb_margin"].detach().float()
            add_nb_idx = state["add_nb_idx"].long()
            rem_nb_idx = state["rem_nb_idx"].long()
            zero_idx = torch.zeros_like(add_nb_idx)

            neighbor_valid = add_nb | rem_nb
            neighbor_flat_idx = torch.where(
                add_nb, add_nb_idx, torch.where(rem_nb, rem_nb_idx, zero_idx)
            )
            neighbor_margin = torch.where(
                add_nb,
                add_nb_margin,
                torch.where(rem_nb, rem_nb_margin, zeros),
            )
            u_combined = torch.where(
                add_nb,
                state["u_add"],
                torch.where(rem_nb, state["u_rem"], zeros),
            )
            margin_d = state["margin"].detach().float()
            sep_add = margin_d - add_nb_margin
            sep_rem = -(margin_d - rem_nb_margin)
            pair_sep = torch.where(
                add_nb, sep_add, torch.where(rem_nb, sep_rem, zeros)
            )
            use_pair = state["pair_add_mask"] | state["pair_rem_mask"]
            selected_loss = (
                state["loss_add"] * add.float() + state["loss_rem"] * rem.float()
            ).detach()

            img_idx = (
                torch.arange(batch, device=device)
                .view(batch, 1, 1)
                .expand(batch, height, width)[valid]
                .to(torch.int32)
                .cpu()
                .reshape(-1)
                .contiguous()
            )
            flat_idx = (
                torch.arange(height * width, device=device)
                .view(1, height, width)
                .expand(batch, height, width)[valid]
                .to(torch.int64)
                .cpu()
                .reshape(-1)
                .contiguous()
            )

            series = {
                "img_idx": img_idx,
                "flat_idx": flat_idx,
                "y": flat_f32(state["Y"]),
                "margin": flat_f32(state["margin"]),
                "add": flat_bool(add),
                "remove": flat_bool(rem),
                "neighbor_valid": flat_bool(neighbor_valid),
                "neighbor_flat_idx": flat_i64(neighbor_flat_idx),
                "neighbor_margin": flat_f32(neighbor_margin),
                "u": flat_f32(u_combined),
                "pair_sep": flat_f32(pair_sep),
                "use_pair": flat_bool(use_pair),
                "selected_loss": flat_f32(selected_loss),
            }

            scalars = {
                key: float(value.detach().float().item())
                for key, value in stats.items()
            }
            scalars["valid_pixels_n"] = float(n_valid)
            scalars["neighbor_error_n"] = float(
                (add_nb.sum() + rem_nb.sum()).item()
            )
        return {"scalars": scalars, "series": series}
