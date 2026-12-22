"""ECSR v6: 16-window error-region selection with worst-view replay loss (Run6).

Training-only.  The module itself has no trainable parameters and deployment
strips everything under ``ecsr.``.

E6 keeps the Run5 real-error region supervision but changes three things:

* four mutually exclusive error groups: structural FN (real_structure ``add``),
  remaining FN, near-background FP (FP within 4 px of GT foreground) and far
  background FP;
* per-image per-group window quotas (FN: 4 + 4, FP: ``8-k`` near + ``k`` far,
  ``k = clip(round(8 * FP_far / max(1, FP_far + FP_near)), 2, 6)``) that also
  set the per-group loss shares (quota / 16);
* for normal / +20% / -20% local-difference replay views, each valid pixel
  uses the worst view (ties prefer normal) in
  ``0.5 * sp(-z_normal) + 0.5 * sp(-z_worst)`` (``z = (2y-1) * m``), plus a
  protection term over the selected intervention region (W dilated by 4).

Reference equations (Run6 §4):

    L错 = mean_batch[ sum_group (quota_g / 16) *
                       mean_selected_windows(mean_error_pixels(l_fix)) ]
    L保 = 0.5 * A(protected_TN, sp(-z_worst)) + 0.5 * A(protected_TP, sp(-z_worst))
    L_E = L错 + 0.25 * L保
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ecsr import dilate, real_structure
from .ecsr_v5 import (
    WINDOW_SIZE,
    _as_mask,
    _grid_to_pixels,
    _groups_grid_to_pixels,
    _margin,
    _rand,
    _window_sum,
)

PROTECT_RADIUS = 4
PROTECT_MARGIN = 1.0
PROTECT_WEIGHT = 0.25
INTERVENTION_STRENGTH = 0.20

FN_STRUCT_QUOTA = 4
FN_REST_QUOTA = 4
FP_TOTAL_QUOTA = 8
FP_MIN_QUOTA = 2
FP_MAX_QUOTA = 6
TOTAL_SLOTS = 16
TOP_K = 8  # at most FP_TOTAL_QUOTA windows can be selected from one group

GROUP_NAMES = ("fn_struct", "fn_rest", "fp_near", "fp_far")
MODES = ("v6_full",)


class ECSRV6(nn.Module):
    """Run6 E6 region selection and worst-view replay loss (parameter-free)."""

    def __init__(self, mode: str = "v6_full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"ECSRV6 mode must be one of {MODES}, got {mode!r}")
        self.mode = mode

    def _resolve_mode(self, mode: Optional[str]) -> str:
        resolved = self.mode if mode is None else mode
        if resolved not in MODES:
            raise ValueError(f"ECSRV6 mode must be one of {MODES}, got {resolved!r}")
        return resolved

    @torch.no_grad()
    def select(
        self,
        main: torch.Tensor,
        mask: torch.Tensor,
        mode: Optional[str] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Select error windows from the normal-view prediction (detached)."""
        self._resolve_mode(mode)
        mask_t = _as_mask(mask)
        margin = _margin(main.float()).detach()  # (B,1,H,W)
        prob = margin.sigmoid()
        pred, y, valid, fn, fp, add, _rem, correct = real_structure(prob, mask_t)
        pred = pred[:, 0]
        y = y[:, 0]
        valid = valid[:, 0]
        fn = fn[:, 0]
        fp = fp[:, 0]
        add = add[:, 0]
        correct = correct[:, 0]
        batch, h, w = y.shape
        device = main.device

        near_gt = dilate(y.unsqueeze(1), PROTECT_RADIUS)[:, 0]
        groups = torch.stack(
            (fn & add, fn & ~add, fp & near_gt, fp & ~near_gt), dim=1
        )  # (B,4,H,W), mutually exclusive and covering every valid error
        groups = groups.to(device)

        gh = (h + WINDOW_SIZE - 1) // WINDOW_SIZE
        gw = (w + WINDOW_SIZE - 1) // WINDOW_SIZE
        counts = torch.stack(
            [_window_sum(groups[:, i : i + 1].float(), gh, gw) for i in range(4)], dim=1
        )  # (B,4,gh,gw), integer-valued pixel counts per window

        # FP quota k: far share of all FP pixels, rounded half up, clipped to [2, 6].
        fp_near_px = groups[:, 2].flatten(1).sum(dim=1).float()
        fp_far_px = groups[:, 3].flatten(1).sum(dim=1).float()
        fp_total = (fp_near_px + fp_far_px).clamp_min(1.0)
        ratio = (FP_TOTAL_QUOTA * fp_far_px / fp_total).clamp(0.0, FP_TOTAL_QUOTA)
        k_far = torch.floor(ratio + 0.5).clamp(FP_MIN_QUOTA, FP_MAX_QUOTA).long()
        quota = torch.stack(
            (
                torch.full_like(k_far, FN_STRUCT_QUOTA),
                torch.full_like(k_far, FN_REST_QUOTA),
                FP_TOTAL_QUOTA - k_far,
                k_far,
            ),
            dim=1,
        )  # (B,4)

        # Sort every group's windows by candidate count; ties use the fixed training
        # selection stream (same stream as Run5) and never let empty windows win.
        flat = counts.view(batch, 4, -1)
        tie = _rand((batch, 4, flat.shape[-1]), generator, device)
        score = flat + tie / float(WINDOW_SIZE * WINDOW_SIZE + 1)
        order = torch.argsort(score, dim=-1, descending=True)
        top_k = min(TOP_K, flat.shape[-1])
        top = order[..., :top_k]
        top_counts = torch.gather(flat, 2, top)
        rank = torch.arange(top_k, device=device).view(1, 1, -1)
        keep = (rank < quota.unsqueeze(-1)) & (top_counts > 0.5)
        sel_flat = torch.zeros_like(flat, dtype=torch.bool)
        sel_flat.scatter_(2, top, keep)
        win_sel = sel_flat.view(batch, 4, gh, gw)  # (B,4,gh,gw)

        selected = groups & _groups_grid_to_pixels(win_sel, (h, w))
        intervention_win = win_sel.any(dim=1)  # (B,gh,gw)
        intervention_pix = _grid_to_pixels(intervention_win, (h, w))
        intervention_region = dilate(intervention_pix.unsqueeze(1), PROTECT_RADIUS)[:, 0]

        state: Dict[str, Any] = {
            "y": y,
            "valid": valid,
            "pred": pred,
            "groups": groups,
            "counts": counts,
            "quota": quota,
            "k_far": k_far,
            "win_sel": win_sel,
            "selected": selected,
            "correct": correct,
            "intervention_win": intervention_win,
            "intervention_region": intervention_region & valid,
            "gh": gh,
            "gw": gw,
        }
        return state

    def region_loss(
        self,
        views: Union[torch.Tensor, Sequence[torch.Tensor]],
        mask: torch.Tensor,
        state: Dict[str, Any],
        mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """E6 loss for normal / +20% / -20% replay views sharing fixed selection."""
        self._resolve_mode(mode)
        if torch.is_tensor(views):
            views = (views, views, views)
        else:
            views = tuple(views)
        if len(views) == 1:
            views = (views[0], views[0], views[0])
        if len(views) != 3:
            raise ValueError(f"E6 region_loss expects 1 or 3 views, got {len(views)}")
        device = views[0].device
        y = state["y"].to(device).bool()
        valid = state["valid"].to(device).bool()
        win_sel = state["win_sel"].to(device).bool()  # (B,4,gh,gw)
        selected = state["selected"].to(device).bool()  # (B,4,H,W)
        quota = state["quota"].to(device).long()  # (B,4)
        region = state["intervention_region"].to(device).bool()
        batch, gh, gw = win_sel.shape[0], win_sel.shape[2], win_sel.shape[3]

        yf = y.float()
        sgn = 2.0 * yf - 1.0  # (B,H,W)
        margins = [_margin(v.float())[:, 0] for v in views]  # each (B,H,W)
        z = [sgn * m for m in margins]

        # Per-pixel worst view according to detached z; strict '<' keeps the earlier
        # view on ties, so normal wins, then plus, then minus.
        with torch.no_grad():
            z_det = [zi.detach() for zi in z]
            worst = z_det[0].clone()
            width = torch.zeros_like(worst, dtype=torch.long)
            for j in (1, 2):
                take = z_det[j] < worst
                width = torch.where(take, torch.full_like(width, j), width)
                worst = torch.where(take, z_det[j], worst)
        z_star = torch.where(width == 1, z[1], torch.where(width == 2, z[2], z[0]))

        sp0 = F.softplus(-z[0])
        sp_star = F.softplus(-z_star)
        loss_fix = 0.5 * sp0 + 0.5 * sp_star  # (B,H,W)

        # L_error: per group -> per selected window mean -> per image mean over
        # selected windows -> weighted by the fixed group share (quota/16).
        group_contrib: List[torch.Tensor] = []
        stats: Dict[str, torch.Tensor] = {}
        for g, name in enumerate(GROUP_NAMES):
            sel = selected[:, g].float()  # (B,H,W)
            num = _window_sum((loss_fix * sel).unsqueeze(1), gh, gw)  # (B,gh,gw)
            cnt = _window_sum(sel.unsqueeze(1), gh, gw)  # (B,gh,gw)
            valid_win = win_sel[:, g] & (cnt > 0.5)
            win_mean = num / cnt.clamp_min(1.0)
            nwin = valid_win.float().sum(dim=(1, 2))
            per_img = (win_mean * valid_win.float()).sum(dim=(1, 2)) / nwin.clamp_min(1.0)
            share = quota[:, g].float() / float(TOTAL_SLOTS)
            contrib = share * per_img
            group_contrib.append(contrib)
            stats[f"e6_error_{name}"] = contrib.detach().mean()
        loss_error = torch.stack(group_contrib, dim=0).sum(dim=0).mean()

        # Protection over W dilated by 4: normal-correct valid pixels that are either
        # near the normal decision boundary (|m| < 1) or flipped by a replay view.
        with torch.no_grad():
            m0 = margins[0].detach()
            pred_n = m0 > 0
            correct_n = pred_n == y
            wrong_p = (margins[1].detach() > 0) != y
            wrong_m = (margins[2].detach() > 0) != y
            protect = (
                valid
                & region
                & correct_n
                & ((m0.abs() < PROTECT_MARGIN) | wrong_p | wrong_m)
            )
            protect_tn = protect & ~y
            protect_tp = protect & y
        ptn_f = protect_tn.float()
        ptp_f = protect_tp.float()
        l_tn = (sp_star * ptn_f).sum() / ptn_f.sum().clamp_min(1.0)
        l_tp = (sp_star * ptp_f).sum() / ptp_f.sum().clamp_min(1.0)
        l_protect = 0.5 * l_tn + 0.5 * l_tp
        loss = loss_error + PROTECT_WEIGHT * l_protect

        sel_any = selected.any(dim=1) & valid
        stats.update(
            {
                "e6_error": loss_error.detach(),
                "e6_protect": l_protect.detach(),
                "e6_protect_tn": l_tn.detach(),
                "e6_protect_tp": l_tp.detach(),
                "e6_loss": loss.detach(),
                "e6_protect_n": protect.sum().to(torch.float32),
                "e6_protect_tn_n": protect_tn.sum().to(torch.float32),
                "e6_protect_tp_n": protect_tp.sum().to(torch.float32),
                "e6_worst_normal_n": ((width == 0) & sel_any).sum().to(torch.float32),
                "e6_worst_plus_n": ((width == 1) & sel_any).sum().to(torch.float32),
                "e6_worst_minus_n": ((width == 2) & sel_any).sum().to(torch.float32),
            }
        )
        return loss, stats

    @torch.no_grad()
    def select_stats(self, state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Selection coverage/quota diagnostics accumulated over batches."""
        groups = state["groups"].bool()
        selected = state["selected"].bool()
        win_sel = state["win_sel"].bool()
        counts = state["counts"]
        quota = state["quota"]
        region = state["intervention_region"].bool()
        win_pix = state["intervention_win"].bool()
        device = groups.device
        px = groups.flatten(2).sum(dim=2).float()  # (B,4)
        sel_px = selected.flatten(2).sum(dim=2).float()
        nonempty = counts > 0.5
        win_n = (win_sel & nonempty).flatten(2).sum(dim=2).float()
        any_n = nonempty.flatten(2).sum(dim=2).float()
        has = px > 0
        out: Dict[str, torch.Tensor] = {}
        for i, name in enumerate(GROUP_NAMES):
            ratio = torch.where(has[:, i], sel_px[:, i] / px[:, i].clamp_min(1.0),
                                torch.zeros_like(px[:, i]))
            out[f"e6_{name}_px_n"] = px[:, i].sum()
            out[f"e6_{name}_sel_n"] = sel_px[:, i].sum()
            out[f"e6_{name}_win_n"] = win_n[:, i].sum()
            out[f"e6_{name}_win_any_n"] = any_n[:, i].sum()
            out[f"e6_{name}_img_n"] = has[:, i].float().sum()
            out[f"e6_{name}_sel_ratio_img_mean"] = (ratio * has[:, i].float()).sum() / has[:, i].float().sum().clamp_min(1.0)
            out[f"e6_{name}_quota_sum"] = quota[:, i].float().sum()
            out[f"e6_{name}_share_mean"] = (quota[:, i].float() / float(TOTAL_SLOTS)).mean()
        out["e6_fn_px_n"] = px[:, 0].sum() + px[:, 1].sum()
        out["e6_fp_px_n"] = px[:, 2].sum() + px[:, 3].sum()
        out["e6_fp_near_px_n"] = px[:, 2].sum()
        out["e6_fp_far_px_n"] = px[:, 3].sum()
        out["e6_sel_total_n"] = sel_px.sum()
        out["e6_win_total_n"] = win_n.sum()
        out["e6_interv_win_n"] = win_pix.flatten(1).sum().float()
        out["e6_interv_region_px_n"] = (region.to(device)).flatten(1).sum().float()
        out["e6_k_fp_far_mean"] = state["k_far"].float().mean()
        out["e6_k_fp_far_sum"] = state["k_far"].float().sum()
        out["e6_interv_win_img_n"] = win_pix.flatten(1).any(dim=1).float().sum()
        out["e6_interv_region_any_img_n"] = region.to(device).flatten(1).any(dim=1).float().sum()
        return out

    def forward(
        self,
        views: Union[torch.Tensor, Sequence[torch.Tensor]],
        mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, None, Dict[str, torch.Tensor]]:
        if torch.is_tensor(views):
            main = views
            triple = (views, views, views)
        else:
            views = tuple(views)
            main = views[0]
            triple = views if len(views) == 3 else (main, main, main)
        state = self.select(main, mask, mode=mode, generator=generator)
        loss, stats = self.region_loss(triple, mask, state, mode=mode)
        out = self.select_stats(state)
        out.update(stats)
        return loss, None, out

    def summary(self) -> Dict[str, Any]:
        return {
            "module": "ECSRV6",
            "mode": self.mode,
            "window_size": WINDOW_SIZE,
            "group_names": list(GROUP_NAMES),
            "fn_quotas": [FN_STRUCT_QUOTA, FN_REST_QUOTA],
            "fp_quota_total": FP_TOTAL_QUOTA,
            "fp_quota_range": [FP_MIN_QUOTA, FP_MAX_QUOTA],
            "protect_radius": PROTECT_RADIUS,
            "protect_margin": PROTECT_MARGIN,
            "protect_weight": PROTECT_WEIGHT,
            "intervention_strength": INTERVENTION_STRENGTH,
        }

    @torch.no_grad()
    def diagnose_batch(
        self,
        views: Union[torch.Tensor, Sequence[torch.Tensor]],
        mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Diagnostic payload: scalars + flat per-pixel arrays for selection analysis."""
        if torch.is_tensor(views):
            main = views
            triple = (views, views, views)
        else:
            views = tuple(views)
            main = views[0]
            triple = views if len(views) == 3 else (main, main, main)
        state = self.select(main, mask, mode=mode, generator=generator)
        loss, stats = self.region_loss(triple, mask, state, mode=mode)
        out = self.select_stats(state)
        out.update(stats)
        scalars = {k: float(v.detach().float().item()) for k, v in out.items()}
        group_id = torch.zeros_like(state["y"], dtype=torch.long)
        for i in range(4):
            group_id = torch.where(state["groups"][:, i], torch.full_like(group_id, i + 1), group_id)
        return {
            "scalars": scalars,
            "series": {
                "y": state["y"].long(),
                "valid": state["valid"].long(),
                "group_id": group_id,
                "selected": state["selected"].any(dim=1).long(),
                "fp_near": state["groups"][:, 2].long(),
                "fp_far": state["groups"][:, 3].long(),
                "region": state["intervention_region"].long(),
                "loss": loss.detach(),
            },
        }
