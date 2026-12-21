"""ECSR v5: Run5 region supervision, evidence weighting and local intervention.

The module has no trainable parameters.  All selections are made from the
detached main prediction of the current batch, so the deployment graph and the
C1 parameter set stay unchanged.  Modes:

* ``v5_region``     - R: four error-group region losses + protected neighbours.
* ``v5_noprotect``  - R without the neighbourhood protection term.
* ``v5_evidence``   - R with teacher evidence weights in ``[0.5, 1.5]``.
* ``v5_full``       - E5: R on normal / +20% / -20% local difference replays.
* ``v5_random``     - E5 with the same number of randomly placed windows.
* ``v5_joint``      - E5 replays with teacher evidence weights on all three views.

``v5_evidence`` does not need the E5 feature replay; the model applies the
teacher evidence and calls :meth:`ECSRV5.forward` once.  ``v5_full`` and
``v5_random`` / ``v5_joint`` compose the three training views inside
``TIERBaseline.forward`` and call :meth:`ECSRV5.region_loss` on each view.
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ecsr import dilate, real_structure

WINDOW_SIZE = 16
MAX_WINDOWS = 4
PROTECT_RADIUS = 4
PROTECT_MARGIN = 1.0
PROTECT_WEIGHT = 0.25
INTERVENTION_STRENGTH = 0.20

MODES = ("v5_region", "v5_noprotect", "v5_evidence", "v5_full", "v5_random", "v5_joint")
GROUP_NAMES = ("fn_struct", "fn_rest", "fp_struct", "fp_rest")


def _as_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 4:
        if mask.shape[1] != 1:
            raise ValueError(f"mask channels must be 1, got {tuple(mask.shape)}")
        mask = mask[:, 0]
    if mask.dim() != 3:
        raise ValueError(f"mask must be (B,H,W) or (B,1,H,W), got {tuple(mask.shape)}")
    return mask


def _margin(main: torch.Tensor) -> torch.Tensor:
    if main.dim() != 4 or main.shape[1] != 2:
        raise ValueError(f"main logits must be (B,2,H,W), got {tuple(main.shape)}")
    return main[:, 1:2].float() - main[:, 0:1].float()


def _rand(shape: Tuple[int, ...], generator: Optional[torch.Generator], device: torch.device) -> torch.Tensor:
    if generator is None:
        return torch.rand(shape, device=device)
    return torch.rand(shape, generator=generator, device=generator.device).to(device)


def _randperm_uniform(n: int, generator: Optional[torch.Generator], device: torch.device) -> torch.Tensor:
    if n <= 1:
        return torch.arange(n, device=device)
    if generator is None:
        return torch.randperm(n, device=device)
    return torch.randperm(n, generator=generator, device=generator.device).to(device)


def _window_sum(x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Sum ``x`` (B,1,H,W) over a padded ``gh x gw`` grid of 16x16 windows."""
    h, w = x.shape[-2:]
    pad_h = gh * WINDOW_SIZE - h
    pad_w = gw * WINDOW_SIZE - w
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return F.avg_pool2d(x, WINDOW_SIZE, WINDOW_SIZE, 0).squeeze(1) * float(WINDOW_SIZE * WINDOW_SIZE)


def _grid_to_pixels(grid: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Expand a (B,gh,gw) bool grid to (B,H,W) pixel coverage."""
    h, w = target_hw
    pix = grid.unsqueeze(1).repeat_interleave(WINDOW_SIZE, dim=2).repeat_interleave(WINDOW_SIZE, dim=3)
    return pix[:, 0, :h, :w]


def _groups_grid_to_pixels(grid: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Expand a (B,G,gh,gw) bool grid to (B,G,H,W)."""
    h, w = target_hw
    pix = grid.unsqueeze(2).repeat_interleave(WINDOW_SIZE, dim=3).repeat_interleave(WINDOW_SIZE, dim=4)
    return pix[:, :, 0, :h, :w]


def windows_to_feature(windows: torch.Tensor, size: Tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
    """Map a (B,gh,gw) window mask to a (B,1,h,w) float mask for a feature map."""
    x = windows.float().unsqueeze(1).repeat_interleave(WINDOW_SIZE, dim=2).repeat_interleave(WINDOW_SIZE, dim=3)
    if x.shape[-2:] != tuple(size):
        x = F.interpolate(x, size=tuple(size), mode="nearest")
    return x.to(dtype=dtype)


def _normalize_evidence(
    evidence: Dict[str, Any], batch: int, target_hw: Tuple[int, int], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    if not isinstance(evidence, dict) or "q_fn" not in evidence or "q_fp" not in evidence:
        raise ValueError("evidence must be a dict with q_fn and q_fp tensors")
    h, w = target_hw
    out = []
    for key in ("q_fn", "q_fp"):
        q = evidence[key]
        if not torch.is_tensor(q):
            raise TypeError(f"evidence[{key}] must be a tensor")
        q = q.detach().float()
        if q.dim() == 4:
            if q.shape[1] != 1:
                raise ValueError(f"evidence[{key}] channels must be 1, got {tuple(q.shape)}")
            q = q[:, 0]
        if q.dim() != 3 or q.shape[0] != batch:
            raise ValueError(f"evidence[{key}] must be (B,H,W), got {tuple(q.shape)}")
        if q.shape[-2:] != (h, w):
            q = F.interpolate(q.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        q = q.to(device).clamp(0.0, 1.0)
        out.append(q)
    return out[0], out[1], bool(evidence.get("shuffle", False))


def _shuffle_q(
    q: torch.Tensor,
    selected: torch.Tensor,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """Permute evidence weights across selected windows inside each error group."""
    if selected.dim() != 4:
        raise ValueError("selected must be (B,4,H,W)")
    out = q.clone()
    batch = out.shape[0]
    flat = out.reshape(batch, -1)
    for b in range(batch):
        for g in range(selected.shape[1]):
            idx = torch.nonzero(selected[b, g].reshape(-1), as_tuple=False).squeeze(1)
            n = idx.numel()
            if n <= 1:
                continue
            vals = flat[b, idx]
            flat[b, idx] = vals[_randperm_uniform(n, generator, q.device)]
    return out


class ECSRV5(nn.Module):
    """Training-only region supervision / local intervention module."""

    def __init__(self, mode: str = "v5_region"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"ECSRV5 mode must be one of {MODES}, got {mode!r}")
        self.mode = mode

    def _resolve_mode(self, mode: Optional[str]) -> str:
        resolved = self.mode if mode is None else mode
        if resolved not in MODES:
            raise ValueError(f"ECSR v5 mode must be one of {MODES}, got {resolved!r}")
        return resolved

    @torch.no_grad()
    def select(
        self,
        main: torch.Tensor,
        mask: torch.Tensor,
        mode: Optional[str] = None,
        generator: Optional[torch.Generator] = None,
        random_generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Detached selection of error groups and windows for one batch."""
        resolved = self._resolve_mode(mode)
        mask_t = _as_mask(mask)
        margin = _margin(main).detach()
        batch, _, h, w = margin.shape
        device = margin.device
        # Use the main head's own detached prediction, matching E4/E4_POINT.
        # ``real_structure`` expects the class-1 probability (B, 1, H, W).
        prob = margin.sigmoid()
        pred, y, valid, fn, fp, add, rem, correct = real_structure(prob, mask_t)
        y4 = y
        pred = pred[:, 0]
        y = y[:, 0]
        valid = valid[:, 0]
        fn = fn[:, 0]
        fp = fp[:, 0]
        add = add[:, 0]
        rem = rem[:, 0]
        correct = correct[:, 0]

        groups = torch.stack(
            (fn & add, fn & ~add, fp & rem, fp & ~rem), dim=1
        )  # (B,4,H,W); groups are disjoint and cover all valid errors.
        # Diagnostic sub-types required by the Run5 plan: whole-block misses,
        # inner misses, boundary spill-over and far-background false positives.
        # The four sub-types are mutually exclusive and also cover all valid errors.
        fn_near_pred = dilate(pred.unsqueeze(1), 4).squeeze(1)
        fp_near_gt = dilate(y4, 4).squeeze(1)
        subtypes = {
            "whole_miss": fn & ~fn_near_pred,
            "inner_miss": fn & fn_near_pred,
            "boundary_spill": fp & fp_near_gt,
            "far_bg_fp": fp & ~fp_near_gt,
        }

        gh = max(1, (h + WINDOW_SIZE - 1) // WINDOW_SIZE)
        gw = max(1, (w + WINDOW_SIZE - 1) // WINDOW_SIZE)
        counts = torch.stack(
            [_window_sum(groups[:, g : g + 1].float(), gh, gw) for g in range(4)], dim=1
        )  # (B,4,gh,gw)
        flat_counts = counts.reshape(batch, 4, gh * gw)
        tie = _rand((batch, 4, gh * gw), generator, device)
        score = flat_counts + tie / float(WINDOW_SIZE * WINDOW_SIZE + 1)
        order = torch.argsort(score, dim=-1, descending=True, stable=True)
        k = min(MAX_WINDOWS, gh * gw)
        top = order[:, :, :k]
        top_counts = torch.gather(flat_counts, 2, top)
        valid_top = top_counts > 0.5
        sel_flat = torch.zeros(batch, 4, gh * gw, dtype=torch.bool, device=device)
        sel_flat.scatter_(2, top, valid_top)
        win_sel = sel_flat.view(batch, 4, gh, gw)
        win_sel_pix = _groups_grid_to_pixels(win_sel, (h, w))
        selected = groups & win_sel_pix  # (B,4,H,W)

        sel_fn = selected[:, 0] | selected[:, 1]
        sel_fp = selected[:, 2] | selected[:, 3]
        abs_margin = margin[:, 0].abs().detach()
        protect_bg = (
            dilate(sel_fn.unsqueeze(1), PROTECT_RADIUS).squeeze(1)
            & correct
            & ~y
            & (abs_margin < PROTECT_MARGIN)
        )
        protect_fg = (
            dilate(sel_fp.unsqueeze(1), PROTECT_RADIUS).squeeze(1)
            & correct
            & y
            & (abs_margin < PROTECT_MARGIN)
        )

        union_win = win_sel.any(dim=1)  # (B,gh,gw)
        if resolved == "v5_random":
            key = _rand((batch, gh * gw), random_generator, device)
            order_r = torch.argsort(key, dim=1, descending=False, stable=True)
            rank_pos = torch.empty_like(order_r)
            ramp = torch.arange(gh * gw, device=device, dtype=order_r.dtype).expand(batch, -1)
            rank_pos.scatter_(1, order_r, ramp)
            wanted = union_win.reshape(batch, -1).sum(dim=1, keepdim=True)
            intervention_win = (rank_pos < wanted).view(batch, gh, gw)
        else:
            intervention_win = union_win

        return {
            "mode": resolved,
            "size": (h, w),
            "grid": (gh, gw),
            "y": y,
            "valid": valid,
            "groups": groups,
            "counts": counts,
            "win_sel": win_sel,
            "selected": selected,
            "protect_bg": protect_bg,
            "protect_fg": protect_fg,
            "intervention_win": intervention_win,
            "subtypes": subtypes,
        }

    @torch.no_grad()
    def select_stats(self, state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        groups = state["groups"]
        selected = state["selected"]
        win_sel = state["win_sel"]
        stats: Dict[str, torch.Tensor] = {}
        subtypes = state.get("subtypes")
        if subtypes is not None:
            for name in ("whole_miss", "inner_miss", "boundary_spill", "far_bg_fp"):
                stats[f"e5_sub_{name}_n"] = subtypes[name].float().sum()
        for gi, name in enumerate(GROUP_NAMES):
            g = groups[:, gi]
            s = selected[:, gi]
            w_sel = win_sel[:, gi]
            stats[f"e5_{name}_px_n"] = g.float().sum()
            stats[f"e5_{name}_sel_n"] = s.float().sum()
            stats[f"e5_{name}_win_n"] = w_sel.float().sum()
            stats[f"e5_{name}_win_any_n"] = (w_sel.flatten(2).any(dim=2)).float().sum()
            stats[f"e5_{name}_img_n"] = s.flatten(1).any(dim=1).float().sum()
            g_img = g.flatten(1).sum(dim=1)
            s_img = s.flatten(1).sum(dim=1)
            has_g = g_img > 0.5
            if bool(has_g.any()):
                ratio = s_img[has_g] / g_img[has_g].clamp_min(1.0)
                stats[f"e5_{name}_sel_ratio_img_mean"] = ratio.float().mean()
            else:
                stats[f"e5_{name}_sel_ratio_img_mean"] = torch.zeros((), device=groups.device)
        fn_total = groups[:, :2].any(dim=1).float().sum()
        fp_total = groups[:, 2:].any(dim=1).float().sum()
        stats["e5_fn_px_n"] = fn_total
        stats["e5_fp_px_n"] = fp_total
        err_img = groups.any(dim=1).flatten(1).sum(dim=1)
        sel_img = selected.any(dim=1).flatten(1).sum(dim=1)
        has_err = err_img > 0.5
        if bool(has_err.any()):
            stats["e5_sel_ratio_img_mean"] = (
                sel_img[has_err] / err_img[has_err].clamp_min(1.0)
            ).float().mean()
        else:
            stats["e5_sel_ratio_img_mean"] = torch.zeros((), device=groups.device)
        stats["e5_sel_total_n"] = selected.any(dim=1).float().sum()
        stats["e5_win_total_n"] = win_sel.any(dim=1).float().sum()
        stats["e5_interv_win_n"] = state["intervention_win"].float().sum()
        stats["e5_protect_bg_n"] = state["protect_bg"].float().sum()
        stats["e5_protect_fg_n"] = state["protect_fg"].float().sum()
        return stats

    def region_loss(
        self,
        main: torch.Tensor,
        mask: torch.Tensor,
        state: Dict[str, Any],
        evidence: Optional[Dict[str, Any]] = None,
        shuffle_generator: Optional[torch.Generator] = None,
        suffix: str = "",
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute L_region (or the normal-view component of an E5/evidence arm)."""
        _as_mask(mask)
        margin = _margin(main).float()
        if tuple(margin.shape[-2:]) != state["size"] or margin.shape[0] != state["y"].shape[0]:
            raise ValueError(
                f"main shape {tuple(margin.shape)} does not match selection state {state['size']}"
            )
        y = state["y"].to(device=margin.device).float()
        selected = state["selected"].to(device=margin.device)
        win_sel = state["win_sel"].to(device=margin.device)
        protect_bg = state["protect_bg"].to(device=margin.device)
        protect_fg = state["protect_fg"].to(device=margin.device)
        device = margin.device
        batch = margin.shape[0]
        gh, gw = state["grid"]

        loss_map = F.softplus(-(2.0 * y - 1.0) * margin[:, 0])  # (B,H,W)
        weight_map = torch.ones_like(loss_map)
        q_eff = None
        if evidence is not None:
            q_fn, q_fp, do_shuffle = _normalize_evidence(
                evidence, batch, state["size"], device
            )
            q = torch.where(y > 0.5, q_fn, q_fp)
            if do_shuffle:
                q = _shuffle_q(q, selected, shuffle_generator)
            q_eff = q.clamp(0.0, 1.0).detach()
            weight_map = 0.5 + q_eff

        anchor = margin.sum() * 0.0
        group_terms = []
        for g in range(4):
            sel = selected[:, g].float()  # (B,H,W)
            cnt = _window_sum(sel.unsqueeze(1), gh, gw)  # (B,gh,gw)
            weighted_loss = weight_map * loss_map
            num = _window_sum((weighted_loss * sel).unsqueeze(1), gh, gw)
            den = _window_sum((weight_map * sel).unsqueeze(1), gh, gw)
            per_win_num = num / cnt.clamp_min(1.0)
            per_win_den = den / cnt.clamp_min(1.0)
            valid_win = win_sel[:, g] & (cnt > 0.5)
            vf = valid_win.float()
            img_num = (per_win_num * vf).sum(dim=(1, 2))
            img_den = (per_win_den * vf).sum(dim=(1, 2))
            has_img = valid_win.flatten(1).any(dim=1)
            img_term = img_num / img_den.clamp_min(1e-6)
            if bool(has_img.any()):
                group_terms.append(img_term[has_img].mean())
            else:
                # An empty group still occupies its fixed slot in the 4-group mean
                # (connected to the graph via ``anchor``) so a batch with errors in a
                # single group cannot multiply that group's effective coefficient.
                group_terms.append(anchor)
        # FN and FP directions carry equal weight; inside each direction the structural
        # group and the remaining-error group carry equal weight even when one is empty.
        l_fn = torch.stack(group_terms[0:2]).mean()
        l_fp = torch.stack(group_terms[2:4]).mean()
        l_error = torch.stack((l_fn, l_fp)).mean()

        mode = state["mode"]
        prot_weight = 0.0 if mode == "v5_noprotect" else PROTECT_WEIGHT
        if prot_weight > 0.0:
            dir_terms = []
            for pmask in (protect_bg, protect_fg):
                pm = pmask.float()
                cnt = pm.sum(dim=(1, 2))
                img_loss = (loss_map * pm).sum(dim=(1, 2)) / cnt.clamp_min(1.0)
                has = cnt > 0.5
                if bool(has.any()):
                    dir_terms.append(img_loss[has].mean())
                else:
                    dir_terms.append(anchor)
            l_protect = torch.stack(dir_terms).mean()
        else:
            l_protect = anchor
        area = l_error + prot_weight * l_protect
        stats: Dict[str, torch.Tensor] = {
            f"e5_error{suffix}": l_error.detach(),
            f"e5_protect{suffix}": l_protect.detach(),
            f"e5_area{suffix}": area.detach(),
        }
        if q_eff is not None:
            sel_any = selected.any(dim=1)
            sel_n = sel_any.float().sum().clamp_min(1.0)
            stats[f"e5_q_mean{suffix}"] = ((q_eff * sel_any).sum() / sel_n).detach()
            for key, gidx in (("fn", (0, 1)), ("fp", (2, 3))):
                mask_g = selected[:, gidx[0]] | selected[:, gidx[1]]
                n = mask_g.float().sum().clamp_min(1.0)
                stats[f"e5_q_{key}_mean{suffix}"] = ((q_eff * mask_g).sum() / n).detach()
        return area, stats

    def forward(
        self,
        d1: torch.Tensor,
        d2: torch.Tensor,
        main: torch.Tensor,
        mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        mode: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
        shuffle_generator: Optional[torch.Generator] = None,
        random_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, None, Dict[str, torch.Tensor]]:
        """Normal-view component.  E5/E5_RANDOM compose replays in ``model.py``."""
        resolved = self._resolve_mode(mode)
        state = self.select(
            main,
            mask,
            mode=resolved,
            generator=generator,
            random_generator=random_generator if random_generator is not None else generator,
        )
        loss, region_stats = self.region_loss(
            main, mask, state, evidence=evidence, shuffle_generator=shuffle_generator
        )
        stats = self.select_stats(state)
        stats.update(region_stats)
        return loss, None, stats

    @torch.no_grad()
    def diagnose_batch(
        self,
        d1: torch.Tensor,
        d2: torch.Tensor,
        main: torch.Tensor,
        mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        mode: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
        shuffle_generator: Optional[torch.Generator] = None,
        random_generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Per-pixel selection diagnostics on the normal view."""
        resolved = self._resolve_mode(mode)
        state = self.select(
            main, mask, mode=resolved, generator=generator,
            random_generator=random_generator if random_generator is not None else generator,
        )
        loss, region_stats = self.region_loss(
            main, mask, state, evidence=evidence, shuffle_generator=shuffle_generator
        )
        scalars: Dict[str, float] = {}
        for key, value in {**self.select_stats(state), **region_stats}.items():
            if torch.is_tensor(value):
                value = value.detach().float().mean()
            scalars[key] = float(value)
        scalars["e5_area_value"] = float(loss.detach())

        margin = _margin(main.float())
        batch, _, h, w = margin.shape
        device = margin.device
        y = state["y"].to(device=device)
        valid = state["valid"].to(device=device)
        groups = state["groups"].to(device=device)
        selected = state["selected"].to(device=device)
        protect_bg = state["protect_bg"].to(device=device)
        protect_fg = state["protect_fg"].to(device=device)
        gid = torch.full((batch, h, w), -1, dtype=torch.long, device=device)
        for g in range(4):
            gid[groups[:, g]] = g
        sel_any = selected.any(dim=1)
        q_edge: Optional[torch.Tensor] = None
        if evidence is not None:
            try:
                q_fn, q_fp, do_shuffle = _normalize_evidence(evidence, batch, (h, w), device)
                q = torch.where(y > 0.5, q_fn, q_fp)
                if do_shuffle:
                    q = _shuffle_q(q, selected, shuffle_generator)
                q_edge = q.clamp(0.0, 1.0).detach()
            except Exception:
                q_edge = None

        series: Dict[str, torch.Tensor] = {k: [] for k in (
            "img_idx", "flat_idx", "gt", "y", "margin", "group_id",
            "selected", "protect_bg", "protect_fg",
        )}
        if q_edge is not None:
            series["q"] = []
        for b in range(batch):
            vf = valid[b].reshape(-1)
            ids = torch.nonzero(vf, as_tuple=False).squeeze(1)
            n = ids.numel()
            if n == 0:
                continue
            series["img_idx"].append(torch.full((n,), b, dtype=torch.long, device=device))
            series["flat_idx"].append(ids.to(device))
            series["gt"].append(y[b].reshape(-1)[ids].float())
            series["y"].append((margin[b, 0].reshape(-1)[ids] > 0).float())
            series["margin"].append(margin[b, 0].reshape(-1)[ids].float())
            series["group_id"].append(gid[b].reshape(-1)[ids].float())
            series["selected"].append(sel_any[b].reshape(-1)[ids].bool())
            series["protect_bg"].append(protect_bg[b].reshape(-1)[ids].bool())
            series["protect_fg"].append(protect_fg[b].reshape(-1)[ids].bool())
            if q_edge is not None:
                series["q"].append(q_edge[b].reshape(-1)[ids].float())
        out_series: Dict[str, torch.Tensor] = {}
        for key, chunks in series.items():
            if chunks:
                out_series[key] = torch.cat(chunks)
            else:
                out_series[key] = torch.zeros(0, dtype=torch.long)
        scalars["e5_valid_px_n"] = float(out_series["img_idx"].numel())
        scalars["e5_selected_px_n"] = float(out_series["selected"].sum())
        return {"scalars": scalars, "series": out_series}

    def summary(self) -> Dict[str, Any]:
        return {
            "module": "ECSRV5",
            "mode": self.mode,
            "window": WINDOW_SIZE,
            "max_windows": MAX_WINDOWS,
            "protect_radius": PROTECT_RADIUS,
            "protect_margin": PROTECT_MARGIN,
            "protect_weight": PROTECT_WEIGHT,
            "intervention_strength": INTERVENTION_STRENGTH,
        }
