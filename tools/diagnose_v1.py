#!/usr/bin/env python3
"""Val-only mechanism diagnostics for a v1_tier checkpoint (ICTPD / ECSR).

This is an analysis tool, not an evaluation protocol: it always reads a
non-test split (``--split val`` by default), never calls ``model.train()`` and
never selects a model.  It rebuilds the model through ``models.build.load_model``
(so ``ictpd.*`` / ``ecsr.*`` buffers are strict-loaded), extracts the real
forward intermediates and writes ``diagnostics_val.json`` plus optional PNGs.

Reported blocks
---------------
ICTPD: surprise ``e`` distribution on val cells (stable vs changed via
       ``prototype_q`` + ``PredictScale``), intervention stability with two fixed
       photometric strengths and fixed seeds, prototype usage/entropy and
       constant/all-zero projected-feature ratios.
ECSR : real prediction structure (FN/FP/add/remove), teacher repair/damage rates
       split by true-change-correct vs background-correct, reliable coverage,
       boundary-band damage, remaining FP/FN and a fixed-seed counterfactual
       check.

Usage
-----
python tools/diagnose_v1.py --run Run1_IE_sysu_seed42_strict --dataset SYSU \
    --checkpoint /share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/<...>/best.pth \
    --output /home/yqwang/outputs/TIER-CD/v1_tier/<run>/SYSU-CD-256 --png-dir <same dir>/diagnostics
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASETS = {
    "LEVIR": "LEVIR-CD-256",
    "WHU": "WHU-CD-256",
    "SYSU": "SYSU-CD-256",
    "CDD": "CDD-CD-256",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STABLE_MAX = 0.05
CHANGE_MIN = 0.95
VALID_MIN = 0.99
RELIABLE_ADD = 0.7
RELIABLE_REMOVE = 0.3
BOUNDARY_RADIUS = 2
CF_BLOCK = 16
CELL_DEFAULT = 16


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def default_kl_map(logits, target):
    log_prob = F.log_softmax(logits, dim=1)
    return (target * (target.clamp_min(1e-8).log() - log_prob)).sum(dim=1, keepdim=True)


def default_cell_targets(mask, size):
    m = (mask == 1).float().unsqueeze(1)
    v = (mask != 255).float().unsqueeze(1)
    return F.adaptive_avg_pool2d(m, size), F.adaptive_avg_pool2d(v, size)


def default_prototype_q(feat, bank, temperature=0.10):
    bank = bank.float()
    sim = F.conv2d(F.normalize(feat.float(), dim=1), F.normalize(bank, dim=1)[:, :, None, None])
    return (sim / temperature).softmax(dim=1)


def default_photometric(x, generator):
    """Fallback only; the real implementation comes from models.innovations.ictpd."""
    device = x.device
    batch = x.shape[0]
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    y = x * std + mean
    brightness = torch.rand(batch, 1, 1, 1, generator=generator, device=device) * 0.08 - 0.04
    y = y + brightness
    contrast = 1.0 + torch.rand(batch, 1, 1, 1, generator=generator, device=device) * 0.2 - 0.1
    gray = y.mean(dim=1, keepdim=True)
    y = (y - gray) * contrast + gray
    gain = 0.95 + torch.rand(batch, 3, 1, 1, generator=generator, device=device) * 0.10
    y = (y * gain).clamp(0.0, 1.0)
    return (y - mean) / std


def dilate(x, radius):
    k = 2 * radius + 1
    out = F.max_pool2d(x.float().unsqueeze(1), k, stride=1, padding=radius)
    return out.squeeze(1) > 0


def erode(x, radius):
    k = 2 * radius + 1
    out = F.max_pool2d((~x).float().unsqueeze(1), k, stride=1, padding=radius)
    return out.squeeze(1) == 0


def opening(x, radius):
    return dilate(erode(x, radius), radius)


def closing(x, radius):
    return erode(dilate(x, radius), radius)


def local_structure(p, mask):
    """Mirror of models.innovations.ecsr.real_structure (used only if the import fails)."""
    if p.dim() == 4 and p.shape[1] == 1:
        pred = p[:, 0] > 0.5
    else:
        pred = p.argmax(dim=1) > 0
    gt = mask == 1
    valid = mask != 255
    safe = valid & ~dilate(~valid, 8)
    fn = (~pred) & gt & valid
    fp = pred & (~gt) & valid
    add = fn & safe & (dilate(pred, 4) | (closing(pred, 4) & ~pred) | (gt & ~opening(gt, 2)))
    remove = fp & safe & (dilate(gt, 4) | (pred & ~opening(pred, 2)))
    correct = (pred == gt) & valid
    return pred, gt, valid, fn, fp, add, remove, correct


def structure(p, mask, ecsr_mod):
    """Foreground probability ``p`` -> the eight real_structure maps (4D, B,1,H,W)."""
    if ecsr_mod is not None and hasattr(ecsr_mod, "real_structure"):
        out = ecsr_mod.real_structure(p, mask)
        if isinstance(out, tuple) and len(out) == 8:
            return out
    return local_structure(p, mask)


def blend(a, b, strength):
    return a + strength * (b - a)


def resize_to(q, size):
    """Resize a prototype target map to the projected grid (nearest keys stay crisp)."""
    if tuple(q.shape[-2:]) == tuple(size):
        return q
    return F.interpolate(q, size=size, mode="bilinear", align_corners=False)


def forward_core(model, t1, t2):
    """Re-run the main forward path and return the real intermediates."""
    encoded = model.encode(t1, t2)
    if not isinstance(encoded, (tuple, list)) or len(encoded) != 2:
        raise RuntimeError("model.encode() did not return (f1, f2)")
    f1, f2 = encoded
    p1 = [proj(f) for proj, f in zip(model.proj, f1)]
    p2 = [proj(f) for proj, f in zip(model.proj, f2)]
    feats = [tfm(a, b) for tfm, a, b in zip(model.tfm, p1, p2)]
    d4 = feats[3]
    d3 = model.dec3(d4, feats[2])
    d2 = model.dec2(d3, feats[1])
    d1 = model.dec1(d2, feats[0])
    logits = model.head(d1)
    main = F.interpolate(logits, size=t1.shape[-2:], mode="bilinear", align_corners=False)
    return {"t1": t1, "t2": t2, "p1": p1, "p2": p2, "feats": feats, "d1": d1, "d2": d2, "main": main}


class Dist:
    """Mean/std/quantiles/counts for a scalar distribution without keeping samples."""

    def __init__(self, lo=0.0, hi=5.0, bins=50):
        self.lo, self.hi, self.bins = lo, hi, bins
        self.n = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.gt1 = 0
        self.gt2 = 0
        self.hist = [0] * bins

    def add(self, values):
        v = values.detach().float().reshape(-1)
        if v.numel() == 0:
            return
        self.n += int(v.numel())
        self.total += float(v.sum().item())
        self.total_sq += float((v * v).sum().item())
        self.gt1 += int((v > 1.0).sum().item())
        self.gt2 += int((v > 2.0).sum().item())
        clipped = v.clamp(self.lo, self.hi)
        idx = ((clipped - self.lo) * ((self.bins - 1) / max(self.hi - self.lo, 1e-12))).round().long()
        counts = torch.bincount(idx, minlength=self.bins)[: self.bins].tolist()
        self.hist = [a + b for a, b in zip(self.hist, counts)]

    def mean(self):
        return self.total / self.n if self.n else None

    def std(self):
        if not self.n:
            return None
        var = self.total_sq / self.n - (self.total / self.n) ** 2
        return math.sqrt(max(var, 0.0))

    def quantile(self, q):
        if not self.n:
            return None
        target = q * self.n
        seen = 0
        for i, count in enumerate(self.hist):
            seen += count
            if seen >= target:
                return self.lo + (i / max(self.bins - 1, 1)) * (self.hi - self.lo)
        return self.hi

    def frac_gt(self, threshold):
        return (self.gt1 if threshold >= 1.0 else self.gt2) / self.n if self.n else None


class ChannelStats:
    def __init__(self, channels):
        self.channels = channels
        self.n = 0
        self.s = torch.zeros(channels)
        self.ss = torch.zeros(channels)
        self.zeros = torch.zeros(channels)

    def add(self, x):
        x = x.detach().float()
        if x.shape[1] != self.channels:
            return
        self.n += x.shape[0] * x.shape[2] * x.shape[3]
        self.s += x.sum(dim=(0, 2, 3)).cpu()
        self.ss += (x * x).sum(dim=(0, 2, 3)).cpu()
        self.zeros += (x == 0).sum(dim=(0, 2, 3)).cpu()

    def report(self):
        if not self.n:
            return {}
        mean = self.s / self.n
        var = (self.ss / self.n - mean * mean).clamp_min(0.0)
        std = var.sqrt()
        return {
            "channels": self.channels,
            "constant_channel_ratio": float((std < 1e-6).float().mean()),
            "zero_value_ratio": float(self.zeros.sum() / (self.n * self.channels)),
            "mean_abs_channel_mean": float(mean.abs().mean()),
        }


class ClusterStats:
    def __init__(self, k):
        self.k = k
        self.counts = [0] * k
        self.entropy = Dist(0.0, math.log(max(k, 2)), 50)
        self.max_prob = Dist(0.0, 1.0, 50)
        self.onehot = 0
        self.uniform = 0
        self.n = 0

    def add(self, q):
        if q.shape[1] != self.k:
            return
        self.n += q.shape[0] * q.shape[2] * q.shape[3]
        idx = q.argmax(dim=1).reshape(-1)
        counts = torch.bincount(idx, minlength=self.k)[: self.k].tolist()
        self.counts = [a + b for a, b in zip(self.counts, counts)]
        self.entropy.add(-(q.clamp_min(1e-8).log() * q).sum(dim=1))
        max_prob = q.max(dim=1).values
        self.max_prob.add(max_prob)
        self.onehot += int((max_prob > 0.99).sum().item())
        self.uniform += int((max_prob < 0.07).sum().item())

    def report(self):
        used = sum(1 for c in self.counts if c > 0)
        return {
            "k": self.k,
            "cells": self.n,
            "mean_entropy": self.entropy.mean(),
            "mean_max_prob": self.max_prob.mean(),
            "onehot_fraction": self.onehot / self.n if self.n else None,
            "uniform_fraction": self.uniform / self.n if self.n else None,
            "unique_argmax_clusters": used,
            "cluster_usage": used / self.k,
            "cluster_counts": self.counts,
        }


class ScaleStats:
    def __init__(self, key):
        self.key = key
        self.stable_e = Dist(0.0, 5.0, 50)
        self.changed_e = Dist(0.0, 5.0, 50)
        self.stable_s = Dist(0.0, 1.0, 50)
        self.changed_s = Dist(0.0, 1.0, 50)
        self.stable_read = Dist(0.0, 1.0, 50)
        self.changed_read = Dist(0.0, 1.0, 50)
        self.intervention = {}
        self.channels = {}
        self.q = None
        self.cells = {"stable": 0, "changed": 0, "valid": 0}
        self.module_stats = {}
        self.cell_px = None

    def add_clean(self, e, s, read_prob, stable, change, valid, q1, q2, p1s, p2s):
        self.cell_px = int(valid.shape[-2])
        self.cells["valid"] += int(valid.sum().item())
        self.cells["stable"] += int(stable.sum().item())
        self.cells["changed"] += int(change.sum().item())
        if stable.any():
            self.stable_e.add(e[stable])
            self.stable_s.add(s[stable])
            self.stable_read.add(read_prob[stable])
        if change.any():
            self.changed_e.add(e[change])
            self.changed_s.add(s[change])
            self.changed_read.add(read_prob[change])
        if self.q is None:
            self.q = ClusterStats(int(q1.shape[1]))
        self.q.add(q1)
        self.q.add(q2)
        for name, feat in (("p1", p1s), ("p2", p2s)):
            if name not in self.channels:
                self.channels[name] = ChannelStats(int(feat.shape[1]))
            self.channels[name].add(feat)

    def add_intervention(self, strength, reliability, response, stable, change):
        slot = self.intervention.setdefault(
            strength, {"stable": Dist(0.0, 1.0, 50), "changed": Dist(0.0, 1.0, 50), "response": Dist(0.0, 5.0, 50)}
        )
        if stable.any():
            slot["stable"].add(reliability[stable])
        if change.any():
            slot["changed"].add(reliability[change])
        slot["response"].add(response)

    def report(self):
        def group(dist_e, dist_s, dist_read, n_cells):
            return {
                "cells": n_cells,
                "mean_e": dist_e.mean(),
                "std_e": dist_e.std(),
                "p50_e": dist_e.quantile(0.50),
                "p90_e": dist_e.quantile(0.90),
                "frac_e_gt_1": dist_e.frac_gt(1.0),
                "frac_e_gt_2": dist_e.frac_gt(2.0),
                "mean_surprise": dist_s.mean(),
                "mean_change_prob": dist_read.mean(),
            }

        intervention = {}
        for strength, slot in sorted(self.intervention.items()):
            intervention[f"strength_{strength:g}"] = {
                "stable_mean_reliability": slot["stable"].mean(),
                "changed_mean_reliability": slot["changed"].mean(),
                "mean_feature_response": slot["response"].mean(),
                "p90_feature_response": slot["response"].quantile(0.90),
            }
        return {
            "cell_px": self.cell_px,
            "cells": self.cells,
            "stable": group(self.stable_e, self.stable_s, self.stable_read, self.cells["stable"]),
            "changed": group(self.changed_e, self.changed_s, self.changed_read, self.cells["changed"]),
            "intervention": intervention,
            "prototype_q": self.q.report() if self.q is not None else {},
            "feature_collapse": {name: stats.report() for name, stats in self.channels.items()},
            "module_forward_stats": self.module_stats,
        }


class IctpdAccumulator:
    def __init__(self, strengths, photometric, kl_map, prototype_q, cell_targets):
        self.strengths = list(strengths)
        self.photometric = photometric
        self.kl_map = kl_map
        self.prototype_q = prototype_q
        self.cell_targets = cell_targets
        self.scales = {}
        self.errors = []
        self.batches = 0
        self.uses_intervention = True

    def add_batch(self, model, core, mask, args, batch_index):
        ictpd = getattr(model, "ictpd", None)
        scales = list(getattr(ictpd, "scales", []) or [])
        banks = [getattr(ictpd, "bank2", None), getattr(ictpd, "bank3", None)]
        if len(scales) != 2 or any(bank is None for bank in banks):
            raise RuntimeError("model.ictpd does not expose 2 scales and bank2/bank3")
        p1, p2, t1, t2 = core["p1"], core["p2"], core["t1"], core["t2"]
        self.batches += 1
        targets = self._prototype_targets(ictpd, t1, t2)

        pg_by_strength = {}
        if self.photometric is not None:
            for strength in self.strengths:
                generator = torch.Generator(device=t1.device)
                generator.manual_seed(int(args.seed) * 1000 + int(round(strength * 100)) + batch_index)
                g1 = self.photometric(t1, generator)
                g2 = self.photometric(t2, generator)
                xg1 = blend(t1, g1, strength)
                xg2 = blend(t2, g2, strength)
                encoded = model.encode(xg1, xg2)
                fg1, fg2 = encoded
                pg1 = [proj(f) for proj, f in zip(model.proj, fg1)]
                pg2 = [proj(f) for proj, f in zip(model.proj, fg2)]
                pg_by_strength[strength] = (pg1, pg2)
        else:
            self.uses_intervention = False
            self.errors.append("photometric() unavailable; intervention stability skipped")

        for i, ps in enumerate(scales):
            stat = self.scales.setdefault(i, ScaleStats(str(i)))
            feature_index = i + 1
            p1s, p2s = p1[feature_index], p2[feature_index]
            q1, q2 = targets[i]
            q1 = resize_to(q1, p1s.shape[-2:])
            q2 = resize_to(q2, p1s.shape[-2:])
            y, v = self.cell_targets(mask, p1s.shape[-2:])
            stable = (y <= STABLE_MAX) & (v >= VALID_MIN)
            change = (y >= CHANGE_MIN) & (v >= VALID_MIN)
            valid = v >= VALID_MIN
            c1, z1 = p1s.float().chunk(2, dim=1)
            c2, z2 = p2s.float().chunk(2, dim=1)
            e = 0.5 * (self.kl_map(ps.predict(c1), q2) + self.kl_map(ps.predict(c2), q1))
            s = -torch.expm1(-e)
            read_prob = torch.sigmoid(ps.read((z1 - z2).abs()))
            stat.add_clean(e, s, read_prob, stable, change, valid, q1, q2, p1s, p2s)
            try:
                _, module_stats = ps(p1s, p2s, p1s, p2s, q1, q2, mask, mode="full")
                stat.module_stats = {k: float(v) for k, v in dict(module_stats).items()}
            except Exception as exc:  # keep diagnostics alive if the module API shifts
                self.errors.append(f"PredictScale.forward failed on scale {i}: {exc!r}")
            for strength, (pg1, pg2) in pg_by_strength.items():
                pg1s, pg2s = pg1[feature_index], pg2[feature_index]
                eg = 0.5 * (
                    self.kl_map(ps.predict(pg1s.float().chunk(2, dim=1)[0]), q2)
                    + self.kl_map(ps.predict(pg2s.float().chunk(2, dim=1)[0]), q1)
                )
                reliability = torch.exp(-(eg - e).abs())
                response = (F.normalize(pg1s.float(), dim=1) - F.normalize(p1s.float(), dim=1)).abs()
                response = response.mean(dim=1, keepdim=True)
                stat.add_intervention(strength, reliability, response, stable, change)

    def _prototype_targets(self, ictpd, t1, t2):
        """Prototype keys from the frozen reference encoder, exactly as ICTPD computes them."""
        targets = getattr(ictpd, "_prototype_targets", None)
        if targets is not None:
            return list(targets(t1, t2))
        reference = getattr(ictpd, "reference", None)
        banks = [getattr(ictpd, "bank2", None), getattr(ictpd, "bank3", None)]
        if reference is None or any(bank is None for bank in banks) or self.prototype_q is None:
            raise RuntimeError("model.ictpd has no _prototype_targets/reference+bank2+bank3")
        with torch.no_grad():
            f1 = reference(t1.float())
            f2 = reference(t2.float())
        out = []
        for bank, feature_index in zip(banks, (1, 2)):
            out.append((self.prototype_q(f1[feature_index], bank),
                        self.prototype_q(f2[feature_index], bank)))
        return out

    def report(self):
        return {
            "available": True,
            "intervention": self.uses_intervention,
            "strengths": self.strengths,
            "batches": self.batches,
            "scales": {str(i): stat.report() for i, stat in sorted(self.scales.items())},
            "errors": self.errors,
        }


class EcsrAccumulator:
    """Structure + teacher statistics on val pixels."""

    def __init__(self):
        self.pixels = 0
        self.pred_pos = 0
        self.gt_pos = 0
        self.tp = self.fp = self.tn = self.fn = 0
        self.add = self.remove = self.target = 0
        self.correct = 0
        self.fixed = 0
        self.damaged = 0
        self.change_correct = self.change_damaged = 0
        self.bg_correct = self.bg_damaged = 0
        self.reliable_add = self.reliable_remove = 0
        self.remaining_fp = self.remaining_fn = 0
        self.band_pixels = self.band_correct = self.band_damaged = 0
        self.teacher_actions = [0, 0, 0]
        self.cf = {
            "images": 0,
            "edited": 0,
            "targets": 0,
            "agree": 0,
            "unaffected_agree": 0,
            "unaffected_n": 0,
            "edited_add": 0,
            "edited_remove": 0,
            "errors": [],
        }

    def add_structure(self, pred, gt, valid, fn, fp, add, remove, correct):
        pred = pred.bool()
        gt = gt.bool()
        valid = valid.bool()
        self.pixels += int(valid.sum().item())
        self.pred_pos += int((pred & valid).sum().item())
        self.gt_pos += int((gt & valid).sum().item())
        self.tp += int((pred & gt & valid).sum().item())
        self.fp += int((pred & ~gt & valid).sum().item())
        self.tn += int((~pred & ~gt & valid).sum().item())
        self.fn += int((~pred & gt & valid).sum().item())
        self.add += int(add.sum().item())
        self.remove += int(remove.sum().item())
        self.target += int((add | remove).sum().item())
        self.correct += int(correct.sum().item())

    def add_teacher(self, model, core, main, mask, prob, pred, gt, fn, fp, add, remove, correct, args):
        teacher = getattr(model, "ecsr", None)
        if teacher is None or not hasattr(teacher, "repair"):
            self.cf["errors"].append("model.ecsr/repair unavailable")
            return
        q = teacher.repair(core["d1"], core["d2"], prob, pred)
        q_prob = q.softmax(dim=1)
        action = q.argmax(dim=1, keepdim=True)
        keep_act, add_act, remove_act = action == 0, action == 1, action == 2
        # ECSR's own hard-repair rule: Remove wins ties, Add only fills background.
        hard = (pred & (action != 2)) | ((~pred) & (action == 1))
        target = add | remove
        fixed = (hard == gt) & target
        damaged = (hard != gt) & correct
        self.fixed += int(fixed.sum().item())
        self.damaged += int(damaged.sum().item())
        self.change_correct += int((correct & gt).sum().item())
        self.change_damaged += int((damaged & gt).sum().item())
        self.bg_correct += int((correct & ~gt).sum().item())
        self.bg_damaged += int((damaged & ~gt).sum().item())
        self.teacher_actions[0] += int((keep_act & target).sum().item())
        self.teacher_actions[1] += int((add_act & target).sum().item())
        self.teacher_actions[2] += int((remove_act & target).sum().item())
        repair_prob = (~pred).float() * q_prob[:, 1:2] + pred.float() * (1.0 - q_prob[:, 2:3])
        self.reliable_add += int((add & (repair_prob >= RELIABLE_ADD)).sum().item())
        self.reliable_remove += int((remove & (repair_prob <= RELIABLE_REMOVE)).sum().item())
        self.remaining_fp += int((fp & ~remove).sum().item())
        self.remaining_fn += int((fn & ~add).sum().item())
        gt3 = gt[:, 0]
        band = (dilate(gt3, BOUNDARY_RADIUS) & ~erode(gt3, BOUNDARY_RADIUS)).unsqueeze(1)
        self.band_pixels += int(band.sum().item())
        self.band_correct += int((correct & band).sum().item())
        self.band_damaged += int((damaged & band).sum().item())
        self._counterfactual(teacher, core, prob, pred, gt, add, remove, correct, hard, args)

    def _counterfactual(self, teacher, core, prob, pred, gt, add, remove, correct, hard, args):
        batch, _, height, width = pred.shape
        if height % CF_BLOCK or width % CF_BLOCK:
            self.cf["errors"].append(f"cannot build {CF_BLOCK}x{CF_BLOCK} counterfactual on {height}x{width}")
            return
        generator = torch.Generator(device=pred.device)
        generator.manual_seed(int(args.seed) + 17)
        grid = torch.rand((batch, 1, height // CF_BLOCK, width // CF_BLOCK),
                          generator=generator, device=pred.device) < 0.5
        sample = F.interpolate(grid.float(), size=(height, width), mode="nearest") > 0
        edited = sample & (add | remove)
        pred_cf = torch.where(edited, gt, pred)
        # action_targets() semantics: edited/correct pixels must stay (Keep); untouched S keeps
        # its Add/Remove label; everything outside S is ignored (255).
        label_cf = torch.full(pred.shape, 255, dtype=torch.long, device=pred.device)
        label_cf[correct | edited] = 0
        label_cf[add & ~edited] = 1
        label_cf[remove & ~edited] = 2
        q_cf = teacher.repair(core["d1"], core["d2"], prob, pred_cf)
        action_cf = q_cf.argmax(dim=1, keepdim=True)
        hard_cf = (pred_cf & (action_cf != 2)) | ((~pred_cf) & (action_cf == 1))
        valid_cf = label_cf != 255
        agree = (action_cf == label_cf) & valid_cf
        unaffected = (add | remove) & ~edited
        self.cf["images"] += batch
        self.cf["edited"] += int(edited.sum().item())
        self.cf["edited_add"] += int((edited & add).sum().item())
        self.cf["edited_remove"] += int((edited & remove).sum().item())
        self.cf["targets"] += int(valid_cf.sum().item())
        self.cf["agree"] += int(agree.sum().item())
        self.cf["unaffected_n"] += int(unaffected.sum().item())
        self.cf["unaffected_agree"] += int(((hard_cf == hard) & unaffected).sum().item())

    def report(self, available, mode, teacher_used):
        def ratio(num, den):
            return (num / den) if den else None

        pixels = self.pixels
        metrics = {
            "pixels": pixels,
            "pred_positive": self.pred_pos,
            "gt_positive": self.gt_pos,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            "iou": ratio(self.tp, self.tp + self.fp + self.fn),
            "recall": ratio(self.tp, self.tp + self.fn),
            "precision": ratio(self.tp, self.tp + self.fp),
            "oa": ratio(self.tp + self.tn, pixels),
            "pred_fg_ratio": ratio(self.pred_pos, pixels),
            "gt_fg_ratio": ratio(self.gt_pos, pixels),
        }
        structure = {
            "fn": self.fn,
            "fp": self.fp,
            "fn_coverage": ratio(self.add, self.fn),
            "fp_coverage": ratio(self.remove, self.fp),
            "add": self.add,
            "remove": self.remove,
            "s_target": self.target,
            "s_target_ratio": ratio(self.target, pixels),
            "correct": self.correct,
        }
        teacher = {"available": bool(teacher_used), "mode": mode}
        if teacher_used:
            teacher.update({
                "repair_rate": ratio(self.fixed, self.target),
                "damage_rate": ratio(self.damaged, self.correct),
                "fixed": self.fixed,
                "damaged": self.damaged,
                "s_target": self.target,
                "correct": self.correct,
                "change_correct": {
                    "correct": self.change_correct,
                    "damaged": self.change_damaged,
                    "damage_rate": ratio(self.change_damaged, self.change_correct),
                },
                "background_correct": {
                    "correct": self.bg_correct,
                    "damaged": self.bg_damaged,
                    "damage_rate": ratio(self.bg_damaged, self.bg_correct),
                },
                "reliable": {
                    "add": self.reliable_add,
                    "remove": self.reliable_remove,
                    "coverage": ratio(self.reliable_add + self.reliable_remove, self.target),
                },
                "remaining": {
                    "fp": self.remaining_fp,
                    "fn": self.remaining_fn,
                    "fp_ratio_of_original": ratio(self.remaining_fp, self.fp),
                    "fn_ratio_of_original": ratio(self.remaining_fn, self.fn),
                },
                "boundary_band": {
                    "band_pixels": self.band_pixels,
                    "correct": self.band_correct,
                    "damaged": self.band_damaged,
                    "damage_rate": ratio(self.band_damaged, self.band_correct),
                },
                "actions_on_s": dict(zip(("keep", "add", "remove"), self.teacher_actions)),
                "counterfactual": {
                    "block": CF_BLOCK,
                    "images": self.cf["images"],
                    "edited_pixels": self.cf["edited"],
                    "edited_fraction_of_s": ratio(self.cf["edited"], self.target),
                    "edited_add": self.cf["edited_add"],
                    "edited_remove": self.cf["edited_remove"],
                    "target_agreement": ratio(self.cf["agree"], self.cf["targets"]),
                    "unaffected_agreement": ratio(self.cf["unaffected_agree"], self.cf["unaffected_n"]),
                    "errors": self.cf["errors"],
                },
            })
        return {"available": available, "metrics": metrics, "structure": structure, "teacher": teacher}


def parse_strengths(values):
    out = []
    for value in values:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise argparse.ArgumentTypeError("intervention strength must be in [0, 1]")
        out.append(value)
    return out


def build_parser():
    parser = argparse.ArgumentParser(
        description="Val-only ICTPD/ECSR mechanism diagnostics for one v1_tier checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "notes:\n"
            "  * always a non-test split (--split val); never used to select a model\n"
            "  * surprise e = 0.5*(KL(predict(c1)||q2) + KL(predict(c2)||q1)) per cell\n"
            "  * reliability r = exp(-|e_intervened - e_clean|); strengths blend photometric aug\n"
            "  * writes <output>/diagnostics_val.json, plus PNGs only with --png-dir\n"
        ),
    )
    parser.add_argument("--checkpoint", required=True, help="training checkpoint (best/last)")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS), help="dataset short name")
    parser.add_argument("--run", default=None, help="run name for the record (defaults to ckpt args)")
    parser.add_argument("--data-root", default="/share_datasets/CD", help="dataset root")
    parser.add_argument("--split", default="val", choices=("val", "train"), help="split to diagnose (never test)")
    parser.add_argument("--device", default="cuda", help="torch device (default cuda)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="limit images (0 = full split)")
    parser.add_argument("--seed", type=int, default=2026, help="fixed seed for intervention/counterfactual")
    parser.add_argument("--intervention-strengths", nargs="+", default=["0.5", "1.0"],
                        help="photometric blend strengths (default 0.5 1.0)")
    parser.add_argument("--output", default=None, help="json path or directory (default next to checkpoint)")
    parser.add_argument("--png-dir", default=None, help="optional directory for RGB|GT|pred|error PNGs")
    parser.add_argument("--png-max", type=int, default=4, help="max PNG triplets (default 4)")
    return parser


def resolve_output(args, checkpoint):
    if args.output is None:
        return Path(checkpoint).parent / f"diagnostics_{args.split}.json"
    out = Path(args.output)
    if out.suffix.lower() == ".json":
        return out
    return out / f"diagnostics_{args.split}.json"


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (torch.Tensor,)):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def save_png(path, image, mask, pred, main, title):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image_np = image.permute(1, 2, 0).detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy().astype(np.int64)
    gt_np = np.where(mask_np == 255, 0.5, mask_np.astype(np.float32))
    pred_np = pred.detach().cpu().numpy().astype(bool)
    error = np.ones((*pred_np.shape, 3), dtype=np.float32)
    error[(pred_np) & (mask_np != 1)] = (0.85, 0.15, 0.15)
    error[(~pred_np) & (mask_np == 1)] = (0.15, 0.25, 0.85)
    error[(pred_np) & (mask_np == 1)] = (0.10, 0.55, 0.25)
    error[mask_np == 255] = (0.65, 0.65, 0.65)

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4), dpi=110)
    axes[0].imshow(np.clip(image_np, 0.0, 1.0))
    axes[0].set_title("T1 RGB")
    axes[1].imshow(gt_np, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("GT")
    axes[2].imshow(pred_np, cmap="gray", vmin=0.0, vmax=1.0)
    axes[2].set_title("pred @0.5")
    axes[3].imshow(error)
    axes[3].set_title("error: red FP, blue FN, grey ignore")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    clock = time.time()
    canonical = DATASETS[args.dataset]
    checkpoint = os.path.abspath(args.checkpoint)
    if not os.path.isfile(checkpoint):
        print(f"ERROR checkpoint not found: {checkpoint}")
        return 2

    from torch.utils.data import DataLoader

    from models.build import load_model
    from models.data import ChangeDetectionDataset

    device = torch.device(args.device)
    model, ckpt = load_model(checkpoint, device=str(device))
    model.eval()
    ckpt_args = dict(ckpt.get("args") or {})
    ictpd_mode = str(ckpt_args.get("ictpd_mode", "off"))
    ecsr_mode = str(ckpt_args.get("ecsr_mode", "off"))
    strengths = parse_strengths(args.intervention_strengths)

    ictpd_mod = None
    try:
        ictpd_mod = importlib.import_module("models.innovations.ictpd")
    except Exception as exc:
        print(f"[warn] cannot import models.innovations.ictpd: {exc!r}")
    photometric = getattr(ictpd_mod, "photometric", None) if ictpd_mod else None
    prototype_q = getattr(ictpd_mod, "prototype_q", None) if ictpd_mod else None
    kl_map = getattr(ictpd_mod, "kl_map", None) if ictpd_mod else None
    try:
        common_mod = importlib.import_module("models.innovations.common")
    except Exception:
        common_mod = None
    cell_targets = getattr(common_mod, "cell_targets", None) if common_mod else None
    prototype_q = prototype_q or default_prototype_q
    kl_map = kl_map or default_kl_map
    cell_targets = cell_targets or default_cell_targets

    ecsr_mod = None
    if ecsr_mode in ("full", "no_cf", "weight"):
        try:
            ecsr_mod = importlib.import_module("models.innovations.ecsr")
        except Exception as exc:
            print(f"[warn] cannot import models.innovations.ecsr: {exc!r}")

    dataset = ChangeDetectionDataset(
        root=args.data_root,
        dataset=canonical,
        split=args.split,
        crop_size=args.crop_size,
        train=False,
        limit=(args.limit or None),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    fingerprint = {}
    for split in ("train", "val", "test"):
        path = Path(args.data_root) / canonical / "list" / f"{split}.txt"
        if path.is_file():
            digest = sha256_file(path)
            fingerprint[split] = {
                "sha256": digest,
                "sha256_16": digest[:16],
                "lines": sum(1 for line in path.open(encoding="utf-8") if line.strip()),
            }

    ictpd_acc = None
    if ictpd_mode != "off" and getattr(model, "ictpd", None) is not None:
        ictpd_acc = IctpdAccumulator(strengths, photometric, kl_map, prototype_q, cell_targets)
    ecsr_acc = EcsrAccumulator()
    teacher_used = ecsr_mode in ("full", "no_cf") and getattr(model, "ecsr", None) is not None

    png_files = []
    png_error = None
    png_dir = Path(args.png_dir) if args.png_dir else None
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)

    confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "pixels": 0, "images": 0}
    consistency = None
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            t1, t2, mask, names = batch
            t1 = t1.to(device, non_blocking=True)
            t2 = t2.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            core = forward_core(model, t1, t2)
            main = core["main"]
            if consistency is None:
                auto = model(t1, t2)
                auto_main = auto[0] if isinstance(auto, tuple) else auto
                consistency = float((auto_main - main).abs().max().item())

            pred = main.argmax(dim=1) > 0
            gt = mask == 1
            valid = mask != 255
            confusion["images"] += int(t1.shape[0])
            confusion["pixels"] += int(valid.sum().item())
            confusion["tp"] += int((pred & gt).sum().item())
            confusion["fp"] += int((pred & ~gt & valid).sum().item())
            confusion["tn"] += int((~pred & ~gt & valid).sum().item())
            confusion["fn"] += int((~pred & gt).sum().item())

            if ictpd_acc is not None:
                try:
                    ictpd_acc.add_batch(model, core, mask, args, batch_index)
                except Exception as exc:
                    ictpd_acc.errors.append(f"batch {batch_index}: {exc!r}")
                    if len(ictpd_acc.errors) > 8:
                        ictpd_acc = None

            prob = (main[:, 1:2].float() - main[:, 0:1].float()).sigmoid()
            pred_s, gt_s, valid_s, fn_s, fp_s, add_s, remove_s, correct_s = structure(prob, mask, ecsr_mod)
            ecsr_acc.add_structure(pred_s, gt_s, valid_s, fn_s, fp_s, add_s, remove_s, correct_s)
            if teacher_used:
                try:
                    ecsr_acc.add_teacher(model, core, main, mask, prob, pred_s, gt_s,
                                         fn_s, fp_s, add_s, remove_s, correct_s, args)
                except Exception as exc:
                    ecsr_acc.cf["errors"].append(f"batch {batch_index}: {exc!r}")

            if png_dir is not None and len(png_files) < args.png_max:
                try:
                    for j in range(t1.shape[0]):
                        if len(png_files) >= args.png_max:
                            break
                        image = t1[j] * std + mean
                        name = str(names[j]).replace(os.sep, "_")
                        if name.lower().endswith(".png"):
                            name = name[:-4]
                        safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
                        out_png = png_dir / f"{batch_index:04d}_{j:02d}_{safe_name}.png"
                        title = f"{canonical} {args.split} {Path(checkpoint).parent.name} {name}"
                        save_png(out_png, image, mask[j], main[j].argmax(0) > 0, main[j], title)
                        png_files.append(str(out_png))
                except Exception as exc:
                    png_error = repr(exc)
                    png_dir = None

    n = confusion
    metrics = {
        "images": n["images"],
        "pixels": n["pixels"],
        "tp": n["tp"],
        "fp": n["fp"],
        "tn": n["tn"],
        "fn": n["fn"],
        "f1": (2 * n["tp"] / (2 * n["tp"] + n["fp"] + n["fn"])) if (2 * n["tp"] + n["fp"] + n["fn"]) else None,
        "iou": (n["tp"] / (n["tp"] + n["fp"] + n["fn"])) if (n["tp"] + n["fp"] + n["fn"]) else None,
        "recall": (n["tp"] / (n["tp"] + n["fn"])) if (n["tp"] + n["fn"]) else None,
        "precision": (n["tp"] / (n["tp"] + n["fp"])) if (n["tp"] + n["fp"]) else None,
        "oa": (n["tp"] + n["tn"]) / n["pixels"] if n["pixels"] else None,
    }

    ramp_start = int(ckpt_args.get("innovation_start", 5))
    ramp_len = int(ckpt_args.get("innovation_ramp", 5))
    epoch = int(ckpt.get("epoch", -1))
    if epoch < ramp_start:
        ramp = 0.0
    elif ramp_len <= 0:
        ramp = 1.0
    else:
        ramp = min(1.0, (epoch - ramp_start + 1) / ramp_len)

    ictpd_report = {"available": False, "reason": "ictpd_mode=off or module missing in checkpoint"}
    if ictpd_acc is not None:
        ictpd_report = ictpd_acc.report()
        bank_path = ckpt_args.get("ictpd_bank")
        ictpd_report["bank"] = {
            "path": bank_path,
            "sha256": sha256_file(bank_path) if bank_path and os.path.isfile(bank_path) else None,
        }
        ictpd_report["surprise_definition"] = "e = 0.5*(KL(softmax(predict(c1)/tau)||q2)+KL(softmax(predict(c2)/tau)||q1)) per cell"
        ictpd_report["reliability_definition"] = "r = exp(-|e_intervened - e_clean|) on stable/changed cells"
        ictpd_report["intervention_definition"] = "x_g = x + strength*(photometric(x, fixed seed) - x)"
        ictpd_report["cell_target_definition"] = "stable: y<=0.05 and valid>=0.99; changed: y>=0.95 and valid>=0.99"

    ecsr_report = ecsr_acc.report(available=True, mode=ecsr_mode, teacher_used=teacher_used)
    if not teacher_used:
        ecsr_report["reason"] = (
            "ecsr_mode=off" if ecsr_mode == "off"
            else "ecsr_mode=weight (no explicit teacher module)" if ecsr_mode == "weight"
            else "model.ecsr missing in checkpoint"
        )

    payload = {
        "script": "tools/diagnose_v1.py",
        "created_at": started,
        "command": " ".join(sys.argv),
        "split": args.split,
        "checkpoint": checkpoint,
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_bytes": os.path.getsize(checkpoint),
        "run": args.run or ckpt_args.get("run") or Path(checkpoint).parent.name,
        "dataset": canonical,
        "run_version": ckpt_args.get("version"),
        "protocol": ckpt_args.get("protocol"),
        "seed": ckpt_args.get("seed"),
        "epoch": epoch,
        "best_f1_in_checkpoint": ckpt.get("best_f1"),
        "modes": {"ictpd": ictpd_mode, "ecsr": ecsr_mode},
        "innovation_schedule": {
            "start": ramp_start,
            "ramp": ramp_len,
            "weight_at_epoch": ramp,
            "ictpd_weight": ckpt_args.get("ictpd_weight"),
            "ecsr_weight": ckpt_args.get("ecsr_weight"),
        },
        "dataset_fingerprint": {"root": os.path.abspath(args.data_root), "dataset": canonical, "splits": fingerprint},
        "eval": metrics,
        "forward_consistency_max_abs_diff": consistency,
        "ictpd": ictpd_report,
        "ecsr": ecsr_report,
        "png": {"available": bool(png_files), "dir": str(png_dir) if png_dir else None,
                "files": png_files, "error": png_error},
        "device": str(device),
        "timing": {
            "started_at": started,
            "seconds": round(time.time() - clock, 2),
            "peak_memory_mb": (torch.cuda.max_memory_allocated() / (1 << 20)) if device.type == "cuda" else None,
        },
        "notes": [
            "analysis only: non-test split, no model selection, never writes test numbers",
            "model rebuilt by models.build.load_model with strict state_dict (ictpd/ecsr included)",
            "intervention uses two fixed photometric strengths with fixed per-batch seeds",
            "teacher statistics use the checkpoint's own ECSR module in eval mode (no_grad)",
        ],
    }

    out_path = resolve_output(args, checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(json_safe(payload), fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(f"[diagnose] {canonical} {args.split} images={metrics['images']} "
          f"F1={metrics['f1'] if metrics['f1'] is None else round(metrics['f1'], 4)} "
          f"epoch={epoch} ckpt={Path(checkpoint).name}")
    if ictpd_report.get("available"):
        scales = ictpd_report.get("scales", {})
        for key, value in scales.items():
            stable = value.get("stable", {})
            print(f"[ictpd s{key}] stable e={stable.get('mean_e')} changed e="
                  f"{value.get('changed', {}).get('mean_e')} collapse="
                  f"{value.get('feature_collapse', {}).get('p1', {}).get('constant_channel_ratio')}")
    print(f"[ecsr] available={ecsr_report['available']} "
          f"repair={ecsr_report.get('teacher', {}).get('repair_rate')} "
          f"damage={ecsr_report.get('teacher', {}).get('damage_rate')}")
    print(f"[diagnose] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
