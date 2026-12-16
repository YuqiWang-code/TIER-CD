"""Fast CPU tests for tools/diagnose_v4.py (Run4 fixed-validation diagnostics)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("diagnose_v4", ROOT / "tools" / "diagnose_v4.py")
dv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dv)


# ---------------------------------------------------------------------------
# Synthetic tiny model / dataset for end-to-end run_diagnostics tests
# ---------------------------------------------------------------------------


class _TinyEncoder(nn.Module):
    def forward(self, x):
        return [
            F.avg_pool2d(x, 2),
            F.avg_pool2d(x, 4),
            F.avg_pool2d(x, 8),
            F.avg_pool2d(x, 16),
        ]

    def forward_until(self, x, n):
        return self.forward(x)[:n]


class _TinyTFM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(2 * c, c, 1)

    def forward(self, a, b, dm=None):
        if dm is None:
            d = (a - b).abs()
            m = (a + b) * 0.5
        else:
            d, m = dm
        return F.relu(self.conv(torch.cat([d, m], dim=1)))


class _TinyRouter(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(2 * c, 1, 1)

    def forward(self, d, m):
        return torch.tanh(self.conv(torch.cat([d, m], dim=1)))


class _TinyDec(nn.Module):
    def __init__(self, c_hi, c_lo):
        super().__init__()
        self.conv = nn.Conv2d(c_hi + c_lo, c_lo, 1)

    def forward(self, hi, lo):
        hi = F.interpolate(hi, size=lo.shape[-2:], mode="bilinear", align_corners=False)
        return F.relu(self.conv(torch.cat([hi, lo], dim=1)))


class _TinyIctpd(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.seen_modes = []

    def diagnose_batch(self, t1, t2, p1, p2, ev1, ev2, g1, g2, router_g, mask, main, mode=None, generator=None):
        assert router_g is not None and len(router_g) == 2
        assert ev1 is None and ev2 is None and g1 is None and g2 is None  # v4_sign
        self.calls += 1
        self.seen_modes.append(mode)
        b = int(mask.shape[0])
        n = 3 * b
        scalars = {}
        series = {}
        for s in ("stage2", "stage3"):
            scalars[s] = {
                "valid_cells_n": torch.tensor(n),
                "gt_stable_n": torch.tensor(2 * b),
                "gt_changed_n": torch.tensor(b),
                "pos_group_n": torch.tensor(b),
                "neg_group_n": torch.tensor(b),
                "stable_fp_n": torch.tensor(b),
                "pos_weight_sum": torch.tensor(1.0),
                "neg_weight_sum": torch.tensor(2.0),
                "pos_mass": torch.tensor(0.5),
                "neg_mass": torch.tensor(0.25),
                "g_mean": torch.tensor(0.2),
                "g_abs_mean": torch.tensor(0.25),
                "g_positive_fraction": torch.tensor(0.4),
                "g_mean_stable": torch.tensor(0.1),
                "g_mean_changed": torch.tensor(0.3),
                "g_gap": torch.tensor(0.2),
                "excess_clean_mean_stable": torch.tensor(0.05),
                "excess_clean_mean_changed": torch.tensor(0.15),
                "coverage_pos": torch.tensor(0.5),
                "coverage_neg": torch.tensor(0.6),
                "stable_fp_coverage_neg": torch.tensor(0.7),
            }
            series[s] = {
                "g": torch.full((n,), 0.25),
                "t": torch.zeros(n),
                "y": torch.zeros(n),
                "v": torch.ones(n),
                "f": torch.zeros(n),
                "n": torch.zeros(n),
                "w": torch.ones(n),
                "a": torch.zeros(n),
                "group": torch.zeros(n, dtype=torch.int8),
                "gt_stable": torch.ones(n, dtype=torch.bool),
                "gt_changed": torch.zeros(n, dtype=torch.bool),
                "excess_clean": torch.zeros(n),
            }
        return {"scalars": scalars, "series": series}


class _TinyEcsr(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.seen_modes = []

    def diagnose_batch(self, d1, d2, main, mask, generator=None, mode=None):
        self.calls += 1
        self.seen_modes.append(mode)
        y = torch.tensor([0.0, 1.0, 1.0, 0.0])
        margin = torch.tensor([0.5, -0.5, 0.2, 1.0])
        add = torch.tensor([False, True, True, False])
        remove = torch.tensor([True, False, False, True])
        neighbor_valid = torch.tensor([True, True, False, True])
        u = torch.tensor([0.1, -0.2, 0.0, -0.5])
        pair_sep = torch.tensor([0.3, 0.8, -0.1, 0.2])
        use_pair = (u <= 0) & neighbor_valid
        selected_loss = torch.where(add | remove, torch.tensor(0.4), torch.tensor(0.0))
        return {
            "scalars": {"e4_add_n": 2.0, "e4_remove_n": 2.0},
            "series": {
                "img_idx": torch.zeros(4, dtype=torch.int32),
                "flat_idx": torch.arange(4),
                "y": y,
                "margin": margin,
                "add": add,
                "remove": remove,
                "neighbor_valid": neighbor_valid,
                "neighbor_flat_idx": torch.arange(4),
                "neighbor_margin": torch.zeros(4),
                "u": u,
                "pair_sep": pair_sep,
                "use_pair": use_pair,
                "selected_loss": selected_loss,
            },
        }


class _TinyModel(nn.Module):
    def __init__(self, router_mode="off", ictpd_mode="off", ecsr_mode="off"):
        super().__init__()
        self.router_mode = router_mode
        self.ictpd_mode = ictpd_mode
        self.ecsr_mode = ecsr_mode
        self.channels = (4, 6, 8, 10)
        self.encoder = _TinyEncoder()
        self.proj = nn.ModuleList([nn.Conv2d(3, c, 1) for c in self.channels])
        self.routers = nn.ModuleList([_TinyRouter(self.channels[1]), _TinyRouter(self.channels[2])])
        self.tfm = nn.ModuleList([_TinyTFM(c) for c in self.channels])
        self.dec3 = _TinyDec(self.channels[3], self.channels[2])
        self.dec2 = _TinyDec(self.channels[2], self.channels[1])
        self.dec1 = _TinyDec(self.channels[1], self.channels[0])
        self.head = nn.Conv2d(self.channels[0], 2, 1)
        self.ictpd = _TinyIctpd()
        self.ecsr = _TinyEcsr()

    def encode(self, t1, t2):
        return self.encoder(t1), self.encoder(t2)


def _build_tiny(args, encoder_weights=None, pretrained=False):
    torch.manual_seed(1234)
    return _TinyModel(
        router_mode=args.get("router_mode", "off"),
        ictpd_mode=args.get("ictpd_mode", "off"),
        ecsr_mode=args.get("ecsr_mode", "off"),
    )


class _SynthDataset:
    def __init__(self, num=5, size=32, seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.records = [(f"a{i}", f"b{i}", f"m{i}", f"img_{i:03d}") for i in range(num)]
        self.items = []
        for i in range(num):
            t1 = torch.randn(3, size, size, generator=gen)
            t2 = torch.randn(3, size, size, generator=gen)
            mask = torch.zeros(size, size, dtype=torch.long)
            mask[: size // 2, :] = 1
            mask[0, 0] = 255
            self.items.append((t1, t2, mask, self.records[i][3]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _write_run(tmp_path, *, router="v3", ictpd="v4_sign", ecsr="v4_full", tfm="diff_mean",
               config_router=None, dataset="SYSU-CD-256", extra_config=None, ckpt_name="SYSU_best_F1=0.8100.pth"):
    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True)
    ckpt_args = {
        "tfm_mode": tfm,
        "deep_supervision": False,
        "joint_encode": False,
        "ictpd_mode": ictpd,
        "ecsr_mode": ecsr,
        "router_mode": router,
    }
    ckpt_args["dataset"] = dataset
    model = _build_tiny(ckpt_args)
    ckpt_path = ckpt_dir / ckpt_name
    torch.save(
        {"args": ckpt_args, "model": model.state_dict(), "epoch": 7, "best_f1": 0.81},
        ckpt_path,
    )
    config = {
        "dataset": dataset,
        "impl_version": "run4-p1",
        "tfm_mode": tfm,
        "deep_supervision": False,
        "joint_encode": False,
        "router_mode": router if config_router is None else config_router,
        "ictpd_mode": ictpd,
        "ecsr_mode": ecsr,
        "seed": 42,
        "protocol": "strict",
        "ictpd_bank": {"path": "bank.pth"},
        "ictpd_v4_center_stats": None,
        "crop_size": 32,
        "run": "Run4_test",
    }
    if extra_config:
        config.update(extra_config)
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return ckpt_path, config_path, run_dir


def _cli_args(ckpt_path, out_path, data_root, tmp_path, **overrides):
    argv = [
        "--checkpoint", str(ckpt_path),
        "--dataset", "SYSU",
        "--run", "Run4_test",
        "--split", "val",
        "--output", str(out_path),
        "--device", "cpu",
        "--config", str(tmp_path / "run" / "config.json"),
        "--data-root", str(data_root),
        "--output-root", str(tmp_path / "out"),
        "--batch-size", "2",
        "--workers", "0",
        "--num-images", "3",
        "--seed", "42",
        "--series-max-rows", "3",
    ]
    for k, v in overrides.items():
        flag = "--" + k.replace("_", "-")
        if v is None:
            continue
        if v is True:
            argv.append(flag)
        else:
            argv.extend([flag, str(v)])
    return dv.build_parser().parse_args(argv)


@pytest.fixture
def patched(monkeypatch):
    ds = _SynthDataset()
    monkeypatch.setattr(dv, "build_model", _build_tiny)
    monkeypatch.setattr(dv, "ChangeDetectionDataset", lambda *a, **k: ds)
    return ds


# ---------------------------------------------------------------------------
# Tests: CLI, subset, JSON safety, helpers
# ---------------------------------------------------------------------------


def test_parser_supports_run4_flags_and_rejects_unknown():
    p = dv.build_parser()
    args = p.parse_args([
        "--checkpoint", "c.pth", "--dataset", "SYSU", "--run", "R", "--split", "val",
        "--output", "o.json", "--device", "cpu", "--config", "cfg.json",
        "--data-root", "/data", "--output-root", "/out", "--batch-size", "8",
        "--workers", "4", "--num-images", "256", "--seed", "42", "--limit", "0",
        "--stats", "s.json", "--project-root", ".", "--series-max-rows", "10",
    ])
    assert args.checkpoint == "c.pth"
    assert args.dataset == "SYSU"
    assert args.split == "val"
    assert args.num_images == 256 and args.seed == 42
    assert args.batch_size == 8 and args.workers == 4
    # defaults used when diagnose_one.sh omits subset flags
    d = p.parse_args(["--checkpoint", "c.pth", "--dataset", "SYSU", "--output", "o.json"])
    assert d.num_images == dv.DEFAULT_NUM_IMAGES == 256
    assert d.seed == dv.DEFAULT_SEED == 42
    assert d.device == "cuda"
    assert d.split == "val"
    # alias flags
    a = p.parse_args(["--checkpoint", "c", "--dataset", "SYSU", "--output", "o", "--subset", "5", "--subset-seed", "7"])
    assert a.num_images == 5 and a.seed == 7
    with pytest.raises(SystemExit) as ei:
        p.parse_args(["--checkpoint", "c", "--dataset", "SYSU", "--output", "o", "--bogus"])
    assert ei.value.code == 2


def test_main_rejects_test_split_without_writing(tmp_path):
    out = tmp_path / "diag.json"
    argv = [
        "--checkpoint", str(tmp_path / "c.pth"), "--dataset", "SYSU",
        "--split", "test", "--output", str(out), "--device", "cpu",
    ]
    with pytest.raises(SystemExit) as ei:
        dv.main(argv)
    assert ei.value.code == 2
    assert not out.exists()
    with pytest.raises(dv.ToolError):
        dv.run_diagnostics(dv.build_parser().parse_args(argv))


def test_json_safe_handles_nan_inf_tensors_numpy():
    payload = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": -math.inf,
        "ok": 1.5,
        "np_nan": np.float32("nan"),
        "np_int": np.int64(3),
        "t_tensor": torch.tensor([1.0, float("nan"), float("inf")]),
        "t_scalar": torch.tensor(2.0),
        "t_int": torch.tensor(4),
        "np_arr": np.array([1.0, np.nan], dtype=np.float32),
        "nested": [{"x": torch.tensor(-math.inf)}, (1, 2)],
    }
    safe = dv.json_safe(payload)
    text = json.dumps(safe, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    assert safe["nan"] is None and safe["inf"] is None and safe["ninf"] is None
    assert safe["np_nan"] is None
    assert safe["np_int"] == 3
    assert safe["t_tensor"] == [1.0, None, None]
    assert safe["t_scalar"] == 2.0
    assert safe["t_int"] == 4
    assert safe["np_arr"] == [1.0, None]
    assert safe["nested"][0]["x"] is None
    assert safe["nested"][1] == [1, 2]
    # write_json_atomic must produce strict JSON and roundtrip
    out = tmp_path = Path(__file__).resolve().parent / "_tmp_diag4_test.json"
    try:
        dv.write_json_atomic(out, payload)
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded["nan"] is None
        assert loaded["t_tensor"] == [1.0, None, None]
    finally:
        if out.exists():
            out.unlink()


def test_sha256_file_and_checkpoint_kind(tmp_path):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"hello diagnose_v4")
    assert dv.sha256_file(f) == hashlib.sha256(b"hello diagnose_v4").hexdigest()
    with pytest.raises(OSError):
        dv.sha256_file(tmp_path / "missing.bin")
    assert dv.checkpoint_kind("SYSU_best_F1=0.7123.pth") == "best"
    assert dv.checkpoint_kind("SYSU-CD-256_best_F1=0.8123.pth") == "best"
    assert dv.checkpoint_kind("last.pth") == "last"
    assert dv.checkpoint_kind("epoch_012.pth") == "epoch_012"
    assert dv.checkpoint_kind("model.pth") == "checkpoint"


def test_select_subset_names_and_samples():
    names = ["delta", "alpha", "echo", "bravo", "charlie"]
    ranked = sorted(names, key=lambda n: (hashlib.sha256(f"42:{n}".encode()).hexdigest(), n))
    chosen, fp = dv.select_subset_names(names, 3, 42)
    assert chosen == sorted(ranked[:3])
    assert fp == hashlib.sha256("\n".join(chosen).encode()).hexdigest()
    assert dv.select_subset_names(names, 3, 42) == (chosen, fp)
    # deterministic but seed-sensitive over several seeds
    seen = {tuple(dv.select_subset_names(names, 3, s)[0]) for s in range(1, 21)}
    assert len(seen) > 1
    with pytest.raises(dv.ToolError):
        dv.select_subset_names(names, 6, 42)  # exceeds val size
    with pytest.raises(dv.ToolError):
        dv.select_subset_names(names, 0, 42)
    with pytest.raises(dv.ToolError):
        dv.select_subset_names(["a", "a", "b"], 1, 42)

    records = [(f"a{i}", f"b{i}", f"m{i}", n) for i, n in enumerate(names)]
    idx, ids, fp2, is_full = dv.select_samples(records, 3, 42)
    assert ids == chosen and fp2 == fp and is_full is False
    # records are reordered by sorted chosen names -> indices map correctly
    assert all(records[i][3] == n for i, n in zip(idx, ids))
    # requesting the full val split returns all names sorted & is_full
    idx_all, ids_all, fp_all, is_full = dv.select_samples(records, 5, 42)
    assert ids_all == sorted(names) and is_full is True
    assert fp_all == hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    idx_all2, ids_all2, fp_all2, is_full2 = dv.select_samples(records, 99, 42)
    assert ids_all2 == ids_all and fp_all2 == fp_all and is_full2 is True
    assert [idx_all2[i] for i in range(5)] == sorted(range(5), key=lambda i: names[i])
    with pytest.raises(dv.ToolError):
        dv.select_samples(records, 0, 42)
    with pytest.raises(dv.ToolError):
        dv.select_samples([], 1, 42)
    with pytest.raises(dv.ToolError):
        dv.select_samples([("a", "b", "c", "x"), ("a", "b", "c", "x")], 1, 42)


def test_compute_auroc_and_counterfactual_helpers():
    assert dv.compute_auroc([1.0, 2.0], [0.0, 1.0]) == pytest.approx(0.875)
    assert dv.compute_auroc([3.0, 4.0], [0.0, 1.0]) == 1.0
    assert dv.compute_auroc([0.0, 1.0], [3.0, 4.0]) == 0.0
    assert dv.compute_auroc([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert dv.compute_auroc([], [1.0]) is None
    assert dv.compute_auroc([1.0], []) is None
    # non-finite scores are ignored
    assert dv.compute_auroc([1.0, float("nan")], [0.0]) == 1.0
    assert dv.compute_auroc([float("nan")], [0.0]) is None

    main = torch.zeros(1, 2, 2, 2)
    margins = torch.tensor([[0.5, -0.5], [1.0, 0.0]])
    main[0, 1] = margins
    mask = torch.tensor([[1, 0], [1, 255]])
    assert dv.binary_confusion_from_logits(main, mask) == (2, 0, 0, 1)
    # margin == 0 is predicted negative (ties -> no change, strict > 0)
    tie_main = torch.zeros(1, 2, 2, 2)
    tie_main[0, 1] = torch.tensor([[0.5, 0.0], [-0.5, 0.0]])
    assert dv.binary_confusion_from_logits(tie_main, torch.tensor([[1, 1], [0, 255]])) == (1, 0, 1, 1)
    assert dv.binary_confusion_from_logits(main, torch.tensor([[1, 1], [0, 255]])) == (1, 1, 1, 0)
    assert dv.counterfactual_deltas(1, 2, 3, 4) == {"delta_fp": -2, "delta_fn": -2}
    assert dv.counterfactual_deltas(4, 1, 3, 2) == {"delta_fp": 1, "delta_fn": -1}


def test_ictpd_accumulator_weighted_scalars_and_series_cap():
    acc = dv.IctpdAccumulator(max_series_rows=4)

    def make_batch(valid, gt_stable, gt_changed, pos, neg, stable_fp, g_mean, g_pos, cov_pos, cov_neg,
                   gms, gmc, sfp_cov):
        scalars = {}
        series = {}
        for s in ("stage2", "stage3"):
            scalars[s] = {
                "valid_cells_n": valid,
                "gt_stable_n": gt_stable,
                "gt_changed_n": gt_changed,
                "pos_group_n": pos,
                "neg_group_n": neg,
                "stable_fp_n": stable_fp,
                "pos_weight_sum": 1.0,
                "neg_weight_sum": 2.0,
                "pos_mass": 0.5,
                "neg_mass": 0.25,
                "g_mean": g_mean,
                "g_abs_mean": abs(g_mean),
                "g_positive_fraction": g_pos,
                "g_mean_stable": gms,
                "g_mean_changed": gmc,
                "coverage_pos": cov_pos,
                "coverage_neg": cov_neg,
                "stable_fp_coverage_neg": sfp_cov,
            }
            n = int(valid)
            series[s] = {
                "g": torch.full((n,), 0.5),
                "t": torch.zeros(n),
                "y": torch.zeros(n),
                "v": torch.ones(n),
                "f": torch.zeros(n),
                "n": torch.zeros(n),
                "w": torch.ones(n),
                "a": torch.zeros(n),
                "group": torch.zeros(n, dtype=torch.int8),
                "gt_stable": torch.ones(n, dtype=torch.bool),
                "gt_changed": torch.zeros(n, dtype=torch.bool),
                "excess_clean": torch.zeros(n),
            }
        return {"scalars": scalars, "series": series}

    # batch A (stage2 has pos 4, batch B pos 6 -> weighted coverage_pos = (0.2*4+0.5*6)/10 = 0.38)
    acc.add(make_batch(10, 6, 4, 4, 6, 2, 0.2, 0.5, 0.2, 0.4, 0.1, 0.3, 0.25))
    acc.add(make_batch(14, 4, 10, 6, 2, 3, 0.6, 0.8, 0.5, 0.7, 0.2, 0.7, 0.5))
    out = acc.finalize("v4_full")
    assert out["available"] is True and out["mode"] == "v4_full"
    s2 = out["scalars"]["stage2"]
    assert s2["valid_cells_n"] == 24
    assert s2["pos_group_n"] == 10 and s2["neg_group_n"] == 8
    assert s2["gt_stable_n"] == 10 and s2["gt_changed_n"] == 14
    assert s2["stable_fp_n"] == 5
    # g_mean weighted by valid_cells_n
    assert s2["g_mean"] == pytest.approx((0.2 * 10 + 0.6 * 14) / 24)
    # g_positive_fraction weighted by valid_cells_n
    assert s2["g_positive_fraction"] == pytest.approx((0.5 * 10 + 0.8 * 14) / 24)
    # coverage_pos weighted by pos_group_n
    assert s2["coverage_pos"] == pytest.approx((0.2 * 4 + 0.5 * 6) / 10)
    # coverage_neg weighted by neg_group_n
    assert s2["coverage_neg"] == pytest.approx((0.4 * 6 + 0.7 * 2) / 8)
    # stable fp coverage weighted by stable_fp_n
    assert s2["stable_fp_coverage_neg"] == pytest.approx((0.25 * 2 + 0.5 * 3) / 5)
    # g_gap is computed from aggregated mean changed - aggregated mean stable
    gms = (0.1 * 6 + 0.2 * 4) / 10
    gmc = (0.3 * 4 + 0.7 * 10) / 14
    assert s2["g_mean_stable"] == pytest.approx(gms)
    assert s2["g_mean_changed"] == pytest.approx(gmc)
    assert s2["g_gap"] == pytest.approx(gmc - gms)
    # series capped at 4 rows per key; totals recorded from valid cells (24)
    for stage in ("stage2", "stage3"):
        assert len(out["series"][stage]["g"]) == 4
        meta = out["series_meta"]["stages"][stage]
        assert meta["total_rows"] == 24
        assert meta["stored_rows"] == 4
        assert meta["truncated"] is True
    assert out["batches"] == 2


def test_ecsr_accumulator_auroc_aliases_and_series_cap():
    batch = _TinyEcsr().diagnose_batch(None, None, None, None, mode="v4_full")
    acc = dv.EcsrAccumulator(max_series_rows=3)
    acc.add(batch)
    acc.add(batch)
    out = acc.finalize("v4_full")
    sc = out["scalars"]
    assert out["available"] is True and out["mode"] == "v4_full"
    assert sc["valid_pixels_n"] == 8
    assert sc["neighbor_error_n"] == 6
    assert sc["e4_u_le0_n"] == 4 and sc["e4_u_gt0_n"] == 2
    assert sc["pair_selected_frac"] == pytest.approx(4 / 6)
    assert sc["e4_pair_selected_frac"] == pytest.approx(4 / 6)
    assert sc["pair_auroc"] == pytest.approx(0.5)
    assert sc["pair_sep_mean_u_le0"] == pytest.approx(0.5)
    assert sc["pair_sep_mean_u_gt0"] == pytest.approx(0.3)
    assert sc["pair_sep_positive_frac"] == pytest.approx(1.0)
    assert sc["pair_add_n"] == 2 and sc["pair_remove_n"] == 2
    assert sc["add_n"] == 4 and sc["remove_n"] == 4
    assert sc["e4_pair_add_n"] == 2 and sc["e4_pair_remove_n"] == 2
    assert sc["e4_add_n"] == 4 and sc["e4_remove_n"] == 4
    assert sc["e4_l_add"] == pytest.approx(0.4) and sc["e4_l_remove"] == pytest.approx(0.4)
    assert sc["e4_student"] == pytest.approx(0.4)
    assert sc["pair_auroc_definition"]
    assert len(out["series"]["pair_sep"]) == 3
    meta = out["series_meta"]
    assert meta["total_rows"] == 8 and meta["stored_rows"] == 3 and meta["truncated"] is True
    assert json.dumps(dv.json_safe(out), allow_nan=False)

    # Empty accumulator: no ZeroDivision and AUROC None (single empty class)
    empty = dv.EcsrAccumulator(max_series_rows=2).finalize("v4_full")
    esc = empty["scalars"]
    assert esc["pair_auroc"] is None
    assert esc["pair_selected_frac"] == 0.0
    assert esc["pair_sep_mean_u_le0"] == 0.0
    assert esc["e4_add_n"] == 0 and esc["valid_pixels_n"] == 0
    assert empty["series"] == {}


def test_config_resolution_checkpoint_kind_and_modes(tmp_path):
    ckpt = tmp_path / "proj" / "run" / "checkpoint" / "SYSU_best_F1=0.8.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    out = tmp_path / "proj" / "run" / "diagnostics_val_best.json"
    with pytest.raises(dv.ToolError):
        dv.resolve_config_path("", ckpt, out)
    # output parent config fallback
    run_cfg = tmp_path / "proj" / "run" / "config.json"
    run_cfg.write_text("{}", encoding="utf-8")
    assert dv.resolve_config_path("", ckpt, out) == run_cfg  # ckpt.parent.parent/config.json
    # checkpoint sibling config wins over parent
    sib = ckpt.parent / "config.json"
    sib.write_text("{}", encoding="utf-8")
    assert dv.resolve_config_path("", ckpt, out) == sib
    # explicit config wins over everything
    explicit = tmp_path / "explicit.json"
    explicit.write_text("{}", encoding="utf-8")
    assert dv.resolve_config_path(str(explicit), ckpt, out) == explicit
    with pytest.raises(dv.ToolError):
        dv.resolve_config_path(str(tmp_path / "missing.json"), ckpt, out)
    # output dir config when checkpoint lives elsewhere
    other_ckpt = tmp_path / "elsewhere" / "model.pth"
    other_ckpt.parent.mkdir()
    other_ckpt.write_bytes(b"ckpt")
    out_dir = tmp_path / "out_run"
    out_dir.mkdir()
    (out_dir / "config.json").write_text("{}", encoding="utf-8")
    assert dv.resolve_config_path("", other_ckpt, out_dir / "d.json") == out_dir / "config.json"

    args = {
        "tfm_mode": "diff_mean", "deep_supervision": False, "joint_encode": False,
        "ictpd_mode": "v4_sign", "ecsr_mode": "v4_full", "router_mode": "v3",
    }
    good_cfg = {
        "tfm_mode": "diff_mean", "deep_supervision": False, "joint_encode": False,
        "ictpd_mode": "v4_sign", "ecsr_mode": "v4_full", "router_mode": "v3",
    }
    modes = dv.config_modes(good_cfg, args)
    assert modes["router_mode"] == "v3" and modes["ictpd_mode"] == "v4_sign"
    assert modes["ecsr_mode"] == "v4_full"
    bad_cfg = dict(good_cfg, router_mode="off")
    with pytest.raises(dv.ToolError):
        dv.config_modes(bad_cfg, args)
    with pytest.raises(dv.ToolError):
        dv.config_modes({"ictpd_mode": "off"}, args)


def test_resolve_ictpd_v4_stats_validation(tmp_path):
    stats = {
        "algorithm_version": "ictpd-v4-stats-1",
        "dataset": "SYSU",
        "split": "val_fixed_256",
        "scales": {"stage2": {}, "stage3": {}},
    }
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    sha = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    config = {"ictpd_v4_center_stats": {"path": str(stats_path), "sha256": sha}}
    ckpt_args = {"ictpd_mode": "v4_full"}

    # v4_sign requires no stats at all
    assert dv.resolve_ictpd_v4_stats("", config, {"ictpd_mode": "v4_sign"}, "SYSU") is None
    info = dv.resolve_ictpd_v4_stats("", config, ckpt_args, "SYSU")
    assert info == {
        "path": str(stats_path), "sha256": sha,
        "algorithm_version": "ictpd-v4-stats-1", "dataset": "SYSU", "split": "val_fixed_256",
    }
    # checkpoint args carrying the path + sha directly (train.py saves ictpd_v4_stats/_sha)
    ckpt_file_args = {"ictpd_mode": "v4_full", "ictpd_v4_stats": str(stats_path), "ictpd_v4_stats_sha": sha}
    assert dv.resolve_ictpd_v4_stats("", {}, ckpt_file_args, "SYSU-CD-256")["sha256"] == sha
    # explicit missing stats is a hard error even if config would resolve
    with pytest.raises(dv.ToolError):
        dv.resolve_ictpd_v4_stats(str(tmp_path / "nope.json"), config, ckpt_args, "SYSU")
    # no stats anywhere (outside repo) -> clear error
    with pytest.raises(dv.ToolError):
        dv.resolve_ictpd_v4_stats("", {}, ckpt_args, "NONEXISTENT-DATASET")
    # sha mismatch
    with pytest.raises(dv.ToolError):
        dv.resolve_ictpd_v4_stats("", {"ictpd_v4_center_stats": {"path": str(stats_path), "sha256": "0" * 64}}, ckpt_args, "SYSU")
    # wrong dataset
    with pytest.raises(dv.ToolError):
        dv.resolve_ictpd_v4_stats("", config, ckpt_args, "LEVIR-CD-256")
    # wrong algorithm version
    bad = dict(stats, algorithm_version="ictpd-v3-stats-1")
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(dv.ToolError):
        dv.resolve_ictpd_v4_stats(str(bad_path), {}, ckpt_args, "SYSU")
    # wrong split
    bad_split = tmp_path / "bad_split.json"
    bad_split.write_text(json.dumps(dict(stats, split="val")), encoding="utf-8")
    with pytest.raises(dv.ToolError):
        dv.resolve_ictpd_v4_stats(str(bad_split), {}, ckpt_args, "SYSU")


def test_device_from_arg_cpu_and_invalid():
    assert dv.device_from_arg("cpu").type == "cpu"
    with pytest.raises(dv.ToolError):
        dv.device_from_arg("not-a-device")


# ---------------------------------------------------------------------------
# End-to-end tests (monkeypatched tiny model + synthetic dataset, CPU)
# ---------------------------------------------------------------------------


def test_run_diagnostics_end_to_end_full_report(patched, tmp_path):
    ds = patched
    ckpt, cfg, run_dir = _write_run(tmp_path)
    out = run_dir / "diagnostics_val_best.json"
    data_root = tmp_path / "data"
    # config omitted explicitly: discovered via ckpt.parent.parent/config.json
    argv = [
        "--checkpoint", str(ckpt), "--dataset", "SYSU", "--run", "Run4_test",
        "--split", "val", "--output", str(out), "--device", "cpu",
        "--data-root", str(data_root), "--output-root", str(tmp_path / "out"),
        "--batch-size", "2", "--workers", "0", "--num-images", "3", "--seed", "42",
        "--series-max-rows", "3",
    ]
    rc = dv.main(argv)
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))

    required = {
        "schema", "run", "dataset", "split", "checkpoint", "config", "subset",
        "backbone", "counterfactual", "ictpd", "ecsr",
    }
    assert required.issubset(report.keys())
    assert report["schema"] == "run4-diagnostics-1"
    assert report["run"] == "Run4_test"
    assert report["dataset"] == "SYSU-CD-256"
    assert report["split"] == "val"

    cp = report["checkpoint"]
    assert cp["sha256"] == dv.sha256_file(ckpt)
    assert cp["epoch"] == 7
    assert cp["best_f1"] == pytest.approx(0.81)
    assert cp["file"] == ckpt.name
    assert cp["kind"] == "best"
    assert Path(cp["path"]) == ckpt.resolve()

    cfg_sec = report["config"]
    assert cfg_sec["impl_version"] == "run4-p1"
    assert cfg_sec["router_mode"] == "v3"
    assert cfg_sec["ictpd_mode"] == "v4_sign"
    assert cfg_sec["ecsr_mode"] == "v4_full"
    assert cfg_sec["seed"] == 42
    assert cfg_sec["protocol"] == "strict"
    assert cfg_sec["ictpd_bank"] == {"path": "bank.pth"}

    # subset: deterministic 3 of 5 names
    indices, ids, fp, is_full = dv.select_samples(ds.records, 3, 42)
    assert report["subset"] == {
        "size": 3, "seed": 42, "fingerprint": fp, "num_images": 3, "mode": "subset",
    }
    assert is_full is False and len(ids) == 3

    # backbone counts: every valid pixel of the 3 selected 32x32 images (one 255 pixel each)
    bb = report["backbone"]
    assert bb["tp"] + bb["fp"] + bb["fn"] + bb["tn"] == 3 * (32 * 32 - 1)
    for key in ("precision", "recall", "f1", "iou", "oa", "kappa"):
        assert isinstance(bb[key], float)
    # manual reconstruction of backbone + counterfactual via the tiny model
    model = _build_tiny({
        "tfm_mode": "diff_mean", "router_mode": "v3", "ictpd_mode": "v4_sign", "ecsr_mode": "v4_full",
    })
    model.eval()
    exp = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    exp_actual = {"fp": 0, "fn": 0}
    exp_zero = {"fp": 0, "fn": 0}
    diff_found = False
    with torch.no_grad():
        for i in indices:
            t1, t2, mask, _name = ds[i]
            parts = dv.forward_v4_parts(model, t1[None], t2[None])
            parts_z = dv.forward_v4_parts(model, t1[None], t2[None], zero_gates=True)
            if not torch.allclose(parts["main"], parts_z["main"]):
                diff_found = True
            tp, fp_, fn, tn = dv.binary_confusion_from_logits(parts["main"], mask[None])
            exp["tp"] += tp; exp["fp"] += fp_; exp["fn"] += fn; exp["tn"] += tn
            tpz, fp_z, fn_z, tnz = dv.binary_confusion_from_logits(parts_z["main"], mask[None])
            exp_actual["fp"] += fp_; exp_actual["fn"] += fn
            exp_zero["fp"] += fp_z; exp_zero["fn"] += fn_z
    assert diff_found, "tiny model gates should change predictions"
    assert (bb["tp"], bb["fp"], bb["fn"], bb["tn"]) == (exp["tp"], exp["fp"], exp["fn"], exp["tn"])

    cf = report["counterfactual"]
    assert cf["available"] is True
    assert cf["fp_actual"] == exp_actual["fp"] and cf["fn_actual"] == exp_actual["fn"]
    assert cf["fp_no_gate"] == exp_zero["fp"] and cf["fn_no_gate"] == exp_zero["fn"]
    assert cf["delta_fp"] == exp_actual["fp"] - exp_zero["fp"]
    assert cf["delta_fn"] == exp_actual["fn"] - exp_zero["fn"]
    assert "router_gates_zeroed" in cf["convention"]
    assert "sigmoid" in cf["prediction_rule"]

    # ICTPD v4_sign: available, weighted aggregates over 2 batches (2 + 1 images)
    ict = report["ictpd"]
    assert ict["available"] is True and ict["mode"] == "v4_sign"
    for stage in ("stage2", "stage3"):
        sc = ict["scalars"][stage]
        assert sc["valid_cells_n"] == 9  # 3 cells/image * 3 images
        assert sc["coverage_pos"] == pytest.approx(0.5)
        assert sc["coverage_neg"] == pytest.approx(0.6)
        assert sc["g_positive_fraction"] == pytest.approx(0.4)
        assert sc["g_mean_changed"] == pytest.approx(0.3)
        assert sc["g_mean_stable"] == pytest.approx(0.1)
        assert sc["g_gap"] == pytest.approx(0.2)
        assert sc["stable_fp_coverage_neg"] == pytest.approx(0.7)
        # series capped at 3 rows (6 + 3 = 9 total)
        assert len(ict["series"][stage]["g"]) == 3
        meta = ict["series_meta"]["stages"][stage]
        assert meta["total_rows"] == 9 and meta["stored_rows"] == 3 and meta["truncated"] is True

    # ECSR v4_full synthetic stub: 2 batches x 4 pixels
    ecsr = report["ecsr"]
    assert ecsr["available"] is True and ecsr["mode"] == "v4_full"
    es = ecsr["scalars"]
    assert es["pair_auroc"] == pytest.approx(0.5)
    assert es["pair_selected_frac"] == pytest.approx(4 / 6)
    assert es["pair_add_n"] == 2 and es["pair_remove_n"] == 2
    assert es["add_n"] == 4 and es["remove_n"] == 4
    assert es["pair_sep_mean_u_le0"] == pytest.approx(0.5)
    assert es["pair_sep_mean_u_gt0"] == pytest.approx(0.3)
    assert es["valid_pixels_n"] == 8 and es["neighbor_error_n"] == 6
    assert es["e4_u_le0_n"] == 4 and es["e4_u_gt0_n"] == 2
    assert len(ecsr["series"]["pair_sep"]) == 3
    assert ecsr["series_meta"]["truncated"] is True

    # strict JSON: no NaN/Infinity tokens anywhere
    raw = out.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    json.loads(raw)
    assert "errors" in report and "warnings" in report


def test_run_diagnostics_modes_off_marks_unavailable(patched, tmp_path):
    ckpt, cfg, run_dir = _write_run(
        tmp_path, router="off", ictpd="off", ecsr="off", tfm="concat",
    )
    out = run_dir / "diagnostics_val_last.json"
    argv = [
        "--checkpoint", str(ckpt), "--dataset", "SYSU", "--run", "Run4_test",
        "--split", "val", "--output", str(out), "--device", "cpu",
        "--config", str(cfg), "--data-root", str(tmp_path / "data"),
        "--batch-size", "2", "--workers", "0", "--num-images", "2", "--seed", "42",
    ]
    assert dv.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["subset"]["size"] == 2
    assert report["counterfactual"]["available"] is False
    assert report["counterfactual"]["delta_fp"] is None
    assert report["counterfactual"]["delta_fn"] is None
    assert report["ictpd"]["available"] is False and report["ictpd"]["scalars"] == {}
    assert report["ecsr"]["available"] is False and report["ecsr"]["scalars"] == {}
    bb = report["backbone"]
    assert bb["tp"] + bb["fp"] + bb["fn"] + bb["tn"] == 2 * (32 * 32 - 1)
    # full-val subset when num-images covers val: names sorted
    out_full = run_dir / "diagnostics_val_full.json"
    argv2 = list(argv)
    argv2[argv2.index("--num-images") + 1] = "99"
    argv2[argv2.index("--output") + 1] = str(out_full)
    assert dv.main(argv2) == 0
    rep2 = json.loads(out_full.read_text(encoding="utf-8"))
    assert rep2["subset"]["size"] == 5 and rep2["subset"]["mode"] == "full"


def test_run_diagnostics_error_paths(patched, tmp_path):
    # config/checkpoint mode mismatch
    ckpt, cfg, run_dir = _write_run(tmp_path, router="v3", config_router="off")
    out = run_dir / "diag.json"
    argv = [
        "--checkpoint", str(ckpt), "--dataset", "SYSU", "--split", "val",
        "--output", str(out), "--device", "cpu", "--config", str(cfg),
        "--data-root", str(tmp_path / "data"), "--workers", "0",
    ]
    rc = dv.main(argv)
    assert rc == 2 and not out.exists()

    # dataset mismatch config vs --dataset (SYSU-CD-256 in config vs LEVIR)
    ckpt, cfg, run_dir = _write_run(tmp_path / "case2")
    argv_ms = list(argv)
    argv_ms[argv_ms.index("--config") + 1] = str(cfg)
    argv_ms[argv_ms.index("--checkpoint") + 1] = str(ckpt)
    argv_ms[argv_ms.index("--output") + 1] = str(run_dir / "diag_ms.json")
    argv_ms[argv_ms.index("--dataset") + 1] = "LEVIR"
    assert dv.main(argv_ms) == 2
    assert not (run_dir / "diag_ms.json").exists()

    # ictpd v4 mode with router off must raise clearly
    ckpt2, cfg2, run_dir2 = _write_run(
        tmp_path / "second", router="off", ictpd="v4_sign", ecsr="off", tfm="concat",
    )
    argv_ir = [
        "--checkpoint", str(ckpt2), "--dataset", "SYSU", "--split", "val",
        "--output", str(run_dir2 / "diag_ir.json"), "--device", "cpu", "--config", str(cfg2),
        "--data-root", str(tmp_path / "data"), "--workers", "0",
    ]
    assert dv.main(argv_ir) == 2
    assert not (run_dir2 / "diag_ir.json").exists()
