"""Run8 validation bins, pairing, photo schedule and cost accounting."""

import json
import random

import numpy as np
from PIL import Image
import pytest
import torch

from models import run7, run8
from models.engine import build_loaders, evaluate
from models.train import validate_v1
from tools.smoke_run8 import PLAN, load_plan, training_args


def _args(tmp_path, key):
    plan = load_plan(PLAN)
    item = next(a for a in plan["prefixes"] + plan["arms"] if a["id"] == key)
    args = training_args(plan, item, tmp_path / "weights")
    args.data_root = str(tmp_path)
    return args


def test_only_sysu_train_gets_paired_independent_photo_after_59(tmp_path):
    idx = next(i for i in range(50) if np.random.default_rng([42, 60, i, 8]).random() < 0.3)
    rgb = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (256, 1, 3))
    mask = (rgb[:, :, 0] > 194).astype(np.uint8) * 255
    for ds in ("SYSU", "LEVIR"):
        for split in ("train", "val"):
            for folder, arr in (("T1", rgb), ("T2", rgb), ("GT", mask)):
                root = tmp_path / (ds + "-CD-256") / split / folder
                root.mkdir(parents=True)
                for i in range(idx + 1):
                    Image.fromarray(arr).save(root / f"{i:03}.png")

    def fetch(dataset, epoch):
        dataset.set_epoch(epoch)
        random.seed(45)
        x, y, gt, _ = dataset[idx]
        return x, y, gt, random.random()

    results = []
    for arm in ("B_SYSU", "I_SYSU", "E_SYSU", "ALL_SYSU", "ALL_LEVIR"):
        args = _args(tmp_path, arm)
        ds, val, loader, _, split = build_loaders(args, 1, torch.Generator())
        assert not loader.persistent_workers and split == "val" and val.weak_photo_seed is None
        a, b, m, r = fetch(ds, 59)
        x, y, gt, after = fetch(ds, 60)
        assert torch.equal(a, b) and torch.equal(gt, m) and r == after
        if arm.endswith("SYSU"):
            assert not torch.equal(x, y)
            results.append((x, y, gt))
        else:
            assert torch.equal(a, x) and torch.equal(b, y)
    for current in results[1:]:
        assert all(torch.equal(a, b) for a, b in zip(results[0], current))


def test_full_val_counts_include_last_partial_batch_and_ignore_pixels():
    class Predict(torch.nn.Module):
        def forward(self, x, y):
            return torch.stack([1 - x, x], dim=1)

    gt = torch.zeros(3, 15, 15, dtype=torch.long)
    gt[0, 5:10, 5:10] = 1
    pred = gt.clone()
    pred[0, 7, [7, 9]] = 0
    pred[0, 7, [4, 3, 1, 0]] = 1
    gt[1, 0, 0] = 255
    pred[1, 0, 0] = pred[2, 2, 2] = 1
    data = [(p.float(), p.float(), g, "sample") for p, g in zip(pred, gt)]
    row = evaluate(Predict(), data, "cpu", batch_size=2, num_workers=0, amp=False, error_partition=True)
    assert [row[k] for k in run8.ERROR_FIELDS] == [1, 1, 1, 2, 2, 1]
    assert (row["fn"], row["fp"], row["total_pixels"]) == (2, 5, 674)


def test_sysu_b_keeps_photo_control_best_and_logs(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    best = weights / "model_best_F1=0.82.pth"
    best.write_bytes(b"original")
    (tmp_path / "summary.json").write_text(json.dumps(dict(best_checkpoint=str(best), best_epoch=28)))
    (tmp_path / "train_log.csv").write_text("epoch\n59\n")
    (tmp_path / "innovation_stats.jsonl").write_text('{"epoch":59}\n')
    run8.save_photo_control(tmp_path, weights)
    best.write_bytes(b"later")
    (tmp_path / "train_log.csv").write_text("epoch\n59\n60\n")
    saved = json.loads((tmp_path / "summary_through_059.json").read_text())
    assert saved == dict(best_checkpoint=str(weights / "best_through_059.pth"), best_epoch=28)
    assert (weights / "best_through_059.pth").read_bytes() == b"original"
    assert (tmp_path / "train_log_through_059.csv").read_text() == "epoch\n59\n"
    assert json.loads((tmp_path / "innovation_stats_through_059.jsonl").read_text())["epoch"] == 59


def test_prefix_and_phase_cost_exclude_reused_epochs(tmp_path):
    path = tmp_path / "train_log.csv"
    rows = ["seconds,peak_alloc_mb,peak_reserved_mb"] + [
        f"{2 if e < 5 else 4},{e},210" for e in range(200)]
    path.write_text("\n".join(rows[:6]))
    stats = run7.cost_summary(path, _args(tmp_path, "PREFIX_SYSU"), 10, 3)
    assert stats["throughput_pairs_s"] == 80 and not stats["phase_costs"]
    path.write_text("\n".join(rows))
    stats = run7.cost_summary(path, _args(tmp_path, "ALL_SYSU"), 10, 3)
    assert stats["throughput_pairs_s"] == 40 and stats["prefix_best"]
    assert [p["peak_alloc_mb"] for p in stats["phase_costs"].values()] == [9, 59, 199]


def test_epoch20_zero_gradient_is_not_an_orthogonal_direction():
    model = torch.nn.Linear(2, 1)
    main = model(torch.ones(1, 2)).sum()
    record = run7.gradient_probe(model, main, {"ictpd": main * 0, "ecsr": main},
                                 .008, .025, 0, null_zero_cos=True)
    assert 20 in run8.PROBE_EPOCHS and record["ictpd_ratio"] == 0
    assert record["ictpd_cos"] is None and record["ictpd_ecsr_cos"] is None
    assert record["ecsr_cos"] == pytest.approx(1)


def test_run8_rejects_historical_prefix_and_mode(tmp_path):
    args = _args(tmp_path, "B_SYSU")
    args.run7_prefix = True
    with pytest.raises(SystemExit):
        validate_v1(args)
    args.run7_prefix = False
    args.ecsr_mode = "v7_full"
    with pytest.raises(SystemExit):
        validate_v1(args)
