"""Run10 fixed protocol, paired updates, full validation and the SYSU raw branch."""

import json
from pathlib import Path

import pytest
import torch

from models import run7, run8, run10, train
from models.build import build_model
from models.engine import build_optimizer, evaluate, load_checkpoint, lr_at, save_checkpoint, train_one_epoch
from models.innovations.common import pulse_schedule


def args_for(root, arm="ALL", label="SYSU"):
    cli = [
        "--dataset", f"{label}-CD-256", "--version", "v1_tier", "--protocol", "strict",
        "--run", f"Run10_{arm}_{label}_seed42_strict", "--architecture", "C10",
        "--impl-version", "10", "--tfm-mode", "diff_mean", "--innovation-policy", "pulse",
        "--innovation-decay-start", "60", "--innovation-end", "120",
        "--ictpd-student-start", "5", "--ecsr-student-start", "5", "--evidence-start", "5",
        "--save-diagnostic-epochs", "10,30,59", "--data-root", str(root / "data"),
        "--ckpt-root", str(root / "weights"), "--output-root", str(root / "out"),
        "--encoder-weights", str(root / "encoder.pth"),
    ]
    for name, key in (("ictpd", "I"), ("ecsr", "E")):
        enabled = arm in (key, "ALL")
        cli.extend([f"--{name}-mode", "v10_full" if enabled else "off",
                    f"--{name}-weight", "0.02" if enabled else "0"])
    if arm in ("PREFIX", "RAW"):
        cli.append("--run10-" + arm.lower())
    args = train.parse_args(cli)
    args.physical_gpu = 0
    args.impl_version = train.impl_version(args)
    return args


@pytest.mark.parametrize("arm", ["B", "I", "E", "ALL", "PREFIX", "RAW"])
def test_run10_cli_and_train_val_only_config(tmp_path, monkeypatch, arm):
    args = args_for(tmp_path, arm)
    train.validate_v1(args)
    lists = Path(args.data_root) / args.dataset / "list"
    lists.mkdir(parents=True)
    for split in ("train", "val", "test"):
        (lists / f"{split}.txt").write_text(f"{split}.png\n")
    monkeypatch.setattr(train, "git_commit", lambda: "local")
    cfg = train.core_config(args)
    assert set(cfg["split_fingerprints"]) == {"train", "val"}
    assert cfg["architecture"] == "C10"
    assert cfg["run10_raw"] == (arm == "RAW") and cfg["run10_prefix"] == (arm == "PREFIX")
    assert cfg["ictpd_weight"] == (0.02 if arm in ("ALL", "I") else 0)
    assert cfg["ecsr_weight"] == (0.02 if arm in ("ALL", "E") else 0)


@pytest.mark.parametrize("field,value", [
    ("architecture", "C1"), ("ictpd_mode", "v9_full"), ("ictpd_bank", "old.pt"),
    ("ictpd_weight", 0.008), ("ecsr_weight", 0.025), ("innovation_decay_start", 30),
    ("innovation_end", 60), ("ictpd_student_start", 10), ("run10_prefix", True),
    ("run9_prefix", True), ("impl_version_num", 9), ("protocol", "test-as-val"),
    ("save_diagnostic_epochs", "10,59"), ("run10_raw", True),
])
def test_run10_rejects_unpaired_settings(tmp_path, field, value):
    args = args_for(tmp_path)
    setattr(args, field, value)
    with pytest.raises(SystemExit):
        train.validate_v1(args)


def test_confidence_is_class_balanced_and_ignores_wrong_or_marginal_pixels():
    c = run10.CONF_MARGIN
    margin = torch.tensor([c + 2, c, -6., -c - 3, 4., 30.], requires_grad=True)
    logits = torch.stack([torch.zeros_like(margin), margin], dim=0)[None]
    y = torch.tensor([[1, 1, 1, 0, 0, 255]])
    loss = run10.confidence_loss(logits, y)
    assert loss.item() == pytest.approx(0.5 * (2/3 + 3/2))
    loss.backward()
    torch.testing.assert_close(margin.grad, torch.tensor([1/6, 0, 0, -1/4, 0, 0]))
    assert run10.confidence_loss(logits[:, :, :1], y[:, :1]).item() == pytest.approx(1)
    assert run10.confidence_loss(logits, torch.full_like(y, 255)) == 0


def test_run10_pulse_and_dataset_specific_confidence(tmp_path):
    args = args_for(tmp_path)
    for epoch, expected in ((4, 0), (5, .2), (9, 1), (10, 1), (59, 1), (60, 1),
                            (100, 1/3), (119, 1/60), (120, 0), (199, 0)):
        assert pulse_schedule(epoch, args.innovation_start, args.innovation_ramp,
                              args.innovation_decay_start, args.innovation_end) == pytest.approx(expected)
    for epoch, expected in ((19, 0), (20, .001), (28, .009), (29, .01), (199, .01)):
        assert run10.confidence_weight(args, epoch) == pytest.approx(expected)
    assert run10.confidence_weight(args_for(tmp_path, "RAW"), 100) == 0
    assert run10.confidence_weight(args_for(tmp_path, "B", "LEVIR"), 100) == 0
    with pytest.raises(SystemExit):
        train.validate_v1(args_for(tmp_path, "RAW", "LEVIR"))


def test_full_validation_uses_final_argmax_and_accounts_for_each_flip():
    class Outputs(torch.nn.Module):
        architecture = "C10"

        def forward_c10(self, b, r):
            return torch.stack([torch.zeros_like(b), b + r], 1), b, r

    class Samples(list):
        dataset_dir = "SYSU-CD-256"

    mask = torch.zeros(4, 4, dtype=torch.long)
    mask[0, :2] = 1
    b = torch.full((4, 4), -1.)
    b[0] = torch.tensor([-1., 1., 1., -1.])
    r = torch.zeros_like(b)
    r[0] = torch.tensor([2., -2., -2., 2.])
    fg, bg = torch.ones_like(mask), torch.zeros_like(mask)
    samples = Samples([(b, r, mask, "mixed"), (-b.abs(), torch.zeros_like(r), bg, "empty"),
                       (-b.abs(), r, fg, "whole")])
    metrics = evaluate(Outputs(), samples, "cpu", batch_size=2, num_workers=0,
                       amp=False, error_partition=True)
    assert metrics["num_images"] == 3 and metrics["total_pixels"] == 48
    assert metrics["tp"] == 3 and metrics["region_tp"] == 1
    assert metrics["fp"] == metrics["region_fp"] == 1
    assert metrics["f1"] == pytest.approx(6/22) and metrics["region_f1"] == pytest.approx(2/20)
    assert [metrics[k] for k in run10.FLIPS] == [3, 1, 1, 1]
    groups = metrics["detail_groups"]
    assert groups["mixed"] == dict.fromkeys(run10.FLIPS, 1)
    assert groups["pure_fg"]["fn_to_tp"] == 2
    assert groups["phase"][0]["fn_to_tp"] == 2 and groups["phase"][3]["tn_to_fp"] == 1
    assert groups["objects"]["object_recovered"] == 1
    assert json.loads(json.dumps(groups, allow_nan=False)) == groups
    assert metrics["detail_mean_abs_max"] == 0


def test_first_batch_main_loss_and_actual_training_schedule(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            _paired_updates(tmp_path)
    finally:
        torch.set_num_threads(threads)


def _paired_updates(tmp_path):
    gen = torch.Generator().manual_seed(8)
    x, y = torch.randn(2, 2, 3, 32, 32, generator=gen)
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[0, :16] = 1
    names = ["one", "two"]
    data = [(x, y, mask, names)]
    for arm in ("B", "ALL"):
        args = args_for(tmp_path, arm)
        train.validate_v1(args)
        args.no_amp = True
        args.warmup_steps = 5
        path = Path(args.ckpt_root) / args.version / args.run / args.dataset
        path.mkdir(parents=True)
        torch.manual_seed(args.seed)
        model = build_model(vars(args), pretrained=False)
        opt = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
        out = train_one_epoch(model, data, opt, "cpu", 5, 1, 200, args)
        if arm == "B":
            ref = torch.load(path / "first_batch.pth", weights_only=True)
            assert ref["main_loss"].item() == out["main"]
    with pytest.raises(RuntimeError, match="main_loss"):
        run7.compare_batch(args, names, x, y, mask, ref["logits"], ref["main_loss"] + 1)
    assert out["i_weight_eff"] == out["e_weight_eff"] == pytest.approx(.004)
    probe = train_one_epoch(model, data, opt, "cpu", 100, 1, 200, args)
    assert probe["i_weight_eff"] == probe["e_weight_eff"] == pytest.approx(.02/3)
    assert probe["confidence_weight"] == .01
    assert probe["loss"] == pytest.approx(probe["main"] + .01 * probe["confidence_loss"]
                                          + .02/3 * (probe["ictpd_loss"] + probe["ecsr_loss"]))
    diag, = probe["_grad_diag"]
    assert min(diag["bn_updates"].values()) > 0 and len(diag["phase_errors"]) == 16
    assert diag["pure_drift_max"] <= 1e-6 and diag["mixed_drift_max"] <= 1e-6
    assert diag["ictpd_ecsr_cos"] is None and diag["after_clip"] <= 1
    assert opt.param_groups[0]["lr"] == lr_at(100, 200, 5, args.lr_backbone, args.min_lr)
    tail = train_one_epoch(model, data, opt, "cpu", 120, 1, 200, args)
    assert tail["i_weight_eff"] == tail["e_weight_eff"] == 0
    assert not {"ictpd_loss", "ecsr_loss", "_grad_diag"}.intersection(tail)


def test_raw_restores_epoch_19_rng_optimizer_bn_and_earlier_best(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "git_commit", lambda: "local")
    b, raw = args_for(tmp_path, "B"), args_for(tmp_path, "RAW")
    src = Path(b.output_root) / b.version / b.run / b.dataset
    weights = Path(b.ckpt_root) / b.version / b.run / b.dataset
    target, dst_weights = tmp_path / "control", tmp_path / "control_weights"
    for folder in (src, weights, target, dst_weights):
        folder.mkdir(parents=True)
    (src / "config.json").write_text(json.dumps(train.core_config(b)))
    (src / "train_log.csv").write_text("epoch,global_step\n" + "".join(f"{e},{e+1}\n" for e in range(20)))
    (src / "innovation_stats.jsonl").write_text("{}\n" * 20)
    model = torch.nn.Module()
    model.encoder = torch.nn.BatchNorm1d(2)
    model.head = torch.nn.Linear(2, 1)
    opt = build_optimizer(model, .001, .003, .0005)
    gen = torch.Generator().manual_seed(5)
    ema = run10.make_ema(model, b)
    save_checkpoint(str(weights / "best.pth"), model, opt, 11, .81, b, generator=gen, ema=ema)
    model.head(model.encoder(torch.tensor([[1., 2.], [3., 4.]]))).sum().backward()
    opt.step()
    run10.update_ema(ema, model)
    save_checkpoint(str(weights / "diagnostic_epoch_019.pth"), model, opt, 19, .81, b, generator=gen, ema=ema)
    summary = dict(best_epoch=11, best_f1=.81, best_checkpoint=str(weights / "best.pth"))
    (src / "summary.json").write_text(json.dumps(summary))
    run8.save_photo_control(src, weights, epoch=19)
    (src / "train_log.csv").write_text("later epochs\n")
    prefix = run7.read_prefix(raw, train.core_config(raw), 1)
    opt.state.clear()
    gen.manual_seed(0)
    model.encoder.reset_running_stats()
    budget = dict(deploy_params_m=2.925610, train_params_m=2.925610, flops_g=1.12077)
    restored = run10.make_ema(model, raw)
    assert run7.start_branch(prefix, model, opt, raw, gen, target, dst_weights, budget, ema=restored) == (20, .81)
    assert torch.equal(restored.head.weight, ema.head.weight)
    assert not torch.equal(restored.head.weight, model.head.weight)
    assert torch.equal(gen.get_state(), prefix[1]["train_generator"])
    assert model.encoder.num_batches_tracked == 1 and opt.state[model.head.weight]["step"] == 1
    assert (target / "train_log.csv").read_text().endswith("19,20\n")
    assert len((target / "innovation_stats.jsonl").read_text().splitlines()) == 20
    best = torch.load(next(dst_weights.glob("*best*")), weights_only=False)
    assert best["epoch"] == 11 and best["args"]["run"] == raw.run
    assert best["model"]["encoder.num_batches_tracked"] == 0


@pytest.mark.parametrize("label", ["LEVIR", "SYSU", "WHU", "CDD"])
def test_four_dataset_training_and_ema_config(tmp_path, label):
    args = args_for(tmp_path, label=label)
    train.validate_v1(args)
    assert train.impl_version(args) == "run10-evidence-2"
    expected = run10.SYSU_EMA if label == "SYSU" else None
    assert train.core_config(args)["sysu_ema"] == expected
    assert run10.make_ema(torch.nn.Linear(3, 1), args_for(tmp_path, "PREFIX", label)) is None
    assert (run10.make_ema(torch.nn.Linear(3, 1), args) is not None) == (label == "SYSU")


def test_sysu_ema_validation_and_online_resume_use_distinct_weights(tmp_path):
    args = args_for(tmp_path)
    online = torch.nn.BatchNorm1d(2)
    opt = torch.optim.AdamW(online.parameters(), lr=1e-3)
    ema = run10.make_ema(online, args)
    with torch.no_grad():
        online.weight.fill_(3.)
        online.running_mean.fill_(7.)
        online.num_batches_tracked.fill_(10)
    run10.update_ema(ema, online)
    assert not ema.training and not ema.weight.requires_grad
    torch.testing.assert_close(ema.weight, torch.full((2,), 1.02))
    torch.testing.assert_close(ema.running_mean, torch.full((2,), .07))
    assert ema.num_batches_tracked == 10
    path = str(tmp_path / "last.pth")
    save_checkpoint(path, online, opt, 10, .8, args, ema=ema)
    check = torch.nn.BatchNorm1d(2)
    load_checkpoint(path, check, device="cpu")
    assert torch.equal(check.weight, ema.weight)
    resumed = run10.make_ema(check, args)
    load_checkpoint(path, check, opt, device="cpu", ema=resumed)
    assert torch.equal(check.weight, online.weight)
    assert torch.equal(resumed.running_mean, ema.running_mean)
    assert torch.equal(check.running_mean, online.running_mean)


def test_extension_object_thresholds_are_dataset_specific():
    from models.run10_objects import SMALL_AREA, object_flips

    mask = torch.zeros(1, 16, 16, dtype=torch.long)
    mask[0, :8, :8] = 1
    region, final = torch.zeros_like(mask).bool(), mask.bool()
    assert SMALL_AREA["WHU-CD-256"] == 669 and SMALL_AREA["CDD-CD-256"] == 56
    assert object_flips(region, final, mask, "WHU")["object_small_recovered"] == 1
    assert object_flips(region, final, mask, "CDD")["object_small_recovered"] == 0
