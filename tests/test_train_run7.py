"""Run7 invariants across prefix, fresh arms and same-arm resumes."""

import csv
import json
import random

import pytest
import torch

from models import run7
from models.build import build_model, load_model
from models.engine import build_optimizer, save_checkpoint, train_one_epoch
from models.train import core_config, resolve_resume, validate_v1
from tools.queue_run7 import PLAN, load_plan, train_cmd
from tools.smoke_run7 import _synthetic_bank, training_args


def _args(tmp_path, arm, version=7):
    if version == 9:
        from tools import smoke_run9 as smoke
        plan, parse = smoke.load_plan(smoke.PLAN), smoke.training_args
    elif version == 8:
        from tools import smoke_run8 as smoke
        plan, parse = smoke.load_plan(smoke.PLAN), smoke.training_args
    else:
        plan, parse = load_plan(PLAN), training_args
    item = next(a for a in plan["prefixes"] + plan["arms"] if a["id"] == arm + "_LEVIR")
    args = parse(plan, item, tmp_path / "weights")
    args.output_root = str(tmp_path / "outputs")
    args.physical_gpu = "1"
    args.no_amp = True
    args.warmup_steps = 5
    return args


def _model(args):
    torch.manual_seed(42)
    model = build_model(vars(args), pretrained=False)
    if args.ictpd_mode != "off":
        model.ictpd.init_from_student(model.encoder.state_dict(), _synthetic_bank())
    return model, build_optimizer(model, 1e-4, 3e-4, 5e-4)


def _dirs(args):
    dirs = [run7._path(args, root, args.run.split("_")[1]) for root in (args.output_root, args.ckpt_root)]
    for path in dirs:
        path.mkdir(parents=True)
    return dirs


@pytest.mark.parametrize("version", [7, 8, 9])
def test_pair_prefix_includes_best_rng_moments_and_unchanged_teacher(tmp_path, version):
    args = _args(tmp_path, "PREFIX", version)
    src, weights = _dirs(args)
    model, opt = _model(args)
    gen = torch.Generator().manual_seed(123)
    data = [(torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64),
             torch.randint(0, 2, (2, 64, 64)), ["a", "b"])]
    train_one_epoch(model, data, opt, "cpu", 0, 1, 200, args)
    save_checkpoint(str(weights / "best.pth"), model, opt, 0, 0.75, args, generator=gen)
    orig = model.head.weight.detach().clone()
    train_one_epoch(model, data, opt, "cpu", 4, 1, 200, args)
    save_checkpoint(str(weights / "last.pth"), model, opt, 4, 0.75, args, generator=gen)
    expected_rng = random.random()
    config = dict(vars(args), git_commit="example", split_fingerprints={}, encoder_weights_sha256=None)
    (src / "config.json").write_text(json.dumps(config))
    (src / "summary.json").write_text(json.dumps(dict(epochs=5, best_epoch=0, best_f1=0.75, best_checkpoint="best.pth")))
    (src / "train_log.csv").write_text("epoch,global_step\n" + "".join(f"{e},{e+1}\n" for e in range(5)))
    (src / "innovation_stats.jsonl").write_text("{}\n" * 5)
    expected = {}
    for arm in ("B", "I", "E", "ALL"):
        args = _args(tmp_path, arm, version)
        dst, ckpt = _dirs(args)
        branch, branch_opt = _model(args)
        if args.ictpd_mode != "off":
            teacher = next(branch.ictpd.reference.parameters()).detach().clone()
        prefix = run7.read_prefix(args, config, 1)
        epoch, score = run7.start_branch(prefix, branch, branch_opt, args, gen, dst, ckpt,
                                         dict(deploy_params_m=2.894018, train_params_m=5.124386, flops_g=1.0621))
        assert (epoch, score) == (5, 0.75)
        assert random.random() == expected_rng
        assert (src / "train_log.csv").read_bytes() == (dst / "train_log.csv").read_bytes()
        assert torch.equal(branch.head.weight, model.head.weight)
        if args.ictpd_mode != "off":
            assert torch.equal(teacher, next(branch.ictpd.reference.parameters()))
            assert all(p not in branch_opt.state for p in branch_opt.param_groups[2]["params"])
        assert torch.equal(branch_opt.state[branch.head.weight]["exp_avg"], opt.state[model.head.weight]["exp_avg"])
        assert branch_opt.state[branch.head.weight]["step"].item() == 2
        best, stored = load_model(next(ckpt.glob("*_best_F1=*.pth")), "cpu")
        assert torch.equal(best.head.weight, orig)
        assert stored["args"]["run"] == args.run and stored["prefix_best"] and stored["epoch"] == 0
        del best, stored, prefix
        loss = train_one_epoch(branch, data, branch_opt, "cpu", 5, 1, 200, args)
        if arm in ("B", "E"):
            expected[arm] = (loss["main"], branch.head.weight.detach().clone())
        else:
            ref_loss, ref_head = expected["B" if arm == "I" else "E"]
            assert ref_loss == loss["main"]
            assert torch.equal(branch.head.weight, ref_head)
            assert loss["i_teacher_loss"] > 0 and loss["i_weight_eff"] == 0
    with pytest.raises(RuntimeError, match="workers"):
        run7.read_prefix(args, {**config, "workers": 77}, 1)


def test_early_pairing_and_batch_divergence(tmp_path):
    base, other = _args(tmp_path, "B"), _args(tmp_path, "I")
    out, _ = _dirs(base)
    tensor = torch.ones(1)
    run7.compare_batch(base, ["same"], tensor, tensor, tensor, tensor)
    with pytest.raises(RuntimeError, match="sample order"):
        run7.compare_batch(other, ["other"], tensor, tensor, tensor, tensor)
    with pytest.raises(RuntimeError, match="logits"):
        run7.compare_batch(other, ["same"], tensor, tensor, tensor, -tensor)
    row = dict(epoch=6, tp=4, fp=1, fn=2, tn=5, main_loss="1.000000")
    with (out / "train_log.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    run7.compare_early_epoch(other, row)
    with pytest.raises(RuntimeError, match="diverged"):
        run7.compare_early_epoch(other, {**row, "tp": 2})


def test_prefix_retry_before_first_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("TIERCD_GIT_COMMIT", "prefix-retry")
    args = _args(tmp_path, "PREFIX")
    args.no_amp = False
    run, weights = _dirs(args)
    (run / "config.json").write_text(json.dumps(core_config(args)))
    (run / "complexity.json").write_text("{}")
    log = run / "train_log.csv"
    log.write_text("epoch,main_loss\n")
    plan = load_plan(PLAN)
    cmd = train_cmd(plan, plan["prefixes"][0], tmp_path, tmp_path / "outputs",
                    tmp_path / "weights", tmp_path, "torchrun", "auto")
    args.resume = cmd[cmd.index("--resume") + 1]
    assert args.resume == "auto"
    assert resolve_resume(args, run, weights) == ""
    args.physical_gpu = "0"
    with pytest.raises(SystemExit, match="requires existing"):
        resolve_resume(args, run, weights)
    args.physical_gpu = "1"
    log.write_text("epoch,main_loss\n0,0.9\n")
    with pytest.raises(SystemExit, match="requires existing"):
        resolve_resume(args, run, weights)
    (weights / "last.pth").touch()
    assert resolve_resume(args, run, weights) == str(weights / "last.pth")


@pytest.mark.parametrize("key,value", [
    ("seed", 43), ("ictpd_weight", 0.025), ("run7_prefix", True),
    ("impl_version_num", 6), ("run", "Run7_B_LEVIR_seed42_strict"),
    ("save_diagnostic_epochs", "10,30"), ("limit_train", 1),
])
def test_run7_rejects_wrong_schedule_or_identity(tmp_path, key, value):
    args = _args(tmp_path, "ALL")
    args.no_amp = False
    setattr(args, key, value)
    with pytest.raises(SystemExit):
        validate_v1(args)


def test_grad_diag_three_batches_and_reference_commit(tmp_path):
    args = _args(tmp_path, "ALL")
    model, opt = _model(args)
    data = [(torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64),
             torch.zeros(2, 64, 64, dtype=torch.long), ["a", "b"])] * 5
    data[0][2][0, 10:25, 10:25] = 1
    model.ictpd.ref_epoch.fill_(9)
    model.ictpd.ref_valid.fill_(1)
    model.ictpd.q90.fill_(0.5)
    stats = train_one_epoch(model, data, opt, "cpu", 10, 5, 1000, args)
    assert stats["i7_scale0_ref_epoch"] == 9
    assert model.ictpd.ref_epoch.tolist() == [10, 10]
    probes = stats["_grad_diag"]
    assert [p["step"] for p in probes] == [0, 2, 4]
    assert all(p["ictpd_ratio"] > 0 and p["ecsr_ratio"] > 0 for p in probes)
    assert all("joint_fn_n" in p and "ictpd_ecsr_cos" in p for p in probes)
