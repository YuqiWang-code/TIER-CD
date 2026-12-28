"""Paired Run9 training, LR boundaries and loss-delta probes."""

import math

import pytest
import torch

from models import run9
from models.build import build_model
from models.engine import build_optimizer, lr_at, train_one_epoch
from models.train import validate_v1
from tools.smoke_run6 import _synthetic_bank
from tools.smoke_run9 import PLAN, load_plan, training_args


def args_for(tmp_path, key, version=9):
    path = PLAN if version == 9 else PLAN.with_name("Run8_plan.json")
    if version == 8:
        from tools.queue_run8 import load_plan as read
    else:
        read = load_plan
    plan = read(path)
    arm = next(a for a in plan["prefixes"] + plan["arms"] if a["id"] == key)
    args = training_args(plan, arm, tmp_path)
    args.no_amp = True
    args.warmup_steps = 5
    return args


@pytest.mark.parametrize("key,value", [
    ("run8_prefix", True), ("impl_version_num", 8), ("ictpd_mode", "v8_full"),
    ("ecsr_mode", "v8_full"), ("protocol", "test-as-val"), ("ictpd_weight", .025),
    ("save_diagnostic_epochs", "10,59"), ("seed", 44), ("run9_prefix", True),
])
def test_run9_rejects_unpaired_protocol(tmp_path, key, value):
    args = args_for(tmp_path, "ALL_SYSU")
    args.no_amp = False
    setattr(args, key, value)
    with pytest.raises(SystemExit):
        validate_v1(args)


def test_head_probe_is_weighted_signed_and_leaves_backward_intact():
    head = torch.nn.Conv2d(2, 2, 1)
    values = head(torch.tensor([[[[1., 0.]], [[0., 1.]]]]))
    x, y = values[0, 1, 0]
    main = 3*x + 4*y
    result = run9.head_delta_probe(head, main, {"ictpd": x, "ecsr": -2*y}, .5, .25)
    assert result["head_main_grad_norm"] == 5
    assert result["head_ictpd_delta_ratio"] == pytest.approx(.1)
    assert result["head_ecsr_delta_cos"] == pytest.approx(-.8)
    assert result["head_joint_delta_grad_norm"] == pytest.approx(math.sqrt(.5))
    zero = run9.head_delta_probe(head, main, {"ictpd": x*0}, .1, 0)
    assert zero["head_ictpd_delta_ratio"] == 0 and zero["head_ictpd_delta_cos"] is None
    assert "head_joint_delta_ratio" not in zero
    assert all(p.grad is None for p in head.parameters())
    main.backward()
    assert head.weight.grad[1, :, 0, 0].tolist() == [3., 4.]


def test_joint_probe_uses_one_backward_through_bf16_head():
    head = torch.nn.Conv2d(1, 2, 1)
    # Separate BF16 derivatives round to +1 and -1, but their sum is nonzero.
    y = head(torch.ones(1, 1, 1, 1)).to(torch.bfloat16).float()[0, 1, 0, 0]
    changes = {"ictpd": y * 1.001, "ecsr": -y}
    joint = changes["ictpd"] + changes["ecsr"]
    expected = torch.autograd.grad(joint, head.weight, retain_graph=True)[0].norm().item()
    report = run9.head_delta_probe(head, y, changes, 1., 1.)
    assert expected > 0
    assert report["head_joint_delta_grad_norm"] == expected


def data():
    g = torch.Generator().manual_seed(42)
    x, y = (torch.randn(2, 3, 64, 64, generator=g) for _ in range(2))
    mask = torch.zeros(2, 64, 64, dtype=torch.long)
    mask[0, 12:52, 20:44] = 1
    return [(x, y, mask, ["a", "b"])]


@pytest.mark.parametrize("label", ["LEVIR", "SYSU"])
def test_one_variable_vs_run8_on_shared_batches(tmp_path, label):
    batches = data()
    runs = {}
    for v in (8, 9):
        args = args_for(tmp_path, f"B_{label}", v)
        torch.manual_seed(args.seed)
        model = build_model(vars(args), pretrained=False)
        opt = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
        for epoch in (59, 60, 61, 199):
            out = train_one_epoch(model, batches, opt, "cpu", epoch, 1, 200, args)
            raw = lr_at(epoch, 200, 5, args.lr_backbone, args.min_lr)
            reduced = v == 9 and label == "SYSU" and epoch >= 60
            expected = args.min_lr + (raw-args.min_lr)*.5 if reduced else raw
            assert opt.param_groups[0]["lr"] == expected
            assert opt.param_groups[0]["base_lr"] == args.lr_backbone
            assert opt.param_groups[1]["lr"] == lr_at(epoch, 200, 5, args.lr_head, args.min_lr)
            assert opt.state[model.head.weight]["step"] == (59, 60, 61, 199).index(epoch)+1
            runs[v, epoch] = out["main"], next(model.encoder.parameters()).detach().clone()
    for epoch in (59, 60, 61, 199):
        if label == "LEVIR" or epoch <= 60:
            assert runs[8, epoch][0] == runs[9, epoch][0]
        same = torch.equal(runs[8, epoch][1], runs[9, epoch][1])
        assert same == (label == "LEVIR" or epoch < 60)


def test_all_early_pair_and_head_probe_schedule(tmp_path):
    args = args_for(tmp_path, "ALL_SYSU")
    torch.manual_seed(args.seed)
    model = build_model(vars(args), pretrained=False)
    model.ictpd.init_from_student(model.encoder.state_dict(), _synthetic_bank())
    opt = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    batches = data()
    warm = train_one_epoch(model, batches, opt, "cpu", 9, 1, 200, args)
    assert warm["i_teacher_loss"] > 0 and warm["i_weight_eff"] == 0
    assert "i9_fn_remaining_n" not in warm and warm["e9_fn_excluded_n"] == 0
    model.ictpd.ref_valid.fill_(1)
    model.ictpd.q50.zero_()
    model.ictpd.q90.fill_(.5)
    result = train_one_epoch(model, batches*3, opt, "cpu", 20, 3, 600, args)
    assert [p["step"] for p in result["_grad_diag"]] == [0, 1, 2]
    for probe in result["_grad_diag"]:
        for k in ("ictpd", "ecsr", "joint"):
            assert math.isfinite(probe[f"head_{k}_delta_ratio"])
    for d in ("fn", "fp"):
        assert result[f"e9_{d}_added_owned_overlap_n"] == 0
        assert result[f"i9_{d}_weighted_margin_grad_sum"] == pytest.approx(
            args.ictpd_weight * result[f"i9_{d}_margin_grad_sum"])
        assert result[f"i9_{d}_images_n"] == 6
    tail = train_one_epoch(model, batches, opt, "cpu", 60, 1, 200, args)
    assert tail["i_teacher_loss"] == tail["i_weight_eff"] == tail["e_weight_eff"] == 0
    assert not {"ictpd_loss", "ecsr_loss", "_grad_diag"}.intersection(tail)
