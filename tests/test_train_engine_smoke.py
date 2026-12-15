"""CPU smoke test of ``engine.train_one_epoch`` with the v1 innovation arms.

No dataset is needed: a tiny in-memory loader stands in for the real one, so this
catches loss-composition / logging / ramp regressions that unit tests of the two
modules cannot see.
"""

import os
import sys
from argparse import Namespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.build import build_model  # noqa: E402
from models.engine import build_optimizer, innovation_ramp, train_one_epoch  # noqa: E402

SIZE = 96  # multiple of 32: decoder scales stay exact at 1/2, 1/4, 1/8, 1/16


def _args(**over):
    base = dict(
        no_amp=True,
        cutmix_prob=0.0,
        loss_type="hinge",
        lovasz_weight=2.0,
        warmup_steps=2,
        min_lr=1e-6,
        clip_grad=1.0,
        print_freq=1000,
        seed=42,
        ictpd_mode="full",
        ecsr_mode="full",
        ictpd_weight=0.10,
        ecsr_weight=0.10,
        innovation_start=5,
        innovation_ramp=5,
    )
    base.update(over)
    return Namespace(**base)


def _loader(seed=0, batches=2):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(batches):
        t1 = torch.rand(1, 3, SIZE, SIZE, generator=gen)
        t2 = torch.rand(1, 3, SIZE, SIZE, generator=gen)
        mask = (torch.rand(1, SIZE, SIZE, generator=gen) > 0.85).long()
        out.append((t1, t2, mask, ["synthetic"]))
    return out


def _model(**modes):
    torch.manual_seed(0)
    args = {"tfm_mode": "diff_mean", "deep_supervision": False, "joint_encode": False, **modes}
    return build_model(args, pretrained=False)


def test_ramp_schedule():
    assert innovation_ramp(0, 5, 5) == 0.0
    assert innovation_ramp(4, 5, 5) == 0.0
    assert innovation_ramp(5, 5, 5) == 0.2
    assert innovation_ramp(9, 5, 5) == 1.0
    assert innovation_ramp(50, 5, 5) == 1.0


def test_epoch_zero_does_not_train_innovations_but_logs_them():
    model = _model(ictpd_mode="full", ecsr_mode="full").train()
    optim = build_optimizer(model, 1e-4, 3e-4, 5e-4)
    losses = train_one_epoch(model, _loader(), optim, torch.device("cpu"), 0, 2, 400, _args())
    assert losses["innovation_ramp"] == 0.0
    assert losses["loss"] > 0.0
    for key in ("ictpd_loss", "ecsr_loss", "ictpd_pred", "ecsr_action", "ictpd_cells_n", "ecsr_add_n"):
        assert key in losses, key
    assert all(torch.isfinite(torch.as_tensor(v)) for v in losses.values())


def test_epoch_after_ramp_trains_and_reports_deltas():
    model = _model(ictpd_mode="full", ecsr_mode="full").train()
    optim = build_optimizer(model, 1e-4, 3e-4, 5e-4)
    before = {n: p.detach().clone() for n, p in model.ictpd.named_parameters()}
    losses = train_one_epoch(model, _loader(1), optim, torch.device("cpu"), 5, 2, 400, _args())
    assert losses["innovation_ramp"] == 0.2
    moved = any(not torch.equal(before[n], p.detach()) for n, p in model.ictpd.named_parameters())
    assert moved, "innovation loss stopped reaching ICTPD parameters after the ramp"


def test_pulse_epoch_zero_skips_innovation_forward():
    """Pulse policy with ramp=0 must take the pure main path (no mask/aux_generator)."""
    model = _model(ictpd_mode="v2_full", ecsr_mode="v2_full").train()
    optim = build_optimizer(model, 1e-4, 3e-4, 5e-4)
    args = _args(
        ictpd_mode="v2_full",
        ecsr_mode="v2_full",
        innovation_policy="pulse",
        innovation_decay_start=30,
        innovation_end=60,
        ecsr_student_start=10,
    )
    losses = train_one_epoch(model, _loader(4), optim, torch.device("cpu"), 0, 2, 400, args)
    assert losses["innovation_ramp"] == 0.0
    assert losses["loss"] > 0.0
    assert "ictpd_loss" not in losses
    assert all(torch.isfinite(torch.as_tensor(v)) for v in losses.values())


def test_weight_arm_runs_without_teacher():
    model = _model(ictpd_mode="off", ecsr_mode="weight").train()
    optim = build_optimizer(model, 1e-4, 3e-4, 5e-4)
    losses = train_one_epoch(model, _loader(2), optim, torch.device("cpu"), 6, 2, 400, _args(ecsr_mode="weight"))
    assert "ictpd_loss" not in losses
    assert losses["ecsr_loss"] > 0.0
    assert losses["innovation_ramp"] == 0.4


def test_b_arm_stays_bit_identical_to_c1():
    torch.manual_seed(0)
    plain = build_model({"tfm_mode": "diff_mean"}, pretrained=False)
    torch.manual_seed(0)
    innov = _model(ictpd_mode="full", ecsr_mode="weight")  # different RNG usage inside the modules
    innov_state = innov.state_dict()
    for key, value in plain.state_dict().items():
        assert torch.equal(value, innov_state[key]), key
    assert not any(k.startswith(("ictpd.", "ecsr.")) for k in plain.state_dict())
