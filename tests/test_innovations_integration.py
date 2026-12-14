"""Integration checks for the v1_tier training-only mechanisms on CPU.

These tests exercise the real ``models/`` wiring: model modes, engine-style loss
composition, zero-ramp graph participation (DDP ``find_unused_parameters=False``),
deployment stripping and checkpoint round-trips. They intentionally avoid CUDA so
they can run on any machine; the GPU smoke check lives in ``tools/smoke_check.py``.
"""

import os
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.build import build_deploy_model, build_model, load_deploy_model, load_model  # noqa: E402
from models.innovations.ictpd import photometric  # noqa: E402
from models.model import TIERBaseline, deploy_state_dict  # noqa: E402

SIZE = 128  # multiple of 32 keeps every decoder scale exact without paying 256^2 on CPU
BASE_ARGS = {"tfm_mode": "diff_mean", "deep_supervision": False, "joint_encode": False}


def _batch(batch=2, size=SIZE, seed=0):
    gen = torch.Generator().manual_seed(seed)
    t1 = torch.rand(batch, 3, size, size, generator=gen)
    t2 = torch.rand(batch, 3, size, size, generator=gen)
    mask = (torch.rand(batch, size, size, generator=gen) > 0.90).long()
    mask[0, :4, :4] = 0  # one fully-static tile
    return t1, t2, mask


def _gens():
    return {"ictpd": torch.Generator().manual_seed(11), "ecsr": torch.Generator().manual_seed(22)}


def _model(ictpd_mode="full", ecsr_mode="full"):
    torch.manual_seed(0)
    return build_model({**BASE_ARGS, "ictpd_mode": ictpd_mode, "ecsr_mode": ecsr_mode}, pretrained=False)


def _grad_sum(module):
    total = 0.0
    for param in module.parameters():
        if param.grad is not None:
            total += float(param.grad.abs().sum())
    return total


def test_full_arm_forward_backward_and_stats():
    model = _model().train()
    t1, t2, mask = _batch()
    main, aux = model(t1, t2, mask=mask, aux_generator=_gens())

    assert main.shape == (2, 2, SIZE, SIZE)
    losses = aux["innovation_losses"]
    assert set(losses) == {"ictpd", "ecsr"}
    for value in losses.values():
        assert torch.isfinite(value)

    total = main.mean() + losses["ictpd"] + losses["ecsr"]
    total.backward()
    assert float(_grad_sum(model.encoder)) > 0.0
    assert float(_grad_sum(model.ictpd)) > 0.0
    assert float(_grad_sum(model.ecsr)) > 0.0

    stats = aux["innovation_stats"]
    for key in ("ictpd_pred", "ictpd_common", "ictpd_change", "ictpd_inv", "ecsr_action", "ecsr_kd"):
        assert key in stats
    for key, value in stats.items():
        assert torch.isfinite(torch.as_tensor(value, dtype=torch.float32)), key
    assert int(stats["ictpd_cells_n"]) > 0


def test_zero_ramp_still_participates_in_graph():
    """λ=0 must still build a graph through every innovation parameter (DDP unused-param rule)."""
    model = _model().train()
    t1, t2, mask = _batch()
    main, aux = model(t1, t2, mask=mask, aux_generator=_gens())
    losses = aux["innovation_losses"]
    ramp = 0.0
    total = main.mean() + ramp * (0.10 * losses["ictpd"] + 0.10 * losses["ecsr"])

    params = [p for p in model.ictpd.parameters() if p.requires_grad]
    params += [p for p in model.ecsr.parameters() if p.requires_grad]
    grads = torch.autograd.grad(total, params, allow_unused=False)
    assert len(grads) == len(params)


def test_empty_and_ignore_masks_stay_finite():
    model = _model().train()
    t1, t2, _ = _batch()
    for mask in (
        torch.full((2, SIZE, SIZE), 255, dtype=torch.long),  # nothing valid
        torch.zeros(2, SIZE, SIZE, dtype=torch.long),  # no change at all
        torch.ones(2, SIZE, SIZE, dtype=torch.long),  # all change
    ):
        main, aux = model(t1, t2, mask=mask, aux_generator=_gens())
        losses = aux["innovation_losses"]
        assert all(torch.isfinite(v) for v in losses.values())
        losses["ecsr"].backward(retain_graph=False)
        model.zero_grad(set_to_none=True)


def test_eval_never_runs_innovations_and_deploy_matches():
    model = _model().train()
    t1, t2, mask = _batch()
    model(t1, t2, mask=mask, aux_generator=_gens())  # warm the full graph once
    model.eval()
    with torch.no_grad():
        out = model(t1, t2)
    assert isinstance(out, torch.Tensor) and out.shape == (2, 2, SIZE, SIZE)

    deploy = build_deploy_model({**BASE_ARGS, "ictpd_mode": "full", "ecsr_mode": "full"}).eval()
    deploy.load_state_dict(deploy_state_dict(model.state_dict()), strict=True)
    plain = TIERBaseline(pretrained=False, tfm_mode="diff_mean").eval()
    assert set(deploy.state_dict()) == set(plain.state_dict())
    assert sum(p.numel() for p in deploy.parameters()) == sum(p.numel() for p in plain.parameters())
    with torch.no_grad():
        assert torch.allclose(out, deploy(t1, t2), atol=1e-5)


def test_checkpoint_roundtrip_with_bank_and_modes():
    model = _model()
    with torch.no_grad():
        model.ictpd.bank2.normal_()
        model.ictpd.bank3.normal_()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pth")
        args = {**BASE_ARGS, "ictpd_mode": "full", "ecsr_mode": "full", "dataset": "SYSU-CD-256", "seed": 42}
        torch.save({"model": model.state_dict(), "args": args, "epoch": 0, "best_f1": 0.0}, path)

        rebuilt, ckpt = load_model(path, device=torch.device("cpu"))
        assert ckpt["args"]["ictpd_mode"] == "full"
        for name in ("bank2", "bank3"):
            assert torch.equal(getattr(rebuilt.ictpd, name), getattr(model.ictpd, name))
        for key, value in model.state_dict().items():
            assert torch.equal(value, rebuilt.state_dict()[key]), key

        deploy, _ = load_deploy_model(path, device=torch.device("cpu"))
        assert not any(k.startswith(("ictpd.", "ecsr.")) for k in deploy.state_dict())


def test_weight_mode_and_ecsr_no_cf_are_usable():
    weight_model = _model(ictpd_mode="off", ecsr_mode="weight").train()
    t1, t2, mask = _batch()
    main, aux = weight_model(t1, t2, mask=mask, aux_generator=_gens())
    assert "ictpd" not in aux["innovation_losses"]
    assert torch.isfinite(aux["innovation_losses"]["ecsr"])
    aux["innovation_losses"]["ecsr"].backward()

    nocf = _model(ictpd_mode="off", ecsr_mode="no_cf").train()
    nocf.zero_grad(set_to_none=True)
    _, aux2 = nocf(t1, t2, mask=mask, aux_generator=_gens())
    assert torch.isfinite(aux2["innovation_losses"]["ecsr"])


def test_modes_are_validated():
    with pytest.raises(ValueError):
        TIERBaseline(pretrained=False, ictpd_mode="nope")
    with pytest.raises(ValueError):
        TIERBaseline(pretrained=False, ecsr_mode="nope")
    with pytest.raises(ValueError):
        TIERBaseline(pretrained=False, deep_supervision=True, ecsr_mode="full")


def test_photometric_is_deterministic_and_shape_preserving():
    x = torch.rand(2, 3, 32, 32)
    a = photometric(x, torch.Generator().manual_seed(5))
    b = photometric(x, torch.Generator().manual_seed(5))
    c = photometric(x, torch.Generator().manual_seed(6))
    assert a.shape == x.shape
    assert torch.allclose(a, b)
    assert not torch.allclose(a, c)
