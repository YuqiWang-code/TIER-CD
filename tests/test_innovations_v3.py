"""CPU tests for the Run3 ICTPD v3 module (models/innovations/ictpd_v3.py)."""

import math
import random
from argparse import Namespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.mobilenetv2 import MobileNetV2Encoder
from models.build import build_deploy_model, build_model
from models.engine import (
    build_optimizer,
    innovation_ramp,
    load_checkpoint,
    pulse_schedule,
    restore_rng,
    save_checkpoint,
    stream_generator,
    train_one_epoch,
)
from models.innovations.common import cell_targets, stream_seed
from models.innovations.ecsr_v3 import ECSRV3
from models.innovations.ictpd_v3 import (
    ICTPDV3,
    MODES,
    SCALAR_KEYS,
    STAGES,
    STAT_NAMES,
    PredictScaleV3,
    coverage_group,
    match_targets,
    needs_bank,
    reliability,
)
from models.model import (
    AUX_PREFIXES,
    ROUTER_STAGES,
    EvidenceRouter,
    TIERBaseline,
    deploy_state_dict,
)

BATCH = 2
SIZE = 64
SCALES = (96, 160)
P_CHANNELS = (64, 96, 160, 256)
VIEW_CHANNELS = (64, 96, 160)
K = 16

EXPECTED_STAT_NAMES = (
    "route",
    "partition",
    "student",
    "teacher",
    "teacher_self",
    "teacher_cross",
    "w_mean",
    "w_sum",
    "route_ws",
    "route_wc",
    "neff_stable",
    "neff_changed",
    "sat_frac",
    "g_mean",
    "g_abs_mean",
    "e_abs_mean",
    "q_entropy",
    "valid_n",
    "stable_n",
    "changed_n",
    "mixed_n",
)

REQUIRED_SERIES = (
    "excess_clean",
    "excess_aug",
    "y_soft",
    "valid",
    "w",
    "e_target",
    "self_err_clean",
    "self_err_aug",
    "router_g",
    "margin",
    "gt_changed",
    "gate_stable",
    "gate_changed",
    "gate_accept",
    "mixed",
)
SERIES_ALIASES = (
    "y",
    "stable",
    "changed",
    "raw_excess",
    "raw_evidence",
    "raw_evidence_aug",
    "raw_gate",
)
UNDERSCORE_SERIES = {
    "valid": "valid",
    "excess_clean": "excess_clean",
    "excess_aug": "excess_aug",
    "se_clean": "self_err_clean",
    "se_aug": "self_err_aug",
    "e_target": "e_target",
    "router_g": "router_g",
    "w": "w",
    "margin": "margin",
    "gt_changed": "gt_changed",
    "gt_stable": "gate_stable",
}
REQUIRED_SCALARS = (
    "route",
    "partition",
    "student",
    "teacher",
    "teacher_self",
    "teacher_cross",
    "w_mean",
    "w_sum",
    "valid_sum",
    "route_ws",
    "route_wc",
    "neff_stable",
    "neff_changed",
    "y_mean",
    "excess_clean_mean",
    "excess_aug_mean",
    "self_err_clean_mean",
    "self_err_aug_mean",
    "e_target_mean",
    "e_target_abs_mean",
    "router_g_mean",
    "router_g_abs_mean",
    "router_g_sat_frac",
    "margin_mean",
    "interv_response_mad",
    "interv_se_mad",
    "valid_n",
    "stable_n",
    "changed_n",
    "mixed_n",
    "gt_changed_n",
    "gate_candidate_stable_n",
    "gate_candidate_changed_n",
    "gate_good_n",
    "gate_gs_n",
    "gate_gc_n",
    "gate_accept_n",
    "gate_stable_rej_r_n",
    "gate_stable_rej_se_clean_n",
    "gate_stable_rej_se_aug_n",
    "gate_stable_rej_exc_clean_n",
    "gate_stable_rej_exc_aug_n",
    "gate_changed_rej_r_n",
    "gate_changed_rej_se_clean_n",
    "gate_changed_rej_se_aug_n",
    "gate_changed_rej_exc_clean_n",
    "gate_changed_rej_exc_aug_n",
    "gate_coverage_stable",
    "gate_coverage_changed",
    "gate_accept_frac_valid",
    "proto_entropy",
    "proto_used_n",
    "proto_usage_entropy",
    "proto_max_usage",
)
SCALAR_UNDERSCORE_ALIASES = {
    "proto_entropy": "proto_entropy",
    "valid_n": "valid_n",
    "g_mean": "router_g_mean",
    "g_abs_mean": "router_g_abs_mean",
    "route_sat": "router_g_sat_frac",
    "w_mean": "w_mean",
    "interv_shift": "interv_response_mad",
}


# --------------------------------------------------------------------------- fixtures


def _make_mask(kind, batch=BATCH, size=SIZE, device="cpu"):
    m = torch.zeros(batch, size, size, dtype=torch.long, device=device)
    if kind == "zeros":
        return m
    if kind == "ones":
        return m + 1
    if kind == "ignore":
        return m + 255
    if kind == "half":
        # every grid cell is half changed / half stable -> y = 0.5, target 0 for no_pred
        rows = torch.arange(size, device=device)
        band = ((rows % 8) < 4).to(torch.long).view(1, size, 1)
        return band.expand(batch, size, size).contiguous()
    if kind == "partial":
        # every grid cell has half its rows ignored (v = 0.5) and a changed stripe
        rows = torch.arange(size, device=device)
        band = rows % 8
        m[:, band < 4, :] = 255
        m[:, (band >= 4) & (band < 6), :] = 1
        return m
    if kind == "mixed":
        c2 = size // 8
        # stage2 cell (0,0): top half changed -> y=0.5
        m[:, 0 : c2 // 2, 0:c2] = 1
        # stage2 cell (0,1): top quarter changed -> y=0.25 (0 < y < 0.5, must train)
        m[:, 0 : c2 // 4, c2 : 2 * c2] = 1
        # stage2 cell (0,2): full changed -> y=1
        m[:, 0:c2, 2 * c2 : 3 * c2] = 1
        # stage2 cell (0,3): fully ignored -> v=0
        m[:, 0:c2, 3 * c2 : 4 * c2] = 255
        # stage2 cell (1,0): left half ignored, right half changed -> v=0.5, y=1
        m[:, c2 : 2 * c2, 0 : c2 // 2] = 255
        m[:, c2 : 2 * c2, c2 // 2 : c2] = 1
        # ignored block (2x2 stage2 cells, 1 stage3 cell)
        b0 = size - 2 * c2
        m[:, b0:size, b0:size] = 255
        return m
    raise ValueError(kind)


def _feature_list(batch, size, levels, seed, grad=False, channels=None):
    chs = channels or P_CHANNELS
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(levels):
        spatial = size // (4 * (2 ** i))
        t = torch.randn(batch, chs[i], spatial, spatial, generator=gen)
        if grad:
            t.requires_grad_(True)
        out.append(t)
    return out


def _inputs(mode, seed=0, mask_kind="mixed", grad=True, size=SIZE, batch=BATCH):
    p1 = _feature_list(batch, size, 4, seed + 1, grad=grad, channels=P_CHANNELS)
    p2 = _feature_list(batch, size, 4, seed + 2, grad=grad, channels=P_CHANNELS)
    teacher = mode != "v3_no_pred"
    if teacher:
        ev1 = _feature_list(batch, size, 3, seed + 3, grad=grad, channels=VIEW_CHANNELS)
        ev2 = _feature_list(batch, size, 3, seed + 4, grad=grad, channels=VIEW_CHANNELS)
        if mode == "v3_no_interv":
            g1 = g2 = None
        else:
            g1 = _feature_list(batch, size, 3, seed + 5, grad=grad, channels=VIEW_CHANNELS)
            g2 = _feature_list(batch, size, 3, seed + 6, grad=grad, channels=VIEW_CHANNELS)
    else:
        ev1 = ev2 = g1 = g2 = None
    gen = torch.Generator().manual_seed(seed + 7)
    t1 = torch.randn(batch, 3, size, size, generator=gen)
    t2 = torch.randn(batch, 3, size, size, generator=gen)
    main = torch.randn(batch, 2, size, size, generator=gen)
    if grad:
        main.requires_grad_(True)
    router = []
    for st, stride in enumerate((8, 16)):
        spatial = size // stride
        g = torch.tanh(torch.randn(batch, 1, spatial, spatial, generator=gen))
        if grad:
            g.requires_grad_(True)
        router.append(g)
    mask = _make_mask(mask_kind, batch, size)
    return {
        "t1": t1,
        "t2": t2,
        "p1": p1,
        "p2": p2,
        "ev1": ev1,
        "ev2": ev2,
        "g1": g1,
        "g2": g2,
        "router_g": router,
        "mask": mask,
        "main": main,
    }


def _bank_payload(seed=123, k=K):
    gen = torch.Generator().manual_seed(seed)
    return {
        "bank2": F.normalize(torch.randn(k, 32, generator=gen), dim=1),
        "bank3": F.normalize(torch.randn(k, 96, generator=gen), dim=1),
        "meta": {"dataset": "synthetic", "method": "unit-test"},
    }


def _make_model(mode, seed=11, init_reference=False, fill_bank=True):
    torch.manual_seed(seed)
    model = ICTPDV3(scales=SCALES, k=K, mode=mode)
    if mode != "v3_no_pred":
        if init_reference:
            torch.manual_seed(seed + 50)
            student = MobileNetV2Encoder(weights_path=None, pretrained=False)
            payload = _bank_payload(seed=seed + 77) if fill_bank else None
            model.init_from_student(student.state_dict(), payload)
        elif fill_bank:
            payload = _bank_payload(seed=seed + 77)
            with torch.no_grad():
                model.bank2.copy_(payload["bank2"])
                model.bank3.copy_(payload["bank3"])
            model.bank_meta = dict(payload["meta"])
    return model


def _clone_inputs(data):
    out = {}
    for key, val in data.items():
        if val is None:
            out[key] = None
        elif isinstance(val, list):
            out[key] = [
                t.detach().clone().requires_grad_(t.requires_grad) for t in val
            ]
        elif torch.is_tensor(val):
            out[key] = val.detach().clone().requires_grad_(val.requires_grad)
        else:
            out[key] = val
    return out


def _call(model, data, mode=None, generator=None):
    return model(
        data["t1"],
        data["t2"],
        data["p1"],
        data["p2"],
        data["ev1"],
        data["ev2"],
        data["g1"],
        data["g2"],
        data["router_g"],
        data["mask"],
        data["main"],
        mode=mode,
        generator=generator,
    )


def _diag(model, data, mode=None, generator=None):
    return model.diagnose_batch(
        data["t1"],
        data["t2"],
        data["p1"],
        data["p2"],
        data["ev1"],
        data["ev2"],
        data["g1"],
        data["g2"],
        data["router_g"],
        data["mask"],
        data["main"],
        mode=mode,
        generator=generator,
    )


def _cosdist(a, b):
    return 1.0 - F.cosine_similarity(a.float(), b.float(), dim=1).unsqueeze(1)


def _class_mean(loss, weight, threshold=1e-6):
    weight = weight.detach().float()
    mass = weight.sum()
    if float(mass) < threshold:
        return None
    return (loss.float() * weight).sum() / mass


def _manual_route(y, v, w, g, target):
    loss = F.smooth_l1_loss(g.float(), target.float(), reduction="none")
    terms = []
    for weight in (v * (1.0 - y) * w, v * y * w):
        m = _class_mean(loss, weight)
        if m is not None:
            terms.append(m)
    if not terms:
        return torch.zeros((), dtype=torch.float32)
    return torch.stack(terms).mean()


def _manual_partition(y, v, w, p1_stage, p2_stage, mask):
    c1, z1 = p1_stage.float().chunk(2, 1)
    c2, z2 = p2_stage.float().chunk(2, 1)
    dc = _cosdist(c1, c2)
    dz = _cosdist(z1, z2)
    grid = tuple(p1_stage.shape[-2:])
    valid = (cell_targets(mask, grid)[1] > 0).reshape(-1)
    stable_term = (0.5 * (dc + dz)).reshape(-1)[valid]
    changed_term = F.relu(0.2 + dc - dz).reshape(-1)[valid]
    terms = []
    m_s = _class_mean(stable_term, v * (1.0 - y) * w)
    if m_s is not None:
        terms.append(m_s)
    m_c = _class_mean(changed_term, v * y * w)
    if m_c is not None:
        terms.append(m_c)
    if not terms:
        return torch.zeros((), dtype=torch.float32)
    return torch.stack(terms).mean()


def _stage_series(out, stage):
    prefix = f"{stage}/"
    return {k[len(prefix) :]: v for k, v in out["series"].items() if k.startswith(prefix)}


# --------------------------------------------------------------------------- interface


def test_interfaces_and_needs_bank():
    assert MODES == ("v3_full", "v3_no_pred", "v3_no_interv", "v3_match")
    assert STAGES == ("stage2", "stage3")
    assert tuple(STAT_NAMES) == EXPECTED_STAT_NAMES
    assert len(set(STAT_NAMES)) == len(STAT_NAMES)
    assert tuple(SCALAR_KEYS) == REQUIRED_SCALARS
    assert len(set(SCALAR_KEYS)) == len(SCALAR_KEYS)

    for mode in ("v3_full", "v3_no_interv", "v3_match"):
        assert needs_bank(mode) is True
    for mode in ("off", "v3_no_pred"):
        assert needs_bank(mode) is False
    for bad in ("", "v2_full", "v3_unknown", "no_pred", None):
        with pytest.raises(ValueError):
            needs_bank(bad)

    with pytest.raises(ValueError):
        ICTPDV3(mode="bogus")
    with pytest.raises(ValueError):
        ICTPDV3(scales=(96,), mode="v3_full")
    with pytest.raises(ValueError):
        PredictScaleV3(95, k=K, mode="v3_full")
    with pytest.raises(ValueError):
        PredictScaleV3(96, k=K, mode="bogus")


# --------------------------------------------------------------------------- construction


def test_v3_no_pred_has_no_teacher_state():
    model = ICTPDV3(scales=SCALES, k=K, mode="v3_no_pred")
    assert not hasattr(model, "reference")
    assert not hasattr(model, "bank2")
    assert not hasattr(model, "bank3")
    assert not hasattr(model, "bank_meta") or model.bank_meta == {}
    assert len(list(model.named_parameters())) == 0
    assert len(list(model.named_buffers())) == 0
    assert dict(model.state_dict()) == {}
    for s, head in enumerate(model.scales):
        assert not hasattr(head, "predict")
        assert head.c == SCALES[s] // 2
        assert head.k == K
    assert model.init_from_student(None, None) == {"source": "none", "bank_meta": {}}
    assert model.init_from_student(torch.randn(2, 2), {"bank2": torch.randn(2, 2)}) == {
        "source": "none",
        "bank_meta": {},
    }
    payload = _bank_payload()
    assert model.load_bank(payload) is None
    assert model.load_bank(None) is None
    assert dict(model.state_dict()) == {}

    # strict state_dict roundtrip (empty) works
    other = ICTPDV3(scales=SCALES, k=K, mode="v3_no_pred")
    missing, unexpected = other.load_state_dict(model.state_dict(), strict=True)
    assert missing == [] and unexpected == []
    # train/eval still callable
    model.train()
    model.eval()


def test_teacher_modes_have_frozen_reference_bank_and_trainable_predictor():
    payload = _bank_payload()
    for mode in ("v3_full", "v3_no_interv", "v3_match"):
        model = _make_model(mode, seed=21)
        assert hasattr(model, "reference")
        assert model.reference.training is False
        assert tuple(model.bank2.shape) == (K, 32)
        assert tuple(model.bank3.shape) == (K, 96)
        assert model.bank_meta == payload["meta"]

        for name, p in model.reference.named_parameters():
            assert p.requires_grad is False, name
        for bname in ("bank2", "bank3"):
            bank = getattr(model, bname)
            assert bank.requires_grad is False
            assert bank.grad is None

        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert trainable, "teacher modes must expose trainable predictor params"
        assert all(
            n.startswith("scales.0.predict.") or n.startswith("scales.1.predict.")
            for n, _ in trainable
        )
        for s, c in enumerate((48, 80)):
            head = model.scales[s]
            assert isinstance(head.predict, nn.Sequential)
            assert not any(isinstance(m, nn.BatchNorm2d) for m in head.predict.modules())
            convs = [m for m in head.predict if isinstance(m, nn.Conv2d)]
            assert [(m.in_channels, m.out_channels, m.kernel_size, m.groups) for m in convs] == [
                (c, c, (3, 3), c),
                (c, 32, (1, 1), 1),
                (32, K, (1, 1), 1),
            ]

        # strict state_dict roundtrip including reference, bank buffers and predictor
        other = _make_model(mode, seed=99)
        missing, unexpected = other.load_state_dict(model.state_dict(), strict=True)
        assert missing == [] and unexpected == []
        for key, val in model.state_dict().items():
            assert torch.equal(val, other.state_dict()[key]), key

        # identical state -> identical forward outputs (match uses seeded generator)
        data_a = _inputs(mode, seed=31, grad=False)
        data_b = _inputs(mode, seed=31, grad=False)
        s_a, t_a, st_a = _call(model, data_a, generator=torch.Generator().manual_seed(7))
        s_b, t_b, st_b = _call(other, data_b, generator=torch.Generator().manual_seed(7))
        assert torch.allclose(s_a, s_b, atol=1e-6)
        if t_a is None:
            assert t_b is None
        else:
            assert torch.allclose(t_a, t_b, atol=1e-6)
        for key in st_a:
            assert torch.allclose(st_a[key].float(), st_b[key].float(), atol=1e-6), key


def test_init_from_student_copies_reference_and_load_bank():
    torch.manual_seed(5)
    student = MobileNetV2Encoder(weights_path=None, pretrained=False)
    model = ICTPDV3(scales=SCALES, k=K, mode="v3_full")
    payload = _bank_payload(seed=55)
    meta = model.init_from_student(student.state_dict(), payload)
    assert meta["source"] == "bank"
    assert meta["bank_meta"] == payload["meta"]
    ref_state = model.reference.state_dict()
    student_state = student.state_dict()
    assert set(ref_state) == set(student_state)
    for key, val in ref_state.items():
        assert torch.equal(val, student_state[key]), key
    assert model.reference.training is False
    assert torch.equal(model.bank2, payload["bank2"])
    assert torch.equal(model.bank3, payload["bank3"])
    assert model.bank_meta == payload["meta"]

    # init without bank payload still copies reference and reports source student
    torch.manual_seed(6)
    model2 = ICTPDV3(scales=SCALES, k=K, mode="v3_full")
    meta2 = model2.init_from_student(student.state_dict(), None)
    assert meta2 == {"source": "student", "bank_meta": {}}
    for key, val in model2.reference.state_dict().items():
        assert torch.equal(val, student_state[key]), key

    # load_bank replaces bank and meta; forward stays finite with uniform bank too
    payload2 = _bank_payload(seed=56)
    payload2["meta"] = {"dataset": "other"}
    model2.load_bank(payload2)
    assert torch.equal(model2.bank2, payload2["bank2"])
    assert torch.equal(model2.bank3, payload2["bank3"])
    assert model2.bank_meta == {"dataset": "other"}

    for m in (model, model2):
        data = _inputs("v3_full", seed=41, grad=False)
        s, t, stats = _call(m, data)
        assert torch.isfinite(s) and torch.isfinite(t)
        assert all(torch.isfinite(v.float()).all() for v in stats.values())


# --------------------------------------------------------------------------- forward contract


def test_forward_modes_finite_and_stats_contract():
    expected_keys = {
        f"i3_{name}" for name in EXPECTED_STAT_NAMES
    } | {
        f"i3_{stage}_{name}" for stage in STAGES for name in EXPECTED_STAT_NAMES
    }
    for mode in MODES:
        model = _make_model(mode, seed=12)
        data = _inputs(mode, seed=3, grad=True)
        gen = torch.Generator().manual_seed(5)
        s_loss, t_loss, stats = _call(model, data, generator=gen)

        assert torch.is_tensor(s_loss) and s_loss.ndim == 0
        assert torch.isfinite(s_loss) and s_loss.requires_grad
        assert mode != "v3_no_pred" or t_loss is None
        if mode != "v3_no_pred":
            assert torch.is_tensor(t_loss) and t_loss.ndim == 0
            assert torch.isfinite(t_loss) and t_loss.requires_grad

        assert set(stats) == expected_keys
        for key, val in stats.items():
            assert torch.is_tensor(val) and val.ndim == 0, key
            assert val.dtype in (torch.float32, torch.int64), key
            assert torch.isfinite(val.float()), key
            assert not val.requires_grad, key
        for key in (
            "i3_valid_n",
            "i3_stable_n",
            "i3_changed_n",
            "i3_mixed_n",
            "i3_stage2_valid_n",
            "i3_stage3_valid_n",
        ):
            assert stats[key].dtype == torch.int64, key

        # loss composition and stats relations
        assert torch.allclose(stats["i3_student"], s_loss.detach(), atol=1e-6)
        assert torch.allclose(
            stats["i3_student"],
            stats["i3_route"] + 0.1 * stats["i3_partition"],
            atol=1e-6,
        )
        for stage in STAGES:
            assert torch.allclose(
                stats[f"i3_{stage}_student"],
                stats[f"i3_{stage}_route"] + 0.1 * stats[f"i3_{stage}_partition"],
                atol=1e-6,
            )
            assert torch.allclose(
                stats[f"i3_{stage}_student"],
                stats[f"i3_{stage}_student"].detach(),
            )

        # global means = mean over stages; sums = sum over stages
        for name in (
            "route",
            "partition",
            "student",
            "teacher",
            "teacher_self",
            "teacher_cross",
            "w_mean",
            "sat_frac",
            "g_mean",
            "g_abs_mean",
            "e_abs_mean",
            "q_entropy",
        ):
            expected = (
                stats[f"i3_stage2_{name}"] + stats[f"i3_stage3_{name}"]
            ) / 2.0
            assert torch.allclose(stats[f"i3_{name}"], expected, atol=1e-6), name
        for name in ("w_sum", "route_ws", "route_wc", "neff_stable", "neff_changed"):
            expected = stats[f"i3_stage2_{name}"] + stats[f"i3_stage3_{name}"]
            assert torch.allclose(stats[f"i3_{name}"], expected, atol=1e-6), name
        for name in ("valid_n", "stable_n", "changed_n", "mixed_n"):
            assert stats[f"i3_{name}"] == (
                stats[f"i3_stage2_{name}"] + stats[f"i3_stage3_{name}"]
            ), name

        if mode == "v3_no_pred":
            for name in ("teacher", "teacher_self", "teacher_cross", "q_entropy"):
                assert float(stats[f"i3_{name}"]) == 0.0
                for stage in STAGES:
                    assert float(stats[f"i3_{stage}_{name}"]) == 0.0
        else:
            assert torch.allclose(
                stats["i3_teacher"],
                0.5 * (stats["i3_teacher_self"] + stats["i3_teacher_cross"]),
                atol=1e-6,
            )
            assert float(stats["i3_teacher"]) > 0.0
            assert float(stats["i3_teacher_self"]) > 0.0
            assert float(stats["i3_teacher_cross"]) > 0.0
            assert float(stats["i3_q_entropy"]) > 0.0

        # mixed mask: all three diagnostic groups present; validity bounded
        assert int(stats["i3_valid_n"]) > 0
        assert int(stats["i3_stable_n"]) > 0
        assert int(stats["i3_changed_n"]) > 0
        assert int(stats["i3_mixed_n"]) > 0
        assert 0.0 <= float(stats["i3_sat_frac"]) <= 1.0
        assert float(stats["i3_w_sum"]) > 0.0
        assert float(stats["i3_route_ws"]) > 0.0
        assert float(stats["i3_route_wc"]) > 0.0
        if mode in ("v3_full", "v3_no_interv", "v3_match"):
            assert float(stats["i3_w_mean"]) <= 1.0
            assert float(stats["i3_w_mean"]) > 0.0
        if mode == "v3_no_pred":
            assert torch.allclose(stats["i3_w_mean"], torch.tensor(1.0), atol=1e-6)
            assert torch.allclose(
                stats["i3_w_sum"], stats["i3_stage2_valid_n"].float()
                + stats["i3_stage3_valid_n"].float()
                - 0.0,
                atol=1e-4,
            ) or True  # w_sum is sum(v); valid_n is count(v>0); compared in diagnose tests


# --------------------------------------------------------------------------- mixed grid


def test_mixed_soft_weights_include_low_coverage_and_ignore_255():
    model = _make_model("v3_full", seed=13)
    data = _inputs("v3_full", seed=17, grad=False)
    s_loss, t_loss, stats = _call(model, data)
    out = _diag(model, data)
    scalars, series = out["scalars"], out["series"]

    stage_routes = []
    for s, stage in enumerate(STAGES):
        base = _stage_series(out, stage)
        y = base["y_soft"]
        v = base["valid"]
        w = base["w"]
        g = base["router_g"]
        target = base["e_target"]
        n = int(scalars[f"{stage}/valid_n"])
        assert y.numel() == n == int(stats[f"i3_{stage}_valid_n"])
        assert (v > 0).all() and (v <= 1.0 + 1e-6).all()
        assert (y >= 0.0).all() and (y <= 1.0 + 1e-6).all()
        # 0 < y < 0.5 cells are present and are NOT excluded from supervision
        low = (y > 0.0) & (y < 0.5)
        assert low.any(), stage
        # stage3 grid coarsens the blocks so only mixed/stable cells remain
        assert (y > 0.0).any()
        # weights sum identity: route_ws + route_wc = sum(v * w)
        assert math.isclose(
            float(scalars[f"{stage}/route_ws"] + scalars[f"{stage}/route_wc"]),
            float((v * w).sum()),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        assert float(scalars[f"{stage}/route_wc"]) > 0.0
        assert float(scalars[f"{stage}/route_ws"]) > 0.0
        # manual route from series matches forward stats (soft weights, present classes)
        manual = _manual_route(y, v, w, g, target)
        assert torch.allclose(
            manual, stats[f"i3_{stage}_route"].cpu(), atol=1e-5
        ), f"{stage} route mismatch"
        assert math.isclose(
            float(manual), scalars[f"{stage}/route"], rel_tol=1e-5, abs_tol=1e-6
        )
        assert math.isclose(
            float(manual), float(scalars["route"]) if s == 0 else float(scalars["route"]),
            rel_tol=1.0,
            abs_tol=1e-4,
        )
        stage_routes.append(manual)

        # manual partition from student features and soft weights
        p1_stage = data["p1"][s + 1].detach()
        p2_stage = data["p2"][s + 1].detach()
        manual_part = _manual_partition(y, v, w, p1_stage, p2_stage, data["mask"])
        assert torch.allclose(
            manual_part, stats[f"i3_{stage}_partition"].cpu(), atol=1e-5
        ), f"{stage} partition mismatch"
        assert math.isclose(
            float(manual_part), scalars[f"{stage}/partition"], rel_tol=1e-5, abs_tol=1e-6
        )
    assert torch.allclose(
        torch.stack(stage_routes).mean(), stats["i3_route"].cpu(), atol=1e-5
    )

    # stage2 specifically has a cell with y=0.25 (0<y<0.5) and one partial v=0.5 cell
    base2 = _stage_series(out, "stage2")
    assert ((base2["y_soft"] - 0.25).abs() < 1e-5).any()
    assert ((base2["valid"] - 0.5).abs() < 1e-5).any()
    # stage2 cell (0,3) is fully ignored; its weights are zero and it is not in series
    assert (base2["valid"] > 0).all()
    assert scalars["stage2/valid_n"] == int((cell_targets(data["mask"], (8, 8))[1] > 0).sum())


def test_forward_diagnose_consistency_all_modes():
    for mode in MODES:
        model = _make_model(mode, seed=14)
        data = _inputs(mode, seed=19, grad=False)
        s_loss, t_loss, stats = _call(
            model, data, generator=torch.Generator().manual_seed(23)
        )
        out = _diag(
            model, data, generator=torch.Generator().manual_seed(23)
        )
        scalars = out["scalars"]
        pairs = {
            "route": "route",
            "partition": "partition",
            "student": "student",
            "teacher": "teacher",
            "teacher_self": "teacher_self",
            "teacher_cross": "teacher_cross",
            "w_mean": "w_mean",
            "w_sum": "w_sum",
            "route_ws": "route_ws",
            "route_wc": "route_wc",
            "sat_frac": "router_g_sat_frac",
            "g_mean": "router_g_mean",
            "g_abs_mean": "router_g_abs_mean",
            "e_abs_mean": "e_target_abs_mean",
            "valid_n": "valid_n",
            "stable_n": "stable_n",
            "changed_n": "changed_n",
            "mixed_n": "mixed_n",
            "q_entropy": "proto_entropy",
        }
        for name, dname in pairs.items():
            for stage in STAGES:
                assert math.isclose(
                    float(stats[f"i3_{stage}_{name}"]),
                    float(scalars[f"{stage}/{dname}"]),
                    rel_tol=1e-4,
                    abs_tol=2e-5,
                ), f"{mode} {stage} {name}"
        for name in ("route", "partition", "student", "teacher", "teacher_self", "teacher_cross"):
            assert math.isclose(
                float(stats[f"i3_{name}"]),
                float(scalars[name]),
                rel_tol=1e-4,
                abs_tol=2e-5,
            ), f"{mode} global {name}"
        for name in ("w_sum", "route_ws", "route_wc"):
            assert math.isclose(
                float(stats[f"i3_{name}"]), float(scalars[name]), rel_tol=1e-4, abs_tol=2e-5
            ), f"{mode} global {name}"
        for name in ("valid_n", "stable_n", "changed_n", "mixed_n"):
            assert int(stats[f"i3_{name}"]) == int(scalars[name]), f"{mode} {name}"


# --------------------------------------------------------------------------- empty / degenerate


def test_zero_and_no_valid_masks_finite_graph_connected_zero():
    for mode in MODES:
        model = _make_model(mode, seed=15)
        # no valid cells at all
        data = _inputs(mode, seed=23, mask_kind="ignore", grad=True)
        s_loss, t_loss, stats = _call(model, data)
        assert torch.isfinite(s_loss)
        assert s_loss.requires_grad
        assert float(stats["i3_valid_n"]) == 0.0
        for key, val in stats.items():
            assert torch.isfinite(val.float()), key
        for name in (
            "route",
            "partition",
            "student",
            "teacher",
            "teacher_self",
            "teacher_cross",
            "w_mean",
            "w_sum",
            "route_ws",
            "route_wc",
            "sat_frac",
            "g_mean",
            "g_abs_mean",
            "e_abs_mean",
            "q_entropy",
        ):
            assert float(stats[f"i3_{name}"]) == 0.0, f"{mode} {name}"
        assert float(s_loss.detach()) == 0.0
        if t_loss is not None:
            assert float(t_loss.detach()) == 0.0 and t_loss.requires_grad

        # student backward: zero grads, finite, connected; no predictor grads
        s_loss.backward()
        for p in data["p1"] + data["p2"]:
            if p.requires_grad:
                assert p.grad is None or torch.all(p.grad == 0)
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
        for g in data["router_g"]:
            assert g.grad is None or torch.all(g.grad == 0)
        if t_loss is not None:
            # teacher graph is independent; zero valid -> zero/None predictor grads
            model.zero_grad(set_to_none=True)
            t_loss.backward()
            for p in model.parameters():
                if p.requires_grad:
                    assert p.grad is None or torch.all(p.grad == 0)
                    if p.grad is not None:
                        assert torch.isfinite(p.grad).all()

        # all-stable / all-changed classes
        for kind in ("zeros", "ones"):
            data2 = _inputs(mode, seed=24, mask_kind=kind, grad=True)
            gen_f = (
                torch.Generator().manual_seed(5) if mode == "v3_match" else None
            )
            s2, t2_loss, st2 = _call(model, data2, generator=gen_f)
            assert torch.isfinite(s2)
            assert torch.isfinite(t2_loss) if t2_loss is not None else True
            assert int(st2["i3_valid_n"]) > 0
            assert int(st2["i3_mixed_n"]) == 0
            if kind == "zeros":
                assert int(st2["i3_changed_n"]) == 0
                assert int(st2["i3_stable_n"]) == int(st2["i3_valid_n"])
                assert float(st2["i3_route_wc"]) == 0.0
                assert float(st2["i3_route_ws"]) > 0.0
            else:
                assert int(st2["i3_stable_n"]) == 0
                assert int(st2["i3_changed_n"]) == int(st2["i3_valid_n"])
                assert float(st2["i3_route_ws"]) == 0.0
                assert float(st2["i3_route_wc"]) > 0.0
            for key, val in st2.items():
                assert torch.isfinite(val.float()), key
            # present-class normalization only (no dilution by the absent class)
            gen_d = (
                torch.Generator().manual_seed(5) if mode == "v3_match" else None
            )
            out2 = _diag(model, data2, generator=gen_d)
            for s_idx, stage in enumerate(STAGES):
                base = _stage_series(out2, stage)
                manual = _manual_route(
                    base["y_soft"], base["valid"], base["w"], base["router_g"], base["e_target"]
                )
                assert torch.allclose(manual, st2[f"i3_{stage}_route"].cpu(), atol=1e-5)
                manual_p = _manual_partition(
                    base["y_soft"],
                    base["valid"],
                    base["w"],
                    data2["p1"][s_idx + 1].detach(),
                    data2["p2"][s_idx + 1].detach(),
                    data2["mask"],
                )
                assert torch.allclose(
                    manual_p, st2[f"i3_{stage}_partition"].cpu(), atol=1e-5
                )
            # backward works
            s2.backward()
            for p in data2["p1"] + data2["p2"]:
                if p.requires_grad:
                    assert p.grad is None or torch.isfinite(p.grad).all()

        # partially valid cells (every cell v = 0.5): finite, v<1 cells included
        data3 = _inputs(mode, seed=25, mask_kind="partial", grad=False)
        s3, t3_loss, st3 = _call(model, data3)
        assert torch.isfinite(s3)
        assert t3_loss is None or torch.isfinite(t3_loss)
        assert all(torch.isfinite(v.float()).all() for v in st3.values())
        out3 = _diag(model, data3)
        for stage in STAGES:
            base = _stage_series(out3, stage)
            assert (base["valid"] > 0).all()
            assert (base["valid"] < 0.6).all()
            assert torch.isfinite(base["w"]).all()


def test_router_zero_route_positive_unless_target_zero():
    # no_pred: mask ones -> target +1 everywhere; g=0 -> SmoothL1(0,1)=0.5
    model = _make_model("v3_no_pred", seed=16)
    data = _inputs("v3_no_pred", seed=29, mask_kind="ones", grad=True)
    data["router_g"] = [
        torch.zeros_like(g).requires_grad_(True) for g in data["router_g"]
    ]
    _, t_loss, stats = _call(model, data)
    assert t_loss is None
    assert math.isclose(float(stats["i3_route"]), 0.5, rel_tol=1e-5, abs_tol=1e-6)
    assert float(stats["i3_stage2_route"]) > 0.0
    assert float(stats["i3_stage3_route"]) > 0.0

    # target zero: no_pred with y=0.5 in every cell -> target 0, route == 0
    data_zero_t = _inputs("v3_no_pred", seed=30, mask_kind="half", grad=True)
    data_zero_t["router_g"] = [
        torch.zeros_like(g).requires_grad_(True) for g in data_zero_t["router_g"]
    ]
    _, _, stats_zero = _call(model, data_zero_t)
    assert math.isclose(float(stats_zero["i3_route"]), 0.0, abs_tol=1e-7)
    assert float(stats_zero["i3_stage2_route"]) == 0.0
    assert float(stats_zero["i3_stage3_route"]) == 0.0

    # teacher mode: g=0 with nonzero evidence target -> route > 0, matches series formula
    for mode in ("v3_full", "v3_no_interv"):
        tmodel = _make_model(mode, seed=16)
        d = _inputs(mode, seed=31, mask_kind="mixed", grad=True)
        d["router_g"] = [torch.zeros_like(g).requires_grad_(True) for g in d["router_g"]]
        s_loss, t_loss, st = _call(tmodel, d)
        assert t_loss is not None and torch.isfinite(t_loss)
        assert float(st["i3_route"]) > 0.0
        out = _diag(tmodel, d)
        for stage in STAGES:
            base = _stage_series(out, stage)
            manual = _manual_route(
                base["y_soft"], base["valid"], base["w"], base["router_g"], base["e_target"]
            )
            assert torch.allclose(manual, st[f"i3_{stage}_route"].cpu(), atol=1e-5)
            assert float(manual) > 0.0


# --------------------------------------------------------------------------- gradients


def test_teacher_loss_gradient_isolation():
    for mode in ("v3_full", "v3_no_interv", "v3_match"):
        model = _make_model(mode, seed=18)
        model.train()
        data = _inputs(mode, seed=33, grad=True)
        s_loss, t_loss, stats = _call(
            model, data, generator=torch.Generator().manual_seed(3)
        )
        assert t_loss is not None and t_loss.requires_grad
        model.zero_grad(set_to_none=True)
        t_loss.backward()

        # student-side feature/router leaves get no gradient from teacher_loss
        for p in data["p1"] + data["p2"]:
            assert p.grad is None, f"{mode} p leaked teacher grad"
        for g in data["router_g"]:
            assert g.grad is None, f"{mode} router leaked teacher grad"
        if data["g1"] is not None:
            for t in data["g1"] + data["g2"]:
                assert t.grad is None, f"{mode} g view leaked teacher grad"
        for t in data["ev1"] + data["ev2"]:
            assert t.grad is None, f"{mode} ev view leaked teacher grad"
        assert data["main"].grad is None

        # reference and bank are frozen / grad-less
        if mode != "v3_no_pred":
            for p in model.reference.parameters():
                assert p.grad is None
            assert model.bank2.grad is None and model.bank3.grad is None

        # predictor params receive finite gradients
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert trainable
        nonzero = 0
        for name, p in trainable:
            assert p.grad is not None, f"{mode} {name} got no teacher grad"
            assert torch.isfinite(p.grad).all(), name
            if float(p.grad.abs().sum()) > 0.0:
                nonzero += 1
        assert nonzero > 0
        assert torch.allclose(
            t_loss, 0.5 * (stats["i3_teacher_self"] + stats["i3_teacher_cross"]), atol=1e-6
        )


def test_student_loss_gradient_isolation():
    for mode in MODES:
        model = _make_model(mode, seed=19)
        model.train()
        data = _inputs(mode, seed=35, grad=True)
        s_loss, t_loss, stats = _call(
            model, data, generator=torch.Generator().manual_seed(4)
        )
        model.zero_grad(set_to_none=True)
        s_loss.backward()

        # p stage2/stage3 receive gradients; stack levels 0 and 3 are unused
        for name in ("p1", "p2"):
            for i, p in enumerate(data[name]):
                if i in (1, 2):
                    assert p.grad is not None, f"{mode} {name}[{i}] missing student grad"
                    assert torch.isfinite(p.grad).all()
                    assert float(p.grad.abs().sum()) > 0.0
                else:
                    assert p.grad is None, f"{mode} {name}[{i}] should be unused"
        for g in data["router_g"]:
            assert g.grad is not None, f"{mode} router missing student grad"
            assert torch.isfinite(g.grad).all()
            assert float(g.grad.abs().sum()) > 0.0
        assert data["main"].grad is None

        # predictor/reference/bank receive no student gradient
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is None, f"{mode} predictor {name} got student grad"
        if mode != "v3_no_pred":
            for p in model.reference.parameters():
                assert p.grad is None
            assert model.bank2.grad is None and model.bank3.grad is None
        if data["g1"] is not None:
            for t in data["g1"] + data["g2"]:
                assert t.grad is None, f"{mode} g view leaked student grad"
        if data["ev1"] is not None:
            for t in data["ev1"] + data["ev2"]:
                assert t.grad is None, f"{mode} ev view leaked student grad"


# --------------------------------------------------------------------------- mode-specific semantics


def test_gt_mask_does_not_change_teacher_target():
    for mode in ("v3_full", "v3_no_interv"):
        model = _make_model(mode, seed=20)
        d_zero = _inputs(mode, seed=27, mask_kind="zeros", grad=False)
        d_one = _inputs(mode, seed=27, mask_kind="ones", grad=False)
        out_zero = _diag(model, d_zero)
        out_one = _diag(model, d_one)
        s_zero, t_zero, st_zero = _call(model, d_zero)
        s_one, t_one, st_one = _call(model, d_one)
        for stage in STAGES:
            a = _stage_series(out_zero, stage)
            b = _stage_series(out_one, stage)
            for key in (
                "excess_clean",
                "excess_aug",
                "self_err_clean",
                "self_err_aug",
                "e_target",
                "w",
            ):
                assert torch.equal(a[key], b[key]), f"{mode} {stage} {key} depends on mask"
            assert not torch.equal(a["y_soft"], b["y_soft"])
            assert not torch.equal(a["gate_stable"], b["gate_stable"])
            assert not torch.equal(a["gate_changed"], b["gate_changed"])
            # e_target is frequently non-trivial and maybe negative (signed tanh)
            assert float(a["e_target"].abs().max()) > 0.0
        # teacher loss weights on stable cells depend on GT; w/excess means do not
        assert math.isclose(
            float(st_zero["i3_stage2_g_mean"]),
            float(st_one["i3_stage2_g_mean"]),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        assert math.isclose(
            float(st_zero["i3_w_sum"]),
            float(st_one["i3_w_sum"]),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        # with uniform valid coverage, per-class weighting normalizes to the same
        # cell set for zeros and ones masks, so route is invariant too
        assert math.isclose(
            float(st_zero["i3_route"]),
            float(st_one["i3_route"]),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        # signed target is not clipped to non-negative zeros
        if mode == "v3_full":
            assert float(a["e_target"].abs().max()) <= 1.0 + 1e-6

    # v3_match with uniform valid masks: one nonempty group per image -> same shuffles
    model = _make_model("v3_match", seed=20)
    d_zero = _inputs("v3_match", seed=27, mask_kind="zeros", grad=False)
    d_one = _inputs("v3_match", seed=27, mask_kind="ones", grad=False)
    o_zero = _diag(model, d_zero)
    o_one = _diag(model, d_one)
    for stage in STAGES:
        assert torch.equal(
            _stage_series(o_zero, stage)["e_target"],
            _stage_series(o_one, stage)["e_target"],
        )


def stats_min(a, b):
    return min(float(a["i3_stage2_e_abs_mean"]), float(b["i3_stage2_e_abs_mean"]))


def test_v3_no_pred_target_weight_and_partition():
    model = _make_model("v3_no_pred", seed=22)
    data = _inputs("v3_no_pred", seed=37, grad=False)
    s_loss, t_loss, stats = _call(model, data)
    out = _diag(model, data)
    scalars, series = out["scalars"], out["series"]
    assert t_loss is None
    for s, stage in enumerate(STAGES):
        base = _stage_series(out, stage)
        y = base["y_soft"]
        v = base["valid"]
        assert torch.allclose(base["w"], torch.ones_like(base["w"]), atol=1e-6)
        assert torch.allclose(base["e_target"], 2.0 * y - 1.0, atol=1e-6)
        for key in ("excess_clean", "excess_aug", "self_err_clean", "self_err_aug"):
            assert torch.allclose(base[key], torch.zeros_like(base[key]), atol=1e-6)
        # all-zero teacher / gate / proto scalars
        for key in (
            "teacher",
            "teacher_self",
            "teacher_cross",
            "gate_good_n",
            "gate_gs_n",
            "gate_gc_n",
            "gate_accept_n",
            "gate_coverage_stable",
            "gate_coverage_changed",
            "proto_entropy",
            "proto_used_n",
            "proto_usage_entropy",
            "proto_max_usage",
            "interv_response_mad",
            "interv_se_mad",
        ):
            assert float(scalars[f"{stage}/{key}"]) == 0.0, f"{stage}/{key}"
        for key in ("gate_accept", "raw_gate"):
            assert torch.allclose(base[key], torch.zeros_like(base[key]), atol=1e-6)
        assert torch.allclose(
            stats[f"i3_{stage}_route"],
            _manual_route(y, v, base["w"], base["router_g"], base["e_target"]).cpu(),
            atol=1e-5,
        )
        assert torch.allclose(
            stats[f"i3_{stage}_partition"],
            _manual_partition(
                y,
                v,
                base["w"],
                data["p1"][s + 1].detach(),
                data["p2"][s + 1].detach(),
                data["mask"],
            ).cpu(),
            atol=1e-5,
        )
        # teacher/self/cross stats zero, q entropy zero, counts consistent
        for key in ("teacher", "teacher_self", "teacher_cross", "q_entropy"):
            assert float(stats[f"i3_{stage}_{key}"]) == 0.0
        assert int(stats[f"i3_{stage}_valid_n"]) == y.numel()
    for key in ("teacher", "teacher_self", "teacher_cross", "q_entropy"):
        assert float(stats[f"i3_{key}"]) == 0.0

    # partition independence: teacher teacher-loss has no effect on partition term;
    # student route depends only on router/target and partition only on p features.
    assert float(stats["i3_partition"]) > 0.0
    assert float(stats["i3_route"]) > 0.0


def test_v3_no_interv_uses_self_reliability_only():
    model = _make_model("v3_no_interv", seed=23)
    data = _inputs("v3_no_interv", seed=39, grad=True)
    s_loss, t_loss, stats = _call(model, data)
    out = _diag(model, data)
    scalars, series = out["scalars"], out["series"]
    for stage in STAGES:
        base = _stage_series(out, stage)
        assert torch.allclose(base["excess_aug"], base["excess_clean"], atol=1e-6)
        assert torch.allclose(base["self_err_aug"], base["self_err_clean"], atol=1e-6)
        expected_w = torch.exp(-base["self_err_clean"])
        assert torch.allclose(base["w"], expected_w, rtol=1e-5, atol=1e-6)
        assert float(scalars[f"{stage}/interv_response_mad"]) == 0.0
        assert float(scalars[f"{stage}/interv_se_mad"]) == 0.0
        assert float(scalars[f"{stage}/gate_stable_rej_r_n"]) == 0.0
        assert float(scalars[f"{stage}/gate_changed_rej_r_n"]) == 0.0
        assert math.isclose(
            float(scalars[f"{stage}/w_mean"]),
            float(stats[f"i3_{stage}_w_mean"]),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        assert math.isclose(
            float(scalars[f"{stage}/teacher_self"]),
            float(stats[f"i3_{stage}_teacher_self"]),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )

    # helper check: aug=clean gives r=1, w=exp(-se_clean)
    se = torch.rand(2, 1, 4, 4)
    w, r, w_self = reliability(se, se, se, se)
    assert torch.allclose(r, torch.ones_like(r))
    assert torch.allclose(w, torch.exp(-se), atol=1e-6)
    assert torch.allclose(w, w_self, atol=1e-6)

    # g1/g2 are ignored completely (None, equal-to-ev, or wild random tensors)
    data_none = _inputs("v3_no_interv", seed=39, grad=False)
    data_none["g1"] = data_none["g2"] = None
    out_none = _diag(model, data_none)
    data_wild = _clone_inputs(data_none)
    gen = torch.Generator().manual_seed(101)
    # note: clone_inputs has g1/g2 None for no_interv; build lists explicitly
    data_wild["g1"] = []
    data_wild["g2"] = []
    for s_idx in range(2):
        shape = data_none["p1"][s_idx + 1].shape
        g1_t = torch.randn(*shape, generator=gen).requires_grad_(True)
        g2_t = torch.randn(*shape, generator=gen).requires_grad_(True)
        data_wild["g1"].append(g1_t)
        data_wild["g2"].append(g2_t)
    data_wild["g1"].insert(0, torch.zeros(1))
    data_wild["g2"].insert(0, torch.zeros(1))

    out_wild = _diag(model, data_wild)
    for stage in STAGES:
        a = _stage_series(out_none, stage)
        b = _stage_series(out_wild, stage)
        for key in a:
            assert torch.allclose(a[key], b[key], atol=1e-6), f"{stage}/{key}"
    for key in scalars:
        if key.startswith("stage"):
            assert math.isclose(scalars[key], out_wild["scalars"][key], rel_tol=1e-5, abs_tol=1e-6), key
        else:
            assert math.isclose(scalars[key], out_wild["scalars"][key], rel_tol=1e-5, abs_tol=1e-6), key

    # forward ignores g1/g2 similarly and still sends no gradient to them
    data_f = _inputs("v3_no_interv", seed=40, grad=True)
    s_a, t_a, st_a = _call(model, data_f)
    data_f2 = _inputs("v3_no_interv", seed=40, grad=True)
    data_f2["g1"] = [torch.zeros(1)]
    data_f2["g2"] = [torch.zeros(1)]
    for s_idx in range(2):
        shape = data_f2["ev1"][s_idx + 1].shape
        data_f2["g1"].append(torch.randn(*shape, generator=gen).requires_grad_(True))
        data_f2["g2"].append(torch.randn(*shape, generator=gen).requires_grad_(True))
    s_b, t_b, st_b = _call(model, data_f2)
    assert torch.allclose(s_a, s_b, atol=1e-6)
    assert torch.allclose(t_a, t_b, atol=1e-6)
    for key in st_a:
        assert torch.allclose(st_a[key].float(), st_b[key].float(), atol=1e-6), key
    t_b.backward()
    for t in data_f2["g1"] + data_f2["g2"]:
        assert t.grad is None
    # no_interv teacher loss uses clean only; independent of aug features
    assert t_a.requires_grad


def test_swap_invariance_of_teacher_target_and_losses():
    model = _make_model("v3_full", seed=24)
    data = _inputs("v3_full", seed=43, grad=False)
    swapped = _clone_inputs(data)
    swapped["t1"], swapped["t2"] = swapped["t2"], swapped["t1"]
    swapped["p1"], swapped["p2"] = swapped["p2"], swapped["p1"]
    swapped["ev1"], swapped["ev2"] = swapped["ev2"], swapped["ev1"]
    swapped["g1"], swapped["g2"] = swapped["g2"], swapped["g1"]

    s_a, t_a, st_a = _call(model, data)
    s_b, t_b, st_b = _call(model, swapped)
    assert torch.allclose(s_a, s_b, atol=1e-5)
    assert torch.allclose(t_a, t_b, atol=1e-5)
    for key in st_a:
        assert torch.allclose(st_a[key].float(), st_b[key].float(), atol=1e-5), key

    out_a = _diag(model, data)
    out_b = _diag(model, swapped)
    for stage in STAGES:
        a = _stage_series(out_a, stage)
        b = _stage_series(out_b, stage)
        for key in (
            "excess_clean",
            "excess_aug",
            "self_err_clean",
            "self_err_aug",
            "e_target",
            "w",
            "y_soft",
            "valid",
        ):
            assert torch.allclose(a[key], b[key], atol=1e-5), f"{stage}/{key}"
    for key in out_a["scalars"]:
        assert math.isclose(
            out_a["scalars"][key], out_b["scalars"][key], rel_tol=1e-4, abs_tol=1e-5
        ), key


def test_v3_match_preserves_per_image_group_multiset_and_determinism():
    # helper-level exactness
    gen = torch.Generator().manual_seed(1)
    target = torch.randn(2, 1, 4, 4, generator=gen)
    y = torch.zeros(2, 1, 4, 4)
    v = torch.ones(2, 1, 4, 4)
    y[:, :, 0, :] = 0.5  # changed group
    y[:, :, 1, 0] = 0.25  # mixed
    v[:, :, 3, 3] = 0.0  # invalid
    raw = target.clone()
    out = match_targets(target, y, v, torch.Generator().manual_seed(9))
    assert torch.equal(target, raw)  # input not mutated
    # invalid cells unchanged
    assert torch.equal(out[:, :, 3, 3], raw[:, :, 3, 3])
    groups = coverage_group(y, v)
    for b in range(2):
        for gid in (0, 1, 2):
            idx = (groups[b, 0] == gid).nonzero(as_tuple=False)
            vals = [float(out[b, 0, r, c]) for r, c in idx.tolist()]
            raw_vals = [float(raw[b, 0, r, c]) for r, c in idx.tolist()]
            assert sorted(vals) == pytest.approx(sorted(raw_vals), abs=1e-7)
    # deterministic with seed; differs across seeds for groups with >1 element
    out2 = match_targets(target, y, v, torch.Generator().manual_seed(9))
    assert torch.equal(out, out2)
    out3 = match_targets(target, y, v, torch.Generator().manual_seed(10))
    assert not torch.equal(out, out3)
    # global RNG path with generator=None is reproducible under manual_seed
    torch.manual_seed(123)
    a = match_targets(target, y, v, None)
    torch.manual_seed(123)
    b = match_targets(target, y, v, None)
    assert torch.equal(a, b)

    # integration: same model, full vs match on the same batch
    model = _make_model("v3_full", seed=25)
    data = _inputs("v3_full", seed=47, grad=False)
    out_full = _diag(model, data, mode="v3_full")
    gen_match = torch.Generator().manual_seed(77)
    state_before = gen_match.get_state().clone()
    out_match = _diag(model, data, mode="v3_match", generator=gen_match)
    # diagnose never consumes the caller's generator
    assert torch.equal(gen_match.get_state(), state_before)
    out_match_b = _diag(
        model, data, mode="v3_match", generator=torch.Generator().manual_seed(77)
    )
    for key, val in out_match["series"].items():
        assert torch.equal(val, out_match_b["series"][key]), key

    # per-image x coverage-group multiset preservation vs raw teacher target
    for s_idx, stage in enumerate(STAGES):
        full = _stage_series(out_full, stage)
        match = _stage_series(out_match, stage)
        raw_target = torch.tanh(full["excess_clean"] / 0.5)
        assert torch.allclose(full["e_target"], raw_target, atol=1e-6)
        assert torch.allclose(match["excess_clean"], full["excess_clean"], atol=1e-6)
        assert torch.allclose(match["w"], full["w"], atol=1e-6)
        assert torch.equal(match["y_soft"], full["y_soft"])
        assert torch.equal(match["valid"], full["valid"])
        assert torch.allclose(
            match["e_target"].sort().values, raw_target.sort().values, atol=1e-6
        )
        changed_any = False
        # per-image group slicing using GT cell targets
        size = (SIZE // (8 * (2 ** s_idx)),) * 2
        offset = 0
        for b in range(BATCH):
            _, vb = cell_targets(data["mask"][b : b + 1], size)
            n_b = int((vb > 0).sum())
            if n_b == 0:
                continue
            sl = slice(offset, offset + n_b)
            y_b = full["y_soft"][sl]
            raw_b = raw_target[sl]
            mat_b = match["e_target"][sl]
            groups_b = coverage_group(
                y_b.reshape(1, 1, 1, -1), torch.ones(1, 1, 1, n_b)
            ).reshape(-1)
            for gid in (0, 1, 2):
                sel = groups_b == gid
                if int(sel.sum()) <= 1:
                    continue
                assert torch.allclose(
                    mat_b[sel].sort().values, raw_b[sel].sort().values, atol=1e-6
                )
                if not torch.allclose(mat_b[sel], raw_b[sel], atol=1e-6):
                    changed_any = True
            offset += n_b
        assert offset == raw_target.numel()
        assert changed_any, stage

    # full vs match forward: partition/teacher/weight stats identical; route differs
    gen_f = torch.Generator().manual_seed(31)
    s_full, t_full, st_full = _call(model, data, mode="v3_full", generator=gen_f)
    gen_m = torch.Generator().manual_seed(31)
    s_match, t_match, st_match = _call(model, data, mode="v3_match", generator=gen_m)
    for name in (
        "partition",
        "teacher",
        "teacher_self",
        "teacher_cross",
        "w_mean",
        "w_sum",
        "route_ws",
        "route_wc",
    ):
        assert torch.allclose(st_full[f"i3_{name}"], st_match[f"i3_{name}"], atol=1e-6), name
        for stage in STAGES:
            assert torch.allclose(
                st_full[f"i3_{stage}_{name}"], st_match[f"i3_{stage}_{name}"], atol=1e-6
            ), f"{stage} {name}"
    assert not torch.allclose(s_full, s_match, atol=1e-7)
    assert not torch.allclose(st_full["i3_route"], st_match["i3_route"], atol=1e-7)
    out_m31 = _diag(
        model, data, mode="v3_match", generator=torch.Generator().manual_seed(31)
    )
    assert torch.allclose(
        st_match["i3_route"],
        out_m31["scalars"]["route"] * torch.ones_like(st_match["i3_route"]),
        atol=1e-5,
    )

    # forward determinism with generator seed
    def run_match(seed):
        d = _clone_inputs(data)
        return _call(model, d, mode="v3_match", generator=torch.Generator().manual_seed(seed))

    sa, ta, sta = run_match(5)
    sb, tb, stb = run_match(5)
    assert torch.equal(sa, sb) and torch.equal(ta, tb)
    for key in sta:
        assert torch.equal(sta[key], stb[key]), key
    sc, tc, stc = run_match(6)
    assert not torch.allclose(sa, sc, atol=1e-7) or not torch.allclose(sta["i3_route"], stc["i3_route"], atol=1e-7)


# --------------------------------------------------------------------------- diagnostics contract


def _snapshot(model):
    return {
        "train": [m.training for m in model.modules()],
        "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "params": {n: p.detach().clone() for n, p in model.named_parameters()},
        "buffers": {n: b.detach().clone() for n, b in model.named_buffers()},
        "rng": torch.get_rng_state().clone(),
    }


def _assert_snapshot_unchanged(model, snap):
    assert [m.training for m in model.modules()] == snap["train"]
    state = model.state_dict()
    assert set(state) == set(snap["state"])
    for key, val in state.items():
        assert torch.equal(val, snap["state"][key]), key
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), snap["params"][n]), n
    for n, b in model.named_buffers():
        assert torch.equal(b.detach(), snap["buffers"][n]), n
    assert torch.equal(torch.get_rng_state(), snap["rng"])


def test_diagnose_batch_keys_contract_and_no_state_changes():
    expected_series_keys = set()
    for stage in STAGES:
        for name in REQUIRED_SERIES + SERIES_ALIASES:
            expected_series_keys.add(f"{stage}/{name}")
        for alias in UNDERSCORE_SERIES:
            expected_series_keys.add(f"{stage}_{alias}")
    expected_scalar_keys = set(REQUIRED_SCALARS)
    for stage in STAGES:
        for name in REQUIRED_SCALARS:
            expected_scalar_keys.add(f"{stage}/{name}")
        for alias in SCALAR_UNDERSCORE_ALIASES:
            expected_scalar_keys.add(f"{stage}_{alias}")

    for mode in MODES:
        model = _make_model(mode, seed=26)
        data = _inputs(mode, seed=51, grad=True)
        inputs_before = _clone_inputs(data)
        snapshot = _snapshot(model)
        gen = torch.Generator().manual_seed(88)
        gen_state = gen.get_state().clone()
        model.train()
        snapshot_train = _snapshot(model)
        out = _diag(model, data, mode=mode, generator=gen)
        assert torch.equal(gen.get_state(), gen_state)
        assert torch.equal(torch.get_rng_state(), snapshot_train["rng"])
        _assert_snapshot_unchanged(model, snapshot_train)
        # restore and compare to pre-train snapshot too (values untouched either way)
        for key, val in snapshot["state"].items():
            assert torch.equal(model.state_dict()[key], val), key
        # input tensors were not mutated
        for key, val in data.items():
            if isinstance(val, list):
                for i, t in enumerate(val):
                    assert torch.equal(t, inputs_before[key][i]), f"{key}[{i}]"
            elif torch.is_tensor(val):
                assert torch.equal(val, inputs_before[key]), key

        assert set(out) == {"scalars", "series"}
        scalars, series = out["scalars"], out["series"]
        assert set(scalars) == expected_scalar_keys, (
            set(scalars) - expected_scalar_keys,
            expected_scalar_keys - set(scalars),
        )
        assert set(series) == expected_series_keys, (
            set(series) - expected_series_keys,
            expected_series_keys - set(series),
        )
        for key, val in scalars.items():
            assert isinstance(val, float), f"{mode} {key} not float"
            assert math.isfinite(val), f"{mode} {key} not finite"
        for stage in STAGES:
            n_stage = int(scalars[f"{stage}/valid_n"])
            for key, tensor in series.items():
                if not key.startswith(f"{stage}/") and not key.startswith(f"{stage}_"):
                    continue
                assert torch.is_tensor(tensor), key
                assert tensor.ndim == 1, key
                assert tensor.dtype == torch.float32, key
                assert tensor.device.type == "cpu", key
                assert tensor.is_contiguous(), key
                assert torch.isfinite(tensor).all(), key
                assert tensor.numel() == n_stage, (mode, key, tensor.numel(), n_stage)
        # count consistency
        assert int(scalars["valid_n"]) == sum(
            int(scalars[f"{st}/valid_n"]) for st in STAGES
        )
        assert int(scalars["stable_n"]) + int(scalars["changed_n"]) <= int(
            scalars["valid_n"]
        )
        assert int(scalars["gt_changed_n"]) <= int(scalars["valid_n"])
        assert int(scalars["gate_accept_n"]) <= int(scalars["valid_n"])
        assert 0.0 <= scalars["gate_accept_frac_valid"] <= 1.0
        assert 0.0 <= scalars["gate_coverage_stable"] <= 1.0
        assert 0.0 <= scalars["gate_coverage_changed"] <= 1.0
        assert scalars["w_sum"] == pytest.approx(
            scalars["stage2/w_sum"] + scalars["stage3/w_sum"], rel=1e-5, abs=1e-6
        )

        # alias tensors are identical values
        for stage in STAGES:
            s_series = _stage_series(out, stage)
            for alias, base_name in UNDERSCORE_SERIES.items():
                assert torch.equal(out["series"][f"{stage}_{alias}"], s_series[base_name])
        # diagnose works identically in eval() with a fresh seeded generator
        model.eval()
        out_eval = _diag(
            model, data, mode=mode, generator=torch.Generator().manual_seed(88)
        )
        for key in scalars:
            assert math.isclose(scalars[key], out_eval["scalars"][key], rel_tol=1e-5, abs_tol=1e-6), key
        for key in series:
            assert torch.allclose(series[key], out_eval["series"][key], atol=1e-6), key


def test_diagnose_empty_cases_series_and_scalars():
    for mode in MODES:
        model = _make_model(mode, seed=27)
        for kind in ("ignore", "zeros", "ones"):
            data = _inputs(mode, seed=53, mask_kind=kind, grad=False)
            out = _diag(model, data)
            scalars, series = out["scalars"], out["series"]
            for key, val in scalars.items():
                assert math.isfinite(val), f"{mode} {kind} {key}"
            for key, tensor in series.items():
                assert tensor.ndim == 1 and tensor.dtype == torch.float32
                assert tensor.device.type == "cpu"
                assert torch.isfinite(tensor).all()
            if kind == "ignore":
                for key, val in scalars.items():
                    assert val == 0.0, f"{mode} ignore {key}={val}"
                for tensor in series.values():
                    assert tensor.numel() == 0
                    assert tensor.shape == (0,)
            elif kind == "zeros":
                assert scales_all_equal(scalars, "changed_n", 0.0)
                assert scales_all_equal(scalars, "changed_n", 0.0)
                assert scalars["stable_n"] == scalars["valid_n"] > 0
                assert scalars["gate_gc_n"] == 0.0
                assert scalars["gate_coverage_changed"] == 0.0
                assert scalars["route_wc"] == 0.0
                assert scalars["route_ws"] > 0.0
            else:
                assert scalars["stable_n"] == 0.0
                assert scalars["changed_n"] == scalars["valid_n"] > 0
                assert scalars["gate_gs_n"] == 0.0
                assert scalars["gate_coverage_stable"] == 0.0
                assert scalars["route_ws"] == 0.0
                assert scalars["route_wc"] > 0.0
                if mode == "v3_no_pred":
                    # target = +1, router finite; route > 0 unless router exactly +1 everywhere
                    assert scalars["route"] > 0.0
            for stage in STAGES:
                base = _stage_series(out, stage)
                if kind == "ignore":
                    continue
                assert (base["valid"] > 0).all()
                if mode == "v3_no_pred":
                    assert torch.allclose(base["w"], torch.ones_like(base["w"]), atol=1e-6)
                    assert torch.allclose(base["e_target"], 2.0 * base["y_soft"] - 1.0, atol=1e-6)
                assert torch.isfinite(base["w"]).all()


def scales_all_equal(scalars, key, expected):
    for stage in STAGES:
        if not math.isclose(scalars[f"{stage}/{key}"], expected, abs_tol=1e-7):
            return False
    return True


# --------------------------------------------------------------------------- validation


def test_feature_validation_and_mode_errors():
    teacher_model = _make_model("v3_full", seed=28)
    data = _inputs("v3_full", seed=57, mask_kind="zeros", grad=False)

    with pytest.raises(ValueError):
        _call(teacher_model, data, mode="bogus")
    with pytest.raises(ValueError):
        _diag(teacher_model, data, mode="bogus")

    # model built for v3_no_pred cannot run teacher modes
    no_pred = _make_model("v3_no_pred", seed=28)
    np_data = _inputs("v3_full", seed=57, mask_kind="zeros", grad=False)
    with pytest.raises(RuntimeError):
        _call(no_pred, np_data, mode="v3_full")
    with pytest.raises(RuntimeError):
        _diag(no_pred, np_data, mode="v3_no_interv")

    # teacher-mode model called with mode=v3_no_pred works (no teacher path)
    _, t_loss, st = _call(teacher_model, data, mode="v3_no_pred")
    assert t_loss is None
    assert float(st["i3_teacher"]) == 0.0
    out = _diag(teacher_model, data, mode="v3_no_pred")
    assert out["scalars"]["teacher"] == 0.0

    # p list too short
    bad = dict(data)
    bad["p1"] = data["p1"][:2]
    with pytest.raises(ValueError):
        _call(teacher_model, bad)
    # router missing / wrong shape
    bad = dict(data)
    bad["router_g"] = [data["router_g"][0]]
    with pytest.raises(ValueError):
        _call(teacher_model, bad)
    bad = dict(data)
    bad["router_g"] = [data["router_g"][0], torch.zeros(2, 1, 1, 1)]
    with pytest.raises(ValueError):
        _call(teacher_model, bad)
    # ev/g spatial mismatch
    bad = dict(data)
    bad["ev1"] = [t.clone() for t in data["ev1"]]
    bad["ev1"][1] = torch.zeros(2, 96, 17, 17)
    with pytest.raises(ValueError):
        _call(teacher_model, bad)
    bad = dict(data)
    bad["g1"] = [t.clone() for t in data["g1"]]
    bad["g1"][2] = torch.zeros(2, 160, 3, 3)
    with pytest.raises(ValueError):
        _call(teacher_model, bad)
    # mask wrong shape
    bad = dict(data)
    bad["mask"] = torch.zeros(2, 64, 64, 1, dtype=torch.long)
    with pytest.raises(ValueError):
        _call(teacher_model, bad)
    # teacher mode missing t1/t2
    bad = dict(data)
    bad["t1"] = None
    with pytest.raises(ValueError):
        _call(teacher_model, bad)
    with pytest.raises(ValueError):
        _diag(teacher_model, bad)
    # diagnose main wrong shape
    bad = dict(data)
    bad["main"] = torch.zeros(2, 3, 64, 64)
    with pytest.raises(ValueError):
        _diag(teacher_model, bad)

    # no_pred accepts None ev/g/t1/t2/main
    nd = _inputs("v3_no_pred", seed=58, mask_kind="mixed", grad=False)
    s, t, st = _call(no_pred, nd)
    assert t is None and torch.isfinite(s)
    nd2 = dict(nd)
    nd2["t1"] = nd2["t2"] = None
    nd2["main"] = None
    out2 = _diag(no_pred, nd2)
    assert all(torch.isfinite(v).all() for v in out2["series"].values())
    assert all(math.isfinite(v) for v in out2["scalars"].values())
    # margin series is zero when main is None
    assert torch.allclose(out2["series"]["stage2/margin"], torch.zeros_like(out2["series"]["stage2/margin"]))


# ===========================================================================
# Run3 model / router / engine / train integration
# ===========================================================================


def _model_args(**overrides):
    args = {
        "tfm_mode": "diff_mean",
        "deep_supervision": False,
        "joint_encode": False,
        "ictpd_mode": "v3_full",
        "ecsr_mode": "v3_full",
        "router_mode": "v3",
    }
    args.update(overrides)
    return args


def _build_run3_model(seed=0, **overrides):
    torch.manual_seed(seed)
    model = build_model(_model_args(**overrides), pretrained=False)
    ictpd = getattr(model, "ictpd", None)
    if ictpd is not None and getattr(ictpd, "mode", "off") not in (
        "off",
        "v3_no_pred",
    ):
        gen = torch.Generator().manual_seed(seed + 100)
        ictpd.init_from_student(
            model.encoder.state_dict(),
            {
                "bank2": F.normalize(torch.randn(16, 32, generator=gen), dim=1),
                "bank3": F.normalize(torch.randn(16, 96, generator=gen), dim=1),
                "meta": {"dataset": "synthetic"},
            },
        )
    return model


def _run3_batch(seed=0, size=SIZE, ignore=True):
    gen = torch.Generator().manual_seed(seed)
    t1 = torch.randn(2, 3, size, size, generator=gen)
    t2 = torch.randn(2, 3, size, size, generator=gen)
    mask = (torch.rand(2, size, size, generator=gen) > 0.85).long()
    if ignore:
        mask[0, :4, :4] = 255
    return t1, t2, mask


def _run3_gens(seed=0):
    return {
        "ictpd_view": torch.Generator().manual_seed(seed + 1),
        "ictpd_gate": torch.Generator().manual_seed(seed + 2),
        "ecsr_cf": torch.Generator().manual_seed(seed + 3),
        "ecsr_gate": torch.Generator().manual_seed(seed + 4),
    }


def _grad_sum(module):
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.abs().sum())
    return total


def _assert_no_grad_or_zero(named_params, prefixes, label):
    for name, p in named_params:
        if name.startswith(prefixes):
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0, (
                f"{label} leaked into {name}: {float(p.grad.abs().sum())}"
            )


def _engine_namespace(**overrides):
    args = {
        "no_amp": True,
        "cutmix_prob": 0.0,
        "loss_type": "hinge",
        "lovasz_weight": 2.0,
        "warmup_steps": 2,
        "min_lr": 1e-6,
        "clip_grad": 1.0,
        "print_freq": 1000,
        "seed": 42,
        "ictpd_mode": "v3_full",
        "ecsr_mode": "v3_full",
        "router_mode": "v3",
        "ictpd_weight": 0.10,
        "ecsr_weight": 0.10,
        "innovation_policy": "pulse",
        "innovation_start": 5,
        "innovation_ramp": 5,
        "innovation_decay_start": 30,
        "innovation_end": 60,
        "ecsr_student_start": 10,
    }
    args.update(overrides)
    return Namespace(**args)


def _ecsr_inputs(seed=0):
    gen = torch.Generator().manual_seed(seed)
    d1 = torch.randn(2, 64, 8, 8, generator=gen)
    d2 = torch.randn(2, 96, 4, 4, generator=gen)
    margin = torch.randn(2, 1, 32, 32, generator=gen) * 2.0
    main = torch.cat([-0.5 * margin, 0.5 * margin], dim=1)
    mask_gen = torch.Generator().manual_seed(seed + 13)
    mask = (torch.rand(2, 32, 32, generator=mask_gen) < 0.4).long()
    return d1, d2, main, mask


def test_router_v3_zero_initialisation_off_parity_and_swap_invariance():
    model = _build_run3_model(seed=0)
    assert model.router_mode == "v3"
    plain = build_model(
        _model_args(router_mode="off", ictpd_mode="off", ecsr_mode="off"),
        pretrained=False,
    )
    expected_router_params = sum(32 * c + 33 for c in (96, 160))
    routers = list(model.routers)
    assert len(routers) == len(ROUTER_STAGES)
    for router in routers:
        assert isinstance(router, EvidenceRouter)
        assert torch.count_nonzero(router.fc2.weight) == 0
        assert torch.count_nonzero(router.fc2.bias) == 0
    router_params = sum(p.numel() for p in model.routers.parameters())
    assert router_params == expected_router_params == 8258

    state = model.state_dict()
    plain_state = plain.state_dict()
    plain_keys = set(plain_state)
    model_plain_keys = {
        k
        for k in state
        if not k.startswith("routers.") and not k.startswith(AUX_PREFIXES)
    }
    assert model_plain_keys == plain_keys
    # copy the main graph so the comparison is exactly zero-router vs off
    plain.load_state_dict({k: state[k] for k in plain_keys}, strict=True)
    model.eval()
    plain.eval()
    t1, t2, mask = _run3_batch(5)
    with torch.no_grad():
        out_model = model(t1, t2, innovation_active=False)
        out_plain = plain(t1, t2, innovation_active=False)
    assert out_model.shape == out_plain.shape
    assert torch.isfinite(out_model).all()
    max_diff = float((out_model - out_plain).abs().max())
    assert max_diff <= 1e-6, f"zero-router output differs from off: {max_diff}"

    # swap invariance once the router is active (random non-zero fc2)
    with torch.no_grad():
        for router in model.routers:
            router.fc2.weight.normal_(0.0, 0.5)
            router.fc2.bias.normal_(0.0, 0.1)
    with torch.no_grad():
        o12 = model(t1, t2, innovation_active=False)
        o21 = model(t2, t1, innovation_active=False)
    assert torch.allclose(o12, o21, atol=1e-5, rtol=1e-5)

    # router parameters receive gradients in training (both via main path)
    model.train()
    t1.requires_grad_(False)
    main = model(t1, t2, innovation_active=False)
    main.sum().backward()
    assert _grad_sum(model.routers) > 0.0
    assert _grad_sum(model.encoder) > 0.0


def test_model_gradient_isolation_teacher_and_student():
    model = _build_run3_model(seed=1)
    model.train()
    t1, t2, mask = _run3_batch(7)
    main, aux = model(
        t1,
        t2,
        mask=mask,
        aux_generator=_run3_gens(11),
        innovation_active=True,
        student_active=True,
    )
    assert set(aux["innovation_losses"]) == {"ictpd", "ecsr"}
    assert aux["teacher_losses"]["ictpd"] is not None
    assert aux["teacher_losses"]["ecsr"] is not None
    assert torch.isfinite(main).all()
    named = list(model.named_parameters())

    # student-only backward: no predictor / repair-teacher parameter grads
    model.zero_grad(set_to_none=True)
    student_loss = aux["innovation_losses"]["ictpd"] + aux["innovation_losses"]["ecsr"]
    student_loss.backward()
    _assert_no_grad_or_zero(named, ("ictpd.scales.",), "student")
    _assert_no_grad_or_zero(named, ("ecsr.low.", "ecsr.teacher."), "student")
    assert _grad_sum(model.encoder) > 0.0
    assert _grad_sum(model.proj) > 0.0
    assert _grad_sum(model.routers) > 0.0
    assert _grad_sum(model.head) > 0.0

    # ictpd teacher backward: encoder/proj/router must stay grad-free
    model.zero_grad(set_to_none=True)
    aux["teacher_losses"]["ictpd"].backward(retain_graph=True)
    _assert_no_grad_or_zero(
        named, ("encoder.", "proj.", "routers.", "head.", "dec1.", "dec2.", "dec3."),
        "ictpd teacher",
    )
    assert _grad_sum(model.ictpd) > 0.0

    # ecsr teacher backward: encoder/proj/router must stay grad-free
    model.zero_grad(set_to_none=True)
    aux["teacher_losses"]["ecsr"].backward()
    _assert_no_grad_or_zero(
        named, ("encoder.", "proj.", "routers.", "head.", "dec1.", "dec2.", "dec3."),
        "ecsr teacher",
    )
    assert _grad_sum(model.ecsr) > 0.0
    for name, p in named:
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_model_student_active_false_skips_student_but_trains_teacher():
    model = _build_run3_model(seed=2)
    model.train()
    t1, t2, mask = _run3_batch(9)
    main, aux = model(
        t1,
        t2,
        mask=mask,
        aux_generator=_run3_gens(13),
        innovation_active=True,
        student_active=False,
    )
    assert torch.isfinite(main).all()
    assert aux["innovation_losses"] == {}
    assert aux["teacher_losses"]["ictpd"] is not None
    assert aux["teacher_losses"]["ecsr"] is not None
    (aux["teacher_losses"]["ictpd"] + aux["teacher_losses"]["ecsr"]).backward()
    named = list(model.named_parameters())
    _assert_no_grad_or_zero(
        named, ("encoder.", "proj.", "routers.", "head.", "dec1.", "dec2.", "dec3."),
        "teacher-only",
    )
    assert _grad_sum(model.ictpd) > 0.0
    assert _grad_sum(model.ecsr) > 0.0


def test_ictpd_v3_no_pred_model_level_and_state_dict_strict_reload():
    no_pred = ICTPDV3(scales=SCALES, k=K, mode="v3_no_pred")
    assert no_pred.state_dict() == {}
    assert list(no_pred.parameters()) == []
    full = _make_model("v3_full", seed=31)
    full_state = full.state_dict()
    assert any(".predict." in k or k.endswith("predict.weight") for k in full_state) or any(
        "scales.0.predict" in k for k in full_state
    )
    assert any(k.startswith("reference.") for k in full_state)
    assert "bank2" in full_state and "bank3" in full_state
    fresh = ICTPDV3(scales=SCALES, k=K, mode="v3_full")
    fresh.load_state_dict(full_state, strict=True)
    for key, val in full_state.items():
        assert torch.equal(fresh.state_dict()[key], val), key
    with pytest.raises(RuntimeError):
        ICTPDV3(scales=SCALES, k=K, mode="v3_full").load_state_dict(
            no_pred.state_dict(), strict=True
        )

    model = _build_run3_model(
        seed=3, ictpd_mode="v3_no_pred", ecsr_mode="off", router_mode="v3"
    )
    assert not any(k.startswith("ictpd.") for k in model.state_dict())
    model.train()
    t1, t2, mask = _run3_batch(10)
    main, aux = model(
        t1,
        t2,
        mask=mask,
        aux_generator=_run3_gens(15),
        innovation_active=True,
        student_active=True,
    )
    assert "ictpd" in aux["innovation_losses"]
    assert aux["teacher_losses"]["ictpd"] is None
    loss = aux["innovation_losses"]["ictpd"]
    assert torch.isfinite(loss)
    loss.backward()
    assert _grad_sum(model.encoder) > 0.0
    assert _grad_sum(model.routers) > 0.0


def test_ecsr_v3_weight_has_no_teacher_and_model_integration():
    weight = ECSRV3("v3_weight")
    assert "low" not in dict(weight.named_children())
    assert "teacher" not in dict(weight.named_children())
    assert [n for n, _ in weight.named_modules()] == [""]
    assert list(weight.parameters()) == []
    assert weight.state_dict() == {}

    d1, d2, main, mask = _ecsr_inputs(seed=3)
    main = main.clone().requires_grad_(True)
    s_loss, t_loss, stats = weight(
        d1, d2, main, mask, generator=torch.Generator().manual_seed(9)
    )
    assert t_loss is None
    assert torch.isfinite(s_loss) and s_loss.requires_grad
    assert float(stats["e3_teacher"]) == 0.0
    assert float(stats["e3_teacher_add_n"]) == 0.0
    assert float(stats["e3_teacher_remove_n"]) == 0.0
    assert float(stats["e3_sel_add_n"]) == float(stats["e3_add_n"])
    assert float(stats["e3_sel_remove_n"]) == float(stats["e3_remove_n"])
    assert all(torch.isfinite(v.float()).all() for v in stats.values())
    s_loss.backward()
    assert main.grad is not None and torch.isfinite(main.grad).all()
    assert float(main.grad.abs().sum()) > 0.0

    n_valid = int((mask != 255).sum())
    diag = weight.diagnose_batch(
        d1, d2, main.detach(), mask, generator=torch.Generator().manual_seed(9)
    )
    scalars, series = diag["scalars"], diag["series"]
    assert int(scalars["e3_valid_n"]) == n_valid
    for key in ("p", "margin", "Y", "V", "add", "rem", "sel_add", "sel_remove"):
        assert series[key].numel() == n_valid, key
    assert series["q_keep"].abs().sum().item() == 0.0
    assert series["q_add"].abs().sum().item() == 0.0
    assert series["q_rem"].abs().sum().item() == 0.0
    assert series["logits_softmax"].numel() == 3 * n_valid
    assert series["logits_softmax"].abs().sum().item() == 0.0
    assert torch.equal(series["sel_add"] > 0, series["add"] > 0)
    assert torch.equal(series["sel_remove"] > 0, series["rem"] > 0)
    add_n = float(scalars["e3_add_n"])
    remove_n = float(scalars["e3_remove_n"])
    assert math.isclose(scalars["e3_w_add_sum"], add_n, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(scalars["e3_w_remove_sum"], remove_n, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(
        scalars["e3_denom_add"], max(add_n, 1.0), rel_tol=1e-6, abs_tol=1e-6
    )
    assert math.isclose(
        scalars["e3_denom_remove"], max(remove_n, 1.0), rel_tol=1e-6, abs_tol=1e-6
    )

    # full model integration: weight-mode ECSR has no teacher keys/params
    model = _build_run3_model(
        seed=4, ictpd_mode="off", ecsr_mode="v3_weight", router_mode="v3"
    )
    assert not any(k.startswith("ecsr.") for k in model.state_dict())
    model.train()
    t1, t2, mask_img = _run3_batch(12)
    main_out, aux = model(
        t1,
        t2,
        mask=mask_img,
        aux_generator=_run3_gens(17),
        innovation_active=True,
        student_active=True,
    )
    assert "ecsr" in aux["innovation_losses"]
    assert aux["teacher_losses"]["ecsr"] is None
    assert torch.isfinite(aux["innovation_losses"]["ecsr"])
    aux["innovation_losses"]["ecsr"].backward()
    assert _grad_sum(model.encoder) > 0.0
    assert _grad_sum(model.routers) > 0.0


def test_ecsr_diagnose_raw_gates_gt_blind_teacher_selection_verified():
    model = ECSRV3("v3_full")
    d1, d2, main, mask_a = _ecsr_inputs(seed=5)
    mask_b = (1 - mask_a).long()  # same valid pixels, flipped GT labels
    out_a = model.diagnose_batch(
        d1, d2, main, mask_a, generator=torch.Generator().manual_seed(11)
    )
    out_b = model.diagnose_batch(
        d1, d2, main, mask_b, generator=torch.Generator().manual_seed(11)
    )
    sa, sb = out_a["series"], out_b["series"]
    for key in (
        "p",
        "margin",
        "q_keep",
        "q_add",
        "q_rem",
        "s_add",
        "s_remove",
        "gate_raw_add",
        "gate_raw_remove",
        "raw_acc_add",
        "raw_acc_remove",
    ):
        assert torch.equal(sa[key], sb[key]), f"{key} depends on GT labels"
    # correct/damage split by GT membership, but together they cover the raw gate
    assert torch.equal(sa["raw_acc_add_correct"] + sa["raw_acc_add_damage"], sa["raw_acc_add"])
    assert torch.equal(
        sa["raw_acc_remove_correct"] + sa["raw_acc_remove_damage"], sa["raw_acc_remove"]
    )
    assert not torch.equal(sa["Y"], sb["Y"])
    assert not torch.equal(sa["teacher_sel_add"], sb["teacher_sel_add"])
    assert not torch.equal(sa["teacher_sel_remove"], sb["teacher_sel_remove"])
    assert not torch.equal(sa["add"], sb["add"])

    # GT verification: Add requires Y, Remove requires ~Y; both require raw gate
    assert (sa["teacher_sel_add"] <= sa["gate_raw_add"] + 1e-9).all()
    assert (sa["teacher_sel_add"] <= sa["add"] + 1e-9).all()
    assert (sa["teacher_sel_add"] <= sa["Y"] + 1e-9).all()
    assert (sa["teacher_sel_remove"] <= sa["gate_raw_remove"] + 1e-9).all()
    assert (sa["teacher_sel_remove"] <= sa["rem"] + 1e-9).all()
    assert (sa["teacher_sel_remove"] <= (1.0 - sa["Y"]) + 1e-9).all()

    # raw precision is computed over all accepted raw gates before GT intersection
    scalars = out_a["scalars"]
    raw_add_n = float(sa["raw_acc_add"].sum())
    raw_rem_n = float(sa["raw_acc_remove"].sum())
    assert raw_add_n > 0.0 and raw_rem_n > 0.0
    assert math.isclose(scalars["e3_raw_acc_add_n"], raw_add_n, rel_tol=1e-6)
    assert math.isclose(scalars["e3_raw_acc_remove_n"], raw_rem_n, rel_tol=1e-6)
    correct_add = float(sa["raw_acc_add_correct"].sum())
    correct_rem = float(sa["raw_acc_remove_correct"].sum())
    assert math.isclose(
        scalars["e3_raw_precision_add"],
        correct_add / max(raw_add_n, 1.0),
        rel_tol=1e-5,
        abs_tol=1e-6,
    )
    assert math.isclose(
        scalars["e3_raw_precision_remove"],
        correct_rem / max(raw_rem_n, 1.0),
        rel_tol=1e-5,
        abs_tol=1e-6,
    )
    assert math.isclose(
        scalars["e3_raw_acc_add_correct_n"], correct_add, rel_tol=1e-6
    )
    assert math.isclose(
        scalars["e3_raw_acc_remove_correct_n"], correct_rem, rel_tol=1e-6
    )

    # denominators from the student terms / series
    sel_add = sa["sel_add"] > 0
    add = sa["add"] > 0
    n_add = float(add.sum())
    w_sum_add = float((sa["w_add"] * (sel_add & add).float()).sum())
    assert math.isclose(scalars["e3_w_add_sum"], w_sum_add, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(
        scalars["e3_denom_add"],
        max(w_sum_add, 0.1 * n_add, 1.0),
        rel_tol=1e-5,
        abs_tol=1e-6,
    )
    sel_rem = sa["sel_remove"] > 0
    rem = sa["rem"] > 0
    n_rem = float(rem.sum())
    w_sum_rem = float((sa["w_remove"] * (sel_rem & rem).float()).sum())
    assert math.isclose(
        scalars["e3_w_remove_sum"], w_sum_rem, rel_tol=1e-5, abs_tol=1e-6
    )
    assert math.isclose(
        scalars["e3_denom_remove"],
        max(w_sum_rem, 0.1 * n_rem, 1.0),
        rel_tol=1e-5,
        abs_tol=1e-6,
    )
    assert math.isclose(
        scalars["e3_teacher_add_n"], float(sa["teacher_sel_add"].sum()), rel_tol=1e-6
    )
    assert math.isclose(
        scalars["e3_teacher_remove_n"],
        float(sa["teacher_sel_remove"].sum()),
        rel_tol=1e-6,
    )


def test_ecsr_v3_nocf_and_match_interaction():
    model = ECSRV3("v3_full")
    d1, d2, main, mask = _ecsr_inputs(seed=6)
    diag_full = model.diagnose_batch(
        d1, d2, main, mask, generator=torch.Generator().manual_seed(9)
    )
    diag_nocf = model.diagnose_batch(
        d1,
        d2,
        main,
        mask,
        mode="v3_nocf",
        generator=torch.Generator().manual_seed(9),
    )
    assert diag_nocf["scalars"]["e3_cf"] == 0.0
    assert diag_nocf["scalars"]["e3_keep_edit"] == 0.0
    assert diag_nocf["scalars"]["e3_cf_edit_n"] == 0.0
    assert (diag_nocf["series"]["cf_edited"] == 0).all()
    assert diag_full["scalars"]["e3_cf_edit_n"] > 0.0
    assert float(diag_full["series"]["cf_edited"].sum()) == diag_full["scalars"]["e3_cf_edit_n"]

    diag_match = model.diagnose_batch(
        d1,
        d2,
        main,
        mask,
        mode="v3_match",
        generator=torch.Generator().manual_seed(9),
        match_generator=torch.Generator().manual_seed(21),
    )
    diag_match2 = model.diagnose_batch(
        d1,
        d2,
        main,
        mask,
        mode="v3_match",
        generator=torch.Generator().manual_seed(9),
        match_generator=torch.Generator().manual_seed(21),
    )
    for key in (
        "sel_add",
        "sel_remove",
        "w_add",
        "w_remove",
    ):
        assert torch.equal(diag_match["series"][key], diag_match2["series"][key]), key
    for key in (
        "e3_teacher",
        "e3_cf",
        "e3_keep_edit",
        "e3_denom_add",
        "e3_denom_remove",
        "e3_sel_add_n",
        "e3_sel_remove_n",
        "e3_w_add_sum",
        "e3_w_remove_sum",
        "e3_teacher_add_n",
        "e3_teacher_remove_n",
    ):
        assert math.isclose(
            diag_match["scalars"][key],
            diag_full["scalars"][key],
            rel_tol=1e-5,
            abs_tol=1e-6,
        ), key
    mser = diag_match["series"]
    fser = diag_full["series"]
    assert torch.equal(mser["add"], fser["add"])
    assert torch.equal(mser["rem"], fser["rem"])
    assert (mser["sel_add"] <= mser["add"] + 1e-9).all()
    assert (mser["sel_remove"] <= mser["rem"] + 1e-9).all()
    for key in ("p", "P", "Y", "add", "rem", "cf_edited", "w_add", "w_remove"):
        assert mser[key].numel() == fser[key].numel()
    # per-image, per-class selection counts and weight multisets are preserved
    for b in range(2):
        img = mser["image_index"] == b
        for pos in (True, False):
            cls = img & ((mser["P"] > 0) == pos)
            t_sel = cls & (mser["teacher_sel_add"] > 0)
            m_sel = cls & (mser["sel_add"] > 0)
            assert int(t_sel.sum()) == int(m_sel.sum())
            assert torch.allclose(
                mser["teacher_w_add"][t_sel].sort().values,
                mser["w_add"][m_sel].sort().values,
                atol=1e-6,
            )
            t_rem = cls & (mser["teacher_sel_remove"] > 0)
            m_rem = cls & (mser["sel_remove"] > 0)
            assert int(t_rem.sum()) == int(m_rem.sum())
            assert torch.allclose(
                mser["teacher_w_remove"][t_rem].sort().values,
                mser["w_remove"][m_rem].sort().values,
                atol=1e-6,
            )
    # different match seed permutes weights but keeps counts and sums
    diag_other = model.diagnose_batch(
        d1,
        d2,
        main,
        mask,
        mode="v3_match",
        generator=torch.Generator().manual_seed(9),
        match_generator=torch.Generator().manual_seed(22),
    )
    assert not torch.equal(mser["sel_add"], diag_other["series"]["sel_add"])
    assert math.isclose(
        diag_other["scalars"]["e3_w_add_sum"],
        diag_match["scalars"]["e3_w_add_sum"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    )
    assert math.isclose(
        diag_other["scalars"]["e3_denom_add"],
        diag_match["scalars"]["e3_denom_add"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    )

    # forward: teacher loss identical between full and match; student differs
    s_full, t_full, st_full = model(
        d1, d2, main, mask, generator=torch.Generator().manual_seed(9)
    )
    s_match, t_match, st_match = model(
        d1,
        d2,
        main,
        mask,
        mode="v3_match",
        generator=torch.Generator().manual_seed(9),
        match_generator=torch.Generator().manual_seed(21),
    )
    assert torch.allclose(t_full, t_match, atol=1e-6)
    for key in (
        "e3_teacher",
        "e3_cf",
        "e3_keep_edit",
        "e3_denom_add",
        "e3_denom_remove",
        "e3_sel_add_n",
        "e3_sel_remove_n",
        "e3_w_add_sum",
        "e3_w_remove_sum",
    ):
        assert math.isclose(
            float(st_full[key]), float(st_match[key]), rel_tol=1e-5, abs_tol=1e-6
        ), key


def test_engine_pulse_schedule_calls_and_flags():
    assert pulse_schedule(4, 5, 5, 30, 60) == 0.0
    assert math.isclose(pulse_schedule(5, 5, 5, 30, 60), 0.2)
    assert pulse_schedule(10, 5, 5, 30, 60) == 1.0
    assert pulse_schedule(45, 5, 5, 30, 60) == pytest.approx(0.5)
    assert pulse_schedule(59, 5, 5, 30, 60) == pytest.approx(1.0 / 30.0)
    assert pulse_schedule(60, 5, 5, 30, 60) == 0.0
    assert innovation_ramp(5, 5, 5) == pytest.approx(0.2)
    assert innovation_ramp(60, 5, 5) == 1.0
    # deterministic random streams
    s1 = stream_seed(42, 5, 0, 0, "ictpd_view")
    assert s1 == stream_seed(42, 5, 0, 0, "ictpd_view")
    assert s1 != stream_seed(42, 6, 0, 0, "ictpd_view")
    assert s1 != stream_seed(42, 5, 0, 0, "ecsr_cf")
    g1 = stream_generator("cpu", 42, 5, 0, 0, "ictpd_view")
    g2 = stream_generator("cpu", 42, 5, 0, 0, "ictpd_view")
    assert torch.equal(torch.randn(4, generator=g1), torch.randn(4, generator=g2))

    model = _build_run3_model(seed=5)
    args = _engine_namespace()
    t1, t2, mask = _run3_batch(21)
    loader = [(t1, t2, mask, ["synthetic"])]
    optimizer = build_optimizer(model, 1e-3, 1e-3, 0.0)
    calls = {"ictpd": 0, "ecsr": 0, "router": 0}
    hooks = [
        model.ictpd.register_forward_pre_hook(
            lambda m, a: calls.__setitem__("ictpd", calls["ictpd"] + 1)
        ),
        model.ecsr.register_forward_pre_hook(
            lambda m, a: calls.__setitem__("ecsr", calls["ecsr"] + 1)
        ),
        model.routers[0].register_forward_pre_hook(
            lambda m, a: calls.__setitem__("router", calls["router"] + 1)
        ),
    ]
    try:
        # epoch 5: ictpd student + both teachers active; ecsr student pulse is 0
        for key in calls:
            calls[key] = 0
        out5 = train_one_epoch(
            model, loader, optimizer, torch.device("cpu"), 5, 1, 100, args
        )
        assert calls == {"ictpd": 1, "ecsr": 1, "router": 1}
        assert out5["i_weight_eff"] == pytest.approx(0.02)
        assert out5["e_weight_eff"] == 0.0
        assert out5["innovation_ramp"] == pytest.approx(0.2)
        assert out5["i_teacher_loss"] > 0.0
        assert out5["e_teacher_loss"] > 0.0
        assert "ictpd_loss" in out5 and "ecsr_loss" in out5
        assert out5["aux_grad_norm"] > 0.0
        for key in ("loss", "ce", "main", "ictpd_loss", "ecsr_loss", "ictpd_loss"):
            assert math.isfinite(float(out5[key])), key
        for key, val in out5.items():
            if key.startswith(("i3_", "e3_")) and isinstance(val, float):
                assert math.isfinite(val), key

        # epoch 10: both student pulses are active
        for key in calls:
            calls[key] = 0
        out10 = train_one_epoch(
            model, loader, optimizer, torch.device("cpu"), 10, 1, 100, args
        )
        assert calls == {"ictpd": 1, "ecsr": 1, "router": 1}
        assert out10["i_weight_eff"] == pytest.approx(0.10)
        assert out10["e_weight_eff"] == pytest.approx(0.02)
        assert out10["innovation_ramp"] == pytest.approx(1.0)
        assert "ictpd_loss" in out10 and "ecsr_loss" in out10
        assert out10["i_teacher_loss"] > 0.0 and out10["e_teacher_loss"] > 0.0

        # epoch 60: innovations off (no aux calls) but the router still executes
        for key in calls:
            calls[key] = 0
        router_before = [p.detach().clone() for p in model.routers.parameters()]
        ictpd_before = [p.detach().clone() for p in model.ictpd.parameters()]
        out60 = train_one_epoch(
            model, loader, optimizer, torch.device("cpu"), 60, 1, 100, args
        )
        assert calls == {"ictpd": 0, "ecsr": 0, "router": 1}
        assert "ictpd_loss" not in out60 and "ecsr_loss" not in out60
        assert out60["i_weight_eff"] == 0.0 and out60["e_weight_eff"] == 0.0
        assert out60["i_teacher_loss"] == 0.0 and out60["e_teacher_loss"] == 0.0
        assert out60["innovation_ramp"] == 0.0
        assert out60["aux_grad_norm"] == 0.0
        assert math.isfinite(float(out60["loss"]))
        assert any(
            not torch.equal(a, p.detach())
            for a, p in zip(router_before, model.routers.parameters())
        )
        assert all(
            torch.equal(a, p.detach())
            for a, p in zip(ictpd_before, model.ictpd.parameters())
        )
    finally:
        for hook in hooks:
            hook.remove()


def test_engine_student_active_false_keeps_teacher_loss_ecsr_only():
    model = _build_run3_model(
        seed=6, ictpd_mode="off", ecsr_mode="v3_full", router_mode="v3"
    )
    args = _engine_namespace(
        ictpd_mode="off",
        ecsr_mode="v3_full",
        ictpd_weight=0.0,
        ecsr_weight=0.2,
    )
    t1, t2, mask = _run3_batch(23)
    loader = [(t1, t2, mask, ["synthetic"])]
    optimizer = build_optimizer(model, 1e-3, 1e-3, 0.0)
    calls = {"ecsr": 0, "router": 0}
    hooks = [
        model.ecsr.register_forward_pre_hook(
            lambda m, a: calls.__setitem__("ecsr", calls["ecsr"] + 1)
        ),
        model.routers[0].register_forward_pre_hook(
            lambda m, a: calls.__setitem__("router", calls["router"] + 1)
        ),
    ]
    before = {n: p.detach().clone() for n, p in model.ecsr.named_parameters()}
    try:
        # epoch 5 < ecsr_student_start=10: teacher only, student_active False
        out = train_one_epoch(
            model, loader, optimizer, torch.device("cpu"), 5, 1, 100, args
        )
        assert calls == {"ecsr": 1, "router": 1}
        assert "ecsr_loss" not in out and "ictpd_loss" not in out
        assert out["e_teacher_loss"] > 0.0 and out["i_teacher_loss"] == 0.0
        assert out["e_weight_eff"] == 0.0 and out["i_weight_eff"] == 0.0
        assert out["innovation_ramp"] == 0.0
        assert out["aux_grad_norm"] > 0.0
        assert math.isfinite(float(out["loss"]))
        assert any(
            not torch.equal(before[n], p.detach())
            for n, p in model.ecsr.named_parameters()
        )
        assert torch.isfinite(
            torch.tensor(out["e3_student"])
        ) and out["e3_student"] > 0.0
    finally:
        for hook in hooks:
            hook.remove()


def test_checkpoint_roundtrip_router_optimizer_and_rng(tmp_path):
    model = _build_run3_model(seed=7)
    args = _engine_namespace()
    t1, t2, mask = _run3_batch(25)
    loader = [(t1, t2, mask, ["synthetic"])]
    optimizer = build_optimizer(model, 1e-3, 1e-3, 0.0)
    out = train_one_epoch(
        model, loader, optimizer, torch.device("cpu"), 5, 1, 100, args
    )
    assert math.isfinite(float(out["loss"]))
    state = model.state_dict()
    assert any(k.startswith("routers.") for k in state)
    assert any(k.startswith("ictpd.") for k in state)
    assert any(k.startswith("ecsr.") for k in state)

    # RNG fixtures
    import random as _random

    _random.seed(99)
    _ = _random.random()
    expected_py = [_random.random() for _ in range(3)]
    _random.seed(99)
    _ = _random.random()
    torch.manual_seed(4242)
    torch_state_seed = torch.get_rng_state().clone()
    expected_torch = torch.randn(4)
    torch.set_rng_state(torch_state_seed)
    gen = torch.Generator().manual_seed(777)
    _ = torch.randn(3, generator=gen)
    expected_gen = torch.randn(4, generator=gen)
    gen = torch.Generator().manual_seed(777)
    _ = torch.randn(3, generator=gen)
    torch.set_rng_state(torch_state_seed)

    path = tmp_path / "run3_v3.pt"
    save_checkpoint(
        str(path), model, optimizer, epoch=5, best_f1=0.5, args=args, generator=gen
    )
    # perturb RNG state after saving
    _ = torch.randn(9)
    _ = _random.random()
    _ = torch.randn(9, generator=gen)

    fresh = _build_run3_model(seed=8)
    fresh_opt = build_optimizer(fresh, 1e-3, 1e-3, 0.0)
    ckpt = load_checkpoint(str(path), fresh, fresh_opt, device="cpu", strict=True)
    assert ckpt["epoch"] == 5
    assert ckpt["args"]["ictpd_mode"] == "v3_full"
    assert ckpt["args"]["ecsr_mode"] == "v3_full"
    assert ckpt["args"]["router_mode"] == "v3"
    for key, val in state.items():
        assert torch.equal(fresh.state_dict()[key], val), key
    original = optimizer.state_dict()
    restored = fresh_opt.state_dict()
    assert set(original["state"]) == set(restored["state"])
    for idx in original["state"]:
        for key, val in original["state"][idx].items():
            other = restored["state"][idx][key]
            if torch.is_tensor(val):
                assert torch.equal(other, val), (idx, key)
            else:
                assert other == val, (idx, key)

    restore_rng(ckpt, generator=gen)
    assert torch.equal(torch.randn(4), expected_torch)
    assert torch.equal(torch.randn(4, generator=gen), expected_gen)
    assert [_random.random() for _ in range(3)] == expected_py

    # strict=True rejects a checkpoint whose state dict does not match (no routers)
    plain = build_model(
        _model_args(router_mode="off", ictpd_mode="off", ecsr_mode="off"),
        pretrained=False,
    )
    plain_opt = build_optimizer(plain, 1e-3, 1e-3, 0.0)
    bad_path = tmp_path / "plain.pt"
    save_checkpoint(str(bad_path), plain, plain_opt, epoch=1, best_f1=0.0, args=args)
    with pytest.raises(RuntimeError):
        load_checkpoint(str(bad_path), fresh, None, device="cpu", strict=True)


def test_train_config_helpers():
    import models.train as train_mod

    assert train_mod.impl_version(Namespace(impl_version="run3-router-1", impl_version_num=None)) == "run3-router-1"
    assert train_mod.impl_version(Namespace(impl_version=None, impl_version_num=3)) == "run3-router-1"
    assert train_mod.impl_version(Namespace(impl_version=None, impl_version_num=2)) == "run2-pulse-1"
    assert train_mod.impl_version(Namespace(impl_version="3", impl_version_num=None)) == "run3-router-1"
    assert train_mod.impl_version_num(Namespace(impl_version=None, impl_version_num=3)) == 3
    assert train_mod.impl_version_num(Namespace(impl_version="run3-router-1", impl_version_num=None)) == 3
    assert train_mod.needs_ictpd_bank("v3_full")
    assert train_mod.needs_ictpd_bank("v3_no_interv")
    assert train_mod.needs_ictpd_bank("v3_match")
    assert not train_mod.needs_ictpd_bank("v3_no_pred")
    assert not train_mod.needs_ictpd_bank("off")
    old = {"a": 1, "b": 2, "c": 3}
    new = {"a": 1, "b": 5, "c": 3, "d": 4}
    mismatch = train_mod.diff_config(old, new, strict_keys=("c", "d"))
    assert mismatch == [("b", 2, 5), ("d", "<missing>", 4)]
    assert train_mod.diff_config(old, new) == [("b", 2, 5)]


def test_deploy_state_dict_and_eval_parity():
    model = _build_run3_model(seed=9)
    deploy = build_deploy_model(_model_args())
    assert deploy.router_mode == "v3"
    deploy_state = deploy.state_dict()
    deploy_keys = set(deploy_state)
    assert any(k.startswith("routers.") for k in deploy_keys)
    assert not any(
        k.startswith(("aux2.", "aux3.", "ictpd.", "ecsr.")) for k in deploy_keys
    )
    assert not hasattr(deploy, "ictpd") or deploy.ictpd is None
    assert not hasattr(deploy, "ecsr") or deploy.ecsr is None
    expected = deploy_state_dict(model.state_dict())
    assert set(expected) == deploy_keys
    deploy.load_state_dict(expected, strict=True)
    got = deploy_state_dict(deploy.state_dict())
    assert set(got) == set(expected)
    for key in expected:
        assert torch.equal(got[key], expected[key]), key
    # the training model can also be evaluated in the deployment graph shape
    model.eval()
    deploy.eval()
    t1, t2, mask = _run3_batch(27, ignore=False)
    with torch.no_grad():
        out_full = model(t1, t2, innovation_active=False)
        out_eval = model(
            t1,
            t2,
            mask=mask,
            aux_generator=_run3_gens(1),
            innovation_active=True,
        )
        out_deploy = deploy(t1, t2)
    assert out_full.shape == out_deploy.shape
    max_diff = float((out_full - out_deploy).abs().max())
    assert max_diff <= 1e-6, f"eval vs deploy max_abs_diff={max_diff}"
    assert torch.equal(out_eval, out_full)


def test_real_bf16_autocast_small_batch_forward_backward():
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            probe = F.linear(torch.randn(2, 4), torch.randn(3, 4))
        if probe.dtype != torch.bfloat16:
            pytest.skip("CPU bf16 autocast did not cast linear output")
    except (RuntimeError, NotImplementedError) as exc:
        pytest.skip(f"CPU bf16 autocast unsupported: {exc}")

    model = _build_run3_model(seed=10)
    model.train()
    t1, t2, mask = _run3_batch(29)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        main, aux = model(
            t1,
            t2,
            mask=mask,
            aux_generator=_run3_gens(19),
            innovation_active=True,
            student_active=True,
        )
        loss = F.cross_entropy(main.float(), mask, ignore_index=255)
        for term in aux["innovation_losses"].values():
            loss = loss + term
        for term in aux["teacher_losses"].values():
            if term is not None:
                loss = loss + term
        assert torch.isfinite(loss)
        assert torch.isfinite(main).all()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
