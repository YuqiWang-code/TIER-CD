"""CPU-only unit tests for the ICTPD mechanism (spec v1_tier section 8.2).

The tests never touch a dataset or the pretrained weights file: the reference
encoder is built with ``pretrained=False`` and every forward uses synthetic
tensors.  Feature lists follow the real model layout (64/96/160/256 channels at
strides 4/8/16/32 respectively) so the projected scales 96 and 160 are the ones
the integration passes.
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.backbones.mobilenetv2 import MobileNetV2Encoder
from models.innovations.ictpd import ICTPD, PredictScale, photometric, prototype_q
from tools.build_ictpd_bank import spherical_kmeans

FLOAT_STATS = (
    "ictpd_pred",
    "ictpd_common",
    "ictpd_change",
    "ictpd_inv",
    "ictpd_surprise",
    "ictpd_reliability",
)
COUNT_STATS = ("ictpd_stable_cells_n", "ictpd_cells_n")
K = 16
SCALES = (96, 160)


def _feature_shapes(batch, size):
    """Channel/spatial shapes of the four projected levels for a ``size`` input."""
    return [
        (batch, 64, size // 4, size // 4),
        (batch, 96, size // 8, size // 8),
        (batch, 160, size // 16, size // 16),
        (batch, 256, size // 32, size // 32),
    ]


def make_mask(batch, size, kind="mixed"):
    """Return a 0/1/255 mask; ``mixed`` marks exactly one changed cell per scale."""
    mask = torch.zeros(batch, size, size, dtype=torch.int64)
    if kind == "mixed":
        patch = max(1, size // 32)
        mask[:, :patch, :patch] = 1
    elif kind == "all_changed":
        mask.fill_(1)
    elif kind == "all_255":
        mask.fill_(255)
    return mask


def make_inputs(batch=2, size=128, seed=0, grad=False, mask_kind="mixed"):
    """Build synthetic t1/t2, clean and intervened projected feature lists."""
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    def features():
        return [rand(*shape).requires_grad_(grad) for shape in _feature_shapes(batch, size)]

    return {
        "t1": rand(batch, 3, size, size),
        "t2": rand(batch, 3, size, size),
        "p1": features(),
        "p2": features(),
        "pg1": features(),
        "pg2": features(),
        "mask": make_mask(batch, size, mask_kind),
        "size": size,
        "batch": batch,
    }


def call(model, inputs, mode="full"):
    """Forward the model with keyword inputs from :func:`make_inputs`."""
    return model(
        inputs["t1"],
        inputs["t2"],
        inputs["p1"],
        inputs["p2"],
        inputs["pg1"],
        inputs["pg2"],
        inputs["mask"],
        mode=mode,
    )


@pytest.fixture(scope="module")
def model():
    """A small two-scale ICTPD head with a randomly initialized frozen reference."""
    torch.manual_seed(1234)
    return ICTPD(scales=SCALES, k=K).eval()


class _ConstantLogits(torch.nn.Module):
    """Predictor stand-in that always emits one-hot-like logits at ``index``."""

    def __init__(self, k, index):
        super().__init__()
        self.k = k
        self.index = index

    def forward(self, x):
        logits = torch.full(
            (x.shape[0], self.k, x.shape[-2], x.shape[-1]), -20.0, device=x.device, dtype=x.dtype
        )
        logits[:, self.index] = 20.0
        return logits


def test_stats_keys_and_finiteness(model):
    """Full mode returns the documented float stats, counts and a finite scalar loss."""
    inputs = make_inputs(seed=1)
    loss, stats = call(model, inputs)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert set(stats) == set(FLOAT_STATS) | set(COUNT_STATS)
    for key in FLOAT_STATS:
        value = stats[key]
        assert torch.isfinite(torch.as_tensor(value)).all(), key
        assert float(value) >= 0.0, key
    assert stats["ictpd_cells_n"].dtype == torch.long
    assert stats["ictpd_stable_cells_n"].dtype == torch.long
    scale2 = (inputs["size"] // 8) ** 2
    scale3 = (inputs["size"] // 16) ** 2
    assert int(stats["ictpd_cells_n"]) == inputs["batch"] * (scale2 + scale3)
    assert int(stats["ictpd_stable_cells_n"]) == int(stats["ictpd_cells_n"]) - 2 * inputs["batch"]


def test_uniform_prediction_has_positive_kl():
    """A uniform predictor against a one-hot target has KL == log(K) > 0."""
    q = torch.zeros(2, K, 4, 4)
    q[:, 0] = 1.0
    logits = torch.zeros(2, K, 4, 4)
    from models.innovations.ictpd import kl_map

    kl = kl_map(logits, q)
    assert torch.allclose(kl.mean(), torch.tensor(float(torch.log(torch.tensor(float(K))))), atol=1e-4)
    assert float(kl.mean()) > 0.0


def test_one_hot_matched_prediction_has_zero_kl():
    """A predictor that matches the one-hot target has KL ~ 0 (per cell and in the head)."""
    from models.innovations.ictpd import kl_map

    q = torch.zeros(2, K, 4, 4)
    q[:, 3] = 1.0
    logits = torch.full((2, K, 4, 4), -20.0)
    logits[:, 3] = 20.0
    assert float(kl_map(logits, q).mean()) < 1e-5

    head = PredictScale(96, k=K)
    head.predict = _ConstantLogits(K, 3)
    batch, size, dummy = 2, 64, 8
    p1 = [torch.randn(batch, 96, dummy, dummy) for _ in range(2)]
    p2 = [torch.randn(batch, 96, dummy, dummy) for _ in range(2)]
    pg1 = [torch.randn(batch, 96, dummy, dummy) for _ in range(2)]
    pg2 = [torch.randn(batch, 96, dummy, dummy) for _ in range(2)]
    q_target = q.new_zeros(batch, K, dummy, dummy)
    q_target[:, 3] = 1.0
    _, stats = head(
        p1[0], p2[0], pg1[0], pg2[0], q_target, q_target, make_mask(batch, size, "stable"), mode="full"
    )
    assert float(stats["ictpd_pred"]) < 1e-3


def test_all_255_mask_is_finite(model):
    """An all-255 mask marks no valid cells; the loss stays finite and connected."""
    inputs = make_inputs(seed=2, mask_kind="all_255")
    loss, stats = call(model, inputs)
    assert torch.isfinite(loss)
    assert int(stats["ictpd_cells_n"]) > 0
    assert int(stats["ictpd_stable_cells_n"]) == 0
    for key in FLOAT_STATS:
        assert torch.isfinite(torch.as_tensor(stats[key])).all(), key
    assert loss.requires_grad


def test_all_stable_mask(model):
    """Every valid cell is stable: counts equal the number of cells."""
    inputs = make_inputs(seed=3, mask_kind="all_stable")
    loss, stats = call(model, inputs)
    assert torch.isfinite(loss)
    assert int(stats["ictpd_stable_cells_n"]) == int(stats["ictpd_cells_n"]) > 0


def test_all_changed_mask(model):
    """No valid cell is stable: the stable counter is zero and the loss is finite."""
    inputs = make_inputs(seed=4, mask_kind="all_changed")
    loss, stats = call(model, inputs)
    assert torch.isfinite(loss)
    assert int(stats["ictpd_cells_n"]) > 0
    assert int(stats["ictpd_stable_cells_n"]) == 0


def test_batch_size_one_has_no_nan(model):
    """Batch size 1 with a mixed mask stays finite forward and backward."""
    inputs = make_inputs(batch=1, seed=5)
    loss, stats = call(model, inputs)
    assert torch.isfinite(loss)
    for key in FLOAT_STATS:
        assert torch.isfinite(torch.as_tensor(stats[key])).all(), key
    loss.backward()
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_production_shapes_256(model):
    """The 256x256 path yields 96x32x32 / 160x16x16 projections and 1280 cells."""
    inputs = make_inputs(size=256, seed=6)
    loss, stats = call(model, inputs)
    assert torch.isfinite(loss)
    assert int(stats["ictpd_cells_n"]) == inputs["batch"] * (32 * 32 + 16 * 16)
    assert int(stats["ictpd_stable_cells_n"]) == int(stats["ictpd_cells_n"]) - 2 * inputs["batch"]


def test_zero_bank_is_finite(model):
    """Before ``init_from_student`` the bank buffers are zero; the loss stays finite."""
    assert torch.count_nonzero(model.bank2) == 0
    inputs = make_inputs(seed=7)
    loss, stats = call(model, inputs)
    assert torch.isfinite(loss)
    for key in FLOAT_STATS:
        assert torch.isfinite(torch.as_tensor(stats[key])).all(), key


def test_photometric_preserves_geometry():
    """Photometric intervention changes pixels, keeps shape/dtype and stays affine."""
    generator = torch.Generator(device="cpu").manual_seed(11)
    rgb = 0.2 + 0.6 * torch.rand(2, 3, 16, 16, generator=generator)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (rgb - mean) / std

    out = photometric(x, torch.Generator(device="cpu").manual_seed(3))
    assert out.shape == x.shape
    assert out.dtype == torch.float32
    assert not torch.allclose(out, x)
    assert float((out - x).abs().max()) > 1e-3

    # Per-image/channel affine map: identical geometry, no spatial rearrangement.
    for b in range(x.shape[0]):
        for c in range(x.shape[1]):
            src = x[b, c].flatten()
            dst = out[b, c].flatten()
            src_centered = src - src.mean()
            slope = (src_centered * (dst - dst.mean())).sum() / src_centered.pow(2).sum()
            intercept = dst.mean() - slope * src.mean()
            assert torch.allclose(dst, slope * src + intercept, atol=1e-5)

    # Same generator seed reproduces the intervention; another seed differs.
    again = photometric(x, torch.Generator(device="cpu").manual_seed(3))
    other = photometric(x, torch.Generator(device="cpu").manual_seed(4))
    assert torch.equal(out, again)
    assert not torch.equal(out, other)


def test_reference_is_frozen_and_bn_stats_unchanged(model):
    """The reference encoder receives no gradients and its BN running stats never move."""
    reference = model.reference
    assert reference.training is False
    assert all(not parameter.requires_grad for parameter in reference.parameters())
    before = {name: buffer.detach().clone() for name, buffer in reference.named_buffers()}
    assert before, "reference encoder exposes batch-norm buffers"

    inputs = make_inputs(seed=8, grad=True)
    loss, _ = call(model, inputs)
    loss.backward()

    assert all(parameter.grad is None for parameter in reference.parameters())
    for name, buffer in reference.named_buffers():
        assert torch.equal(buffer, before[name]), name


def test_gradients_flow_to_projections_only(model):
    """p1/p2 (and intervened projections) get gradients; reference and bank do not."""
    inputs = make_inputs(seed=9, grad=True)
    loss, _ = call(model, inputs)
    loss.backward()
    for name in ("p1", "p2", "pg1", "pg2"):
        for index in (1, 2):
            grad = inputs[name][index].grad
            assert grad is not None, f"{name}[{index}] has no gradient"
            assert torch.isfinite(grad).all(), f"{name}[{index}] gradient is not finite"
    assert model.bank2.grad is None
    assert model.bank3.grad is None
    assert all(parameter.grad is None for parameter in model.reference.parameters())


def test_bank_buffers_registered(model):
    """bank2/bank3 are real buffers and appear in the state dict."""
    buffers = dict(model.named_buffers())
    assert buffers["bank2"].shape == (K, 32)
    assert buffers["bank3"].shape == (K, 96)
    state = model.state_dict()
    assert "bank2" in state and "bank3" in state
    assert state["bank2"].dtype == torch.float32


def test_modes_zero_documented_terms(model):
    """no_pred zeroes the prediction term, no_interv zeroes inv; both stay finite."""
    inputs = make_inputs(seed=10)
    loss, stats = call(model, inputs, mode="no_pred")
    assert torch.isfinite(loss) and loss.requires_grad
    assert float(stats["ictpd_pred"]) == 0.0
    assert math.isfinite(float(stats["ictpd_surprise"]))
    assert float(stats["ictpd_surprise"]) >= 0.0
    assert float(stats["ictpd_inv"]) >= 0.0

    loss, stats = call(model, inputs, mode="no_interv")
    assert torch.isfinite(loss) and loss.requires_grad
    assert float(stats["ictpd_inv"]) == 0.0
    assert float(stats["ictpd_change"]) > 0.0

    with pytest.raises(ValueError):
        call(model, inputs, mode="bogus")


def test_prototype_q_is_normalized_detached_and_selects_cosine():
    """prototype_q is a detached distribution; the matching anchor maximizes cosine."""
    generator = torch.Generator(device="cpu").manual_seed(12)
    bank = F.normalize(torch.randn(K, 32, generator=generator), dim=1)
    feat = torch.randn(2, 32, 5, 6, generator=generator)
    q = prototype_q(feat, bank)
    assert q.shape == (2, K, 5, 6)
    assert not q.requires_grad
    assert torch.allclose(q.sum(dim=1), torch.ones(2, 5, 6), atol=1e-5)
    assert float(q.min()) >= 0.0
    similarity = F.normalize(feat, dim=1).permute(0, 2, 3, 1) @ bank.t()
    assert torch.equal(q.argmax(dim=1), similarity.argmax(dim=-1))

    identity = torch.eye(K)
    one_hot_feat = identity.t().reshape(K, K, 1, 1)
    assigned = prototype_q(one_hot_feat, identity)
    assert torch.equal(assigned.argmax(dim=1).reshape(-1), torch.arange(K))
    assert float(assigned.max()) > 0.99


def test_init_from_student_strict_copy_and_bank_payload():
    """init_from_student copies the student encoder and optionally loads the bank."""
    torch.manual_seed(21)
    student = MobileNetV2Encoder(weights_path=None, pretrained=False)
    student_state = student.state_dict()
    model = ICTPD(scales=SCALES, k=K)
    meta = model.init_from_student(student_state)
    assert meta["source"] == "student"
    assert meta["bank_meta"] == {}
    for key, value in model.reference.state_dict().items():
        assert torch.equal(value, student_state[key]), key
    assert model.reference.training is False
    assert all(not parameter.requires_grad for parameter in model.reference.parameters())

    bank2 = F.normalize(torch.randn(K, 32), dim=1)
    bank3 = F.normalize(torch.randn(K, 96), dim=1)
    payload = {"bank2": bank2, "bank3": bank3, "meta": {"dataset": "SYSU-CD-256", "k": K}}
    model_bank = ICTPD(scales=SCALES, k=K)
    meta = model_bank.init_from_student(student_state, payload)
    assert meta["source"] == "bank"
    assert meta["bank_meta"]["dataset"] == "SYSU-CD-256"
    assert torch.allclose(model_bank.bank2, bank2)
    assert torch.allclose(model_bank.bank3, bank3)

    wrapped = {"bank": payload, "epoch": 3}
    model_wrapped = ICTPD(scales=SCALES, k=K)
    meta = model_wrapped.init_from_student(student_state, wrapped)
    assert meta["source"] == "bank"
    assert torch.allclose(model_wrapped.bank2, bank2)

    with pytest.raises(RuntimeError):
        ICTPD(scales=SCALES, k=K).init_from_student({"features.0.weight": torch.zeros(1)})


def test_spherical_kmeans_recovers_synthetic_clusters():
    """16 synthetic clusters + noise: separated centres, no empty cluster, deterministic."""
    torch.manual_seed(2026)
    k, dim, per = 16, 32, 40
    orthonormal, _ = torch.linalg.qr(torch.randn(dim, k))
    directions = orthonormal.t().contiguous()
    clustered = directions.repeat_interleave(per, 0) + 0.02 * torch.randn(k * per, dim)
    noise = F.normalize(torch.randn(48, dim), dim=1)
    tokens = F.normalize(torch.cat([clustered, noise], dim=0), dim=1)

    learned, assign, counts = spherical_kmeans(tokens, k=k, iterations=25, seed=2026)
    assert learned.shape == (k, dim)
    assert torch.isfinite(learned).all()
    assert torch.allclose(learned.norm(dim=1), torch.ones(k), atol=1e-5)
    assert int(counts.sum()) == tokens.shape[0]
    assert int((counts == 0).sum()) == 0
    assert int(counts.min()) > 0
    similarity = learned @ learned.t()
    off_diagonal = similarity - torch.diag(torch.diag(similarity))
    assert float(off_diagonal.max()) < 0.5, "centres should stay well separated"

    members = assign[: k * per].reshape(k, per)
    majority = torch.mode(members, dim=1).values
    # Uniform noise tokens may claim one centre slot; every real cluster still
    # owns a dominant centre.
    assert len(set(majority.tolist())) >= k - 2

    again, assign_again, counts_again = spherical_kmeans(tokens, k=k, iterations=25, seed=2026)
    assert torch.equal(learned, again)
    assert torch.equal(assign, assign_again)
    assert torch.equal(counts, counts_again)

    clean = F.normalize(
        directions.repeat_interleave(per, 0) + 0.02 * torch.randn(k * per, dim), dim=1
    )
    _, clean_assign, clean_counts = spherical_kmeans(clean, k=k, iterations=25, seed=2026)
    clean_majority = torch.mode(clean_assign.reshape(k, per), dim=1).values
    assert len(set(clean_majority.tolist())) == k, "a noise-free corpus recovers every cluster"
    assert int((clean_counts == 0).sum()) == 0
