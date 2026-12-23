#!/usr/bin/env python3
"""Build the fixed ICTPD prototype bank from training pairs only.

The bank is the only external asset of the ICTPD mechanism (spec v1_tier 3.3).
It is built from a frozen ImageNet MobileNetV2 reference encoder: 512 training
pairs are sampled without replacement, both frames are encoded, and 64 random
tokens per frame and per scale are L2-normalized in FP32.  Spherical k-means
(K=16, 25 iterations) yields ``bank2[16,32]`` for stride 16 and ``bank3[16,96]``
for stride 32.

Only ``<data-root>/<canonical>/list/train.txt`` is read; val/test lists are never
opened, so the bank cannot leak evaluation data.  The asset stores a provenance
block (canonical dataset, train-list SHA256, encoder-weight SHA256, seed, K,
temperature, cluster counts, algorithm version) and refuses to overwrite a
different asset unless ``--force`` is given.

Usage (server)::

    python tools/build_ictpd_bank.py \\
        --dataset SYSU-CD --data-root /share_datasets/yqwang/datasets \\
        --output /share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth
"""

import argparse
import hashlib
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Bank layout: buffer name -> (projected/reference feature index, channel count).
BANK_SPECS = (("bank2", 1, 32), ("bank3", 2, 96))
ALGORITHM = "spherical-kmeans"
ALGORITHM_VERSION = "ictpd-bank-v1"
K = 16
TEMPERATURE = 0.10
ITERATIONS = 25
MAX_TOKENS = 65536
TOKENS_PER_FRAME = 64
PAIRS = 512
CROP_SIZE = 256

#: Provenance keys that must match before an existing asset may be reused.
_META_KEYS = (
    "dataset",
    "train_list_sha256",
    "encoder_weights_sha256",
    "seed",
    "k",
    "temperature",
    "algorithm",
    "algorithm_version",
    "iterations",
    "pairs_sampled",
    "tokens_per_frame",
    "max_tokens",
)


def sha256_file(path, chunk_size=1 << 20):
    """Return the hex SHA256 of a file without loading it whole."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assign_centers(tokens, centers):
    """Cosine-assign every token to its closest centre and return the fit value."""
    similarity = tokens @ centers.t()
    assign = similarity.argmax(dim=1)
    fit = similarity.gather(1, assign[:, None]).squeeze(1)
    return assign, fit


def _reseed_candidates(tokens, centers, fit, used, threshold=0.95):
    """Yield worst-fitting tokens that are not already represented by a centre.

    Candidates closer than ``threshold`` cosine to any centre (including ones
    seeded earlier in the same update) are skipped: they would duplicate a
    cluster that already exists instead of covering a missing one.
    """
    for index in torch.argsort(fit).tolist():
        if index in used:
            continue
        candidate = tokens[index]
        if float(candidate.norm()) < 0.5:
            continue
        if centers.shape[0] and float((centers @ candidate).max()) >= threshold:
            continue
        yield index


def _worst_unused_token(tokens, fit, used):
    """Return the global worst-fitting token index not used yet, or ``None``."""
    for index in torch.argsort(fit).tolist():
        if index not in used and float(tokens[index].norm()) >= 0.5:
            return index
    return None


def _update_centers(tokens, centers, assign, fit):
    """Mean-of-members update with empty clusters re-seeded from the worst token."""
    k = centers.shape[0]
    updated = centers.clone()
    used = set()
    for cluster in range(k):
        members = tokens[assign == cluster]
        if members.numel():
            updated[cluster] = F.normalize(members.mean(0, keepdim=True), dim=1, eps=1e-8)
            continue
        seeded = next(_reseed_candidates(tokens, updated, fit, used), None)
        if seeded is None:
            seeded = _worst_unused_token(tokens, fit, used)
        if seeded is None:
            continue
        used.add(seeded)
        updated[cluster] = tokens[seeded]
    return updated


def _initial_centers(tokens, k, seed):
    """Seeded farthest-point (k-means++) initialization drawn from the tokens.

    Uniform random token seeds duplicate each other when a corpus contains many
    natural clusters; duplicated seeds split one cluster and leave another one
    uncovered.  Sampling proportional to squared cosine distance keeps the
    fixed-seed reproducibility while making every cluster start represented.
    """
    generator = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63 - 1))
    n_tokens = tokens.shape[0]
    first = int(torch.randint(n_tokens, (1,), generator=generator).item())
    chosen = [first]
    best = tokens @ tokens[first]
    while len(chosen) < k:
        distance = (1.0 - best).clamp_min(0.0).pow(2)
        if float(distance.sum()) <= 0.0:
            remaining = [index for index in range(n_tokens) if index not in set(chosen)]
            pick = int(torch.randint(len(remaining), (1,), generator=generator).item())
            chosen.append(remaining[pick])
        else:
            # ``tokens`` may live on CUDA while the seed generator is CPU;
            # multinomial requires the probabilities and generator on the same
            # device, so draw on CPU and index back on the token device.
            chosen.append(int(torch.multinomial(distance.detach().cpu(), 1, generator=generator).item()))
        best = torch.maximum(best, tokens @ tokens[chosen[-1]])
    return tokens[torch.tensor(chosen, dtype=torch.long, device=tokens.device)].clone()


def spherical_kmeans(tokens, k=K, iterations=ITERATIONS, seed=2026):
    """Fixed-seed spherical k-means returning ``(centers, assign, counts)``.

    ``tokens`` is ``N x C`` (FP32, any scale).  Centres are L2-normalized and
    every token belongs to the centre with the largest cosine.  Empty clusters
    are re-seeded from the worst-fitting token so the returned counts never
    contain a zero.
    """
    if tokens.dim() != 2:
        raise ValueError(f"tokens must be 2-D, got shape {tuple(tokens.shape)}")
    tokens = tokens.float()
    if not torch.isfinite(tokens).all():
        raise ValueError("tokens contain NaN/Inf")
    n_tokens, dim = tokens.shape
    k = int(k)
    if k <= 0 or n_tokens < k:
        raise ValueError(f"need at least {k} tokens, got {n_tokens}")
    tokens = F.normalize(tokens, dim=1, eps=1e-8)
    if float(tokens.norm(dim=1).min()) < 0.5:
        raise ValueError("tokens contain zero vectors")
    if torch.unique(tokens, dim=0).shape[0] < k:
        raise ValueError("fewer distinct tokens than clusters")

    centers = _initial_centers(tokens, k, seed)
    for _ in range(max(1, int(iterations))):
        assign, fit = _assign_centers(tokens, centers)
        centers = _update_centers(tokens, centers, assign, fit)

    assign, fit = _assign_centers(tokens, centers)
    counts = torch.bincount(assign, minlength=k)
    if int((counts == 0).sum()):
        # Late safety net: refill stragglers and reassign once.
        used = set()
        for cluster in torch.nonzero(counts == 0, as_tuple=False).flatten().tolist():
            for index in _reseed_candidates(tokens, centers, fit, used):
                centers[cluster] = tokens[index]
                used.add(index)
                break
        assign, fit = _assign_centers(tokens, centers)
        counts = torch.bincount(assign, minlength=k)
    if int((counts == 0).sum()):
        raise RuntimeError("spherical k-means left an empty cluster after re-seeding")
    return centers, assign, counts


def collect_tokens(encoder, dataset, indices, seed=2026, per_frame=TOKENS_PER_FRAME,
                   max_tokens=MAX_TOKENS, batch_pairs=8, device="cpu"):
    """Encode sampled training pairs and return L2-normalized tokens per scale.

    ``indices`` are dataset positions restricted to the train split by the
    caller.  Both frames of every pair contribute tokens; positions are chosen
    per frame with a seeded generator.  The returned dict is
    ``{buffer_name: Tensor[N, C]}``, plus an ``info`` dict with the number of
    encoded pairs and dropped zero tokens.
    """
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    generators = {}
    for offset, (name, _, _) in enumerate(BANK_SPECS):
        gen = torch.Generator(device="cpu").manual_seed((int(seed) + 97 * offset) % (2**63 - 1))
        generators[name] = gen
    collected = {name: [] for name, _, _ in BANK_SPECS}
    dropped = 0
    pairs = 0
    batch_pairs = max(1, int(batch_pairs))
    with torch.no_grad():
        for start in range(0, len(indices), batch_pairs):
            chunk = indices[start:start + batch_pairs]
            frames = [dataset[index] for index in chunk]
            t1 = torch.stack([item[0] for item in frames]).float().to(device)
            t2 = torch.stack([item[1] for item in frames]).float().to(device)
            feats1 = encoder(t1)
            feats2 = encoder(t2)
            for name, feature_index, channels in BANK_SPECS:
                for feats in (feats1, feats2):
                    if len(feats) <= feature_index:
                        raise RuntimeError("reference encoder returned fewer feature levels than expected")
                    feat = feats[feature_index].detach().float()
                    if feat.shape[1] != channels:
                        raise RuntimeError(
                            f"{name}: expected {channels} channels, got {feat.shape[1]}"
                        )
                    for item in range(feat.shape[0]):
                        columns = feat[item].reshape(channels, -1).transpose(0, 1).contiguous()
                        take = min(int(per_frame), columns.shape[0])
                        positions = torch.randperm(columns.shape[0], generator=generators[name])[:take]
                        token = F.normalize(columns[positions].float(), dim=1, eps=1e-8)
                        keep = token.norm(dim=1) > 0.5
                        dropped += int((~keep).sum())
                        token = token[keep]
                        if token.numel():
                            collected[name].append(token)
            pairs += len(chunk)
            if all(
                bool(sum(part.shape[0] for part in collected[name]) >= max_tokens)
                for name, _, _ in BANK_SPECS
            ):
                break
    tokens, info = {}, {"pairs": pairs, "dropped_zero_tokens": dropped}
    for name, _, channels in BANK_SPECS:
        parts = collected[name]
        flat = torch.cat(parts, dim=0) if parts else torch.zeros(0, channels)
        if flat.shape[0] > int(max_tokens):
            gen = torch.Generator(device="cpu").manual_seed((int(seed) + 31) % (2**63 - 1))
            keep = torch.randperm(flat.shape[0], generator=gen)[:int(max_tokens)]
            flat = flat[keep]
        tokens[name] = flat
    return tokens, info


def _resolve_device(name):
    """Resolve the CLI device string, falling back to CPU when CUDA is absent."""
    name = str(name)
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("[ictpd-bank] CUDA unavailable; falling back to CPU")
        return "cpu"
    return name


def build_bank(args):
    """Run the full pipeline: sample train pairs, cluster tokens, save the asset."""
    from models.backbones.mobilenetv2 import DEFAULT_WEIGHTS, MobileNetV2Encoder
    from models.data.dataset import ChangeDetectionDataset, canonical_dataset

    dataset_name = canonical_dataset(args.dataset)
    data_root = Path(args.data_root)
    list_path = data_root / dataset_name / "list" / "train.txt"
    if not list_path.is_file():
        raise FileNotFoundError(f"train list not found: {list_path}")
    weights_path = Path(args.encoder_weights) if args.encoder_weights else Path(DEFAULT_WEIGHTS)
    if not weights_path.is_file():
        raise FileNotFoundError(f"encoder weights not found: {weights_path}")

    dataset = ChangeDetectionDataset(
        str(data_root), dataset_name, split="train", train=False, crop_size=CROP_SIZE
    )
    total_pairs = len(dataset)
    wanted = min(int(args.pairs), total_pairs)
    sampler = random.Random(int(args.seed))
    indices = sorted(sampler.sample(range(total_pairs), wanted))
    print(
        f"[ictpd-bank] dataset={dataset_name} train_pairs={total_pairs} "
        f"sampled={len(indices)} list={list_path}"
    )

    device = _resolve_device(args.device)
    encoder = MobileNetV2Encoder(weights_path=str(weights_path), pretrained=True).to(device)
    encoder.eval()
    tokens, info = collect_tokens(
        encoder,
        dataset,
        indices,
        seed=args.seed,
        per_frame=args.tokens_per_frame,
        max_tokens=args.max_tokens,
        batch_pairs=args.batch_pairs,
        device=device,
    )

    payload = {}
    cluster_counts = {}
    token_counts = {}
    cluster_usage = {}
    for name, _, channels in BANK_SPECS:
        if tokens[name].shape[0] < K:
            raise RuntimeError(f"{name}: only {tokens[name].shape[0]} tokens, need at least {K}")
        centers, _assign, counts = spherical_kmeans(
            tokens[name], k=K, iterations=args.iterations, seed=args.seed
        )
        payload[name] = centers.cpu()
        cluster_counts[name] = [int(value) for value in counts.tolist()]
        token_counts[name] = int(tokens[name].shape[0])
        cluster_usage[name] = [round(float(value), 6) for value in (counts / counts.sum()).tolist()]
        print(
            f"[ictpd-bank] {name}: tokens={token_counts[name]} channels={channels} "
            f"counts={cluster_counts[name]}"
        )
        if max(cluster_usage[name]) > 0.5:
            print(f"[ictpd-bank] WARNING: {name} cluster distribution collapsed "
                  f"(max usage {max(cluster_usage[name]):.3f}); inspect the bank before training")

    payload["meta"] = {
        "dataset": dataset_name,
        "split": "train",
        "train_list": str(list_path),
        "train_list_sha256": sha256_file(list_path),
        "encoder": "mobilenetv2",
        "encoder_weights": str(weights_path),
        "encoder_weights_sha256": sha256_file(weights_path),
        "seed": int(args.seed),
        "k": K,
        "temperature": TEMPERATURE,
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "iterations": int(args.iterations),
        "pairs_sampled": int(info["pairs"]),
        "tokens_per_frame": int(args.tokens_per_frame),
        "max_tokens": int(args.max_tokens),
        "tokens": token_counts,
        "cluster_counts": cluster_counts,
        "cluster_usage": cluster_usage,
        "dropped_zero_tokens": int(info["dropped_zero_tokens"]),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    save_bank(payload, args.output, force=args.force)


def save_bank(payload, output, force=False):
    """Save ``{'bank2','bank3','meta'}``; refuse a differing existing asset."""
    path = Path(output)
    meta = payload["meta"]
    if path.exists() and not force:
        try:
            existing = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001 - report any unreadable asset
            raise RuntimeError(f"existing bank {path} is unreadable ({exc}); pass --force to replace") from exc
        old = existing.get("meta") if isinstance(existing, dict) else None
        if not isinstance(old, dict):
            raise RuntimeError(f"existing bank {path} has no provenance meta; pass --force to replace")
        diff = [key for key in _META_KEYS if old.get(key) != meta.get(key)]
        if diff:
            raise RuntimeError(
                f"refusing to overwrite {path}: provenance differs in {', '.join(diff)}; "
                "pass --force to replace"
            )
        print(f"[ictpd-bank] reusing existing {path} (provenance matches)")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"[ictpd-bank] wrote {path} sha256={sha256_file(path)}")
    return True


def build_parser():
    """Return the CLI parser for the bank builder."""
    parser = argparse.ArgumentParser(description="Build the ICTPD spherical k-means prototype bank")
    parser.add_argument("--dataset", required=True, help="dataset name/alias, e.g. SYSU-CD")
    parser.add_argument("--data-root", required=True, help="dataset root containing <canonical>/list/train.txt")
    parser.add_argument("--encoder-weights", default=None,
                        help="ImageNet MobileNetV2 weights (default: models.backbones.mobilenetv2.DEFAULT_WEIGHTS)")
    parser.add_argument("--output", required=True, help="output .pth asset path")
    parser.add_argument("--seed", type=int, default=2026, help="sampling/clustering seed")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda")
    parser.add_argument("--force", action="store_true", help="replace an existing asset with different provenance")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--tokens-per-frame", type=int, default=TOKENS_PER_FRAME)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--batch-pairs", type=int, default=8)
    return parser


def main(argv=None):
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    build_bank(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
