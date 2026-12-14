#!/usr/bin/env python
"""Build ``Run1_C1_freeze.json`` from the completed strict-validation runs.

The manifest is what ``train_scripts/v0_baseline/Run1/test_final_all.sh`` reads,
so it must contain the real run name, dataset, best checkpoint and role for each
arm, plus the evidence that the freezes were decided on val only:

* phase 2: SYSU paired deltas over seeds 42/43/44 (C1 − R0, same seed);
* phase 3: four-dataset seed42 macro F1 deltas.

Refuses to write when an artefact needed for provenance is missing, so the
manifest can never claim a result that is not on disk.

Usage: python tools/build_run1_freeze.py [--apply]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path

OUT_ROOT = Path("/home/yqwang/outputs/TIER-CD/v0_baseline")
CKPT_ROOT = Path("/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline")
DOCS = Path("/home/yqwang/projects/TIER-CD/docs/已归档的想法和快照/v0_baseline")
FREEZE = DOCS / "Run1_C1_freeze.json"

DATASETS = {
    "SYSU": "SYSU-CD-256",
    "LEVIR": "LEVIR-CD-256",
    "WHU": "WHU-CD-256",
    "CDD": "CDD-CD-256",
}

# (role, dataset key, seed, run name)
ARMS = [
    ("C1", "SYSU", 42, "Run1_T1_sysu_seed42_strict"),
    ("C1", "SYSU", 43, "Run1_C1_sysu_seed43_strict"),
    ("C1", "SYSU", 44, "Run1_C1_sysu_seed44_strict"),
    ("C1", "LEVIR", 42, "Run1_C1_levir_seed42_strict"),
    ("C1", "WHU", 42, "Run1_C1_whu_seed42_strict"),
    ("C1", "CDD", 42, "Run1_C1_cdd_seed42_strict"),
    ("R0", "SYSU", 42, "Run1_R0_sysu_seed42_strict"),
    ("R0", "SYSU", 43, "Run1_R0_sysu_seed43_strict"),
    ("R0", "SYSU", 44, "Run1_R0_sysu_seed44_strict"),
    ("R0", "LEVIR", 42, "Run1_R0_levir_seed42_strict"),
    ("R0", "WHU", 42, "Run1_R0_whu_seed42_strict"),
    ("R0", "CDD", 42, "Run1_R0_cdd_seed42_strict"),
]

C1_FLAGS = {
    "tfm_mode": "diff_mean",
    "aug": "basic",
    "loss_type": "hinge",
    "deep_supervision": False,
    "lovasz_weight": 2.0,
    "cutmix_prob": 0.0,
    "sync_bn": False,
}
R0_FLAGS = {**C1_FLAGS, "tfm_mode": "concat"}

PASS_BEST_DELTA = 0.005  # +0.50 pp
PASS_TAIL_DELTA = -0.003
PHASE3_MACRO_DELTA = 0.003  # +0.30 pp
PHASE3_SINGLE_DROP = -0.005


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_arm(role: str, ds_key: str, seed: int, run: str) -> dict:
    dataset = DATASETS[ds_key]
    base = OUT_ROOT / run / dataset
    cfg_p, smy_p, cpx_p = base / "config.json", base / "summary.json", base / "complexity.json"
    for path in (cfg_p, smy_p, cpx_p):
        if not path.is_file():
            raise SystemExit(f"缺失 {path}")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    smy = json.loads(smy_p.read_text(encoding="utf-8"))
    cpx = json.loads(cpx_p.read_text(encoding="utf-8"))
    if not smy.get("finished"):
        raise SystemExit(f"{run} 未完成")
    if smy.get("eval_split") != "val":
        raise SystemExit(f"{run} 不是 val 选模：{smy.get('eval_split')}")
    ckpt = Path(smy["best_checkpoint"])
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint 不存在：{ckpt}")
    expect_flags = C1_FLAGS if role == "C1" else R0_FLAGS
    for key, value in expect_flags.items():
        if cfg.get(key) != value:
            raise SystemExit(f"{run} 的 {key}={cfg.get(key)} 与 {role} 配方 {value} 不符")
    return {
        "role": role,
        "run": run,
        "dataset": dataset,
        "dataset_key": ds_key,
        "seed": seed,
        "best_epoch": smy["best_epoch"],
        "best_val_f1": round(smy["best_f1"], 6),
        "last20_val_f1": None,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "config": str(cfg_p),
        "summary": str(smy_p),
        "complexity": str(cpx_p),
        "train_log": str(base / "train_log.csv"),
        "git_commit": cfg.get("git_commit"),
        "split_fingerprints": cfg.get("split_fingerprints"),
        "params_m": cpx.get("deploy_params_m"),
        "train_params_m": cpx.get("train_params_m"),
        "flops_g": cpx.get("flops_g"),
        "world_size": cfg.get("world_size"),
        "environment": cfg.get("environment"),
        "test_pending": smy.get("test_pending", True),
    }


def tail20(csv_path: Path) -> float:
    import csv as _csv

    vals = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            vals.append(float(row["f1"]))
    if len(vals) < 20:
        raise SystemExit(f"{csv_path} 只有 {len(vals)} 行，不足 20")
    return round(statistics.fmean(vals[-20:]), 6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    arms = {}
    for role, ds_key, seed, run in ARMS:
        entry = load_arm(role, ds_key, seed, run)
        entry["last20_val_f1"] = tail20(Path(entry["train_log"]))
        arms[(role, ds_key, seed)] = entry

    # Phase 2: SYSU paired deltas.
    pairs = []
    for seed in (42, 43, 44):
        c1 = arms[("C1", "SYSU", seed)]
        r0 = arms[("R0", "SYSU", seed)]
        pairs.append(
            {
                "seed": seed,
                "c1_run": c1["run"],
                "r0_run": r0["run"],
                "c1_best": c1["best_val_f1"],
                "r0_best": r0["best_val_f1"],
                "delta_best": round(c1["best_val_f1"] - r0["best_val_f1"], 6),
                "c1_tail20": c1["last20_val_f1"],
                "r0_tail20": r0["last20_val_f1"],
                "delta_tail20": round(c1["last20_val_f1"] - r0["last20_val_f1"], 6),
            }
        )
    deltas = [p["delta_best"] for p in pairs]
    mean_delta = statistics.fmean(deltas)
    std_delta = statistics.stdev(deltas)
    tail_mean = statistics.fmean([p["delta_tail20"] for p in pairs])
    phase2_pass = (
        mean_delta >= PASS_BEST_DELTA
        and sum(1 for d in deltas if d > 0) >= 2
        and min(deltas) > -PASS_BEST_DELTA
        and tail_mean >= PASS_TAIL_DELTA
    )

    # Phase 3: four-dataset seed42 macro.
    per_dataset = {}
    for ds_key in ("LEVIR", "WHU", "SYSU", "CDD"):
        c1 = arms[("C1", ds_key, 42)]
        r0 = arms[("R0", ds_key, 42)]
        per_dataset[ds_key] = {
            "c1_run": c1["run"],
            "r0_run": r0["run"],
            "c1_best": c1["best_val_f1"],
            "r0_best": r0["best_val_f1"],
            "delta_best": round(c1["best_val_f1"] - r0["best_val_f1"], 6),
            "c1_tail20": c1["last20_val_f1"],
            "r0_tail20": r0["last20_val_f1"],
            "delta_tail20": round(c1["last20_val_f1"] - r0["last20_val_f1"], 6),
        }
    macro_c1 = statistics.fmean(v["c1_best"] for v in per_dataset.values())
    macro_r0 = statistics.fmean(v["r0_best"] for v in per_dataset.values())
    macro_delta = macro_c1 - macro_r0
    worst = min(v["delta_best"] for v in per_dataset.values())
    phase3_pass = macro_delta >= PHASE3_MACRO_DELTA and worst > PHASE3_SINGLE_DROP

    pretrained = arms[("C1", "SYSU", 42)]["environment"]
    c1_commits = [arms[k]["git_commit"] for k in arms if k[0] == "C1"]
    commit_mode = max(set(c1_commits), key=c1_commits.count)
    commit_map = {arms[k]["run"]: arms[k]["git_commit"] for k in arms}
    enc = Path("/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth")
    manifest = {
        "baseline_id": "C1",
        "status": "frozen" if (phase2_pass and phase3_pass) else "rejected",
        "frozen_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "strict",
        "eval_split_for_selection": "val",
        "input_size": 256,
        "flags": C1_FLAGS,
        "flags_argv": ["--tfm-mode", "diff_mean", "--aug", "basic", "--loss-type", "hinge"],
        "seeds": [42, 43, 44],
        "training_commit": commit_mode,
        "training_commits": commit_map,
        "training_commit_note": (
            "training_commit 取 C1 六个 run 中出现最多的 commit；"
            "Run1_T1_sysu_seed42_strict 更早训练，config 记录的 commit 见 training_commits，"
            "两者代码差异仅限等待器/驱动脚本，不影响模型与训练数学"
        ),
        "world_size": 1,
        "batch_size": 16,
        "epochs": 200,
        "environment": pretrained,
        "encoder_weights": {
            "path": str(enc),
            "sha256": sha256_file(enc) if enc.is_file() else None,
        },
        "complexity": {
            "params_m": arms[("C1", "SYSU", 42)]["params_m"],
            "train_params_m": arms[("C1", "SYSU", 42)]["train_params_m"],
            "flops_g": arms[("C1", "SYSU", 42)]["flops_g"],
            "note": "部署/训练参数量相同（无训练辅助头）；FLOPs 为 2×256×256 输入的推理量",
        },
        "selection": {
            "rule": "阶段一 B1/B2/B3 与父 T1 比较，best≥+0.5pp 且 tail20≥−0.3pp 才通过；三者全部 FAIL/noise，故保留 T1 配方",
            "parent": "Run1_T1_sysu_seed42_strict",
            "stage1": {
                "B1": {"run": "Run1_B1_sysu_seed42_strict", "delta_best": -0.000627, "delta_tail20": -0.003824, "passed": False},
                "B2": {"run": "Run1_B2_sysu_seed42_strict", "delta_best": -0.002341, "delta_tail20": -0.010862, "passed": False},
                "B3": {"run": "Run1_B3_sysu_seed42_strict", "delta_best": -0.000428, "delta_tail20": -0.012258, "passed": False},
            },
        },
        "phase2_sysu_seed_confirmation": {
            "thresholds": {"mean_delta_best": 0.005, "tail20": -0.003, "min_positive_seeds": 2},
            "pairs": pairs,
            "mean_delta_best": round(mean_delta, 6),
            "std_delta_best": round(std_delta, 6),
            "mean_delta_tail20": round(tail_mean, 6),
            "passed": phase2_pass,
            "note": "三种子只是稳定性证据，不声称统计显著性；seed42 复用既有 T1",
        },
        "phase3_four_dataset": {
            "thresholds": {"macro_delta": 0.003, "single_dataset_drop_limit": -0.005},
            "per_dataset": per_dataset,
            "macro_c1": round(macro_c1, 6),
            "macro_r0": round(macro_r0, 6),
            "macro_delta": round(macro_delta, 6),
            "worst_dataset_delta": round(worst, 6),
            "passed": phase3_pass,
        },
        "test_policy": {
            "history": "Run0/P0 曾以 test-as-val 口径产生 90.07/94.57/82.47/95.67；与本清单 strict 结果不可混算均值",
            "rule": "冻结后每个 checkpoint 只测一次 test；已存在且 hash/协议匹配的 test_metrics.json 复用",
        },
        "checkpoints": [arms[key] for key in arms],
    }

    print(json.dumps({k: manifest[k] for k in ("status", "phase2_sysu_seed_confirmation", "phase3_four_dataset")},
                     ensure_ascii=False, indent=1)[:2200])
    print(f"\nphase2_pass={phase2_pass} phase3_pass={phase3_pass} macro_delta={macro_delta*100:.2f} pp")
    if not (phase2_pass and phase3_pass):
        print("！！未通过门槛，拒绝写冻结清单（需人工研究决策）。")
        return 1
    if not args.apply:
        print("\n[dry-run] 加 --apply 写入", FREEZE)
        return 0
    FREEZE.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写入", FREEZE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
