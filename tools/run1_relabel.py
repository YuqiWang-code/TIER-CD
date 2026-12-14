#!/usr/bin/env python
"""Rename mislabelled Run1 runs from ``R0`` to ``C1`` and rewrite their metadata.

Background: the parallel launcher (2026-12-13) named five runs ``Run1_R0_*`` but
passed ``--tfm-mode diff_mean``, which is the C1 candidate recipe, not the R0
reference recipe (train.py defaults = concat/basic/hinge).  This script renames
both the output directory and the checkpoint directory, then rewrites the
``run`` / ``csv`` / ``best_checkpoint`` fields so every stored path stays valid.

Guards: refuses when the target exists, when ``tfm_mode != diff_mean`` (so an
honest R0 run can never be renamed by accident) or when the run is unfinished.

Dry-run by default; pass ``--apply`` to perform the rename.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

OUT_ROOT = Path("/home/yqwang/outputs/TIER-CD/v0_baseline")
CKPT_ROOT = Path("/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline")

MOVES = [
    ("Run1_R0_sysu_seed43_strict", "Run1_C1_sysu_seed43_strict", "SYSU-CD-256"),
    ("Run1_R0_sysu_seed44_strict", "Run1_C1_sysu_seed44_strict", "SYSU-CD-256"),
    ("Run1_R0_levir_seed42_strict", "Run1_C1_levir_seed42_strict", "LEVIR-CD-256"),
    ("Run1_R0_whu_seed42_strict", "Run1_C1_whu_seed42_strict", "WHU-CD-256"),
    ("Run1_R0_cdd_seed42_strict", "Run1_C1_cdd_seed42_strict", "CDD-CD-256"),
]

EXPECTED_TFM = "diff_mean"


def rewrite_json(path: Path, old: str, new: str) -> list[str]:
    """Replace substring ``old`` with ``new`` and validate the JSON still parses."""
    text = path.read_text(encoding="utf-8")
    if old not in text:
        return []
    updated = text.replace(old, new)
    json.loads(updated)  # fail loudly instead of writing a broken artefact
    path.write_text(updated, encoding="utf-8")
    keys = []
    data = json.loads(updated)
    if data.get("run") == new:
        keys.append("run")
    if isinstance(data.get("csv"), str) and new in data["csv"]:
        keys.append("csv")
    if isinstance(data.get("best_checkpoint"), str) and new in data["best_checkpoint"]:
        keys.append("best_checkpoint")
    return keys or ["<other>"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually rename (default: dry run)")
    args = ap.parse_args()

    ok = True
    for old, new, dataset in MOVES:
        src, dst = OUT_ROOT / old, OUT_ROOT / new
        ckpt_src, ckpt_dst = CKPT_ROOT / old, CKPT_ROOT / new
        config, summary = src / dataset / "config.json", src / dataset / "summary.json"

        if not src.is_dir():
            print(f"SKIP  {old}: 输出目录不存在")
            continue
        if dst.exists():
            print(f"SKIP  {old}: 目标 {new} 已存在")
            ok = False
            continue
        if not config.is_file() or not summary.is_file():
            print(f"SKIP  {old}: 缺少 config.json / summary.json")
            ok = False
            continue

        cfg = json.loads(config.read_text(encoding="utf-8"))
        smy = json.loads(summary.read_text(encoding="utf-8"))
        if cfg.get("tfm_mode") != EXPECTED_TFM:
            print(f"SKIP  {old}: tfm_mode={cfg.get('tfm_mode')} ≠ {EXPECTED_TFM}，不是 C1 配方")
            ok = False
            continue
        if not smy.get("finished"):
            print(f"SKIP  {old}: 未完成（finished 为空）")
            ok = False
            continue
        if ckpt_dst.exists():
            print(f"SKIP  {old}: 目标 checkpoint 目录 {ckpt_dst} 已存在")
            ok = False
            continue

        print(f"PLAN  {old} -> {new}  (epochs={smy.get('epochs')}, "
              f"bestF1={smy.get('best_f1'):.4f}@ep{smy.get('best_epoch')})")
        print(f"      ckpt {ckpt_src} -> {ckpt_dst}")
        if not args.apply:
            continue

        shutil.move(str(src), str(dst))
        if ckpt_src.is_dir():
            shutil.move(str(ckpt_src), str(ckpt_dst))
        else:
            print(f"WARN  checkpoint 目录不存在：{ckpt_src}")
        for name in ("config.json", "summary.json"):
            changed = rewrite_json(dst / dataset / name, old, new)
            print(f"      {name}: 更新键 {changed}")

    if not args.apply:
        print("\n[dry-run] 加 --apply 执行")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
