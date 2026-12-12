#!/usr/bin/env python3
"""统计变化检测数据集划分、文件完整性与变化像素比例（服务器上运行）。

掩码二值化与 models/data/dataset.py 完全一致：max<=1 用 >0，否则 >=128。
用法：
    python tools/dataset_stats.py --root /share_datasets/CD
    python tools/dataset_stats.py --root /share_datasets/CD --json /tmp/stats.json
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.data.dataset import mask_to_binary  # noqa: E402

DATASETS = ["CDD-CD-256", "LEVIR-CD-256", "SYSU-CD-256", "WHU-CD-256"]
SPLITS = ["train", "val", "test"]


def read_list(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def one_label(path: str) -> tuple[int, int, int, int, float]:
    """返回 (有效像素数, 变化像素数, 原始灰度级数, 错误码, 单 patch 前景比例)。"""
    try:
        arr = np.asarray(Image.open(path))
    except Exception:
        return 0, 0, 0, 1, 0.0
    binary = mask_to_binary(arr)
    changed = int(binary.sum())
    size = int(binary.size)
    return size, changed, int(np.unique(arr).size), 0, changed / max(size, 1)


def scan_split(ds_dir: Path, split: str, workers: int) -> dict:
    list_path = ds_dir / "list" / f"{split}.txt"
    if not list_path.is_file():
        return {"split": split, "error": f"missing list {list_path}"}
    names = read_list(list_path)
    out = {
        "split": split,
        "count": len(names),
        "missing": 0,
        "read_errors": 0,
        "pixels": 0,
        "changed": 0,
        "all_background": 0,
        "label_levels_hist": {},
        "fg_p50": None,
        "fg_p90": None,
    }
    jobs = []
    for name in names:
        paths = {k: ds_dir / k / name for k in ("A", "B", "label")}
        missing = [k for k, p in paths.items() if not p.is_file()]
        if missing:
            out["missing"] += 1
            continue
        jobs.append(str(paths["label"]))
    out["dir_counts"] = {k: sum(1 for _ in (ds_dir / k).iterdir()) for k in ("A", "B", "label") if (ds_dir / k).is_dir()}

    ratios = []
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for size, changed, levels, err, ratio in pool.map(one_label, jobs, chunksize=64):
                out["read_errors"] += err
                out["pixels"] += size
                out["changed"] += changed
                ratios.append(ratio)
                if changed == 0:
                    out["all_background"] += 1
                if levels:
                    out["label_levels_hist"][str(levels)] = out["label_levels_hist"].get(str(levels), 0) + 1
    total = out["pixels"]
    out["change_ratio_pct"] = round(100.0 * out["changed"] / total, 4) if total else None
    out["all_background_pct"] = round(100.0 * out["all_background"] / max(len(ratios), 1), 3)
    if ratios:
        out["fg_p50"] = round(float(np.percentile(ratios, 50)) * 100, 4)
        out["fg_p90"] = round(float(np.percentile(ratios, 90)) * 100, 4)
    out["names"] = names
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/share_datasets/CD")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--splits", nargs="*", default=SPLITS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    report: dict = {"root": str(root), "mask_rule": "max<=1 ? >0 : >=128", "datasets": {}}
    for ds in args.datasets:
        ds_dir = root / ds
        if not ds_dir.is_dir():
            print(f"跳过：{ds_dir} 不存在", file=sys.stderr)
            continue
        report["datasets"][ds] = {}
        for split in args.splits:
            res = scan_split(ds_dir, split, args.workers)
            report["datasets"][ds][split] = res
            ratio = res.get("change_ratio_pct")
            print(
                f"{ds:14s} {split:5s} files={res.get('count', 0):6d} missing={res.get('missing', 0):3d} "
                f"err={res.get('read_errors', 0):3d} change={ratio if ratio is not None else 'n/a'}% "
                f"all_bg={res.get('all_background_pct', 0):.2f}%"
            )

    # 跨 split 重名检查（同一个 patch 同时出现在 train/val/test 会泄漏）
    print("\n跨 split 重名：")
    for ds, splits in report["datasets"].items():
        names = {s: set(x.get("names", [])) for s, x in splits.items()}
        report["datasets"][ds]["overlap"] = {
            f"{a}&{b}": len(names.get(a, set()) & names.get(b, set()))
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        }
        print(f"  {ds}: {report['datasets'][ds]['overlap']}")

    print("\n| 数据集 | 总数 | train/val/test | 缺失 | 读取错误 | train change | val change | test change |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds, splits in report["datasets"].items():
        counts = "/".join(str(splits.get(s, {}).get("count", 0)) for s in ("train", "val", "test"))
        total = sum(splits.get(s, {}).get("count", 0) for s in ("train", "val", "test"))
        missing = sum(splits.get(s, {}).get("missing", 0) for s in ("train", "val", "test"))
        errs = sum(splits.get(s, {}).get("read_errors", 0) for s in ("train", "val", "test"))
        ratios = []
        for s in ("train", "val", "test"):
            r = splits.get(s, {}).get("change_ratio_pct")
            ratios.append(f"{r:.3f}%" if r is not None else "-")
        print(f"| {ds} | {total} | {counts} | {missing} | {errs} | " + " | ".join(ratios) + " |")

    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 已写入 {args.json}")


if __name__ == "__main__":
    main()
