#!/usr/bin/env python
"""Read-only summariser for strict validation runs (Run1).

It reads ``outputs/<version>/<run>/<canonical dataset>/`` artefacts only:
config.json, summary.json, train_log.csv and complexity.json.  Test metrics are
deliberately ignored so that combination screening cannot peek at test.

Every run must be a complete 200-epoch strict/val run; rows are checked so a
truncated log or an eval-on-test log cannot be summarised silently.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

CANONICAL = ("LEVIR-CD-256", "WHU-CD-256", "SYSU-CD-256", "CDD-CD-256")
PASS_DELTA = 0.005  # +0.50 percentage points in raw fraction
TAIL_TOL = -0.003  # last-20 mean may not drop more than 0.30 pp


def _fail(message: str) -> "NoReturn":
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def _find_run_dir(root: Path, run: str, dataset: Optional[str]) -> Path:
    run_dir = root / run
    if not run_dir.is_dir():
        _fail(f"run directory not found: {run_dir}")
    if dataset:
        target = run_dir / dataset
        if not target.is_dir():
            _fail(f"dataset directory not found: {target}")
        return target
    candidates = [
        p for p in run_dir.iterdir() if p.is_dir() and p.name in CANONICAL
    ]
    if len(candidates) != 1:
        _fail(
            f"{run_dir} must contain exactly one canonical dataset directory, "
            f"found: {[p.name for p in candidates]}"
        )
    return candidates[0]


def _load(run: str, root: Path, dataset: Optional[str]) -> Dict[str, Any]:
    d = _find_run_dir(root, run, dataset)
    cfg_path, sum_path, log_path = d / "config.json", d / "summary.json", d / "train_log.csv"
    for p in (cfg_path, sum_path, log_path):
        if not p.is_file():
            _fail(f"missing artefact: {p}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    if cfg.get("protocol") != "strict" or cfg.get("eval_split") != "val":
        _fail(f"{run}: protocol={cfg.get('protocol')} eval_split={cfg.get('eval_split')}, need strict/val")
    if int(cfg.get("epochs", -1)) != 200:
        _fail(f"{run}: epochs={cfg.get('epochs')}, need 200")
    with log_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 200:
        _fail(f"{run}: train_log.csv has {len(rows)} rows, need 200")
    if [int(r["epoch"]) for r in rows] != list(range(200)):
        _fail(f"{run}: epochs are not 0..199")
    if any(r["protocol"] != "strict" or r["eval_split"] != "val" for r in rows):
        _fail(f"{run}: some rows are not strict/val")
    for r in rows:
        try:
            f1 = float(r["f1"])
        except (KeyError, ValueError):
            _fail(f"{run}: row {r.get('epoch')} has no valid f1")
        if f1 != f1:  # NaN
            _fail(f"{run}: NaN f1 at epoch {r.get('epoch')}")
    if summary.get("best_f1") is None or summary.get("best_epoch") is None:
        _fail(f"{run}: summary.json lacks best_f1/best_epoch")

    best = max(rows, key=lambda r: float(r["f1"]))
    best_f1 = float(best["f1"])
    tail = statistics.mean(float(r["f1"]) for r in rows[-20:])
    complexity_path = d / "complexity.json"
    complexity = (
        json.loads(complexity_path.read_text(encoding="utf-8"))
        if complexity_path.is_file()
        else {}
    )
    return {
        "run": run,
        "dir": str(d),
        "dataset": cfg.get("dataset"),
        "tfm_mode": cfg.get("tfm_mode"),
        "aug": cfg.get("aug"),
        "loss_type": cfg.get("loss_type"),
        "deep_supervision": bool(cfg.get("deep_supervision", False)),
        "best_epoch": int(best["epoch"]),
        "best_f1": best_f1,
        "summary_best_f1": float(summary["best_f1"]),
        "last20_f1": tail,
        "drop": best_f1 - tail,
        "best_recall": float(best["recall"]),
        "best_precision": float(best["precision"]),
        "best_pred_fg": float(best.get("pred_fg_ratio") or 0.0),
        "gt_fg": float(best.get("gt_fg_ratio") or 0.0),
        "last_recall": float(rows[-1]["recall"]),
        "last_precision": float(rows[-1]["precision"]),
        "deploy_params_m": complexity.get("deploy_params_m", summary.get("params_m")),
        "flops_g": complexity.get("flops_g", summary.get("flops_g")),
        "best_checkpoint": summary.get("best_checkpoint"),
    }


def _delta(value: float, parent: float) -> float:
    return value - parent


def _verdict(child: Dict[str, Any], parent: Dict[str, Any]) -> Dict[str, Any]:
    d_best = _delta(child["best_f1"], parent["best_f1"])
    d_tail = _delta(child["last20_f1"], parent["last20_f1"])
    d_recall = _delta(child["best_recall"], parent["best_recall"])
    passed = d_best >= PASS_DELTA and d_tail >= TAIL_TOL
    if d_best < 0.003:
        label = "noise"
    elif d_best < PASS_DELTA:
        label = "below_bar"
    elif passed:
        label = "pass"
    else:
        label = "unstable"
    return {
        "parent": parent["run"],
        "delta_best": d_best,
        "delta_tail20": d_tail,
        "delta_best_recall": d_recall,
        "passed": passed,
        "label": label,
        "recall_warning": d_recall < -0.01,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/v0_baseline", help="outputs/<version> directory")
    parser.add_argument("--dataset", default=None, help="canonical dataset dir (default: auto)")
    parser.add_argument("--parent", default=None, help="parent run name for paired deltas")
    parser.add_argument("--json-out", default=None, help="write the summary as JSON")
    parser.add_argument("runs", nargs="+", help="run names")
    args = parser.parse_args(argv)

    root = Path(args.root)
    data = [_load(run, root, args.dataset) for run in args.runs]
    parent = _load(args.parent, root, args.dataset) if args.parent else None

    header = (
        f"{'run':38s} {'tfm':9s} {'aug':7s} {'loss':7s} {'DS':3s} "
        f"{'best_ep':>7s} {'bestF1':>8s} {'tail20':>8s} {'drop':>7s} "
        f"{'bestR':>7s} {'bestP':>7s} {'lastR':>7s} {'lastP':>7s} "
        f"{'predFG':>7s} {'gtFG':>6s} {'M':>6s} {'G':>7s}"
    )
    print(header)
    print("-" * len(header))
    results = []
    for run in data:
        verdict = _verdict(run, parent) if parent else None
        results.append({"run": run, "verdict": verdict})
        print(
            f"{run['run']:38s} {str(run['tfm_mode']):9s} {str(run['aug']):7s} "
            f"{str(run['loss_type']):7s} {str(run['deep_supervision']):3s} "
            f"{run['best_epoch']:7d} {run['best_f1']:8.4f} {run['last20_f1']:8.4f} "
            f"{run['drop']:7.4f} {run['best_recall']:7.4f} {run['best_precision']:7.4f} "
            f"{run['last_recall']:7.4f} {run['last_precision']:7.4f} "
            f"{run['best_pred_fg']:7.4f} {run['gt_fg']:6.4f} "
            f"{float(run['deploy_params_m'] or 0):6.3f} {float(run['flops_g'] or 0):7.3f}"
        )
        if verdict:
            mark = "PASS" if verdict["passed"] else f"FAIL({verdict['label']})"
            print(
                f"  vs {verdict['parent']}: best {verdict['delta_best'] * 100:+.3f} pp, "
                f"tail20 {verdict['delta_tail20'] * 100:+.3f} pp, "
                f"bestRecall {verdict['delta_best_recall'] * 100:+.3f} pp -> {mark}"
                + (" [recall drop > 1 pp: inspect FP/FN]" if verdict["recall_warning"] else "")
            )
    if parent:
        print(
            f"\nthresholds: best >= {PASS_DELTA * 100:.1f} pp and tail20 >= "
            f"{TAIL_TOL * 100:.1f} pp vs parent ({parent['run']})"
        )
    if args.json_out:
        payload = {
            "runs": results,
            "parent": parent,
            "thresholds": {"best_delta": PASS_DELTA, "tail20_delta": TAIL_TOL},
        }
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
