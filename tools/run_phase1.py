#!/usr/bin/env python
"""Run1 phase-1 driver: B1 -> B2 -> B3 (SYSU, seed42, strict, val-only).

The decisions are made with the pre-registered rules from
``docs/已归档的想法和快照/v0_baseline/TIER-CD_Run1_Final_Baseline_Validation.md``:

* pass if Best Val F1 improves by >= 0.50 pp AND the last-20-epoch mean drops
  by no more than 0.30 pp versus the parent;
* recall drop > 1 pp is recorded as a warning for manual inspection;
* B2 adds softmax Lovasz on the selected parent (aug from B1 decision);
* B3 adds deep supervision on the selected parent (loss from B2 decision).

The script never runs test.  It writes every decision and the resulting C1
candidate to ``docs/已归档的想法和快照/v0_baseline/`` (server repo checkout).  If a run already
finished (summary.json + 200-row CSV), it is reused instead of retrained.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import summarize_run1_val as val  # noqa: E402

T1_RUN = "Run1_T1_sysu_seed42_strict"
PASS_DELTA = val.PASS_DELTA
TAIL_TOL = val.TAIL_TOL


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    log_path = Path("/home/yqwang/outputs/TIER-CD/v0_baseline/Run1_phase1_driver.log")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def gpu_free_mib(gpu: str) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0].strip())


def ensure_gpu_free(gpu: str, min_free_mib: int = 12000) -> None:
    """Only the selected card is checked: the user explicitly reserved GPU1 while
    CASA-CD keeps GPU0.  Concurrency with our own parallel runs is intentional, so
    we only require enough free memory (and never preempt a foreign process)."""
    try:
        apps = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        apps = ""
    if apps:
        log(f"GPU{gpu} 已有计算进程 {apps.split()[:6]}，按并行口径继续（仅检查显存）")
    free = gpu_free_mib(gpu)
    if free < min_free_mib:
        raise RuntimeError(f"GPU{gpu} 空闲显存不足（free={free} MiB，需 >= {min_free_mib} MiB）")


def read_flags(config: Dict[str, Any]) -> List[str]:
    flags = [
        "--tfm-mode", str(config.get("tfm_mode", "diff_mean")),
        "--aug", str(config.get("aug", "basic")),
        "--loss-type", str(config.get("loss_type", "hinge")),
    ]
    if config.get("deep_supervision"):
        flags.append("--deep-supervision")
    return flags


def flags_dict(flags: List[str]) -> Dict[str, Any]:
    d = {"tfm_mode": "diff_mean", "aug": "basic", "loss_type": "hinge", "deep_supervision": False}
    for i, tok in enumerate(flags):
        if tok == "--tfm-mode":
            d["tfm_mode"] = flags[i + 1]
        elif tok == "--aug":
            d["aug"] = flags[i + 1]
        elif tok == "--loss-type":
            d["loss_type"] = flags[i + 1]
        elif tok == "--deep-supervision":
            d["deep_supervision"] = True
    return d


def run_dir(outputs_root: Path, run: str) -> Path:
    return outputs_root / run / "SYSU-CD-256"


def run_ready(outputs_root: Path, run: str) -> bool:
    d = run_dir(outputs_root, run)
    csv_path, summary = d / "train_log.csv", d / "summary.json"
    if not (csv_path.is_file() and summary.is_file()):
        return False
    try:
        val._load(run, outputs_root, "SYSU-CD-256")
        return True
    except SystemExit:
        return False


def train(exp: str, flags: List[str], repo: Path, port: int, gpu: str, nproc: str,
          min_free_mib: int) -> None:
    ensure_gpu_free(gpu, min_free_mib)
    env = dict(os.environ, PORT=str(port), GPUS=gpu, NPROC=nproc)
    cmd = [
        "bash", str(repo / "train_scripts/v0_baseline/Run1/train_one.sh"),
        exp, "SYSU", "42", *flags, "--resume", "none",
    ]
    log(f"START {exp}: {' '.join(flags)} (port={port}, GPU={gpu}, nproc={nproc})")
    with subprocess.Popen(cmd, cwd=repo, env=env) as proc:
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"{exp} training failed with exit code {code}")
    log(f"DONE  {exp}")


def metrics(run: str, outputs_root: Path) -> Dict[str, Any]:
    return val._load(run, outputs_root, "SYSU-CD-256")


def verdict(child: Dict[str, Any], parent: Dict[str, Any]) -> Dict[str, Any]:
    return val._verdict(child, parent)


def run_stage(
    name: str,
    flags: List[str],
    parent_run: str,
    outputs_root: Path,
    repo: Path,
    port: int,
    gpu: str,
    nproc: str,
    min_free_mib: int,
) -> Dict[str, Any]:
    run = f"Run1_{name}_sysu_seed42_strict"
    d = run_dir(outputs_root, run)
    if d.exists():
        if not run_ready(outputs_root, run):
            log(f"ATTACH {run}: 目录已存在但未完成，等待正在运行的训练结束（不重训、不覆盖）")
            deadline = time.time() + 12 * 3600
            while not run_ready(outputs_root, run):
                if time.time() > deadline:
                    raise RuntimeError(f"{run} 等待超过 12h 仍未完成；请人工检查后重跑")
                time.sleep(60)
            log(f"ATTACH {run}: 已完成")
        else:
            log(f"REUSE {run} (already complete)")
    else:
        train(name, flags, repo, port, gpu, nproc, min_free_mib)
    child = metrics(run, outputs_root)
    parent = metrics(parent_run, outputs_root)
    v = verdict(child, parent)
    record = {
        "stage": name,
        "run": run,
        "flags": flags_dict(flags),
        "parent": parent_run,
        "best_epoch": child["best_epoch"],
        "best_f1": child["best_f1"],
        "last20_f1": child["last20_f1"],
        "best_recall": child["best_recall"],
        "best_precision": child["best_precision"],
        "parent_best_f1": parent["best_f1"],
        "parent_last20_f1": parent["last20_f1"],
        "delta_best": v["delta_best"],
        "delta_tail20": v["delta_tail20"],
        "delta_best_recall": v["delta_best_recall"],
        "passed": v["passed"],
        "label": v["label"],
        "recall_warning": v["recall_warning"],
        "checkpoint": child["best_checkpoint"],
    }
    log(
        f"{name}: bestF1={child['best_f1']:.6f} tail20={child['last20_f1']:.6f} "
        f"vs parent {parent_run}: dBest={v['delta_best'] * 100:+.3f}pp "
        f"dTail={v['delta_tail20'] * 100:+.3f}pp -> {'PASS' if v['passed'] else 'FAIL/' + v['label']}"
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", default="/home/yqwang/outputs/TIER-CD/v0_baseline")
    parser.add_argument("--repo", default=str(REPO))
    parser.add_argument("--gpu", default="1", help="nvidia-smi index to use (user reserved GPU1)")
    parser.add_argument("--nproc", default="1", help="torchrun processes; 1 keeps global batch16 on one card")
    parser.add_argument("--min-free-mib", type=int, default=12000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if shutil.which("nvidia-smi") is None:
        raise SystemExit("nvidia-smi 不存在：本脚本只能在服务器执行")
    outputs_root = Path(args.outputs_root)
    repo = Path(args.repo)
    if not (repo / "train_scripts/v0_baseline/Run1/train_one.sh").is_file():
        raise SystemExit(f"找不到 train_one.sh（repo={repo}）")
    if not run_ready(outputs_root, T1_RUN):
        raise SystemExit(f"父对照 {T1_RUN} 不完整，先完成 P0 T1")

    stages: List[Dict[str, Any]] = []
    t1 = metrics(T1_RUN, outputs_root)

    # B1: T1 + strong augmentation.
    b1_flags = ["--tfm-mode", "diff_mean", "--aug", "strong", "--loss-type", "hinge"]
    b1 = run_stage("B1", b1_flags, T1_RUN, outputs_root, repo, 29571,
                   args.gpu, args.nproc, args.min_free_mib)
    stages.append(b1)

    aug = "strong" if b1["passed"] else "basic"
    parent2 = b1["run"] if b1["passed"] else T1_RUN
    parent2_metrics = metrics(parent2, outputs_root)

    # B2: parent + softmax Lovasz.
    b2_flags = ["--tfm-mode", "diff_mean", "--aug", aug, "--loss-type", "softmax"]
    b2 = run_stage("B2", b2_flags, parent2, outputs_root, repo, 29572,
                   args.gpu, args.nproc, args.min_free_mib)
    stages.append(b2)

    loss = "softmax" if b2["passed"] else parent2_metrics["loss_type"]
    parent3 = b2["run"] if b2["passed"] else parent2
    parent3_metrics = metrics(parent3, outputs_root)

    # B3: parent + deep supervision.
    b3_flags = ["--tfm-mode", "diff_mean", "--aug", aug, "--loss-type", loss, "--deep-supervision"]
    b3 = run_stage("B3", b3_flags, parent3, outputs_root, repo, 29573,
                   args.gpu, args.nproc, args.min_free_mib)
    stages.append(b3)

    if b3["passed"]:
        c1_flags = b3_flags
        source = b3["run"]
    elif b2["passed"]:
        c1_flags = b2_flags
        source = b2["run"]
    elif b1["passed"]:
        c1_flags = b1_flags
        source = b1["run"]
    else:
        c1_flags = read_flags(t1)
        source = T1_RUN

    candidate = {
        "baseline_id": "C1_candidate",
        "status": "candidate_pending_seed_confirmation",
        "created": now(),
        "dataset": "SYSU-CD-256",
        "seed": 42,
        "flags": flags_dict(c1_flags),
        "flags_argv": c1_flags,
        "source_run": source,
        "source_best_epoch": (b3 if b3["passed"] else b2 if b2["passed"] else b1 if b1["passed"] else t1)["best_epoch"],
        "source_best_val_f1": (b3 if b3["passed"] else b2 if b2["passed"] else b1 if b1["passed"] else t1)["best_f1"],
        "checkpoint": (b3 if b3["passed"] else b2 if b2["passed"] else b1 if b1["passed"] else t1)["best_checkpoint"],
        "thresholds": {"best_delta": PASS_DELTA, "tail20_delta": TAIL_TOL},
        "note": "阶段一候选；需按任务书阶段二补 seed43/44 配对确认后才能冻结。",
    }
    payload = {
        "created": now(),
        "dataset": "SYSU-CD-256",
        "seed": 42,
        "thresholds": {"best_delta": PASS_DELTA, "tail20_delta": TAIL_TOL},
        "stages": stages,
        "c1_candidate": candidate,
    }

    docs = repo / "docs/已归档的想法和快照/v0_baseline"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "Run1_phase1_decisions.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (docs / "Run1_C1_candidate.json").write_text(
        json.dumps(candidate, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log(f"phase1 finished: C1 candidate source={source} flags={candidate['flags']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - driver must leave a clear traceback
        import traceback

        traceback.print_exc()
        log(f"ABORT: {exc}")
        raise
