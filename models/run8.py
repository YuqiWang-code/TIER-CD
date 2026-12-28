"""Run8/Run9 full-validation error partitions and SYSU epoch-59 branch point."""

import json
import shutil
from pathlib import Path

import torch

from .innovations.ecsr import dilate
from .innovations.ecsr_v7 import interior_mask

ERROR_FIELDS = ("fn_interior", "fn_edge", "fp_1px", "fp_2_4px", "fp_far", "fp_empty")
PROBE_EPOCHS = (10, 20, 30, 59)


@torch.no_grad()
def error_counts(pred, mask):
    """First five bins partition FN+FP. Empty-image FP is a subset of far FP."""
    gt = mask == 1
    fn, fp = gt & (pred == 0), (mask == 0) & (pred == 1)
    inside = interior_mask(gt)
    touch = dilate(gt[:, None], 1)[:, 0]
    near = dilate(gt[:, None], 4)[:, 0]
    empty = ~gt.any(dim=(-2, -1), keepdim=True)
    return torch.stack([(fn & inside).sum(), (fn & ~inside).sum(),
                        (fp & touch).sum(), (fp & near & ~touch).sum(),
                        (fp & ~near).sum(), (fp & empty).sum()])


def save_photo_control(run_dir, ckpt_dir):
    """Keep the best up to epoch 59 alongside the resumable diagnostic checkpoint."""
    run_dir, ckpt_dir = Path(run_dir), Path(ckpt_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    # The ordinary best file can be replaced, even at the same rounded F1.
    target = ckpt_dir / "best_through_059.pth"
    shutil.copyfile(summary["best_checkpoint"], target)
    summary["best_checkpoint"] = str(target)
    (run_dir / "summary_through_059.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name in ("train_log.csv", "innovation_stats.jsonl"):
        shutil.copyfile(run_dir / name, run_dir / name.replace(".", "_through_059."))
