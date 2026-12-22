"""Dataset-level binary metrics from a global confusion matrix (TP/FP/TN/FN)."""

import torch
import torch.distributed as dist


def metrics_from_counts(tp, fp, fn, tn):
    """Binary metrics from a global confusion matrix using the project's epsilon-regularised formulas."""
    total = tp + fp + fn + tn
    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    oa = (tp + tn) / (total + eps)
    iou = tp / (tp + fp + fn + eps)
    expected = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / (total * total + eps)
    kappa = (oa - expected) / (1.0 - expected + eps)
    return {
        "recall": recall,
        "precision": precision,
        "oa": oa,
        "f1": f1,
        "iou": iou,
        "kappa": kappa,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


class ConfusionMatrix:
    def __init__(self, num_classes=2, device="cpu"):
        self.num_classes = num_classes
        self.device = device
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    def reset(self):
        self.mat.zero_()

    @torch.no_grad()
    def update(self, pred, target):
        valid = (target >= 0) & (target < self.num_classes)
        idx = self.num_classes * target[valid].long() + pred[valid].long()
        counts = torch.bincount(idx, minlength=self.num_classes ** 2)
        self.mat += counts.reshape(self.num_classes, self.num_classes)

    def all_reduce(self):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.mat, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def compute(self):
        mat = self.mat.to("cpu")
        tp = mat[1, 1].item()
        fp = mat[0, 1].item()
        fn = mat[1, 0].item()
        tn = mat[0, 0].item()
        return metrics_from_counts(tp, fp, fn, tn)
