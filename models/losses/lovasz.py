"""Binary Lovasz hinge loss (Berman 2018, MIT), equivalent to 2-class lovasz_softmax.

HAM-CD trains with ``CE + 2 * lovasz_softmax(softmax(logits), labels)``; for the
binary case the hinge form on ``logit_fg - logit_bg`` is used here for numerical
stability. Both are the Lovasz extension of IoU.
"""

import torch
import torch.nn.functional as F


def lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    # Binary labels have exact integer prefix counts, including on deterministic CUDA.
    positives = gt_sorted.cumsum(0, dtype=torch.int32).float()
    intersection = gts - positives
    union = gts + (torch.arange(1, p + 1, device=gt_sorted.device) - positives)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_hinge_flat(logits, labels):
    if len(labels) == 0:
        return logits.sum() * 0.0
    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    return torch.dot(F.relu(errors_sorted), grad)


def lovasz_hinge(logits, labels, per_image=True, ignore=255):
    """logits/labels: (B, H, W) and (B, H, W)."""
    if per_image:
        losses = []
        for logit, label in zip(logits, labels):
            if ignore is not None:
                mask = label != ignore
                logit, label = logit[mask], label[mask]
            losses.append(lovasz_hinge_flat(logit, label))
        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()
    if ignore is not None:
        mask = labels != ignore
        logits, labels = logits[mask], labels[mask]
    return lovasz_hinge_flat(logits, labels)


def binary_lovasz_loss(logits, labels, ignore=255):
    """logits: (B, 2, H, W), labels: (B, H, W) with 0/1/ignore."""
    margin = logits[:, 1] - logits[:, 0]
    return lovasz_hinge(margin, labels, per_image=True, ignore=ignore)


def lovasz_softmax_flat(probas, labels, classes="present"):
    """Lovász-Softmax over flattened probabilities (Berman 2018), matching HAM-CD.

    probas: (N, C) after softmax; labels: (N,) integers.
    """
    if probas.numel() == 0:
        return probas.sum() * 0.0
    c = probas.size(1)
    losses = []
    class_to_sum = list(range(c)) if classes in ["all", "present"] else classes
    for cls in class_to_sum:
        fg = (labels == cls).float()
        if classes == "present" and not fg.any():
            continue
        errors = (fg - probas[:, cls]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg[perm])))
    if not losses:
        return probas.sum() * 0.0
    return torch.stack(losses).mean()


def binary_lovasz_softmax_loss(logits, labels, ignore=255):
    """HAM-CD style ``lovasz_softmax(softmax(logits), labels, ignore=255)`` for 2 classes.

    logits: (B, 2, H, W); labels: (B, H, W) with 0/1/ignore. Aggregation is per
    local mini-batch (``per_image=False``), as in HAM-CD.
    """
    prob = logits.float().softmax(dim=1).permute(0, 2, 3, 1).reshape(-1, 2)
    y = labels.reshape(-1)
    valid = y != ignore
    prob, y = prob[valid], y[valid]
    if y.numel() == 0:
        return logits.sum() * 0.0
    return lovasz_softmax_flat(prob, y, classes="present")
