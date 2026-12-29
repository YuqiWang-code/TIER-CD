"""Run10 object and empty-image flips between region and final predictions."""

import cv2
import numpy as np
import torch

from .data.dataset import canonical_dataset

# Train-split Q25 of 8-connected foreground component areas (pixels).
SMALL_AREA = {"LEVIR-CD-256": 429.0, "SYSU-CD-256": 1444.5,
              "WHU-CD-256": 669.0, "CDD-CD-256": 56.0}
OBJECT_GROUPS = ("whole_miss", "partial_hit", "full_hit", "small", "empty")
FLIPS = ("fn_to_tp", "tp_to_fn", "fp_to_tn", "tn_to_fp")
OBJECT_FIELDS = tuple(f"object_{g}_{k}" for g in OBJECT_GROUPS for k in ("n", *FLIPS)) + (
    "object_recovered", "object_lost", "object_small_recovered", "object_small_lost",
)
_BAND = np.ones((9, 9), dtype=np.uint8)


class Components:
    """8-connected GT components. Index zero is always the background."""

    def __init__(self, mask, threshold):
        self.background = mask == 0
        _, self.labels, stats, _ = cv2.connectedComponentsWithStats(
            (mask == 1).astype(np.uint8), connectivity=8)
        self.area = stats[:, cv2.CC_STAT_AREA]
        self.exists = np.arange(len(self.area)) > 0
        self.small = self.exists & (self.area <= threshold)

    def hits(self, pred):
        return np.bincount(self.labels[pred], minlength=len(self.area))

    def groups(self, hits):
        return {
            "whole_miss": self.exists & (hits == 0),
            "partial_hit": self.exists & (hits > 0) & (hits < self.area),
            "full_hit": self.exists & (hits == self.area),
            "small": self.small,
        }

    def band(self, ids):
        """Valid background within four pixels of any of the selected objects."""
        return self.background & (cv2.dilate(ids.astype(np.uint8)[self.labels], _BAND) != 0)


def object_flips(region_pred, pred, mask, dataset):
    """Count b -> b+r flips by the original hit status and object size.

    Foreground counts use the object itself. FP counts use the union of its
    group's four-pixel exterior bands. Bands of different groups can overlap.
    Empty images contribute their entire valid background.
    """
    threshold = SMALL_AREA[canonical_dataset(dataset)]
    total = dict.fromkeys(OBJECT_FIELDS, 0)
    arrays = torch.stack((region_pred.byte(), pred.byte(), mask.byte())).cpu().numpy()
    for a, b, y in zip(*arrays):
        base, final = a.astype(bool), b.astype(bool)
        up, down = ~base & final, base & ~final
        if not (y == 1).any():
            total["object_empty_n"] += 1
            total["object_empty_fp_to_tn"] += np.count_nonzero(down & (y == 0))
            total["object_empty_tn_to_fp"] += np.count_nonzero(up & (y == 0))
            continue
        objects = Components(y, threshold)
        hits = objects.hits(base)
        raised, lowered = objects.hits(up), objects.hits(down)
        final_hits = hits + raised - lowered
        found = objects.exists & (hits == 0) & (final_hits > 0)
        lost = objects.exists & (hits > 0) & (final_hits == 0)
        total["object_recovered"] += int(found.sum())
        total["object_lost"] += int(lost.sum())
        total["object_small_recovered"] += int((found & objects.small).sum())
        total["object_small_lost"] += int((lost & objects.small).sum())
        for group, ids in objects.groups(hits).items():
            if not ids.any():
                continue
            prefix = f"object_{group}_"
            total[prefix + "n"] += int(ids.sum())
            total[prefix + "fn_to_tp"] += int(raised[ids].sum())
            total[prefix + "tp_to_fn"] += int(lowered[ids].sum())
            if raised[0] or lowered[0]:
                band = objects.band(ids)
                total[prefix + "fp_to_tn"] += np.count_nonzero(down & band)
                total[prefix + "tn_to_fp"] += np.count_nonzero(up & band)
    return total
