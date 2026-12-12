"""Binary change-detection dataset for the four benchmark datasets.

The shared server (`/share_datasets/CD`) stores pre-cropped 256x256 patches:

    <root>/<dataset>-256/A/<name>        # time 1
    <root>/<dataset>-256/B/<name>        # time 2
    <root>/<dataset>-256/label/<name>    # 0/255 mask
    <root>/<dataset>-256/list/{train,val,test}.txt

The loader also accepts the classic per-split layout

    <root>/<dataset>/<split>/{T1,T2,GT}/<name>

so the same code works if the raw official releases are used later.

Masks may be 0/1 or 0/255 (CDD ships JPEG masks); binarisation keeps ``>0``
for 0/1 masks and ``>=128`` otherwise.
"""

import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

#: Aliases accepted on the command line -> directory name under the data root.
DATASET_ALIASES = {
    "levir": "LEVIR-CD-256",
    "levir-cd": "LEVIR-CD-256",
    "levir-cd+": "LEVIR-CD-256",
    "levir-cd-256": "LEVIR-CD-256",
    "sysu": "SYSU-CD-256",
    "sysu-cd": "SYSU-CD-256",
    "sysu-cd-256": "SYSU-CD-256",
    "whu": "WHU-CD-256",
    "whu-cd": "WHU-CD-256",
    "whu-cd-256": "WHU-CD-256",
    "cdd": "CDD-CD-256",
    "cdd-cd": "CDD-CD-256",
    "cdd-cd-256": "CDD-CD-256",
}


def canonical_dataset(name):
    """Return the on-disk dataset directory name for a CLI alias."""
    key = name.strip().lower()
    return DATASET_ALIASES.get(key, name.strip())


def _read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _read_mask(path):
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.max(initial=0) <= 1:
        return (arr > 0).astype(np.uint8)
    return (arr >= 128).astype(np.uint8)


def _read_list(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def _normalize(img):
    x = img.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.transpose(x, (2, 0, 1))


def _random_crop_pair(t1, t2, mask, size):
    h, w = mask.shape
    H, W = max(size, h), max(size, w)
    if (H, W) != (h, w):
        pt1 = np.zeros((H, W, 3), np.uint8)
        pt2 = np.zeros((H, W, 3), np.uint8)
        pm = np.zeros((H, W), np.uint8)
        top = random.randint(0, H - h)
        left = random.randint(0, W - w)
        pt1[top:top + h, left:left + w] = t1
        pt2[top:top + h, left:left + w] = t2
        pm[top:top + h, left:left + w] = mask
        t1, t2, mask = pt1, pt2, pm
        h, w = H, W
    top = random.randint(0, h - size)
    left = random.randint(0, w - size)
    t1 = t1[top:top + size, left:left + size]
    t2 = t2[top:top + size, left:left + size]
    mask = mask[top:top + size, left:left + size]
    return t1, t2, mask


def _augment(t1, t2, mask, size):
    t1, t2, mask = _random_crop_pair(t1, t2, mask, size)
    if random.random() < 0.5:
        t1, t2, mask = np.fliplr(t1), np.fliplr(t2), np.fliplr(mask)
    if random.random() < 0.5:
        t1, t2, mask = np.flipud(t1), np.flipud(t2), np.flipud(mask)
    k = random.randrange(4)
    if k:
        t1, t2, mask = np.rot90(t1, k).copy(), np.rot90(t2, k).copy(), np.rot90(mask, k).copy()
    if random.random() < 0.5:
        t1, t2 = t2, t1
    return t1, t2, mask


class ChangeDetectionDataset(Dataset):
    """Samples are ``(t1, t2, mask, name)`` with images as float CHW tensors."""

    def __init__(self, root, dataset, split="train", crop_size=256, train=False, limit=None):
        self.dataset_dir = canonical_dataset(dataset)
        self.root_dir = os.path.join(root, self.dataset_dir)
        if not os.path.isdir(self.root_dir):
            raise FileNotFoundError(f"dataset directory not found: {self.root_dir}")

        list_dir = os.path.join(self.root_dir, "list")
        if os.path.isdir(list_dir) and os.path.isdir(os.path.join(self.root_dir, "A")):
            self.layout = "patches"
            self.split_dir = self.root_dir
            self.records = self._patch_records(list_dir, split)
        else:
            self.layout = "splits"
            self.split_dir = os.path.join(self.root_dir, split)
            self.records = self._split_records(self.split_dir)

        if limit is not None and limit > 0:
            self.records = self.records[:limit]
        if not self.records:
            raise RuntimeError(f"no samples found for {self.dataset_dir}/{split}")

        self.split = split
        self.crop_size = crop_size
        self.train = train

    def _patch_records(self, list_dir, split):
        list_path = os.path.join(list_dir, f"{split}.txt")
        if not os.path.isfile(list_path):
            raise FileNotFoundError(f"split list not found: {list_path}")
        records = []
        for name in _read_list(list_path):
            a = os.path.join(self.root_dir, "A", name)
            b = os.path.join(self.root_dir, "B", name)
            m = os.path.join(self.root_dir, "label", name)
            if not (os.path.isfile(a) and os.path.isfile(b) and os.path.isfile(m)):
                raise FileNotFoundError(f"missing patch for {name}: {a} / {b} / {m}")
            records.append((a, b, m, name))
        return records

    def _split_records(self, split_dir):
        gt_dir = os.path.join(split_dir, "GT")
        if not os.path.isdir(gt_dir):
            raise FileNotFoundError(f"split directory not found: {split_dir}")
        records = []
        for name in sorted(os.listdir(gt_dir)):
            if name.lower().endswith(IMG_EXTS):
                records.append((
                    os.path.join(split_dir, "T1", name),
                    os.path.join(split_dir, "T2", name),
                    os.path.join(gt_dir, name),
                    name,
                ))
        return records

    @property
    def names(self):
        return [r[3] for r in self.records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        a, b, m, name = self.records[index]
        t1 = _read_rgb(a)
        t2 = _read_rgb(b)
        mask = _read_mask(m)
        if self.train:
            t1, t2, mask = _augment(t1, t2, mask, self.crop_size)
        return (
            torch.from_numpy(_normalize(t1)),
            torch.from_numpy(_normalize(t2)),
            torch.from_numpy(mask.astype(np.int64)),
            name,
        )
