from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from xbd_project.utils import normalize_image, read_csv


def load_manifest_rows(path: str | Path, split: str | None = None) -> list[dict[str, Any]]:
    rows = read_csv(path)
    if split is None:
        return rows
    return [row for row in rows if row["split"] == split]


def crop_and_pad(
    image: np.ndarray,
    mask: np.ndarray,
    x0: int,
    y0: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    patch_image = image[y0 : y0 + patch_size, x0 : x0 + patch_size]
    patch_mask = mask[y0 : y0 + patch_size, x0 : x0 + patch_size]
    image_pad = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
    mask_pad = np.zeros((patch_size, patch_size), dtype=np.uint8)
    image_pad[: patch_image.shape[0], : patch_image.shape[1]] = patch_image
    mask_pad[: patch_mask.shape[0], : patch_mask.shape[1]] = patch_mask
    return image_pad, mask_pad


class SegmentationAugmentation:
    def __init__(self, config: dict[str, Any], seed: int = 42) -> None:
        self.config = config
        self.random = random.Random(seed)

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.random.random() < float(self.config.get("hflip_prob", 0.0)):
            image = np.ascontiguousarray(np.flip(image, axis=1))
            mask = np.ascontiguousarray(np.flip(mask, axis=1))
        if self.random.random() < float(self.config.get("vflip_prob", 0.0)):
            image = np.ascontiguousarray(np.flip(image, axis=0))
            mask = np.ascontiguousarray(np.flip(mask, axis=0))
        rotate_prob = float(self.config.get("rotate90_prob", 0.0))
        if rotate_prob > 0.0 and self.random.random() < rotate_prob:
            k = self.random.randint(0, 3)
            image = np.ascontiguousarray(np.rot90(image, k))
            mask = np.ascontiguousarray(np.rot90(mask, k))

        photo_prob = float(self.config.get("photometric_prob", 0.0))
        if photo_prob > 0.0 and self.random.random() < photo_prob:
            brightness_limit = float(self.config.get("brightness_limit", 0.0))
            contrast_limit = float(self.config.get("contrast_limit", 0.0))
            brightness = 1.0 + self.random.uniform(-brightness_limit, brightness_limit)
            contrast = 1.0 + self.random.uniform(-contrast_limit, contrast_limit)
            image = image.astype(np.float32)
            image = (image - 127.5) * contrast + 127.5
            image = image * brightness
            image = np.clip(image, 0.0, 255.0).astype(np.uint8)
        return image, mask


class XBDPatchDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        patch_size: int,
        mean: list[float],
        std: list[float],
        augmentation_config: dict[str, Any] | None = None,
        seed: int = 42,
        overfit_subset: int = 0,
    ) -> None:
        rows = load_manifest_rows(manifest_path, split=split)
        if overfit_subset and split == "train":
            rows = rows[:overfit_subset]
        self.rows = rows
        self.patch_size = patch_size
        self.mean = mean
        self.std = std
        self.augmentation = SegmentationAugmentation(augmentation_config or {}, seed=seed) if split == "train" else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        with Image.open(row["image_path"]) as image_handle:
            image = np.array(image_handle.convert("RGB"), dtype=np.uint8)
        with Image.open(row["mask_path"]) as mask_handle:
            mask = np.array(mask_handle, dtype=np.uint8)

        x0 = int(row["x0"])
        y0 = int(row["y0"])
        image_patch, mask_patch = crop_and_pad(image, mask, x0, y0, self.patch_size)
        if self.augmentation is not None:
            image_patch, mask_patch = self.augmentation(image_patch, mask_patch)
        return {
            "image": normalize_image(image_patch, self.mean, self.std),
            "mask": torch.from_numpy(mask_patch.astype(np.int64)),
            "sample_id": row["sample_id"],
            "event": row["event"],
        }


class XBDImageDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        mean: list[float],
        std: list[float],
    ) -> None:
        self.rows = load_manifest_rows(manifest_path, split=split)
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        with Image.open(row["image_path"]) as image_handle:
            image = np.array(image_handle.convert("RGB"), dtype=np.uint8)
        with Image.open(row["mask_path"]) as mask_handle:
            mask = np.array(mask_handle, dtype=np.uint8)
        return {
            "image": normalize_image(image, self.mean, self.std),
            "mask": torch.from_numpy(mask.astype(np.int64)),
            "sample_id": row["sample_id"],
            "event": row["event"],
            "annotation_path": row["annotation_path"],
            "image_path": row["image_path"],
            "mask_path": row["mask_path"],
            "width": int(row["width"]),
            "height": int(row["height"]),
        }


class EventBalancedSampler(Sampler[int]):
    def __init__(self, dataset: XBDPatchDataset, seed: int = 42) -> None:
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        self.event_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(dataset.rows):
            self.event_to_indices[row["event"]].append(idx)
        self.events = sorted(self.event_to_indices)
        self.total_samples = len(dataset.rows)
        self.samples_per_event = math.ceil(self.total_samples / max(len(self.events), 1))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_event * len(self.events)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        event_indices: dict[str, list[int]] = {}
        for event, indices in self.event_to_indices.items():
            shuffled = indices[:]
            rng.shuffle(shuffled)
            event_indices[event] = shuffled
        ordered: list[int] = []
        for sample_idx in range(self.samples_per_event):
            for event in self.events:
                indices = event_indices[event]
                ordered.append(indices[sample_idx % len(indices)])
        rng.shuffle(ordered)
        return iter(ordered)


def make_train_loader(
    config: dict[str, Any],
    split: str = "train",
) -> tuple[Dataset[dict[str, Any]], DataLoader[dict[str, Any]]]:
    dataset = XBDPatchDataset(
        manifest_path=config["data"]["patch_manifest"],
        split=split,
        patch_size=int(config["data"]["patch_size"]),
        mean=list(config["data"]["mean"]),
        std=list(config["data"]["std"]),
        augmentation_config=config.get("augmentation", {}),
        seed=int(config.get("seed", 42)),
        overfit_subset=int(config["training"].get("overfit_subset", 0)),
    )
    sampler_name = config["training"].get("sampler", "uniform")
    sampler = EventBalancedSampler(dataset, seed=int(config.get("seed", 42))) if sampler_name == "event_balanced" else None
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(config["training"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def make_eval_dataset(config: dict[str, Any], split: str) -> XBDImageDataset:
    return XBDImageDataset(
        manifest_path=config["data"]["image_manifest"],
        split=split,
        mean=list(config["data"]["mean"]),
        std=list(config["data"]["std"]),
    )
