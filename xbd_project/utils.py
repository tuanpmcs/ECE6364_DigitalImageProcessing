from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image, ImageColor

from xbd_project.constants import CLASS_COLORS


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def write_csv(path: str | Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_to_array(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def mask_to_array(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image, dtype=np.uint8)


def save_mask(path: str | Path, mask: np.ndarray) -> None:
    Image.fromarray(mask.astype(np.uint8), mode="L").save(path)


def normalize_image(image: np.ndarray, mean: list[float], std: list[float]) -> torch.Tensor:
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


def denormalize_image(tensor: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    image = tensor.detach().cpu() * std_tensor + mean_tensor
    image = image.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (image * 255.0).astype(np.uint8)


def colorize_mask(mask: np.ndarray) -> Image.Image:
    palette = np.zeros((256, 3), dtype=np.uint8)
    for class_id, color in CLASS_COLORS.items():
        palette[class_id] = color
    colorized = Image.fromarray(mask.astype(np.uint8), mode="P")
    colorized.putpalette(palette.flatten().tolist())
    return colorized.convert("RGB")


def overlay_mask_on_image(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = Image.fromarray(image.astype(np.uint8), mode="RGB")
    mask_rgb = colorize_mask(mask)
    return Image.blend(base, mask_rgb, alpha=alpha)


def chunked(iterable: list[Any], size: int) -> list[list[Any]]:
    return [iterable[idx : idx + size] for idx in range(0, len(iterable), size)]


def compute_tile_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    if positions[-1] != length - tile_size:
        positions.append(length - tile_size)
    return positions


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def timestamp_string() -> str:
    import datetime as _dt

    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_dict(value, prefix=full_key))
        else:
            flattened[full_key] = value
    return flattened


def inverse_sqrt_class_weights(counts: list[int]) -> list[float]:
    weights: list[float] = []
    for count in counts:
        weights.append(1.0 / math.sqrt(max(count, 1)))
    total = sum(weights) or 1.0
    return [weight * len(weights) / total for weight in weights]


def resolve_env_path(path: str | Path) -> Path:
    return Path(os.path.expandvars(str(path))).expanduser()
