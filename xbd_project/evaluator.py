from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from xbd_project.constants import CLASS_NAMES
from xbd_project.metrics import confusion_matrix_from_arrays, summarize_confusion_matrix
from xbd_project.utils import colorize_mask, compute_tile_positions, ensure_dir, read_json, write_json


def predict_full_image(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    tile_size: int,
    stride: int,
    device: torch.device,
    num_classes: int,
) -> np.ndarray:
    model.eval()
    _, height, width = image_tensor.shape
    x_positions = compute_tile_positions(width, tile_size, stride)
    y_positions = compute_tile_positions(height, tile_size, stride)

    logits_sum = torch.zeros((1, num_classes, height, width))
    logits_count = torch.zeros((1, 1, height, width))

    with torch.no_grad():
        for y0 in y_positions:
            for x0 in x_positions:
                tile = image_tensor[:, y0 : y0 + tile_size, x0 : x0 + tile_size]
                padded = torch.zeros((3, tile_size, tile_size), dtype=image_tensor.dtype)
                padded[:, : tile.shape[1], : tile.shape[2]] = tile
                logits = model(padded.unsqueeze(0).to(device)).detach().cpu()
                logits = logits[:, :, : tile.shape[1], : tile.shape[2]]
                logits_sum[:, :, y0 : y0 + tile.shape[1], x0 : x0 + tile.shape[2]] += logits
                logits_count[:, :, y0 : y0 + tile.shape[1], x0 : x0 + tile.shape[2]] += 1.0
    logits_mean = logits_sum / logits_count.clamp_min(1.0)
    prediction = torch.argmax(logits_mean, dim=1).squeeze(0).numpy().astype(np.uint8)
    return prediction


def _polygon_mask(annotation_record: dict[str, Any], width: int, height: int) -> np.ndarray:
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in annotation_record["polygons"]:
        exterior = [tuple(point) for point in polygon[0]]
        if len(exterior) >= 3:
            draw.polygon(exterior, fill=1)
        for hole in polygon[1:]:
            if len(hole) >= 3:
                draw.polygon([tuple(point) for point in hole], fill=0)
    return np.array(canvas, dtype=np.uint8)


def building_level_confusion(
    prediction: np.ndarray,
    annotation_path: str | Path,
    num_classes: int,
) -> np.ndarray:
    annotation = read_json(annotation_path)
    width = int(annotation["image_size"]["width"])
    height = int(annotation["image_size"]["height"])
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for record in annotation["polygons"]:
        ground_truth = int(record["class_id"])
        region = _polygon_mask(record, width, height)
        values = prediction[region == 1]
        if values.size == 0:
            predicted = 0
        else:
            predicted = int(np.bincount(values, minlength=num_classes).argmax())
        confusion[ground_truth, predicted] += 1
    return confusion


def save_confusion_figure(confusion: np.ndarray, title: str, output_path: str | Path) -> None:
    cache_root = Path(output_path).parent / ".mplcache"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.imshow(confusion, cmap="Blues")
    axis.set_title(title)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Ground Truth")
    axis.set_xticks(range(len(CLASS_NAMES)))
    axis.set_yticks(range(len(CLASS_NAMES)))
    axis.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    axis.set_yticklabels(CLASS_NAMES)
    for row in range(confusion.shape[0]):
        for col in range(confusion.shape[1]):
            axis.text(col, row, str(int(confusion[row, col])), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def evaluate_model(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    config: dict[str, Any],
    device: torch.device,
    output_dir: str | Path,
    split: str,
) -> dict[str, Any]:
    num_classes = int(config["data"]["num_classes"])
    tile_size = int(config["evaluation"]["tile_size"])
    tile_stride = int(config["evaluation"]["tile_stride"])
    output_dir = ensure_dir(output_dir)
    prediction_dir = ensure_dir(output_dir / "predictions")
    metrics_dir = ensure_dir(output_dir / "metrics")

    total_pixel_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_building_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_image_rows: list[dict[str, Any]] = []

    for sample in dataset:
        image_tensor = sample["image"]
        target = sample["mask"].numpy().astype(np.uint8)
        prediction = predict_full_image(
            model,
            image_tensor,
            tile_size=tile_size,
            stride=tile_stride,
            device=device,
            num_classes=num_classes,
        )

        pixel_confusion = confusion_matrix_from_arrays(target, prediction, num_classes=num_classes)
        building_confusion = building_level_confusion(
            prediction,
            annotation_path=sample["annotation_path"],
            num_classes=num_classes,
        )
        total_pixel_confusion += pixel_confusion
        total_building_confusion += building_confusion

        pixel_summary = summarize_confusion_matrix(pixel_confusion)
        building_summary = summarize_confusion_matrix(building_confusion)
        per_image_rows.append(
            {
                "sample_id": sample["sample_id"],
                "event": sample["event"],
                "pixel_miou": pixel_summary["miou"],
                "pixel_macro_f1": pixel_summary["macro_f1"],
                "building_macro_f1": building_summary["macro_f1"],
            }
        )

        if bool(config["evaluation"].get("save_predictions", True)):
            Image.fromarray(prediction, mode="L").save(prediction_dir / f"{sample['sample_id']}.png")
            colorize_mask(prediction).save(prediction_dir / f"{sample['sample_id']}_color.png")

    pixel_summary = summarize_confusion_matrix(total_pixel_confusion)
    building_summary = summarize_confusion_matrix(total_building_confusion)
    summary = {
        "split": split,
        "num_images": len(dataset),
        "pixel": pixel_summary,
        "building": building_summary,
        "per_image_metrics_path": str((metrics_dir / "per_image_metrics.csv").resolve()),
    }
    write_json(metrics_dir / "summary.json", summary)

    with (metrics_dir / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "event", "pixel_miou", "pixel_macro_f1", "building_macro_f1"])
        writer.writeheader()
        for row in per_image_rows:
            writer.writerow(row)

    if bool(config["evaluation"].get("save_confusion_figures", True)):
        save_confusion_figure(total_pixel_confusion, f"{split.title()} Pixel Confusion", metrics_dir / "pixel_confusion.png")
        save_confusion_figure(
            total_building_confusion,
            f"{split.title()} Building Confusion",
            metrics_dir / "building_confusion.png",
        )
    return summary
