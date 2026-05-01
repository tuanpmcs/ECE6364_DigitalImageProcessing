from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from xbd_project.config import load_config
from xbd_project.utils import colorize_mask, ensure_dir, read_csv


def _find_candidate_runs(run_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    if (run_dir / "config_resolved.yaml").exists():
        candidates.append(run_dir)
    for child in sorted(run_dir.iterdir()) if run_dir.exists() else []:
        if child.is_dir() and (child / "config_resolved.yaml").exists():
            candidates.append(child)
    return candidates


def _model_tag_from_run(run_path: Path) -> str | None:
    lower_name = run_path.name.lower()
    if "segformer" in lower_name:
        return "segformer"
    if "unet" in lower_name:
        return "unet"
    return None


def _select_runs(run_dir: Path, split: str) -> dict[str, Path]:
    selected: dict[str, Path] = {}
    for candidate in _find_candidate_runs(run_dir):
        model_tag = _model_tag_from_run(candidate)
        prediction_dir = candidate / "eval" / split / "predictions"
        metrics_file = candidate / "eval" / split / "metrics" / "per_image_metrics.csv"
        if model_tag and prediction_dir.exists() and metrics_file.exists():
            selected[model_tag] = candidate
    return selected


def _load_per_image_scores(csv_path: Path) -> dict[str, dict[str, float]]:
    rows = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["sample_id"]] = {
                "pixel_miou": float(row["pixel_miou"]),
                "pixel_macro_f1": float(row["pixel_macro_f1"]),
                "building_macro_f1": float(row["building_macro_f1"]),
            }
    return rows


def build_qualitative_figures(run_dir: str | Path, split: str = "test", limit: int = 6) -> Path:
    run_dir = Path(run_dir)
    runs = _select_runs(run_dir, split=split)
    if "unet" not in runs or "segformer" not in runs:
        raise FileNotFoundError("Could not find both U-Net and SegFormer evaluation outputs under the run directory.")

    cache_root = (run_dir / ".mplcache").resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))
    import matplotlib.pyplot as plt

    config = load_config(runs["unet"] / "config_resolved.yaml")
    image_rows = {row["sample_id"]: row for row in read_csv(config["data"]["image_manifest"]) if row["split"] == split}
    unet_scores = _load_per_image_scores(runs["unet"] / "eval" / split / "metrics" / "per_image_metrics.csv")
    segformer_scores = _load_per_image_scores(runs["segformer"] / "eval" / split / "metrics" / "per_image_metrics.csv")

    common_ids = sorted(set(image_rows) & set(unet_scores) & set(segformer_scores))
    ranked = []
    for sample_id in common_ids:
        combined_score = (unet_scores[sample_id]["pixel_miou"] + segformer_scores[sample_id]["pixel_miou"]) / 2.0
        ranked.append((sample_id, combined_score))
    ranked.sort(key=lambda item: item[1], reverse=True)
    half = max(1, limit // 2)
    selected_ids = [sample_id for sample_id, _ in ranked[:half]]
    selected_ids.extend(sample_id for sample_id, _ in ranked[-half:])
    selected_ids = selected_ids[: min(limit, len(selected_ids))]

    output_dir = ensure_dir(run_dir / "figures" / split)
    for rank, sample_id in enumerate(selected_ids, start=1):
        row = image_rows[sample_id]
        image = np.array(Image.open(row["image_path"]).convert("RGB"))
        target = np.array(Image.open(row["mask_path"]), dtype=np.uint8)
        unet_pred = np.array(Image.open(runs["unet"] / "eval" / split / "predictions" / f"{sample_id}.png"), dtype=np.uint8)
        segformer_pred = np.array(
            Image.open(runs["segformer"] / "eval" / split / "predictions" / f"{sample_id}.png"),
            dtype=np.uint8,
        )

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
        axes[0].imshow(image)
        axes[0].set_title("Input")
        axes[1].imshow(colorize_mask(target))
        axes[1].set_title("Ground Truth")
        axes[2].imshow(colorize_mask(unet_pred))
        axes[2].set_title(f"U-Net\nmIoU={unet_scores[sample_id]['pixel_miou']:.3f}")
        axes[3].imshow(colorize_mask(segformer_pred))
        axes[3].set_title(f"SegFormer\nmIoU={segformer_scores[sample_id]['pixel_miou']:.3f}")
        for axis in axes:
            axis.axis("off")
        fig.suptitle(f"{sample_id} ({row['event']})", fontsize=12)
        fig.tight_layout()
        fig.savefig(output_dir / f"{rank:02d}_{sample_id}.png", dpi=180)
        plt.close(fig)
    return output_dir


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create report/presentation figures from model runs.")
    parser.add_argument("--run-dir", required=True, help="Run directory or parent directory containing runs.")
    parser.add_argument("--split", default="test", help="Split to visualize.")
    parser.add_argument("--limit", type=int, default=6, help="Number of examples to export.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    output_dir = build_qualitative_figures(args.run_dir, split=args.split, limit=args.limit)
    print(f"Saved figures to {output_dir}")


if __name__ == "__main__":
    main()
