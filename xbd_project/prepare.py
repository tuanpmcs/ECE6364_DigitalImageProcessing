from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from xbd_project.constants import ALLOWED_MASK_VALUES, RAW_LABEL_TO_ID
from xbd_project.utils import (
    compute_tile_positions,
    ensure_dir,
    image_to_array,
    inverse_sqrt_class_weights,
    overlay_mask_on_image,
    read_json,
    save_mask,
    set_seed,
    write_csv,
    write_json,
)
from xbd_project.wkt import parse_wkt_polygons


@dataclass
class RawSample:
    sample_id: str
    event: str
    image_path: str
    label_path: str
    width: int
    height: int


def canonicalize_label(raw_label: str) -> str:
    return raw_label.strip().lower().replace(" ", "-").replace("_", "-")


def map_label_to_id(raw_label: str) -> int:
    canonical = canonicalize_label(raw_label)
    return RAW_LABEL_TO_ID.get(canonical, RAW_LABEL_TO_ID.get(raw_label, 0))


def infer_event_from_image_name(image_path: Path) -> str:
    stem = image_path.stem
    if stem.endswith("_post_disaster"):
        prefix = stem[: -len("_post_disaster")]
        if "_" in prefix:
            return prefix.rsplit("_", 1)[0]
    if image_path.parent.name == "images" and image_path.parent.parent.name:
        return image_path.parent.parent.name
    return "unknown-event"


def find_label_path(image_path: Path) -> Path | None:
    label_name = f"{image_path.stem}.json"
    candidates = [
        image_path.with_suffix(".json"),
        image_path.parent / label_name,
        image_path.parent.parent / "labels" / label_name,
        Path(str(image_path).replace("/images/", "/labels/")).with_suffix(".json"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def discover_raw_samples(data_root: str | Path) -> list[RawSample]:
    data_root = Path(data_root)
    samples: list[RawSample] = []
    for image_path in sorted(data_root.rglob("*_post_disaster.png")):
        label_path = find_label_path(image_path)
        if label_path is None:
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        sample = RawSample(
            sample_id=image_path.stem,
            event=infer_event_from_image_name(image_path),
            image_path=str(image_path.resolve()),
            label_path=str(label_path.resolve()),
            width=width,
            height=height,
        )
        samples.append(sample)
    return samples


def parse_annotation(label_path: str | Path, width: int, height: int) -> dict[str, Any]:
    raw = read_json(label_path)
    features = raw.get("features", {})
    xy_features = features.get("xy", []) if isinstance(features, dict) else []
    polygons: list[dict[str, Any]] = []
    for feature in xy_features:
        properties = feature.get("properties", {})
        raw_label = properties.get("subtype", "no-damage")
        class_id = map_label_to_id(raw_label)
        wkt = feature.get("wkt") or feature.get("geometry", {}).get("wkt")
        if not wkt:
            continue
        try:
            shapes = parse_wkt_polygons(wkt)
        except ValueError:
            continue
        normalized_shapes: list[list[list[tuple[int, int]]]] = []
        for shape in shapes:
            normalized_rings: list[list[tuple[int, int]]] = []
            for ring in shape.rings:
                coords: list[tuple[int, int]] = []
                for x_val, y_val in ring:
                    x_int = int(np.clip(round(x_val), 0, max(width - 1, 0)))
                    y_int = int(np.clip(round(y_val), 0, max(height - 1, 0)))
                    coords.append((x_int, y_int))
                if len(coords) >= 3:
                    normalized_rings.append(coords)
            if normalized_rings:
                normalized_shapes.append(normalized_rings)
        if normalized_shapes:
            polygons.append(
                {
                    "uid": properties.get("uid", ""),
                    "raw_label": raw_label,
                    "class_id": class_id,
                    "polygons": normalized_shapes,
                }
            )
    return {
        "image_size": {"width": width, "height": height},
        "polygons": polygons,
    }


def rasterize_annotation(annotation: dict[str, Any], width: int, height: int) -> np.ndarray:
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon_record in annotation["polygons"]:
        class_id = int(polygon_record["class_id"])
        for polygon in polygon_record["polygons"]:
            exterior = polygon[0]
            if len(exterior) >= 3:
                draw.polygon(exterior, fill=class_id)
            for hole in polygon[1:]:
                if len(hole) >= 3:
                    draw.polygon(hole, fill=0)
    return np.array(canvas, dtype=np.uint8)


def choose_test_event(samples: list[RawSample]) -> str:
    counts = Counter(sample.event for sample in samples)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def build_split_map(samples: list[RawSample], seed: int) -> tuple[dict[str, str], str]:
    test_event = choose_test_event(samples)
    event_to_samples: dict[str, list[RawSample]] = defaultdict(list)
    for sample in samples:
        event_to_samples[sample.event].append(sample)

    rng = random.Random(seed)
    split_map: dict[str, str] = {}
    for event, event_samples in sorted(event_to_samples.items()):
        if event == test_event:
            for sample in event_samples:
                split_map[sample.sample_id] = "test"
            continue
        shuffled = event_samples[:]
        rng.shuffle(shuffled)
        val_count = 0
        if len(shuffled) > 1:
            val_count = max(1, int(round(len(shuffled) * 0.15)))
            val_count = min(val_count, len(shuffled) - 1)
        val_ids = {sample.sample_id for sample in shuffled[:val_count]}
        for sample in event_samples:
            split_map[sample.sample_id] = "val" if sample.sample_id in val_ids else "train"
    return split_map, test_event


def make_patch_rows(
    samples: list[RawSample],
    annotations_dir: Path,
    masks_dir: Path,
    split_map: dict[str, str],
    patch_size: int,
    stride: int,
    background_keep_probability: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    image_rows: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []
    event_counts = Counter()
    split_counts = Counter()
    patch_counts = Counter()
    train_class_counts = np.zeros(5, dtype=np.int64)
    rng = random.Random(seed)
    unique_sample_splits: dict[str, set[str]] = defaultdict(set)

    for sample in samples:
        annotation_path = annotations_dir / f"{sample.sample_id}.json"
        mask_path = masks_dir / f"{sample.sample_id}.png"
        split = split_map[sample.sample_id]
        event_counts[sample.event] += 1
        split_counts[split] += 1
        unique_sample_splits[sample.sample_id].add(split)

        image_row = {
            "sample_id": sample.sample_id,
            "event": sample.event,
            "split": split,
            "image_path": sample.image_path,
            "mask_path": str(mask_path.resolve()),
            "annotation_path": str(annotation_path.resolve()),
            "label_path": sample.label_path,
            "width": sample.width,
            "height": sample.height,
        }
        image_rows.append(image_row)

        mask = np.array(Image.open(mask_path), dtype=np.uint8)
        x_positions = compute_tile_positions(sample.width, patch_size, stride)
        y_positions = compute_tile_positions(sample.height, patch_size, stride)
        for y0 in y_positions:
            for x0 in x_positions:
                x1 = min(x0 + patch_size, sample.width)
                y1 = min(y0 + patch_size, sample.height)
                patch_mask = mask[y0:y1, x0:x1]
                contains_building = bool(np.any(patch_mask > 0))
                keep_patch = True
                if split == "train" and not contains_building:
                    keep_patch = rng.random() < background_keep_probability
                if not keep_patch:
                    continue
                row = {
                    "sample_id": sample.sample_id,
                    "event": sample.event,
                    "split": split,
                    "image_path": sample.image_path,
                    "mask_path": str(mask_path.resolve()),
                    "annotation_path": str(annotation_path.resolve()),
                    "label_path": sample.label_path,
                    "width": sample.width,
                    "height": sample.height,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "contains_building": int(contains_building),
                }
                patch_rows.append(row)
                patch_counts[split] += 1
                if split == "train":
                    train_class_counts += np.bincount(patch_mask.reshape(-1), minlength=5)

    leakage_failures = [sample_id for sample_id, splits in unique_sample_splits.items() if len(splits) != 1]
    stats = {
        "event_counts": dict(sorted(event_counts.items())),
        "image_split_counts": dict(split_counts),
        "patch_split_counts": dict(patch_counts),
        "train_class_pixel_counts": train_class_counts.tolist(),
        "train_class_weights": inverse_sqrt_class_weights(train_class_counts.tolist()),
        "checks": {
            "event_leakage_train_test": _assert_event_holdout(image_rows),
            "unique_image_split_assignment": len(leakage_failures) == 0,
            "leakage_failure_sample_ids": leakage_failures,
        },
    }
    return image_rows, patch_rows, stats


def _assert_event_holdout(image_rows: list[dict[str, Any]]) -> bool:
    train_val_events = {row["event"] for row in image_rows if row["split"] in {"train", "val"}}
    test_events = {row["event"] for row in image_rows if row["split"] == "test"}
    return train_val_events.isdisjoint(test_events)


def validate_masks(mask_paths: list[Path]) -> bool:
    for mask_path in mask_paths:
        values = set(np.unique(np.array(Image.open(mask_path), dtype=np.uint8)).tolist())
        if not values.issubset(ALLOWED_MASK_VALUES):
            return False
    return True


def generate_qc_overlays(image_rows: list[dict[str, Any]], out_dir: Path, limit: int, seed: int) -> None:
    ensure_dir(out_dir)
    rng = random.Random(seed)
    selected = image_rows[:]
    rng.shuffle(selected)
    for row in selected[: min(limit, len(selected))]:
        image = image_to_array(row["image_path"])
        mask = np.array(Image.open(row["mask_path"]), dtype=np.uint8)
        overlay = overlay_mask_on_image(image, mask)
        overlay.save(out_dir / f"{row['sample_id']}_overlay.png")


def prepare_dataset(
    data_root: str | Path,
    out_root: str | Path,
    patch_size: int = 256,
    stride: int = 256,
    background_keep_probability: float = 0.2,
    seed: int = 42,
    qc_limit: int = 10,
) -> dict[str, Any]:
    set_seed(seed)
    samples = discover_raw_samples(data_root)
    if not samples:
        raise FileNotFoundError(f"No labeled post-disaster images found under {data_root}.")

    out_root = ensure_dir(out_root)
    masks_dir = ensure_dir(out_root / "masks")
    annotations_dir = ensure_dir(out_root / "annotations")
    qc_dir = ensure_dir(out_root / "qc" / "overlays")

    split_map, test_event = build_split_map(samples, seed=seed)

    for sample in samples:
        annotation = parse_annotation(sample.label_path, sample.width, sample.height)
        annotation["sample_id"] = sample.sample_id
        annotation["event"] = sample.event
        annotation_path = annotations_dir / f"{sample.sample_id}.json"
        write_json(annotation_path, annotation)
        mask = rasterize_annotation(annotation, sample.width, sample.height)
        save_mask(masks_dir / f"{sample.sample_id}.png", mask)

    mask_paths = sorted(masks_dir.glob("*.png"))
    image_rows, patch_rows, stats = make_patch_rows(
        samples=samples,
        annotations_dir=annotations_dir,
        masks_dir=masks_dir,
        split_map=split_map,
        patch_size=patch_size,
        stride=stride,
        background_keep_probability=background_keep_probability,
        seed=seed,
    )
    stats["test_event"] = test_event
    stats["checks"]["mask_values_valid"] = validate_masks(mask_paths)
    stats["patch_size"] = patch_size
    stats["stride"] = stride
    stats["background_keep_probability"] = background_keep_probability

    image_fields = [
        "sample_id",
        "event",
        "split",
        "image_path",
        "mask_path",
        "annotation_path",
        "label_path",
        "width",
        "height",
    ]
    patch_fields = image_fields + ["x0", "y0", "x1", "y1", "contains_building"]
    write_csv(out_root / "image_manifest.csv", image_fields, image_rows)
    write_csv(out_root / "patch_manifest.csv", patch_fields, patch_rows)
    write_json(out_root / "stats.json", stats)
    generate_qc_overlays(image_rows, qc_dir, limit=qc_limit, seed=seed)
    return stats


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare xBD/xView2 data for semantic segmentation.")
    parser.add_argument("--data-root", required=True, help="Path to raw xBD/xView2 data root.")
    parser.add_argument("--out-root", required=True, help="Output directory for prepared artifacts.")
    parser.add_argument("--patch-size", type=int, default=256, help="Patch size used for manifests.")
    parser.add_argument("--stride", type=int, default=256, help="Patch stride used for manifests.")
    parser.add_argument(
        "--background-keep-probability",
        type=float,
        default=0.2,
        help="Probability of keeping a background-only training patch.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--qc-limit", type=int, default=10, help="Number of overlay QC images to save.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    stats = prepare_dataset(
        data_root=args.data_root,
        out_root=args.out_root,
        patch_size=args.patch_size,
        stride=args.stride,
        background_keep_probability=args.background_keep_probability,
        seed=args.seed,
        qc_limit=args.qc_limit,
    )
    print(f"Prepared dataset at {args.out_root}")
    print(f"Held-out test event: {stats['test_event']}")
    print(f"Image split counts: {stats['image_split_counts']}")
    print(f"Patch split counts: {stats['patch_split_counts']}")


if __name__ == "__main__":
    main()
