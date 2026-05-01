#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from xbd_project.config import load_config
from xbd_project.engine import evaluate_checkpoint, train_model
from xbd_project.prepare import prepare_dataset


SMOKE_ROOT = Path("/tmp/xbd_smoke")
RAW_ROOT = SMOKE_ROOT / "raw"
PREPARED_ROOT = SMOKE_ROOT / "prepared"


def square_polygon(x0: int, y0: int, size: int) -> str:
    x1 = x0 + size
    y1 = y0 + size
    return f"POLYGON (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"


def make_feature(uid: str, subtype: str, x0: int, y0: int, size: int) -> dict:
    return {
        "properties": {"uid": uid, "subtype": subtype},
        "wkt": square_polygon(x0, y0, size),
    }


def create_mock_xbd() -> None:
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    for event_idx, event in enumerate(["event-alpha", "event-beta", "event-gamma"]):
        images_dir = RAW_ROOT / event / "images"
        labels_dir = RAW_ROOT / event / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for image_idx in range(3):
            sample_id = f"{event}_{image_idx:08d}_post_disaster"
            image = np.zeros((128, 128, 3), dtype=np.uint8)
            image[:, :, 0] = 30 + event_idx * 40
            image[:, :, 1] = 40 + image_idx * 30
            image[:, :, 2] = 90
            image[16:48, 16:48] = [220, 220, 220]
            image[64:96, 64:96] = [180, 180, 180]
            Image.fromarray(image).save(images_dir / f"{sample_id}.png")

            features = [
                make_feature(f"{sample_id}-a", "no-damage", 16, 16, 32),
                make_feature(f"{sample_id}-b", "minor-damage" if image_idx % 2 == 0 else "destroyed", 64, 64, 32),
            ]
            label = {"features": {"xy": features}}
            with (labels_dir / f"{sample_id}.json").open("w", encoding="utf-8") as handle:
                json.dump(label, handle)


def main() -> None:
    create_mock_xbd()
    prepare_dataset(
        data_root=RAW_ROOT,
        out_root=PREPARED_ROOT,
        patch_size=64,
        stride=64,
        background_keep_probability=1.0,
        seed=7,
        qc_limit=2,
    )
    config = load_config("configs/smoke.yaml")
    unet_run = train_model(config, model_name="unet")
    unet_summary = evaluate_checkpoint(
        config=config,
        checkpoint_path=unet_run / "checkpoints" / "best.pt",
        split="test",
    )[1]
    segformer_run = train_model(config, model_name="segformer")
    segformer_summary = evaluate_checkpoint(
        config=config,
        checkpoint_path=segformer_run / "checkpoints" / "best.pt",
        split="test",
    )[1]
    print("Smoke test complete.")
    print(f"U-Net test mIoU: {unet_summary['pixel']['miou']:.4f}")
    print(f"SegFormer test mIoU: {segformer_summary['pixel']['miou']:.4f}")


if __name__ == "__main__":
    main()
