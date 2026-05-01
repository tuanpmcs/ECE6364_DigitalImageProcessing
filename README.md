# ECE 6364 Final Project Pipeline

This repository implements a reproducible xBD/xView2 semantic-segmentation workflow for building damage mapping from post-disaster RGB imagery.

It includes:

- raw xBD discovery and polygon-to-mask rasterization
- event-consistent train/val/test splitting
- patch manifest generation with background patch filtering
- two baselines under a shared training protocol:
  - `U-Net + ResNet-34`
  - `SegFormer-B0`-style transformer
- pixel-level and building-level evaluation
- qualitative figure generation for the report/presentation

## Project Layout

```text
configs/
  baseline.yaml
  smoke.yaml
xbd_project/
  prepare.py
  dataset.py
  engine.py
  evaluator.py
  figures.py
  metrics.py
  wkt.py
  models/
prepare_xbd
train
evaluate
make_figures
smoke_test.py
```

## Supported Raw Dataset Layouts

The preparation script recursively searches for `*_post_disaster.png` images and their paired JSON labels, so it works with either of these common xBD layouts:

```text
/path/to/xBD/train/images/*.png
/path/to/xBD/train/labels/*.json
```

or

```text
/path/to/xBD/<event>/images/*.png
/path/to/xBD/<event>/labels/*.json
```

Only post-disaster images are used for this project, following the assignment formulation.

## Quick Start

1. Prepare the dataset:

```bash
./prepare_xbd --data-root /path/to/xBD --out-root data/prepared --patch-size 256 --stride 256
```

2. Train the CNN baseline:

```bash
./train --config configs/baseline.yaml --model unet
```

3. Train the transformer baseline:

```bash
./train --config configs/baseline.yaml --model segformer
```

4. Evaluate a checkpoint on validation or test:

```bash
./evaluate --config configs/baseline.yaml --checkpoint runs/unet_baseline/checkpoints/best.pt --split test
```

5. Build qualitative figures from the run directory:

```bash
./make_figures --run-dir runs --split test --limit 6
```

## Important Defaults

- Class mapping:
  - `0`: background
  - `1`: no damage
  - `2`: minor damage
  - `3`: major damage
  - `4`: destroyed
- xBD labels such as `un-classified` and `unclassified` are mapped to `no-damage` by default so buildings are not dropped from the mask.
- Masks are always resized with nearest-neighbor interpolation.
- The held-out test split is the largest event with usable labeled post-disaster images.
- Validation uses `15%` of images from each remaining non-test event.
- Training uses weighted cross-entropy with inverse square-root class weights computed from prepared training patches.

## Outputs Produced by `prepare_xbd`

The preparation stage writes:

- `image_manifest.csv`: one row per full image
- `patch_manifest.csv`: one row per patch
- `masks/*.png`: full-resolution rasterized masks
- `annotations/*.json`: normalized polygon metadata for building-level evaluation
- `qc/overlays/*.png`: image/mask overlays for spot checks
- `stats.json`: split counts, class histograms, class weights, and validation checks

## Smoke Test

A small synthetic end-to-end check is included:

```bash
python3 smoke_test.py
```

This creates a mock xBD-like dataset in `/tmp`, runs preparation, performs one-epoch training/evaluation smoke checks, and verifies both model families execute.

## Dependencies

The code is intentionally self-contained around packages already available in the local environment:

- `torch`
- `torchvision`
- `numpy`
- `Pillow`
- `PyYAML`
- `matplotlib`
- `scikit-learn`

See [requirements.txt](/Volumes/Dev/Study/ECE6364_DigitalImageProcessing/requirements.txt).
