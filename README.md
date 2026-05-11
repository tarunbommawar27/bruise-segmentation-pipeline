# Forensic Bruise Segmentation Pipeline

This repository contains a Python pipeline for preparing a bruise segmentation dataset, training YOLO/SegFormer models, calibrating predictions, selecting thresholds, evaluating Dice scores, and generating result summaries.

## Repository structure

```text
.
├── config.py                  # Central configuration controlled by environment variables
├── scripts/
│   ├── 00_build_universal_dataset.py
│   ├── 01_split.py
│   ├── 02_train_yolo.py
│   ├── 03_train_segformer.py
│   ├── 04_temperature_scaling.py
│   ├── 05_threshold_analysis.py
│   ├── 06_evaluate.py
│   ├── 07_pick_best_labeler.py
│   ├── 08_final_report.py
│   ├── 09_status.py
│   ├── 10_status.py
│   └── utils.py
├── .env.example               # Example path/config settings
├── requirements.txt
└── .gitignore
```

## Important note about data and model weights

Datasets, logs, runtime folders, trained model weights, and pretrained weights are intentionally excluded from GitHub. Add them on the server or local machine using the paths in `.env`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` so the paths point to your machine or server.

## Expected input folders

The default layout is:

```text
data/source/images/
data/source/masks/paul/
data/source/masks/sarah/
data/source/masks/gbarimah/
data/source/yolo_datasets/      # optional existing YOLO labels
pretrained_weights/             # offline model weights
```

You can also set absolute paths in `.env` instead of using this layout.

## Run order

```bash
python scripts/00_build_universal_dataset.py
python scripts/01_split.py
```

Train YOLO for one experiment:

```bash
python scripts/02_train_yolo.py --task taskA --wavelength N --labeler paul --model yolo26n
```

Train SegFormer for one experiment:

```bash
python scripts/03_train_segformer.py --task taskA --wavelength N --labeler paul
```

Fit calibration temperature:

```bash
python scripts/04_temperature_scaling.py --task taskA --wavelength N --labeler paul --model yolo26n
```

Find best threshold:

```bash
python scripts/05_threshold_analysis.py --task taskA --wavelength N --labeler paul --model yolo26n
```

Evaluate:

```bash
python scripts/06_evaluate.py --task taskA --wavelength N --labeler paul --model yolo26n --output_csv logs/results/dice_scores_taskA_WL.csv
```

Pick best labeler/model and write final report:

```bash
python scripts/07_pick_best_labeler.py --mode taskA
python scripts/08_final_report.py
python scripts/10_status.py
```

## Configuration

All machine-specific paths are controlled through `.env` or environment variables. This prevents hardcoded server paths from breaking the repo for another user.

Common variables:

```bash
PIPELINE_ROOT=/path/to/repo
UNIVERSAL_ROOT=/path/to/derived/universal_dataset
SOURCE_IMAGE_DIR=/path/to/source/images
SOURCE_MASK_ROOT=/path/to/source/masks
EXISTING_YOLO_ROOT=/path/to/existing/yolo_datasets
PRETRAINED_DIR=/path/to/pretrained_weights
SEGFORMER_DIR=/path/to/pretrained_weights/segformer_mit_b2
```

## Outputs

Generated outputs are written under:

```text
logs/
logs/results/
trained_weights/
data_runtime/
data/bruise_universal_dataset/
```

These folders are ignored by Git because they can be large and machine-specific.
