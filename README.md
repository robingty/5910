# Satellite land-use classification

Compares a small CNN trained from scratch with fine-tuned ResNet and ViT models
on EuroSAT and UC Merced, and measures the effect of data augmentation.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

    uv sync
    uv run python -m landuse.prepare

`prepare` downloads the data into `data/` and writes the fixed 70/15/15 splits
to `splits/`. Commit `splits/`, but not `data/`.

## Data

- EuroSAT (RGB), 10 classes, 64x64: Helber et al., 2019, https://github.com/phelber/EuroSAT
- UC Merced Land Use, 21 classes, 256x256: Yang and Newsam, 2010,
  http://weegee.vision.ucmerced.edu/datasets/landuse.html

## Training

    uv run python -m landuse.train --dataset eurosat --model small_cnn --augment basic

Each run writes `best.pt`, `history.json` and `metrics.json` under `checkpoints/`.
The best epoch is chosen on validation; the test set is scored once at the end.

`--model` can be `small_cnn`, `resnet18`, `resnet50` or `vit_b_16`. The last three
start from ImageNet weights: the new output layer is trained alone for
`--head-epochs` epochs, then all layers are fine-tuned.

## Web demo

    uv run python app.py

Then open http://127.0.0.1:7860. Missing model weights are downloaded from the
repository's `weights` release into `checkpoints/`. To use the "Random test image"
button, download the data first with `uv run python -m landuse.prepare`.

## Results

Tables and figures are in `results/`. To rebuild them from the saved run files:

    uv run python make_figures.py --runs results/runs --out results_rebuilt