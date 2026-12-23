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
