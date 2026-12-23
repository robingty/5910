"""Make the result table and figures from the saved runs. No GPU needed."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["small_cnn", "resnet18", "resnet50", "vit_b_16"]
AUGMENTS = ["none", "basic", "strong"]
DATASETS = ["ucmerced", "eurosat"]
TITLES = {"ucmerced": "UC Merced", "eurosat": "EuroSAT"}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def bars(ax, df, column, values, title):
    """Mean test accuracy per group; error bar = std over seeds, if more than one."""
    stats = df.groupby(column)["acc"].agg(["mean", "std", "count"]).reindex(values)
    mean = stats["mean"] * 100
    drawn = ax.bar(values, mean, yerr=stats["std"].fillna(0) * 100, capsize=4)
    labels = [
        "" if np.isnan(m) else f"{m:.1f}\n(n={int(n)})"
        for m, n in zip(mean, stats["count"])
    ]
    ax.bar_label(drawn, labels=labels, padding=3, fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_title(title)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="folder with one subfolder per run")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    runs = []
    for f in sorted(Path(args.runs).glob("*/metrics.json")):
        r = json.loads(f.read_text())
        name = f"{r['dataset']}_{r['model']}_{r['augment']}_seed{r['seed']}"
        r["history"] = json.loads((f.parent / "history.json").read_text())
        runs.append((name, r))
        # keep the small result files for GitHub (not the model weights)
        dest = out / "runs" / name
        dest.mkdir(parents=True, exist_ok=True)
        for file in ["metrics.json", "history.json"]:
            shutil.copy(f.parent / file, dest / file)
    if not runs:
        raise SystemExit(f"No metrics.json found under {args.runs}")

    df = pd.DataFrame(
        [
            dict(
                dataset=r["dataset"], model=r["model"], augment=r["augment"],
                seed=r["seed"], acc=r["test"]["accuracy"], f1=r["test"]["macro_f1"],
            )
            for _, r in runs
        ]
    )
    table = df.groupby(["dataset", "model", "augment"])[["acc", "f1"]].agg(
        ["mean", "std", "count"]
    )
    table.columns = ["_".join(c) for c in table.columns]
    table.round(4).to_csv(out / "summary.csv")

    # 1. Model comparison (basic augmentation)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ds in zip(axes, DATASETS):
        sub = df[(df.dataset == ds) & (df.augment == "basic")]
        bars(ax, sub, "model", MODELS, TITLES[ds])
    axes[0].set_ylabel("Test accuracy (%)")
    save(fig, figures / "model_comparison.png")

    # 2. Augmentation comparison
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for row, model in zip(axes, ["small_cnn", "resnet18"]):
        for ax, ds in zip(row, DATASETS):
            sub = df[(df.dataset == ds) & (df.model == model)]
            bars(ax, sub, "augment", AUGMENTS, f"{TITLES[ds]}, {model}")
        row[0].set_ylabel("Test accuracy (%)")
    save(fig, figures / "augmentation_comparison.png")

    for name, r in runs:
        if r["seed"] != 42:
            continue
        # 3. Training curves
        h = r["history"]
        epochs = [e["epoch"] for e in h]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for ax, key, label in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
            for split in ["train", "val"]:
                ax.plot(epochs, [e[split][key] for e in h], label=split)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.legend()
        fig.suptitle(name)
        save(fig, figures / f"curves_{name}.png")

        # 4. Confusion matrices (basic augmentation), normalised by true class
        if r["augment"] != "basic":
            continue
        cm = np.array(r["confusion_matrix"], dtype=float)
        cm /= np.maximum(cm.sum(axis=1, keepdims=True), 1)
        classes = r["classes"]
        size = max(6, 0.4 * len(classes) + 2)
        fig, ax = plt.subplots(figsize=(size, size))
        image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=90)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name)
        for i, j in zip(*np.nonzero(cm >= 0.005)):
            ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center",
                    fontsize=7, color="white" if cm[i, j] > 0.5 else "black")
        fig.colorbar(image, ax=ax, shrink=0.7)
        save(fig, figures / f"confusion_{name}.png")

    print(f"{len(runs)} runs, {len(list(figures.glob('*.png')))} figures -> {out}")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
