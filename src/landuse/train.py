"""Train a model, keep the best epoch on validation, then score it on test."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

from landuse.data import get_loaders
from landuse.models import build_model

# Small CNN input size per dataset.
IMAGE_SIZE = {"eurosat": 64, "ucmerced": 128}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    """One pass over the data. Trains if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, targets, predictions = 0.0, [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            # Mixed precision: faster and uses less GPU memory.
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                outputs = model(images)
                loss = loss_fn(outputs, labels)
        if training:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item() * len(labels)
        targets += labels.tolist()
        predictions += outputs.argmax(1).tolist()

    metrics = {
        "loss": total_loss / len(targets),
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, average="macro"),
    }
    return metrics, targets, predictions


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["eurosat", "ucmerced"], required=True)
    p.add_argument("--model", default="small_cnn", choices=["small_cnn"])
    p.add_argument("--augment", default="basic", choices=["none", "basic", "strong"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image-size", type=int, help="default depends on the dataset")
    p.add_argument("--out", default="checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    args.image_size = args.image_size or IMAGE_SIZE[args.dataset]
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, classes = get_loaders(
        args.dataset, args.image_size, args.augment, args.batch_size
    )
    model = build_model(args.model, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    name = f"{args.dataset}_{args.model}_{args.augment}_seed{args.seed}"
    run_dir = Path(args.out) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{name} on {device}")

    history, best_f1, start = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        train, _, _ = run_epoch(model, loaders["train"], device, optimizer, scaler)
        val, _, _ = run_epoch(model, loaders["val"], device)
        scheduler.step()
        history.append({"epoch": epoch, "train": train, "val": val})
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch {epoch:2d}  train loss {train['loss']:.3f} acc {train['accuracy']:.3f}"
            f"  |  val loss {val['loss']:.3f} acc {val['accuracy']:.3f}"
        )
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save(
                {"model": model.state_dict(), "classes": classes, "args": vars(args)},
                run_dir / "best.pt",
            )

    # The test set is used once, with the epoch chosen on validation.
    best = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best["model"])
    test, targets, predictions = run_epoch(model, loaders["test"], device)
    result = {
        **vars(args),
        "parameters": sum(p.numel() for p in model.parameters()),
        "minutes": (time.time() - start) / 60,
        "test": test,
        "classes": classes,
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"TEST accuracy {test['accuracy']:.4f}  macro-F1 {test['macro_f1']:.4f}")
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
