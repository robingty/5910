"""Download, split and load EuroSAT and UC Merced."""

import json
from pathlib import Path

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.transforms import v2

DATA_DIR = Path("data")
SPLIT_DIR = Path("splits")  # committed to git so every run uses the same split
SEED = 42

UCM_URL = (
    "https://huggingface.co/datasets/torchgeo/ucmerced/resolve/"
    "7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip"
)
UCM_MD5 = "5b7ec56793786b6dc8a908e8854ac0e4"

# ImageNet statistics, matching the pretrained ResNet / ViT weights.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def image_root(name: str) -> Path:
    """Return the folder holding one sub-folder per class, downloading if needed."""
    if name == "eurosat":
        datasets.EuroSAT(root=str(DATA_DIR), download=True)
        return DATA_DIR / "eurosat" / "2750"
    if name == "ucmerced":
        root = DATA_DIR / "ucmerced" / "UCMerced_LandUse" / "Images"
        if not root.exists():
            download_and_extract_archive(UCM_URL, str(DATA_DIR / "ucmerced"), md5=UCM_MD5)
        return root
    raise ValueError(f"unknown dataset: {name}")


def make_splits(name: str) -> dict:
    """Stratified 70/15/15 split. Created once, then reused."""
    path = SPLIT_DIR / f"{name}.json"
    root = image_root(name)
    if path.exists():
        return json.loads(path.read_text())

    folder = datasets.ImageFolder(str(root))
    files = [Path(p).relative_to(root).as_posix() for p, _ in folder.samples]
    labels = [y for _, y in folder.samples]

    train_x, rest_x, train_y, rest_y = train_test_split(
        files, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    val_x, test_x, val_y, test_y = train_test_split(
        rest_x, rest_y, test_size=0.50, stratify=rest_y, random_state=SEED
    )

    splits = {
        "classes": folder.classes,
        "train": list(zip(train_x, train_y)),
        "val": list(zip(val_x, val_y)),
        "test": list(zip(test_x, test_y)),
    }
    SPLIT_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(splits))
    return json.loads(path.read_text())


def build_transform(image_size: int, augment: str = "none") -> v2.Compose:
    """augment: 'none', 'basic' or 'strong'. Use 'none' for val and test."""
    if augment not in {"none", "basic", "strong"}:
        raise ValueError(f"unknown augmentation: {augment}")

    steps = [v2.ToImage(), v2.Resize((image_size, image_size), antialias=True)]
    if augment in {"basic", "strong"}:
        # Overhead images have no fixed "up", so flips and rotations are safe.
        steps += [
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomChoice([v2.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            v2.RandomResizedCrop(image_size, scale=(0.8, 1.0), antialias=True),
        ]
    if augment == "strong":
        steps += [v2.ColorJitter(0.2, 0.2, 0.2), v2.RandAugment()]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    return v2.Compose(steps)


class ImageList(Dataset):
    def __init__(self, root: Path, items: list, transform):
        self.root, self.items, self.transform = root, items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        file, label = self.items[i]
        image = Image.open(self.root / file).convert("RGB")
        return self.transform(image), label


def get_loaders(name, image_size=224, augment="none", batch_size=64, num_workers=2):
    """Return ({'train', 'val', 'test'} loaders, class names)."""
    splits = make_splits(name)
    root = image_root(name)
    loaders = {}
    for part in ("train", "val", "test"):
        train = part == "train"
        transform = build_transform(image_size, augment if train else "none")
        loaders[part] = DataLoader(
            ImageList(root, splits[part], transform),
            batch_size=batch_size,
            shuffle=train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders, splits["classes"]
