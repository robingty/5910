"""Download both datasets, create the splits and check one batch."""

from collections import Counter

from landuse.data import get_loaders, make_splits


def main():
    for name in ("eurosat", "ucmerced"):
        splits = make_splits(name)
        classes = splits["classes"]
        print(f"\n== {name}: {len(classes)} classes ==")
        for part in ("train", "val", "test"):
            print(f"{part:5s} {len(splits[part]):6d} images")
        counts = Counter(label for _, label in splits["train"])
        for i, cls in enumerate(classes):
            print(f"  {cls:22s} {counts[i]:5d} train")

        loaders, _ = get_loaders(name, augment="basic", batch_size=8)
        images, labels = next(iter(loaders["train"]))
        print("batch:", tuple(images.shape), labels.tolist())


if __name__ == "__main__":
    main()
