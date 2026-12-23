"""Web demo: classify an overhead image with a trained model.

Run with:  uv run python app.py
"""

import json
import random
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from landuse.data import DATA_DIR, SPLIT_DIR, build_transform
from landuse.models import build_model

CHECKPOINT_DIR = Path("checkpoints")
# Used when a checkpoint is not on this computer.
RELEASE_URL = "https://github.com/robingty/5910/releases/download/weights"
RUNS = {
    "UC Merced - ResNet-18": "ucmerced_resnet18_basic_seed42",
    "UC Merced - small CNN": "ucmerced_small_cnn_basic_seed42",
    "EuroSAT - ResNet-18": "eurosat_resnet18_basic_seed42",
    "EuroSAT - small CNN": "eurosat_small_cnn_basic_seed42",
}
IMAGE_ROOTS = {
    "ucmerced": DATA_DIR / "ucmerced" / "UCMerced_LandUse" / "Images",
    "eurosat": DATA_DIR / "eurosat" / "2750",
}


@lru_cache(maxsize=None)
def load_model(run: str):
    """Return (model, class names, input transform) for one training run."""
    path = CHECKPOINT_DIR / run / "best.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"{RELEASE_URL}/{run}.pt", str(path))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(saved["args"]["model"], len(saved["classes"]), pretrained=False)
    model.load_state_dict(saved["model"])
    model.eval()
    return model, saved["classes"], build_transform(saved["args"]["image_size"])


def predict(image, choice):
    if image is None:
        return None
    try:
        model, classes, transform = load_model(RUNS[choice])
    except Exception as error:
        raise gr.Error(f"Could not load the model: {error}")
    with torch.no_grad():
        probabilities = model(transform(image.convert("RGB"))[None]).softmax(1)[0]
    return dict(zip(classes, probabilities.tolist()))


def random_test_image(choice):
    """A random image from the test split, with its true class."""
    dataset = RUNS[choice].split("_")[0]
    splits = json.loads((SPLIT_DIR / f"{dataset}.json").read_text())
    file, label = random.choice(splits["test"])
    path = IMAGE_ROOTS[dataset] / file
    if not path.exists():
        raise gr.Error("Dataset not found. Run: uv run python -m landuse.prepare")
    return Image.open(path).convert("RGB"), splits["classes"][label]


with gr.Blocks(title="Land-use classification") as demo:
    gr.Markdown(
        "# Satellite land-use classification\n"
        "Upload an overhead image, or draw one from the test set. "
        "The model can only answer with the classes of its training dataset."
    )
    with gr.Tab("Classify"):
        with gr.Row():
            with gr.Column():
                choice = gr.Dropdown(list(RUNS), value=list(RUNS)[0], label="Model")
                image = gr.Image(type="pil", label="Image", height=300)
                truth = gr.Textbox(label="True class (test images only)")
                sample = gr.Button("Random test image")
                run = gr.Button("Classify", variant="primary")
            output = gr.Label(num_top_classes=5, label="Prediction")
        sample.click(random_test_image, choice, [image, truth]).then(
            predict, [image, choice], output
        )
        image.upload(lambda: "", None, truth)
        run.click(predict, [image, choice], output)
        choice.change(lambda: (None, "", None), None, [image, truth, output])
    with gr.Tab("Results"):
        for name, title in [
            ("model_comparison", "Model comparison"),
            ("augmentation_comparison", "Data augmentation"),
        ]:
            gr.Image(f"results/figures/{name}.png", label=title)


if __name__ == "__main__":
    demo.launch()
