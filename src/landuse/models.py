"""Model definitions."""

from torch import nn
from torchvision import models


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Convolution -> batch norm -> ReLU -> halve the image size."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Four convolution blocks, trained from scratch (the baseline)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # works for any input size
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODEL_NAMES = ["small_cnn", "resnet18", "resnet50", "vit_b_16"]


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Pretrained models keep their ImageNet weights except for a new output layer.

    pretrained=False skips that download, for loading a saved checkpoint.
    """
    if name == "small_cnn":
        return SmallCNN(num_classes)
    if name in ("resnet18", "resnet50"):
        model = models.get_model(name, weights="DEFAULT" if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "vit_b_16":
        model = models.get_model(name, weights="DEFAULT" if pretrained else None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    raise ValueError(f"unknown model: {name}")


def get_head(name: str, model: nn.Module) -> nn.Module:
    """The new output layer of a pretrained model."""
    return model.heads if name == "vit_b_16" else model.fc
