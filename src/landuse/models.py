"""Model definitions."""

from torch import nn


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


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "small_cnn":
        return SmallCNN(num_classes)
    raise ValueError(f"unknown model: {name}")
