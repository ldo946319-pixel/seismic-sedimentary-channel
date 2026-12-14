"""Shared-encoder U-Net with unit-segmentation and boundary-detection heads."""

from __future__ import annotations


def _torch_modules():
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
    except ImportError as exc:
        raise RuntimeError("PyTorch is required: install a compatible build from pytorch.org") from exc
    return torch, nn, F


try:
    _, _nn, _ = _torch_modules()
    _BaseModule = _nn.Module
except RuntimeError:
    class _BaseModule:  # type: ignore[no-redef]
        pass


def _normalization_layer(channels: int, normalization: str):
    _, nn, _ = _torch_modules()
    if normalization == "batch":
        return nn.BatchNorm2d(channels)
    if normalization == "group":
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unsupported normalization: {normalization}")


class ConvBlock(_BaseModule):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0,
                 normalization: str = "batch") -> None:
        _, nn, _ = _torch_modules()
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _normalization_layer(out_channels, normalization),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _normalization_layer(out_channels, normalization),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DecoderBlock(_BaseModule):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float,
                 normalization: str = "batch") -> None:
        _, nn, _ = _torch_modules()
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels, dropout, normalization)

    def forward(self, x, skip):
        _, _, F = _torch_modules()
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(self._concat(x, skip))

    @staticmethod
    def _concat(x, skip):
        torch, _, _ = _torch_modules()
        return torch.cat((x, skip), dim=1)


class MultiTaskUNet(_BaseModule):
    """A conservative, reproducible baseline for 2.5D seismic interpretation."""

    def __init__(
        self,
        in_channels: int = 5,
        num_unit_classes: int = 7,
        num_boundary_classes: int = 3,
        base_channels: int = 32,
        dropout: float = 0.1,
        normalization: str = "batch",
    ) -> None:
        _, nn, _ = _torch_modules()
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c, normalization=normalization)
        self.enc2 = ConvBlock(c, c * 2, normalization=normalization)
        self.enc3 = ConvBlock(c * 2, c * 4, normalization=normalization)
        self.enc4 = ConvBlock(c * 4, c * 8, dropout, normalization)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 8, c * 16, dropout, normalization)
        self.dec4 = DecoderBlock(c * 16, c * 8, c * 8, dropout, normalization)
        self.dec3 = DecoderBlock(c * 8, c * 4, c * 4, dropout, normalization)
        self.dec2 = DecoderBlock(c * 4, c * 2, c * 2, 0.0, normalization)
        self.dec1 = DecoderBlock(c * 2, c, c, 0.0, normalization)
        self.unit_head = nn.Conv2d(c, num_unit_classes, kernel_size=1)
        self.boundary_head = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, num_boundary_classes, kernel_size=1),
        )

    def forward(self, x) -> dict:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        center = self.bottleneck(self.pool(e4))
        d4 = self.dec4(center, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return {
            "unit_logits": self.unit_head(d1),
            "boundary_logits": self.boundary_head(d1),
        }


def build_model(config: dict):
    values = config["model"]
    return MultiTaskUNet(
        in_channels=int(values["in_channels"]),
        num_unit_classes=int(values["num_unit_classes"]),
        num_boundary_classes=int(values["num_boundary_classes"]),
        base_channels=int(values.get("base_channels", 32)),
        dropout=float(values.get("dropout", 0.1)),
        normalization=str(values.get("normalization", "batch")),
    )
