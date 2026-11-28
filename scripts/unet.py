"""Two-level 2D U-Net with scalar input and output on the original grid."""

import torch
from torch import nn


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.GELU(),
    )


class UNet(nn.Module):
    def __init__(self, inputs=1):
        super().__init__()
        self.encoder1 = block(inputs, 16)
        self.encoder2 = block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.bottom = block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decoder2 = block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.decoder1 = block(32, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        first = self.encoder1(x)
        second = self.encoder2(self.pool(first))
        latent = self.bottom(self.pool(second))
        decoded = self.decoder2(torch.cat((self.up2(latent), second), dim=1))
        return self.head(self.decoder1(torch.cat((self.up1(decoded), first), dim=1)))


class Coordinates(nn.Module):
    def forward(self, x):
        axes = [
            torch.linspace(0, 1, n, device=x.device, dtype=x.dtype) for n in x.shape[2:]
        ]
        mesh = torch.stack(torch.meshgrid(*axes, indexing="ij")).expand(
            len(x), -1, -1, -1
        )
        return torch.cat((x, mesh), dim=1)


class MatchedUNet(nn.Module):
    """Six resolution reductions. Bottleneck chosen by parameter count alone."""

    def __init__(self):
        super().__init__()
        widths = (16, 32, 64, 128, 256, 512)
        self.down = nn.ModuleList(block(a, b) for a, b in zip((3, *widths), widths))
        self.pool = nn.MaxPool2d(2)
        self.bottom = block(widths[-1], 1408)
        self.up = nn.ModuleList()
        self.decode = nn.ModuleList()
        incoming = 1408
        for width in reversed(widths):
            self.up.append(nn.ConvTranspose2d(incoming, width, 2, stride=2))
            self.decode.append(block(width * 2, width))
            incoming = width
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for down in self.down:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, decode, skip in zip(self.up, self.decode, reversed(skips)):
            x = decode(torch.cat((up(x), skip), dim=1))
        return self.head(x)
