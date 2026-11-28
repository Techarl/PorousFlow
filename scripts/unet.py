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
    def __init__(self):
        super().__init__()
        self.encoder1 = block(1, 16)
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
