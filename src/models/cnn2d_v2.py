"""
CNN 2D version 2 : réseau résiduel avec attention de canal (Squeeze-and-Excitation)
et pooling temporel par attention, pour classer des spectrogrammes Log-Mel de PCG.

Entrée  : [batch, C, n_mels, trames]  (C = 3 : Log-Mel, delta, delta-delta)
Sortie  : [batch, 2]                   (logits Normal / Anormal)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite(nn.Module):
    """Pondère chaque canal selon son importance globale (Hu et al., 2018)."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction), nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels), nn.Sigmoid())

    def forward(self, x):
        weights = self.fc(x.mean(dim=(2, 3)))
        return x * weights[:, :, None, None]


class ResidualBlock(nn.Module):
    """Deux convolutions 3x3 + BatchNorm, connexion résiduelle, SE, puis sous-échantillonnage."""

    def __init__(self, in_ch, out_ch, pool=(2, 2), dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SqueezeExcite(out_ch)
        self.shortcut = (nn.Identity() if in_ch == out_ch else
                         nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)))
        self.pool = nn.MaxPool2d(pool) if pool else nn.Identity()
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        out = F.relu(out + self.shortcut(x), inplace=True)
        return self.drop(self.pool(out))


class AttentionPooling(nn.Module):
    """Moyenne pondérée des trames : le réseau apprend sur quels instants (B1, B2, souffles) se concentrer."""

    def __init__(self, channels):
        super().__init__()
        self.score = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):                      # x : [batch, canaux, trames]
        weights = torch.softmax(self.score(x), dim=-1)
        mean = (x * weights).sum(dim=-1)
        maximum = x.amax(dim=-1)
        return torch.cat([mean, maximum], dim=1)


class ResCNN2D(nn.Module):
    """CNN 2D résiduel pour la classification Normal / Anormal des PCG."""

    def __init__(self, in_channels=3, widths=(16, 32, 64, 128), dropout=0.3, n_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        pools = [(2, 2), (2, 2), (2, 2), None]
        blocks, ch = [], widths[0]
        for width, pool in zip(widths, pools):
            blocks.append(ResidualBlock(ch, width, pool=pool))
            ch = width
        self.blocks = nn.Sequential(*blocks)
        self.pool = AttentionPooling(ch)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * ch, n_classes))

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = x.mean(dim=2)                      # moyenne sur les fréquences -> [batch, canaux, trames]
        return self.head(self.pool(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = ResCNN2D()
    print(model(torch.randn(4, 3, 32, 157)).shape, count_parameters(model), "paramètres")
