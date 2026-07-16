# Models module defining PyTorch architectures.

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """A basic 2D residual block with stride-2 downsampling and a projection shortcut."""

    def __init__(self, in_channels, out_channels, stride=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class VibrationEncoder(nn.Module):
    """
    Compact 2D CNN Encoder for vibration STFT spectrograms: a conv stem
    followed by 3 residual blocks, reducing a (2 x 160 x 160) input to a
    256-D embedding via global average pooling.
    """

    def __init__(self, in_channels=2, embed_dim=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock(32, 64, stride=2)
        self.layer2 = ResidualBlock(64, 128, stride=2)
        self.layer3 = ResidualBlock(128, embed_dim, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class TemperatureProjector(nn.Module):
    """
    Linear layer projecting the 6-D temperature descriptor to an embedding space.
    """

    def __init__(self, input_dim=6, output_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class LateFusionClassifier(nn.Module):
    """
    Late Fusion model combining vibration and temperature features.
    Set modality='vibration_only' to disable the temperature branch, so the
    same class serves as both the proposed multi-modal model and the
    vibration-only baseline/ablation.
    """

    def __init__(self, num_classes=3, vib_embed_dim=256, temp_embed_dim=32, modality='multimodal'):
        super().__init__()
        assert modality in ('multimodal', 'vibration_only')
        self.modality = modality

        self.vibration_encoder = VibrationEncoder(embed_dim=vib_embed_dim)
        if modality == 'multimodal':
            self.temperature_projector = TemperatureProjector(output_dim=temp_embed_dim)
            classifier_in = vib_embed_dim + temp_embed_dim
        else:
            self.temperature_projector = None
            classifier_in = vib_embed_dim

        self.classifier = nn.Linear(classifier_in, num_classes)

    def forward(self, vib_x, temp_x=None):
        vib_emb = self.vibration_encoder(vib_x)
        if self.modality == 'multimodal':
            temp_emb = self.temperature_projector(temp_x)
            fused = torch.cat([vib_emb, temp_emb], dim=1)
        else:
            fused = vib_emb
        return self.classifier(fused)
