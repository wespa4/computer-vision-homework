import torch
from torch import nn
from torch.nn import functional as F


def convolution_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    channels = (32, 48, 64, 96, 128)

    def __init__(self):
        super().__init__()
        inputs = (3, *self.channels[:-1])
        self.stages = nn.ModuleList(
            convolution_block(in_channels, out_channels)
            for in_channels, out_channels in zip(inputs, self.channels)
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, inputs):
        features = [self.stages[0](inputs)]
        for stage in self.stages[1:]:
            features.append(stage(self.pool(features[-1])))
        return features


class Classifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(self.encoder.channels[-1], num_classes),
        )

    def forward(self, inputs):
        return self.head(self.encoder(inputs)[-1])


class UNet(nn.Module):
    def __init__(self, encoder=None, freeze_encoder=False):
        super().__init__()
        self.encoder = Encoder() if encoder is None else encoder
        self.encoder.requires_grad_(not freeze_encoder)
        channels = self.encoder.channels
        self.decoder = nn.ModuleList(
            convolution_block(deep + skip, skip)
            for deep, skip in zip(reversed(channels[1:]), reversed(channels[:-1]))
        )
        self.head = nn.Conv2d(channels[0], 1, 1)

    def train(self, mode=True):
        super().train(mode)
        if not any(parameter.requires_grad for parameter in self.encoder.parameters()):
            self.encoder.eval()
        return self

    def forward(self, inputs):
        *skips, decoded = self.encoder(inputs)
        for layer, skip in zip(self.decoder, reversed(skips)):
            decoded = F.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            decoded = layer(torch.cat((decoded, skip), dim=1))
        return self.head(decoded)
