"""Neural network architectures for CIFAR-10 Experiments (Exercises 1-4)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the total number of trainable scalar parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLPClassifier(nn.Module):
    """Three-trainable-layer Multi-Layer Perceptron for 32x32x3 CIFAR-10 images."""

    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden1: int = 512,
        hidden2: int = 256,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden1),
            nn.ReLU(inplace=True),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaselineCNN(nn.Module):
    """Three-trainable-layer Convolutional Neural Network (2 Conv2d + 1 Linear).

    Pooling, activation, and optional dropout layers are non-parametric and do not
    add trainable layers, keeping the trainable layer count strictly at three.
    """

    def __init__(
        self,
        channels: tuple[int, int] = (32, 64),
        dropout_p: float = 0.0,
        conv_dropout_p: float = 0.0,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        c1, c2 = channels
        layers: list[nn.Module] = [
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        if conv_dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=conv_dropout_p))

        layers.extend(
            [
                nn.Conv2d(c1, c2, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ]
        )
        if conv_dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=conv_dropout_p))

        self.features = nn.Sequential(*layers)

        head: list[nn.Module] = [nn.Flatten()]
        if dropout_p > 0.0:
            head.append(nn.Dropout(p=dropout_p))
        head.append(nn.Linear(c2 * 8 * 8, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ConfigurableCNN(nn.Module):
    """Flexible CNN supporting controlled width and depth experiments (Exercise 4).

    `stage_channels` is a sequence of stages, where each stage lists the output channel
    counts of consecutive 3x3 Conv2d+ReLU layers followed by a single 2x2 MaxPool2d.
    An AdaptiveAvgPool2d((4, 4)) normalises the spatial grid before the linear head.
    """

    def __init__(
        self,
        stage_channels: Sequence[Sequence[int]],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 3
        for stage in stage_channels:
            for out_channels in stage:
                blocks.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
                blocks.append(nn.ReLU(inplace=True))
                in_channels = out_channels
            blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * 4 * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)
