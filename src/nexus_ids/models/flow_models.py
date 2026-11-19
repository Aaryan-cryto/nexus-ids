"""Flow-level classifiers (PyTorch): deep MLP, 1D CNN, and 1D adaptations of ResNet / GoogLeNet.

Input tensor conventions
    MLP          x: (B, F)                       F = number of preprocessed flow features
    CNN family   x: (B, 1, F)  via ``x.unsqueeze(1)`` - one input channel, length F

A caveat that is repeated in the report: CIC-IDS2017 flow features are *not* a time series. A
Conv1d kernel slides over the column order chosen by the feature schema, so a "local pattern" is a
pattern among neighbouring columns. We group related columns (packet-length stats, IAT stats, flag
counts, ...) next to each other so that neighbourhoods are semantically meaningful, and we test
the sensitivity of the CNN to column order with a permutation ablation.
"""

from __future__ import annotations

import torch
from torch import nn


class DeepMLP(nn.Module):
    """[Linear -> BatchNorm -> ReLU -> Dropout] x depth -> Linear(n_classes)."""

    def __init__(self, n_features: int, n_classes: int, hidden: tuple[int, ...] = (256, 128, 64),
                 dropout: float = 0.2, batch_norm: bool = True, activation: str = "relu"):
        super().__init__()
        act = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "gelu": nn.GELU}[activation]
        layers: list[nn.Module] = []
        d = n_features
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers += [act(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_classes)
        self.config = dict(n_features=n_features, n_classes=n_classes, hidden=list(hidden), dropout=dropout,
                           batch_norm=batch_norm, activation=activation)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class CNN1D(nn.Module):
    """Two Conv1d blocks over the feature axis, then global pooling and a dense head.

    Shapes for F features: (B,1,F) -conv k1-> (B,c1,F) -pool2-> (B,c1,F/2) -conv k2-> (B,c2,F/2)
    -> global max+avg pool -> (B, 2*c2) -> Linear -> (B, n_classes)
    """

    def __init__(self, n_features: int, n_classes: int, channels: tuple[int, int] = (32, 64),
                 kernel_sizes: tuple[int, int] = (5, 3), dropout: float = 0.2):
        super().__init__()
        c1, c2 = channels
        k1, k2 = kernel_sizes
        self.conv1 = nn.Sequential(nn.Conv1d(1, c1, k1, padding=k1 // 2), nn.BatchNorm1d(c1), nn.ReLU())
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Sequential(nn.Conv1d(c1, c2, k2, padding=k2 // 2), nn.BatchNorm1d(c2), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c2, 64), nn.ReLU(), nn.Linear(64, n_classes))
        self.config = dict(n_features=n_features, n_classes=n_classes, channels=list(channels),
                           kernel_sizes=list(kernel_sizes), dropout=dropout)

    def feature_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1 = self.conv1(x.unsqueeze(1))
        a2 = self.conv2(self.pool(a1))
        return a1, a2

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        _, a2 = self.feature_maps(x)
        return torch.cat([a2.amax(-1), a2.mean(-1)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


class _ResBlock1D(nn.Module):
    def __init__(self, c: int, k: int = 3):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU(),
                               nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.f(x))  # identity shortcut: y = F(x) + x


class ResNet1D(nn.Module):
    """ResNet (He et al. 2016) idea in 1D: residual blocks ease optimisation of deeper CNNs."""

    def __init__(self, n_features: int, n_classes: int, channels: int = 32, n_blocks: int = 3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, channels, 5, padding=2), nn.BatchNorm1d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[_ResBlock1D(channels) for _ in range(n_blocks)])
        self.head = nn.Linear(2 * channels, n_classes)
        self.config = dict(n_features=n_features, n_classes=n_classes, channels=channels, n_blocks=n_blocks)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        a = self.blocks(self.stem(x.unsqueeze(1)))
        return torch.cat([a.amax(-1), a.mean(-1)], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


class _Inception1D(nn.Module):
    def __init__(self, c_in: int, c: int):
        super().__init__()
        self.b1 = nn.Conv1d(c_in, c, 1)
        self.b3 = nn.Sequential(nn.Conv1d(c_in, c, 1), nn.Conv1d(c, c, 3, padding=1))
        self.b5 = nn.Sequential(nn.Conv1d(c_in, c, 1), nn.Conv1d(c, c, 5, padding=2))
        self.bp = nn.Sequential(nn.MaxPool1d(3, 1, padding=1), nn.Conv1d(c_in, c, 1))
        self.bn = nn.BatchNorm1d(4 * c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(torch.cat([self.b1(x), self.b3(x), self.b5(x), self.bp(x)], 1)))


class Inception1D(nn.Module):
    """GoogLeNet (Szegedy et al. 2015) idea in 1D: parallel 1/3/5 kernels + pooling branch."""

    def __init__(self, n_features: int, n_classes: int, c: int = 16, n_modules: int = 2):
        super().__init__()
        mods: list[nn.Module] = [_Inception1D(1, c)]
        mods += [_Inception1D(4 * c, c) for _ in range(n_modules - 1)]
        self.body = nn.Sequential(*mods)
        self.head = nn.Linear(8 * c, n_classes)
        self.config = dict(n_features=n_features, n_classes=n_classes, c=c, n_modules=n_modules)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        a = self.body(x.unsqueeze(1))
        return torch.cat([a.amax(-1), a.mean(-1)], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


FLOW_MODELS = {"mlp": DeepMLP, "cnn1d": CNN1D, "resnet1d": ResNet1D, "inception1d": Inception1D}


def build_flow_model(name: str, **kwargs) -> nn.Module:
    return FLOW_MODELS[name](**kwargs)


class FocalLoss(nn.Module):
    """RetinaNet focal loss  FL(p_t) = -alpha_t (1 - p_t)^gamma log(p_t)  (Lin et al. 2017).

    Down-weights easy (mostly benign) examples so the gradient is dominated by hard / rare ones.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits, 1)
        logp_t = logp.gather(1, y[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            loss = loss * self.weight[y]
        return loss.mean()
