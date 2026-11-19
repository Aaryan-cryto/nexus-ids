"""Generative models (PBL item 9): a VAE anomaly detector and a conditional WGAN-GP generator.

VAE (Kingma & Welling 2014), trained on BENIGN training flows only:
    q(z|x) = N(mu(x), diag sigma^2(x)),   z = mu + sigma (.) eps,  eps ~ N(0, I)  (re-parameterisation)
    loss   = ||x - x_hat||^2 + beta * KL(q(z|x) || N(0,I)),
    KL     = -1/2 sum_j (1 + log sigma_j^2 - mu_j^2 - sigma_j^2)
    anomaly score(x) = reconstruction error (+ KL term), thresholded on benign VALIDATION flows.

Conditional WGAN-GP (Arjovsky et al. 2017; Gulrajani et al. 2017):
    critic  D(x, y) maximises  E[D(x_real,y)] - E[D(G(z,y),y)] - lambda E[(||grad D(x_hat,y)||_2 - 1)^2]
    generator G(z, y) minimises  -E[D(G(z,y),y)]
Used to synthesise minority-class flows for a controlled augmentation experiment. Synthetic
samples are only ever added to the TRAINING split; validation/test stay 100% real.
"""

from __future__ import annotations

import torch
from torch import nn


class TabularVAE(nn.Module):
    def __init__(self, n_features: int, latent: int = 8, hidden: tuple[int, int] = (128, 64)):
        super().__init__()
        h1, h2 = hidden
        self.enc = nn.Sequential(nn.Linear(n_features, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.mu = nn.Linear(h2, latent)
        self.logvar = nn.Linear(h2, latent)
        self.dec = nn.Sequential(nn.Linear(latent, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, n_features))
        self.config = dict(n_features=n_features, latent=latent, hidden=list(hidden))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.dec(z), mu, logvar

    @staticmethod
    def loss_terms(x, recon, mu, logvar) -> tuple[torch.Tensor, torch.Tensor]:
        rec = ((x - recon) ** 2).mean(1)
        kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(1)
        return rec, kl

    @torch.no_grad()
    def score(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self.eval()
        recon, mu, logvar = self(x)
        rec, kl = self.loss_terms(x, recon, mu, logvar)
        return {"recon": rec, "kl": kl, "mu": mu, "per_feature_error": (x - recon) ** 2}


class CondGenerator(nn.Module):
    def __init__(self, n_features: int, n_classes: int, z_dim: int = 32, hidden: int = 256):
        super().__init__()
        self.z_dim, self.n_classes = z_dim, n_classes
        self.net = nn.Sequential(nn.Linear(z_dim + n_classes, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, n_features))
        self.config = dict(n_features=n_features, n_classes=n_classes, z_dim=z_dim, hidden=hidden)

    def forward(self, z: torch.Tensor, y_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, y_onehot], 1))

    @torch.no_grad()
    def sample(self, y: torch.Tensor) -> torch.Tensor:
        self.eval()
        z = torch.randn(len(y), self.z_dim, device=y.device)
        return self(z, nn.functional.one_hot(y, self.n_classes).float())


class CondCritic(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features + n_classes, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, y_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, y_onehot], 1)).squeeze(1)


def gradient_penalty(critic: CondCritic, real: torch.Tensor, fake: torch.Tensor, y1h: torch.Tensor) -> torch.Tensor:
    eps = torch.rand(len(real), 1, device=real.device)
    x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    g = torch.autograd.grad(critic(x_hat, y1h).sum(), x_hat, create_graph=True)[0]
    return ((g.norm(2, dim=1) - 1) ** 2).mean()
