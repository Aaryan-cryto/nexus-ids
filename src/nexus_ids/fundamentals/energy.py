"""Energy-based models for conceptual comparison (PBL item 6).

Restricted Boltzmann Machine (binary visible v, binary hidden h):
    E(v, h) = -a.v - b.h - v^T W h,      p(v, h) = exp(-E) / Z
    p(h_j = 1 | v) = sigma(b_j + v.W[:, j]),   p(v_i = 1 | h) = sigma(a_i + W[i].h)
Boltzmann learning rule (log-likelihood gradient) with CD-k approximation:
    dW = eta ( <v h^T>_data - <v h^T>_model )

Free energy  F(v) = -a.v - sum_j softplus(b_j + v.W[:, j])  is used as an anomaly score: an RBM
trained on benign traffic assigns lower free energy to benign-looking (binarised) flows.

Hopfield network: E(s) = -1/2 s^T W s; asynchronous updates never increase E (shown on plots).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class RBM:
    n_visible: int
    n_hidden: int = 16
    seed: int = 0
    W: np.ndarray = field(init=False)
    a: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.W = self.rng.normal(0, 0.01, (self.n_visible, self.n_hidden))
        self.a = np.zeros(self.n_visible)
        self.b = np.zeros(self.n_hidden)

    def free_energy(self, v: np.ndarray) -> np.ndarray:
        return -v @ self.a - np.logaddexp(0, v @ self.W + self.b).sum(1)

    def fit(self, v: np.ndarray, lr: float = 0.05, epochs: int = 10, batch: int = 128, k: int = 1) -> list[float]:
        recon = []
        for _ in range(epochs):
            for s in range(0, len(v), batch):
                v0 = v[s : s + batch]
                ph0 = _sigmoid(v0 @ self.W + self.b)
                h = (self.rng.random(ph0.shape) < ph0).astype(float)
                vk = v0
                for _ in range(k):  # Gibbs chain v -> h -> v
                    pv = _sigmoid(h @ self.W.T + self.a)
                    vk = (self.rng.random(pv.shape) < pv).astype(float)
                    phk = _sigmoid(vk @ self.W + self.b)
                    h = (self.rng.random(phk.shape) < phk).astype(float)
                n = len(v0)
                self.W += lr * (v0.T @ ph0 - vk.T @ phk) / n
                self.a += lr * (v0 - vk).mean(0)
                self.b += lr * (ph0 - phk).mean(0)
            pv = _sigmoid(_sigmoid(v @ self.W + self.b) @ self.W.T + self.a)
            recon.append(float(np.mean((v - pv) ** 2)))
        return recon


def hopfield_store(patterns: np.ndarray) -> np.ndarray:
    """Hebbian storage of +/-1 patterns: W = (1/N) sum_p x_p x_p^T with zero diagonal."""
    w = patterns.T @ patterns / patterns.shape[1]
    np.fill_diagonal(w, 0)
    return w


def hopfield_recall(w: np.ndarray, s: np.ndarray, steps: int = 200, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(seed)
    s = s.copy()
    energies = [float(-0.5 * s @ w @ s)]
    for _ in range(steps):
        i = rng.integers(len(s))
        s[i] = 1 if w[i] @ s >= 0 else -1
        energies.append(float(-0.5 * s @ w @ s))
    return s, energies
