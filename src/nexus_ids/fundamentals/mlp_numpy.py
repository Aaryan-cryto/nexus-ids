"""A multilayer feed-forward network written with NumPy only (forward + hand-derived backward).

Shapes (batch size B, layer widths d_0 .. d_L):
    X        : (B, d_0)
    W[l]     : (d_{l-1}, d_l)     b[l] : (d_l,)
    Z[l]     = A[l-1] @ W[l] + b[l]                       (B, d_l)
    A[l]     = g(Z[l])                                    (B, d_l)
    output   = softmax(Z[L])  with cross-entropy, or sigmoid with BCE when d_L == 1

Backward (cross-entropy + softmax), with Y one-hot (B, d_L):
    dZ[L]    = (P - Y) / B
    dW[l]    = A[l-1]^T @ dZ[l] + lambda * W[l]
    db[l]    = sum_rows dZ[l]
    dA[l-1]  = dZ[l] @ W[l]^T
    dZ[l-1]  = dA[l-1] * g'(Z[l-1])   (times the dropout mask / batch-norm backward when used)

Optional batch normalisation (per hidden layer, before the activation):
    mu, var = mean/var over the batch;  Zhat = (Z - mu)/sqrt(var + eps);  Z' = gamma*Zhat + beta
Its backward pass is implemented in closed form (Ioffe & Szegedy 2015, eq. in docs/MATH.md).

The class keeps an explicit registry that separates *parameters* (learned by gradient descent)
from *hyper-parameters* (chosen by the experimenter) - PBL item 4.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from nexus_ids.fundamentals.activations import ACTIVATIONS, softmax


@dataclass
class HyperParams:
    layer_sizes: list[int]
    activation: str = "relu"
    init: str = "he"  # zeros | small | xavier | he
    l2: float = 0.0
    dropout: float = 0.0
    batch_norm: bool = False
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def init_weights(fan_in: int, fan_out: int, scheme: str, rng: np.random.Generator) -> np.ndarray:
    if scheme == "zeros":
        return np.zeros((fan_in, fan_out))
    if scheme == "small":
        return rng.normal(0.0, 0.01, (fan_in, fan_out))
    if scheme == "xavier":  # Glorot: Var(W) = 2 / (fan_in + fan_out)
        return rng.normal(0.0, np.sqrt(2.0 / (fan_in + fan_out)), (fan_in, fan_out))
    if scheme == "he":  # He: Var(W) = 2 / fan_in, keeps ReLU activations' variance constant
        return rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
    raise ValueError(f"unknown init scheme {scheme!r}")


@dataclass
class NumpyMLP:
    hp: HyperParams
    params: dict[str, np.ndarray] = field(init=False)
    bn_running: dict[str, np.ndarray] = field(init=False)
    _cache: dict[str, Any] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.hp.seed)
        self._rng = rng
        self.params, self.bn_running = {}, {}
        sizes = self.hp.layer_sizes
        for l in range(1, len(sizes)):
            self.params[f"W{l}"] = init_weights(sizes[l - 1], sizes[l], self.hp.init, rng)
            self.params[f"b{l}"] = np.zeros(sizes[l])
            if self.hp.batch_norm and l < len(sizes) - 1:
                self.params[f"gamma{l}"] = np.ones(sizes[l])
                self.params[f"beta{l}"] = np.zeros(sizes[l])
                self.bn_running[f"mu{l}"] = np.zeros(sizes[l])
                self.bn_running[f"var{l}"] = np.ones(sizes[l])

    # ------------------------------------------------------------------ registry (item 4)
    @property
    def n_layers(self) -> int:
        return len(self.hp.layer_sizes) - 1

    def parameter_summary(self) -> dict[str, Any]:
        return {
            "parameters": {k: list(v.shape) for k, v in self.params.items()},
            "n_parameters": int(sum(v.size for v in self.params.values())),
            "hyperparameters": self.hp.to_dict(),
        }

    @property
    def binary(self) -> bool:
        return self.hp.layer_sizes[-1] == 1

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray, train: bool = False) -> np.ndarray:
        act = ACTIVATIONS[self.hp.activation]
        cache: dict[str, Any] = {"A0": x}
        a = x
        for l in range(1, self.n_layers + 1):
            z = a @ self.params[f"W{l}"] + self.params[f"b{l}"]
            cache[f"Z{l}"] = z
            if l == self.n_layers:
                break
            if self.hp.batch_norm:
                z = self._bn_forward(z, l, train, cache)
            a = act.f(z)
            if train and self.hp.dropout > 0:
                mask = (self._rng.random(a.shape) >= self.hp.dropout) / (1.0 - self.hp.dropout)  # inverted dropout
                cache[f"M{l}"] = mask
                a = a * mask
            cache[f"Zpre_act{l}"] = z
            cache[f"A{l}"] = a
        self._cache = cache
        zL = cache[f"Z{self.n_layers}"]
        return ACTIVATIONS["sigmoid"].f(zL) if self.binary else softmax(zL)

    def _bn_forward(self, z: np.ndarray, l: int, train: bool, cache: dict[str, Any], eps: float = 1e-5) -> np.ndarray:
        if train:
            mu, var = z.mean(0), z.var(0)
            self.bn_running[f"mu{l}"] = 0.9 * self.bn_running[f"mu{l}"] + 0.1 * mu
            self.bn_running[f"var{l}"] = 0.9 * self.bn_running[f"var{l}"] + 0.1 * var
        else:
            mu, var = self.bn_running[f"mu{l}"], self.bn_running[f"var{l}"]
        inv = 1.0 / np.sqrt(var + eps)
        zhat = (z - mu) * inv
        cache[f"BN{l}"] = (zhat, inv)
        return self.params[f"gamma{l}"] * zhat + self.params[f"beta{l}"]

    # ------------------------------------------------------------------ loss
    def loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-12
        if self.binary:
            p = probs.ravel()
            data = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        else:
            data = -np.mean(np.log(probs[np.arange(len(y)), y] + eps))
        reg = 0.5 * self.hp.l2 * sum(np.sum(self.params[f"W{l}"] ** 2) for l in range(1, self.n_layers + 1))
        return float(data + reg)

    # ------------------------------------------------------------------ backward
    def backward(self, probs: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        c, B, act = self._cache, len(y), ACTIVATIONS[self.hp.activation]
        if self.binary:
            dz = (probs.ravel() - y)[:, None] / B
        else:
            dz = probs.copy()
            dz[np.arange(B), y] -= 1.0
            dz /= B
        grads: dict[str, np.ndarray] = {}
        for l in range(self.n_layers, 0, -1):
            a_prev = c[f"A{l - 1}"]
            grads[f"W{l}"] = a_prev.T @ dz + self.hp.l2 * self.params[f"W{l}"]
            grads[f"b{l}"] = dz.sum(0)
            if l == 1:
                break
            da = dz @ self.params[f"W{l}"].T
            if f"M{l - 1}" in c:
                da = da * c[f"M{l - 1}"]
            dz = da * act.df(c[f"Zpre_act{l - 1}"])
            if self.hp.batch_norm:
                dz = self._bn_backward(dz, l - 1, grads)
        return grads

    def _bn_backward(self, dout: np.ndarray, l: int, grads: dict[str, np.ndarray]) -> np.ndarray:
        zhat, inv = self._cache[f"BN{l}"]
        n = dout.shape[0]
        grads[f"gamma{l}"] = (dout * zhat).sum(0)
        grads[f"beta{l}"] = dout.sum(0)
        dzhat = dout * self.params[f"gamma{l}"]
        # closed-form batch-norm input gradient
        return (inv / n) * (n * dzhat - dzhat.sum(0) - zhat * (dzhat * zhat).sum(0))

    # ------------------------------------------------------------------ convenience
    def predict(self, x: np.ndarray) -> np.ndarray:
        p = self.forward(x, train=False)
        return (p.ravel() >= 0.5).astype(int) if self.binary else p.argmax(1)
