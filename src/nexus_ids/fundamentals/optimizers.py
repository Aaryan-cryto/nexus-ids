"""Gradient-descent variants written from scratch (PBL item 5).

All optimizers implement ``step(params, grads)`` in place.

* Batch GD / SGD: theta <- theta - eta * g   (the difference is only the batch size fed to g)
* Momentum (Polyak):  v <- mu v - eta g(theta);          theta <- theta + v
* Nesterov (NAG):     v <- mu v - eta g(theta + mu v);   theta <- theta + v
  implemented in the common "look-ahead-free" form (Sutskever et al. 2013):
      v_prev = v;  v = mu v - eta g;  theta += -mu v_prev + (1 + mu) v
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SGD:
    lr: float = 0.1

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        for k, g in grads.items():
            params[k] -= self.lr * g


@dataclass
class Momentum:
    lr: float = 0.05
    mu: float = 0.9
    v: dict[str, np.ndarray] = field(default_factory=dict)

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        for k, g in grads.items():
            v = self.v.setdefault(k, np.zeros_like(g))
            v *= self.mu
            v -= self.lr * g
            params[k] += v


@dataclass
class Nesterov:
    lr: float = 0.05
    mu: float = 0.9
    v: dict[str, np.ndarray] = field(default_factory=dict)

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        for k, g in grads.items():
            v = self.v.setdefault(k, np.zeros_like(g))
            v_prev = v.copy()
            v *= self.mu
            v -= self.lr * g
            params[k] += -self.mu * v_prev + (1.0 + self.mu) * v


OPTIMIZERS = {"batch_gd": SGD, "sgd": SGD, "momentum": Momentum, "nesterov": Nesterov}


def train_numpy_mlp(
    model,
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    optimizer,
    epochs: int = 30,
    batch_size: int | None = 256,
    seed: int = 0,
    augment_noise: float = 0.0,
) -> dict[str, list[float]]:
    """Mini-batch training loop shared by every fundamentals experiment.

    batch_size=None means full-batch gradient descent. ``augment_noise`` adds Gaussian jitter to
    the (already standardised) inputs of each mini-batch - a simple tabular data augmentation.
    """
    rng = np.random.default_rng(seed)
    hist: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    n = len(x)
    bs = n if batch_size is None else batch_size
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, bs):
            b = idx[s : s + bs]
            xb = x[b]
            if augment_noise > 0:
                xb = xb + rng.normal(0, augment_noise, xb.shape)
            probs = model.forward(xb, train=True)
            optimizer.step(model.params, model.backward(probs, y[b]))
        p_tr, p_va = model.forward(x), model.forward(x_val)
        hist["train_loss"].append(model.loss(p_tr, y))
        hist["val_loss"].append(model.loss(p_va, y_val))
        hist["train_acc"].append(float((model.predict(x) == y).mean()))
        hist["val_acc"].append(float((model.predict(x_val) == y_val).mean()))
    return hist
