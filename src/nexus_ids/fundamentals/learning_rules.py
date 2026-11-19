"""Classical learning rules (PBL item 6).

* Hebbian:            dw = eta * y * x                (unbounded growth - shown in the experiment)
* Modified Hebbian:   Oja's rule  dw = eta * y * (x - y w)   -> w converges to the first principal
                      component of the input covariance with ||w|| = 1
* Competitive:        winner-take-all; only the closest prototype moves: dw_k = eta (x - w_k)
* Error-correction:   perceptron rule  dw = eta (t - step(w.x)) x   and the delta / Widrow-Hoff
                      (LMS) rule  dw = eta (t - w.x) x
"""

from __future__ import annotations

import numpy as np


def hebbian(x: np.ndarray, eta: float = 0.01, epochs: int = 5, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, x.shape[1])
    norms = []
    for _ in range(epochs):
        for xi in x[rng.permutation(len(x))]:
            y = xi @ w
            w = w + eta * y * xi
            norms.append(float(np.linalg.norm(w)))
    return w, norms


def oja(x: np.ndarray, eta: float = 0.01, epochs: int = 5, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, x.shape[1])
    norms = []
    for _ in range(epochs):
        for xi in x[rng.permutation(len(x))]:
            y = xi @ w
            w = w + eta * y * (xi - y * w)
            norms.append(float(np.linalg.norm(w)))
    return w, norms


def competitive(x: np.ndarray, k: int = 4, eta: float = 0.05, epochs: int = 10, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Winner-take-all competitive learning. Returns (prototypes, final assignments)."""
    rng = np.random.default_rng(seed)
    w = x[rng.choice(len(x), k, replace=False)].copy()
    for e in range(epochs):
        lr = eta * (1 - e / epochs)
        for xi in x[rng.permutation(len(x))]:
            j = int(np.argmin(((w - xi) ** 2).sum(1)))
            w[j] += lr * (xi - w[j])
    assign = np.argmin(((x[:, None, :] - w[None]) ** 2).sum(-1), axis=1)
    return w, assign


def perceptron(x: np.ndarray, t: np.ndarray, eta: float = 0.1, epochs: int = 20, seed: int = 0) -> tuple[np.ndarray, list[int]]:
    """Rosenblatt error-correction rule; t in {0,1}. Returns (weights incl. bias, errors per epoch)."""
    rng = np.random.default_rng(seed)
    xb = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(xb.shape[1])
    errs = []
    for _ in range(epochs):
        n_err = 0
        for i in rng.permutation(len(xb)):
            y = float(xb[i] @ w >= 0)
            if y != t[i]:
                w += eta * (t[i] - y) * xb[i]
                n_err += 1
        errs.append(n_err)
    return w, errs


def delta_rule(x: np.ndarray, t: np.ndarray, eta: float = 0.01, epochs: int = 20, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Widrow-Hoff / LMS: gradient descent on 0.5 (t - w.x)^2. Targets in {-1, +1}."""
    rng = np.random.default_rng(seed)
    xb = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(xb.shape[1])
    mse = []
    for _ in range(epochs):
        for i in rng.permutation(len(xb)):
            w += eta * (t[i] - xb[i] @ w) * xb[i]
        mse.append(float(np.mean((t - xb @ w) ** 2)))
    return w, mse
