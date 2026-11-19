"""Numerical gradient checking with central differences.

    dL/dtheta_i  ~=  [L(theta + h e_i) - L(theta - h e_i)] / (2h)      error O(h^2)

The relative error  |g_a - g_n| / max(|g_a| + |g_n|, tiny)  should be < 1e-6 in float64 for a
correct backward pass (dropout must be disabled because it makes the loss stochastic).
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def numerical_gradient(f: Callable[[], float], theta: np.ndarray, h: float = 1e-5, max_entries: int | None = None,
                       rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices checked, numerical gradient at those indices). ``theta`` is perturbed in place."""
    flat = theta.reshape(-1)
    idx = np.arange(flat.size)
    if max_entries is not None and flat.size > max_entries:
        idx = (rng or np.random.default_rng(0)).choice(flat.size, max_entries, replace=False)
    grad = np.zeros(len(idx))
    for j, i in enumerate(idx):
        old = flat[i]
        flat[i] = old + h
        fp = f()
        flat[i] = old - h
        fm = f()
        flat[i] = old
        grad[j] = (fp - fm) / (2 * h)
    return idx, grad


def relative_error(a: np.ndarray, b: np.ndarray, floor: float = 1e-12) -> float:
    """Max relative error. ``floor`` turns it into an absolute error for (near-)zero gradients,
    e.g. the bias that feeds a batch-norm layer, whose true gradient is exactly 0."""
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), floor)))


def check_mlp_gradients(model, x: np.ndarray, y: np.ndarray, max_entries: int = 40) -> dict[str, float]:
    """Compare the MLP's analytic backward pass with central differences for every parameter tensor."""
    probs = model.forward(x, train=True)  # train=True so batch-norm uses batch statistics
    analytic = model.backward(probs, y)

    def loss() -> float:
        return model.loss(model.forward(x, train=True), y)

    errors = {}
    for name, theta in model.params.items():
        idx, num = numerical_gradient(loss, theta, max_entries=max_entries)
        errors[name] = relative_error(analytic[name].reshape(-1)[idx], num, floor=1e-6)
    return errors
