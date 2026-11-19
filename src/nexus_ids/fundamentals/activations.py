"""Activation functions and their analytic derivatives.

Each activation is a pair (f, f') where f' is expressed in terms of the pre-activation z.
The step function is included for the McCulloch-Pitts neuron; its derivative is zero almost
everywhere, which is exactly why it cannot be trained with gradient descent (shown in the
activation-comparison experiment).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray


def _sigmoid(z: Array) -> Array:
    # numerically stable logistic: never exponentiates a large positive number
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


@dataclass(frozen=True)
class Activation:
    name: str
    f: Callable[[Array], Array]
    df: Callable[[Array], Array]  # derivative w.r.t. the pre-activation z


ACTIVATIONS: dict[str, Activation] = {
    "step": Activation("step", lambda z: (z >= 0).astype(np.float64), lambda z: np.zeros_like(z, dtype=np.float64)),
    "sigmoid": Activation("sigmoid", _sigmoid, lambda z: _sigmoid(z) * (1.0 - _sigmoid(z))),
    "tanh": Activation("tanh", np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
    "relu": Activation("relu", lambda z: np.maximum(z, 0.0), lambda z: (z > 0).astype(np.float64)),
    "leaky_relu": Activation(
        "leaky_relu", lambda z: np.where(z > 0, z, 0.01 * z), lambda z: np.where(z > 0, 1.0, 0.01)
    ),
    "linear": Activation("linear", lambda z: z, lambda z: np.ones_like(z, dtype=np.float64)),
}


def softmax(z: Array) -> Array:
    """Row-wise softmax with the max-subtraction trick (invariant to adding a constant)."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
