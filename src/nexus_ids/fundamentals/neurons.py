"""Single-neuron models: McCulloch-Pitts (1943) and the sigmoid neuron.

McCulloch-Pitts: y = 1[ sum_i w_i x_i >= theta ], binary inputs, fixed weights, optional
absolute inhibitory inputs. It can realise AND/OR/NOT but not XOR (not linearly separable).

Sigmoid neuron: y = sigma(w.x + b). Differentiable, so it can be trained by gradient descent on
binary cross-entropy: dL/dw = (y_hat - y) x, dL/db = (y_hat - y)  (derivation in docs/MATH.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nexus_ids.fundamentals.activations import ACTIVATIONS


@dataclass
class McCullochPittsNeuron:
    weights: np.ndarray
    threshold: float
    inhibitory: np.ndarray | None = None  # mask of absolutely inhibitory inputs

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x).astype(np.float64)
        fire = (x @ self.weights >= self.threshold).astype(int)
        if self.inhibitory is not None:
            vetoed = (x[:, self.inhibitory.astype(bool)] > 0).any(axis=1)
            fire[vetoed] = 0
        return fire

    # canonical logic gates ---------------------------------------------------------
    @classmethod
    def AND(cls, n: int = 2) -> "McCullochPittsNeuron":
        return cls(np.ones(n), threshold=n)

    @classmethod
    def OR(cls, n: int = 2) -> "McCullochPittsNeuron":
        return cls(np.ones(n), threshold=1)

    @classmethod
    def NOT(cls) -> "McCullochPittsNeuron":
        # one inhibitory input, threshold 0: fires unless the inhibitory input is on
        return cls(np.zeros(1), threshold=0, inhibitory=np.array([1]))


@dataclass
class SigmoidNeuron:
    n_inputs: int
    seed: int = 0
    w: np.ndarray = field(init=False)
    b: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self.w = np.random.default_rng(self.seed).normal(0, 0.1, self.n_inputs)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return ACTIVATIONS["sigmoid"].f(x @ self.w + self.b)

    def fit(self, x: np.ndarray, y: np.ndarray, lr: float = 0.5, epochs: int = 200) -> list[float]:
        """Full-batch gradient descent on binary cross-entropy. Returns the loss curve."""
        losses = []
        for _ in range(epochs):
            p = self.forward(x)
            eps = 1e-12
            losses.append(float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))))
            err = p - y  # dL/dz for sigmoid + BCE
            self.w -= lr * x.T @ err / len(x)
            self.b -= lr * float(err.mean())
        return losses

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.forward(x) >= 0.5).astype(int)


def mp_rule_detector(x: np.ndarray) -> np.ndarray:
    """A McCulloch-Pitts 'signature' detector on binarised flow indicators.

    Columns: [syn_only, many_dst_ports, short_duration, whitelisted_src]. Fires when at least two
    scan indicators are present, and is vetoed by the inhibitory whitelist input. This shows how a
    fixed-threshold neuron is equivalent to a hand-written rule (signature-based detection).
    """
    neuron = McCullochPittsNeuron(np.array([1, 1, 1, 0]), threshold=2, inhibitory=np.array([0, 0, 0, 1]))
    return neuron(x)
