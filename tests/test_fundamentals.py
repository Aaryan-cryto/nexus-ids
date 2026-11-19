"""Unit + gradient tests for the from-scratch fundamentals module (expected product #2)."""

import numpy as np
import pytest

from nexus_ids.fundamentals.activations import ACTIVATIONS, softmax
from nexus_ids.fundamentals.energy import RBM, hopfield_recall, hopfield_store
from nexus_ids.fundamentals.gradcheck import check_mlp_gradients, numerical_gradient, relative_error
from nexus_ids.fundamentals.learning_rules import competitive, delta_rule, hebbian, oja, perceptron
from nexus_ids.fundamentals.mlp_numpy import HyperParams, NumpyMLP
from nexus_ids.fundamentals.neurons import McCullochPittsNeuron, SigmoidNeuron, mp_rule_detector
from nexus_ids.fundamentals.optimizers import SGD, Momentum, Nesterov, train_numpy_mlp

BOOL2 = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def test_mcculloch_pitts_gates():
    assert McCullochPittsNeuron.AND()(BOOL2).tolist() == [0, 0, 0, 1]
    assert McCullochPittsNeuron.OR()(BOOL2).tolist() == [0, 1, 1, 1]
    assert McCullochPittsNeuron.NOT()(np.array([[0], [1]])).tolist() == [1, 0]


def test_mp_rule_detector_inhibition():
    x = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]])
    assert mp_rule_detector(x).tolist() == [1, 0, 0]


def test_sigmoid_neuron_learns_or():
    n = SigmoidNeuron(2)
    losses = n.fit(BOOL2.astype(float), np.array([0, 1, 1, 1.0]), lr=2.0, epochs=500)
    assert losses[-1] < losses[0]
    assert n.predict(BOOL2.astype(float)).tolist() == [0, 1, 1, 1]


@pytest.mark.parametrize("name", ["sigmoid", "tanh", "relu", "leaky_relu", "linear"])
def test_activation_derivatives(name):
    act = ACTIVATIONS[name]
    z = np.linspace(-3, 3, 13) + 0.0137  # avoid the ReLU kink at 0
    num = (act.f(z + 1e-6) - act.f(z - 1e-6)) / 2e-6
    assert np.allclose(act.df(z), num, atol=1e-5)


def test_softmax_rows_sum_to_one_and_shift_invariant():
    z = np.random.default_rng(0).normal(size=(5, 4)) * 50
    p = softmax(z)
    assert np.allclose(p.sum(1), 1)
    assert np.allclose(p, softmax(z + 1000))


@pytest.mark.parametrize("cfg", [
    dict(activation="tanh"),
    dict(activation="sigmoid", l2=0.01),
    dict(activation="relu", init="xavier"),
    dict(activation="tanh", batch_norm=True),
])
def test_mlp_gradcheck_multiclass(cfg):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(16, 5))
    y = rng.integers(0, 3, 16)
    m = NumpyMLP(HyperParams([5, 7, 6, 3], seed=3, **cfg))
    errs = check_mlp_gradients(m, x, y)
    assert max(errs.values()) < 1e-5, errs


def test_mlp_gradcheck_binary():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(12, 4))
    y = rng.integers(0, 2, 12).astype(float)
    m = NumpyMLP(HyperParams([4, 6, 1], activation="tanh", seed=0))
    assert max(check_mlp_gradients(m, x, y).values()) < 1e-5


def test_numerical_gradient_quadratic():
    w = np.array([1.0, -2.0, 3.0])
    _, g = numerical_gradient(lambda: float(np.sum(w**2)), w)
    assert relative_error(g, 2 * w) < 1e-8


@pytest.mark.parametrize("opt", [SGD(lr=0.5), Momentum(lr=0.1), Nesterov(lr=0.1)])
def test_optimizers_reduce_loss_on_xor(opt):
    x = BOOL2.astype(float)
    y = np.array([0, 1, 1, 0])
    m = NumpyMLP(HyperParams([2, 8, 2], activation="tanh", init="xavier", seed=0))
    h = train_numpy_mlp(m, x, y, x, y, opt, epochs=300, batch_size=None)
    assert h["train_loss"][-1] < h["train_loss"][0] * 0.5


def test_parameter_vs_hyperparameter_registry():
    m = NumpyMLP(HyperParams([10, 4, 2], l2=0.1))
    s = m.parameter_summary()
    assert s["n_parameters"] == 10 * 4 + 4 + 4 * 2 + 2
    assert s["hyperparameters"]["l2"] == 0.1


def test_oja_converges_to_first_pc_with_unit_norm():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 2)) @ np.array([[3.0, 0.0], [0.0, 0.5]])
    w, _ = oja(x, eta=0.002, epochs=3)
    assert abs(np.linalg.norm(w) - 1) < 0.05
    assert abs(abs(w[0]) - 1) < 0.05


def test_hebbian_grows_without_bound():
    x = np.random.default_rng(0).normal(size=(500, 3))
    _, norms = hebbian(x, eta=0.01, epochs=2)
    assert norms[-1] > 10 * norms[0]


def test_competitive_and_error_correction():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(-3, 0.3, (50, 2)), rng.normal(3, 0.3, (50, 2))])
    t = np.r_[np.zeros(50), np.ones(50)]
    _, assign = competitive(x, k=2)
    assert len(set(assign[:50])) == 1 and assign[0] != assign[-1]
    _, errs = perceptron(x, t)
    assert errs[-1] == 0
    _, mse = delta_rule(x, 2 * t - 1)
    assert mse[-1] < mse[0]


def test_rbm_and_hopfield_energy():
    rng = np.random.default_rng(0)
    v = (rng.random((300, 8)) < np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.9, 0.1])).astype(float)
    rbm = RBM(8, 4)
    rec = rbm.fit(v, epochs=15)
    assert rec[-1] < rec[0]
    p = np.sign(rng.normal(size=(2, 30)))
    w = hopfield_store(p)
    noisy = p[0].copy(); noisy[:4] *= -1
    s, e = hopfield_recall(w, noisy, steps=300)
    assert all(b <= a + 1e-9 for a, b in zip(e, e[1:]))  # energy never increases
    assert (s == p[0]).mean() > 0.9
