"""PBL items 3-6: tensor sandbox, neurons, NumPy MLP, optimizer comparison, ablations, learning rules,
energy-based model - all run on a real (stratified) subset of the preprocessed CIC-IDS2017 flows.

Outputs: reports/figures/fundamentals/*.png and experiments/fundamentals/results.json
Usage:   python scripts/run_fundamentals.py
"""

from __future__ import annotations

import logging
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from nexus_ids.data.dataset import load_prepared
from nexus_ids.fundamentals import tensor_sandbox
from nexus_ids.fundamentals.activations import ACTIVATIONS
from nexus_ids.fundamentals.energy import RBM, hopfield_recall, hopfield_store
from nexus_ids.fundamentals.gradcheck import check_mlp_gradients
from nexus_ids.fundamentals.learning_rules import competitive, delta_rule, hebbian, oja, perceptron
from nexus_ids.fundamentals.mlp_numpy import HyperParams, NumpyMLP
from nexus_ids.fundamentals.neurons import McCullochPittsNeuron, SigmoidNeuron, mp_rule_detector
from nexus_ids.fundamentals.optimizers import SGD, Momentum, Nesterov, train_numpy_mlp
from nexus_ids.utils import path, save_json, seed_everything, setup_logging

log = logging.getLogger("fundamentals")
FIG = path("reports/figures/fundamentals")
OUT = path("experiments/fundamentals")


def stratified_subset(y: np.ndarray, per_class: int, rng: np.random.Generator) -> np.ndarray:
    idx = []
    for c in np.unique(y):
        ix = np.flatnonzero(y == c)
        idx.append(rng.choice(ix, min(per_class, len(ix)), replace=False))
    return rng.permutation(np.concatenate(idx))


def curves(hists: dict[str, dict], key: str, title: str, fname: str, ylabel: str = "loss") -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, h in hists.items():
        ax[0].plot(h["train_" + key], label=name)
        ax[1].plot(h["val_" + key], label=name)
    ax[0].set_title(f"{title} - train"); ax[1].set_title(f"{title} - validation")
    for a in ax:
        a.set_xlabel("epoch"); a.set_ylabel(ylabel); a.legend(fontsize=8)
        if key == "loss":
            a.set_yscale("log")  # mini-batch methods differ by orders of magnitude from full-batch GD
    fig.tight_layout(); fig.savefig(FIG / fname, dpi=130); plt.close(fig)


def main() -> None:
    setup_logging(); seed_everything(0)
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    d = load_prepared("cicids2017")
    names, classes = d["feature_names"], d["classes"]
    xtr_all, ytr_all, xva_all, yva_all = d["x_train"], d["y_train"], d["x_val"], d["y_val"]
    tr = stratified_subset(ytr_all, 2500, rng); va = stratified_subset(yva_all, 800, rng)
    x, y, xv, yv = xtr_all[tr].astype(np.float64), ytr_all[tr], xva_all[va].astype(np.float64), yva_all[va]
    K, F = len(classes), x.shape[1]
    res: dict = {"subset": {"train": len(x), "val": len(xv), "n_features": F, "classes": classes}}

    # ---------------------------------------------------------------- item 3: tensor sandbox
    res["sandbox"] = tensor_sandbox.make_figures(xtr_all[:20000].astype(np.float64), names, FIG)

    # ---------------------------------------------------------------- item 4: neurons
    gates = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    res["mcculloch_pitts"] = {"AND": McCullochPittsNeuron.AND()(gates).tolist(), "OR": McCullochPittsNeuron.OR()(gates).tolist(),
                              "NOT": McCullochPittsNeuron.NOT()(np.array([[0], [1]])).tolist(),
                              "XOR_note": "no single threshold unit realises XOR (not linearly separable)"}
    raw = d["frame_val"]  # unscaled validation frame for interpretable binary indicators
    ind = np.c_[(raw["syn_flag_count"] > 0) & (raw["ack_flag_count"] == 0), raw["total_fwd_packet"] <= 2,
                raw["flow_duration"] < 1000, np.zeros(len(raw), bool)].astype(int)
    fired = mp_rule_detector(ind)
    is_scan = (raw["family"] == "PortScan").to_numpy()
    res["mp_rule_detector_on_val"] = {"portscan_detection_rate": float(fired[is_scan].mean()) if is_scan.any() else None,
                                      "benign_false_positive_rate": float(fired[(raw["family"] == "BENIGN").to_numpy()].mean())}
    yb = (y != classes.index("BENIGN")).astype(float); yvb = (yv != classes.index("BENIGN")).astype(float)
    sn = SigmoidNeuron(F); losses = sn.fit(x, yb, lr=0.5, epochs=300)
    res["sigmoid_neuron_binary"] = {"final_loss": losses[-1], "val_accuracy": float((sn.predict(xv) == yvb).mean())}

    # NumPy MLP + parameter/hyper-parameter registry + gradient check on real flows
    mlp = NumpyMLP(HyperParams([F, 64, 32, K], activation="relu", init="he", seed=0))
    res["numpy_mlp_gradcheck_on_flows"] = check_mlp_gradients(NumpyMLP(HyperParams([F, 16, K], activation="tanh", seed=1)),
                                                              x[:32], y[:32])
    t0 = time.perf_counter()
    h = train_numpy_mlp(mlp, x, y, xv, yv, Momentum(lr=0.05), epochs=40, batch_size=128)
    res["numpy_mlp"] = {"registry": mlp.parameter_summary(), "seconds": time.perf_counter() - t0,
                        "val_macro_f1": float(f1_score(yv, mlp.predict(xv), average="macro")), "history": h}
    curves({"numpy MLP (momentum)": h}, "loss", "NumPy MLP on CIC-IDS2017 subset", "numpy_mlp_curves.png")

    # ---------------------------------------------------------------- item 5: optimizers
    hp = dict(layer_sizes=[F, 64, 32, K], activation="relu", init="he", seed=0)
    opt_runs = {"batch GD": (SGD(lr=0.5), None), "SGD (mb=64)": (SGD(lr=0.05), 64),
                "Momentum (mb=64)": (Momentum(lr=0.02), 64), "Nesterov (mb=64)": (Nesterov(lr=0.02), 64)}
    hists, opt_res = {}, {}
    for name, (opt, bs) in opt_runs.items():
        m = NumpyMLP(HyperParams(**hp)); t0 = time.perf_counter()
        hists[name] = train_numpy_mlp(m, x, y, xv, yv, opt, epochs=30, batch_size=bs)
        opt_res[name] = {"final_train_loss": hists[name]["train_loss"][-1], "final_val_loss": hists[name]["val_loss"][-1],
                         "val_macro_f1": float(f1_score(yv, m.predict(xv), average="macro")), "seconds": time.perf_counter() - t0}
    res["optimizers"] = opt_res
    curves(hists, "loss", "optimizer comparison", "optimizers.png")

    def ablate(tag: str, variants: dict, x_tr=None, x_va=None, epochs: int = 30) -> None:
        hs, rr = {}, {}
        for name, (hpv, opt, kw) in variants.items():
            m = NumpyMLP(HyperParams(**hpv))
            hs[name] = train_numpy_mlp(m, x if x_tr is None else x_tr, y, xv if x_va is None else x_va, yv, opt, epochs=epochs, **kw)
            rr[name] = {"final_train_loss": hs[name]["train_loss"][-1], "final_val_loss": hs[name]["val_loss"][-1],
                        "train_acc": hs[name]["train_acc"][-1], "val_acc": hs[name]["val_acc"][-1],
                        "val_macro_f1": float(f1_score(yv, m.predict(xv if x_va is None else x_va), average="macro"))}
        res[f"ablation_{tag}"] = rr
        curves(hs, "loss", f"ablation: {tag}", f"ablation_{tag}.png")

    base = dict(layer_sizes=[F, 64, 32, K], activation="relu", seed=0)
    ablate("initialization", {s: ({**base, "init": s}, Momentum(lr=0.02), {"batch_size": 64}) for s in ["zeros", "small", "xavier", "he"]})
    # normalisation: raw (unscaled, log-free) features vs standardised vs standardised + batch norm
    cols = d["preprocessor"].kept_numeric
    raw_tr = d["frame_train"][cols].to_numpy(np.float64)[tr]; raw_va = d["frame_val"][cols].to_numpy(np.float64)[va]
    pad = x.shape[1] - raw_tr.shape[1]  # protocol one-hot columns kept as-is
    raw_tr = np.hstack([raw_tr, x[:, -pad:]]); raw_va = np.hstack([raw_va, xv[:, -pad:]])
    res["normalization_note"] = "raw = original CICFlowMeter units (no log, no scaling); values span ~1e0..1e8"
    hs = {}
    rr = {}
    for name, (xt, xvv, bn) in {"raw features": (raw_tr, raw_va, False), "standardised": (x, xv, False),
                                "standardised + batch norm": (x, xv, True)}.items():
        m = NumpyMLP(HyperParams(**{**base, "init": "he", "batch_norm": bn}))
        with np.errstate(all="ignore"):
            hs[name] = train_numpy_mlp(m, xt, y, xvv, yv, Momentum(lr=0.02), epochs=30, batch_size=64)
            rr[name] = {"final_val_loss": hs[name]["val_loss"][-1], "val_macro_f1": float(f1_score(yv, m.predict(xvv), average="macro"))}
    res["ablation_normalization"] = rr
    curves(hs, "loss", "ablation: normalization", "ablation_normalization.png")
    big = dict(layer_sizes=[F, 256, 256, K], activation="relu", init="he", seed=0)
    small_tr = rng.choice(len(x), 400, replace=False)
    x_small, y_small = x[small_tr], y[small_tr]
    hs, rr = {}, {}
    for name, (hpv, kw) in {"no regularisation": (big, {}), "L2 1e-3": ({**big, "l2": 1e-3}, {}),
                            "dropout 0.3": ({**big, "dropout": 0.3}, {}), "noise augmentation 0.3": (big, {"augment_noise": 0.3})}.items():
        m = NumpyMLP(HyperParams(**hpv))
        hs[name] = train_numpy_mlp(m, x_small, y_small, xv, yv, Momentum(lr=0.02), epochs=80, batch_size=32, **kw)
        rr[name] = {"train_acc": hs[name]["train_acc"][-1], "val_acc": hs[name]["val_acc"][-1],
                    "generalization_gap": hs[name]["train_acc"][-1] - hs[name]["val_acc"][-1],
                    "val_macro_f1": float(f1_score(yv, m.predict(xv), average="macro")), "min_val_loss_epoch": int(np.argmin(hs[name]["val_loss"]))}
    res["ablation_regularization_augmentation_(400_train_flows)"] = rr
    curves(hs, "loss", "regularisation / augmentation (400 training flows)", "ablation_regularization.png")
    # generalisation vs training-set size
    gen = {}
    for n in [100, 400, 2000, len(x)]:
        sel = rng.choice(len(x), n, replace=False)
        m = NumpyMLP(HyperParams(**big))
        hh = train_numpy_mlp(m, x[sel], y[sel], xv, yv, Momentum(lr=0.02), epochs=60, batch_size=32)
        gen[n] = {"train_acc": hh["train_acc"][-1], "val_acc": hh["val_acc"][-1], "gap": hh["train_acc"][-1] - hh["val_acc"][-1]}
    res["generalization_vs_train_size"] = gen
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ns = list(gen); ax.plot(ns, [gen[n]["train_acc"] for n in ns], "o-", label="train"); ax.plot(ns, [gen[n]["val_acc"] for n in ns], "o-", label="validation")
    ax.set_xscale("log"); ax.set_xlabel("training flows"); ax.set_ylabel("accuracy"); ax.legend(); ax.set_title("over-fitting shrinks with data")
    fig.tight_layout(); fig.savefig(FIG / "generalization_vs_size.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- step vs sigmoid vs tanh (item 9 note)
    hs, rr = {}, {}
    for a in ["step", "sigmoid", "tanh", "relu"]:
        m = NumpyMLP(HyperParams([F, 32, K], activation=a, init="xavier", seed=0))
        hs[a] = train_numpy_mlp(m, x, y, xv, yv, Momentum(lr=0.02), epochs=25, batch_size=64)
        rr[a] = {"final_val_loss": hs[a]["val_loss"][-1], "val_macro_f1": float(f1_score(yv, m.predict(xv), average="macro"))}
    res["activation_comparison"] = rr
    curves(hs, "loss", "activation comparison", "activations_training.png")
    z = np.linspace(-5, 5, 400)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a in ["step", "sigmoid", "tanh", "relu"]:
        ax[0].plot(z, ACTIVATIONS[a].f(z), label=a); ax[1].plot(z, ACTIVATIONS[a].df(z), label=a)
    ax[0].set_title("activation f(z)"); ax[1].set_title("derivative f'(z) (step: 0 a.e.)")
    for a_ in ax:
        a_.legend(); a_.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "activations.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- item 6: learning rules
    xs = x[:, :min(F, 20)]
    w_h, n_h = hebbian(xs, eta=1e-3, epochs=1)
    w_o, n_o = oja(xs, eta=1e-3, epochs=3)
    pc1 = np.linalg.svd(xs - xs.mean(0), full_matrices=False)[2][0]
    res["hebbian"] = {"final_weight_norm": n_h[-1], "note": "plain Hebbian grows without bound"}
    res["oja"] = {"final_weight_norm": n_o[-1], "abs_cosine_with_svd_pc1": float(abs(w_o @ pc1) / np.linalg.norm(w_o))}
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.semilogy(n_h, label="Hebbian ||w||"); ax.semilogy(n_o, label="Oja ||w||"); ax.legend(); ax.set_xlabel("update")
    ax.set_title("Hebbian vs modified Hebbian (Oja) weight norm"); fig.tight_layout(); fig.savefig(FIG / "hebbian_oja.png", dpi=130); plt.close(fig)
    protos, assign = competitive(x, k=K, eta=0.05, epochs=5)
    purity = sum(np.bincount(y[assign == k]).max() for k in np.unique(assign)) / len(y)
    res["competitive_learning"] = {"k": K, "cluster_purity_vs_labels": float(purity)}
    bi = np.isin(y, [classes.index("BENIGN"), classes.index("DoS")])
    xb, tb = x[bi], (y[bi] == classes.index("DoS")).astype(float)
    w_p, errs = perceptron(xb, tb, epochs=15)
    w_d, mse = delta_rule(xb, 2 * tb - 1, eta=1e-3, epochs=15)
    res["perceptron_benign_vs_dos"] = {"errors_per_epoch": errs}
    res["delta_rule_benign_vs_dos"] = {"mse_per_epoch": mse}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    ax[0].plot(errs, "o-"); ax[0].set_title("perceptron: misclassifications / epoch"); ax[1].plot(mse, "o-"); ax[1].set_title("delta (LMS) rule: MSE / epoch")
    fig.tight_layout(); fig.savefig(FIG / "error_correction.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- energy-based: RBM + Hopfield
    xbin_tr = (x > 0).astype(float); xbin_va = (xv > 0).astype(float)
    benign = classes.index("BENIGN")
    rbm = RBM(F, 24, seed=0); rec = rbm.fit(xbin_tr[y == benign], epochs=20)
    fe = rbm.free_energy(xbin_va)
    res["rbm_free_energy_anomaly"] = {"val_auroc_attack_vs_benign": float(roc_auc_score(yv != benign, fe)), "recon_mse": rec}
    p = np.sign(np.random.default_rng(1).normal(size=(3, 64)))
    w = hopfield_store(p); noisy = p[0].copy(); noisy[:12] *= -1
    s, e = hopfield_recall(w, noisy, steps=400)
    res["hopfield"] = {"recall_overlap": float((s == p[0]).mean()), "energy_start": e[0], "energy_end": e[-1]}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    ax[0].plot(rec, "o-"); ax[0].set_title("RBM (CD-1) reconstruction MSE on benign flows")
    ax[1].plot(e); ax[1].set_title("Hopfield energy during recall (non-increasing)")
    fig.tight_layout(); fig.savefig(FIG / "energy_models.png", dpi=130); plt.close(fig)

    save_json(res, OUT / "results.json")
    log.info("fundamentals done -> %s", OUT / "results.json")


if __name__ == "__main__":
    main()
