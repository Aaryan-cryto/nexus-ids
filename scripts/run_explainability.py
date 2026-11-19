"""Global explanations + convolution visualisations (PBL items 7 and interpretability).

    python scripts/run_explainability.py
Outputs: experiments/explainability/results.json, reports/figures/explainability/*.png, reports/figures/convolution/*.png
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from nexus_ids.data.dataset import load_prepared
from nexus_ids.explainability.explain import integrated_gradients, permutation_importance, sequence_saliency
from nexus_ids.models.flow_models import build_flow_model
from nexus_ids.models.sequence_models import RecurrentTagger
from nexus_ids.training.engine import load_checkpoint, predict_proba
from nexus_ids.utils import load_json, path, save_json, seed_everything, setup_logging

log = logging.getLogger("explain")
FIG_E = path("reports/figures/explainability")
FIG_C = path("reports/figures/convolution")


def load_flow(name: str, kind: str):
    ck = load_checkpoint(path(f"artifacts/cicids2017/runs/{name}/best.pt"))
    m = build_flow_model(kind, **{k: tuple(v) if isinstance(v, list) else v for k, v in ck["config"].items()})
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def main() -> None:
    setup_logging(); seed_everything(0)
    FIG_E.mkdir(parents=True, exist_ok=True); FIG_C.mkdir(parents=True, exist_ok=True)
    d = load_prepared("cicids2017", with_frames=False)
    names, classes = d["feature_names"], d["classes"]
    xte, yte, xtr, ytr = d["x_test"], d["y_test"], d["x_train"], d["y_train"]
    rng = np.random.default_rng(0)
    cpu = torch.device("cpu")
    mlp = load_flow("mlp", "mlp")
    res: dict = {}

    # ---------------- permutation importance (stratified test sample so rare classes count)
    sel = np.concatenate([rng.choice(np.flatnonzero(yte == c), min(4000, (yte == c).sum()), replace=False) for c in np.unique(yte)])
    pi = permutation_importance(lambda a: predict_proba(mlp, a, cpu).argmax(1), xte[sel], yte[sel], names, n_repeats=2)
    res["permutation_importance_mlp"] = pi
    res["permutation_sample"] = {classes[c]: int((yte[sel] == c).sum()) for c in np.unique(yte[sel])}

    # ---------------- SHAP GradientExplainer (independent check of attributions)
    try:
        import shap

        bg = torch.from_numpy(xtr[rng.choice(np.flatnonzero(ytr == 0), 300, replace=False)])
        att = np.flatnonzero(yte[sel] != 0)
        xs = torch.from_numpy(xte[sel][rng.choice(att, min(400, len(att)), replace=False)])
        expl = shap.GradientExplainer(mlp, bg)
        sv = expl.shap_values(xs, nsamples=100)
        sv = np.stack(sv, -1) if isinstance(sv, list) else sv  # (n, F, C)
        mean_abs = np.abs(sv[..., 1:]).mean((0, 2))
        order = np.argsort(-mean_abs)
        res["shap_mean_abs"] = [{"feature": names[i], "mean_abs_shap": float(mean_abs[i])} for i in order]
        top_pi = [p["feature"] for p in pi[:15]]
        top_sh = [names[i] for i in order[:15]]
        res["top15_overlap_permutation_vs_shap"] = len(set(top_pi) & set(top_sh))
    except Exception as e:  # SHAP is optional; record why it did not run
        res["shap_error"] = repr(e)
        log.warning("SHAP failed: %s", e)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    top = pi[:15][::-1]
    ax[0].barh([p["feature"] for p in top], [p["macro_f1_drop"] for p in top], xerr=[p["std"] for p in top])
    ax[0].set_title("Permutation importance (macro-F1 drop), deep MLP")
    if "shap_mean_abs" in res:
        s = res["shap_mean_abs"][:15][::-1]
        ax[1].barh([p["feature"] for p in s], [p["mean_abs_shap"] for p in s], color="tab:orange")
        ax[1].set_title("SHAP GradientExplainer mean |value| (attack classes)")
    fig.tight_layout(); fig.savefig(FIG_E / "global_importance.png", dpi=130); plt.close(fig)

    # ---------------- per-class Integrated Gradients profile (average |IG| of 50 correct test flows per class)
    base = np.array(load_json(path("artifacts/cicids2017/benign_baseline.json"))["median_benign_standardised"], dtype=np.float32)
    pred = predict_proba(mlp, xte[sel], cpu).argmax(1)
    prof = {}
    for c in range(1, len(classes)):
        ok = np.flatnonzero((yte[sel] == c) & (pred == c))[:50]
        if len(ok) == 0:
            continue
        a = np.mean([np.abs(integrated_gradients(mlp, xte[sel][i], c, base, 32)) for i in ok], 0)
        prof[classes[c]] = [names[i] for i in np.argsort(-a)[:6]]
    res["integrated_gradients_top_features_per_class"] = prof

    # ---------------- feature distribution comparison (benign vs each attack) for the top features
    topf = [p["feature"] for p in pi[:4]]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, f in zip(axs, topf):
        j = names.index(f)
        for c in np.unique(yte[sel]):
            ax.hist(xte[sel][yte[sel] == c, j], bins=50, histtype="step", density=True, label=classes[c])
        ax.set_title(f)
    axs[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(FIG_E / "feature_distributions.png", dpi=130); plt.close(fig)

    # ---------------- 1D CNN: learned kernels and feature maps (item 7)
    cnn = load_flow("cnn1d", "cnn1d")
    w1 = cnn.conv1[0].weight.detach().numpy()[:, 0, :]  # (c1, k)
    examples = {c: xte[np.flatnonzero(yte == classes.index(c))[0]] for c in ["BENIGN", "PortScan", "DoS", "BruteForce"]}
    fig, axs = plt.subplots(len(examples) + 1, 2, figsize=(14, 2.3 * (len(examples) + 1)), gridspec_kw={"width_ratios": [1, 3]})
    axs[0, 0].imshow(w1, aspect="auto", cmap="coolwarm"); axs[0, 0].set_title(f"conv1 kernels ({w1.shape[0]} x k={w1.shape[1]})")
    axs[0, 1].axis("off")
    axs[0, 1].text(0, .5, "y[c, t] = ReLU(BN( b_c + sum_k w[c, k] * x[t + k - k//2] ))\ninput (B, 1, F) -> feature maps (B, 32, F)",
                   fontsize=11, family="monospace")
    for r, (c, x) in enumerate(examples.items(), start=1):
        with torch.no_grad():
            a1, _ = cnn.feature_maps(torch.from_numpy(x[None]))
        axs[r, 0].plot(x, lw=.8); axs[r, 0].set_title(f"{c}: input flow vector (z)")
        axs[r, 1].imshow(a1[0].numpy(), aspect="auto", cmap="viridis"); axs[r, 1].set_title(f"{c}: conv1 feature maps (channels x feature position)")
    fig.tight_layout(); fig.savefig(FIG_C / "conv1d_kernels_feature_maps.png", dpi=120); plt.close(fig)
    perm = load_json(path("artifacts/cicids2017/runs/cnn1d_permuted_features/metrics_test.json")) if path(
        "artifacts/cicids2017/runs/cnn1d_permuted_features/metrics_test.json").exists() else None
    res["cnn_column_order_sensitivity"] = {"cnn1d_macro_f1": load_json(path("artifacts/cicids2017/runs/cnn1d/metrics_test.json"))["macro_f1"],
                                           "cnn1d_permuted_macro_f1": perm["macro_f1"] if perm else None}

    # ---------------- 2D convolution over a host window (time x feature) and 3D over a stack of windows
    seq = np.load(path("artifacts/cicids2017/seq_runs/lstm/test_outputs.npz"))
    from nexus_ids.sequences.pipeline import build_sequence_data  # noqa: F401  (documentation pointer)
    yw = seq["y_win"]
    widx = int(np.flatnonzero(yw == classes.index("PortScan"))[0]) if (yw == classes.index("PortScan")).any() else 0
    rows = seq["rows"][widx][seq["mask"][widx]]
    import pandas as pd
    df = pd.read_parquet(path("data/processed/cicids2017_flows.parquet"))
    pre = d["preprocessor"]
    win = pre.transform(df.iloc[rows])[:, : len(pre.kept_numeric)]  # (T, F) real host window
    xw = torch.from_numpy(win[None, None].astype(np.float32))       # (1, 1, T, F)
    kernels = {"temporal difference (d/dt)": [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
               "feature-neighbourhood difference": [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], "3x3 mean (smoothing)": [[1 / 9] * 3] * 3}
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    axs[0].imshow(win, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3); axs[0].set_title(f"PortScan host window: T={win.shape[0]} flows x F={win.shape[1]}")
    axs[0].set_xlabel("feature"); axs[0].set_ylabel("time step (flow)")
    for ax, (kn, k) in zip(axs[1:], kernels.items()):
        out = F.conv2d(xw, torch.tensor(k, dtype=torch.float32)[None, None], padding=1)[0, 0].numpy()
        ax.imshow(out, aspect="auto", cmap="magma"); ax.set_title(f"2D conv: {kn}")
    fig.tight_layout(); fig.savefig(FIG_C / "conv2d_on_host_window.png", dpi=120); plt.close(fig)
    # 3D: (D = consecutive windows of the same host, H = time, W = features)
    same = np.flatnonzero(yw == yw[widx])[:6]
    stack = []
    for i in same:
        r = seq["rows"][i][seq["mask"][i]]
        w = pre.transform(df.iloc[r])[:, : len(pre.kept_numeric)]
        stack.append(np.pad(w, ((0, 32 - len(w)), (0, 0))))
    vol = torch.from_numpy(np.stack(stack)[None, None].astype(np.float32))  # (1, 1, D, T, F)
    k3 = torch.zeros(1, 1, 3, 3, 3); k3[0, 0, 2] = 1 / 9; k3[0, 0, 0] = -1 / 9  # change across consecutive windows
    out3 = F.conv3d(vol, k3, padding=1)[0, 0].numpy()
    fig, axs = plt.subplots(2, len(stack), figsize=(3 * len(stack), 5))
    for i in range(len(stack)):
        axs[0, i].imshow(stack[i], aspect="auto", cmap="coolwarm", vmin=-3, vmax=3); axs[0, i].set_title(f"window d={i}")
        axs[1, i].imshow(out3[i], aspect="auto", cmap="magma"); axs[1, i].set_title(f"3D conv output d={i}")
    fig.suptitle("3D convolution over (consecutive windows x time x features); kernel = window-to-window change")
    fig.tight_layout(); fig.savefig(FIG_C / "conv3d_on_window_stack.png", dpi=110); plt.close(fig)
    res["convolution_visualisations"] = {"conv2d_input_shape": list(xw.shape), "conv3d_input_shape": list(vol.shape),
                                         "note": "2D/3D convolutions are illustrative operations on real host windows; the trained"
                                                 " models use Conv1d (flow vectors) and recurrent/attention layers (windows)."}

    # ---------------- sequence explanation: attention + gradient saliency over time for one window
    ck = load_checkpoint(path("artifacts/cicids2017/seq_runs/lstm/best.pt"))
    lstm = RecurrentTagger(**ck["config"]); lstm.load_state_dict(ck["state_dict"]); lstm.eval()
    sch = load_json(path("artifacts/cicids2017/sequence_schema.json"))
    from nexus_ids.sequences.builder import SequenceConfig, assign_sessions, relational_features
    sub = df.iloc[rows].copy(); sub["split"] = "test"
    scfg = SequenceConfig(**sch["config"])
    sub = assign_sessions(sub, scfg)
    rel = relational_features(sub, scfg).to_numpy(np.float32)
    xs = np.hstack([pre.transform(sub), (rel - np.array(sch["relational_norm"]["mean"])) / np.array(sch["relational_norm"]["std"])]).astype(np.float32)
    T = len(xs); xpad = np.zeros((32, xs.shape[1]), np.float32); xpad[:T] = xs; mpad = np.zeros(32, bool); mpad[:T] = True
    sal = sequence_saliency(lstm, xpad, mpad, int(yw[widx]))
    att = seq["attention"][widx]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(np.arange(32) - .2, sal / (sal.max() + 1e-9), .4, label="gradient x input saliency (norm.)")
    ax.bar(np.arange(32) + .2, att / (att.max() + 1e-9), .4, label="attention weight (norm.)")
    ax.set_xlabel("time step in window"); ax.legend(); ax.set_title(f"Why the LSTM called this window '{classes[int(yw[widx])]}'")
    fig.tight_layout(); fig.savefig(FIG_E / "sequence_saliency_attention.png", dpi=130); plt.close(fig)
    save_json(res, "experiments/explainability/results.json")
    log.info("explainability done")


if __name__ == "__main__":
    main()
