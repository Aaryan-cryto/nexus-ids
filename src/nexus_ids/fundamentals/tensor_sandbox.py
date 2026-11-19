"""Tensor sandbox (PBL item 3): tensors, broadcasting, inner products, reshaping, SVD and
numerical gradient checking, each with a figure that explains the computation.

Every demo works on *real* network-flow features when a feature matrix is passed in, so the
explanations are tied to the actual product (e.g. how a flow vector becomes a (C, L) tensor for
the 1D CNN, or how much variance the top singular vectors of the traffic matrix capture).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nexus_ids.fundamentals.gradcheck import numerical_gradient, relative_error


def demo_tensors(x: np.ndarray) -> dict[str, Any]:
    """Rank-0..3 tensors built from flow data, and the NumPy <-> PyTorch bridge."""
    flow = x[0]
    batch = x[:8]
    windows = x[: 4 * 16].reshape(4, 16, x.shape[1])  # (sequences, time steps, features)
    arr = batch.astype(np.float32)
    t = torch.from_numpy(arr)  # zero-copy view: torch and NumPy share the same buffer
    return {
        "torch_shares_memory_with_numpy": bool(np.shares_memory(arr, t.numpy())),
        "scalar_rank0": float(flow[0]),
        "vector_rank1_shape": list(flow.shape),
        "matrix_rank2_shape": list(batch.shape),
        "tensor_rank3_shape": list(windows.shape),
        "torch_dtype": str(t.dtype),
        "strides_rank3": list(windows.strides),
    }


def demo_broadcasting(x: np.ndarray) -> dict[str, Any]:
    """Standardisation (x - mu) / sigma is a broadcast of shapes (B, F) op (F,) -> (B, F)."""
    mu, sd = x.mean(0), x.std(0) + 1e-8
    z = (x - mu) / sd
    outer = x[:5, :1] * x[:1, :5]  # (5,1) * (1,5) -> (5,5): broadcasting builds an outer product
    return {"x_shape": list(x.shape), "mu_shape": list(mu.shape), "z_shape": list(z.shape),
            "z_mean_abs_max": float(np.abs(z.mean(0)).max()), "outer_shape": list(outer.shape)}


def demo_inner_products(x: np.ndarray) -> np.ndarray:
    """Cosine-similarity Gram matrix of standardised flows: G = Xn Xn^T (every entry an inner product)."""
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    return xn @ xn.T


def demo_reshape_for_cnn(x: np.ndarray, channels: int = 1) -> dict[str, Any]:
    """A flat flow vector (F,) -> (C=1, L=F) for Conv1d, and -> (1, H, W) for a 2D view."""
    f = x.shape[1]
    side = int(np.ceil(np.sqrt(f)))
    pad = side * side - f
    img = np.pad(x[:4], ((0, 0), (0, pad))).reshape(4, 1, side, side)
    return {"conv1d_input": [len(x), channels, f], "conv2d_input": list(img.shape), "zero_pad": pad}


def demo_svd(x: np.ndarray) -> dict[str, Any]:
    """X = U S V^T. Energy captured by the top-k singular values and the rank-k reconstruction error."""
    xc = x - x.mean(0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    energy = np.cumsum(s**2) / np.sum(s**2)
    errs = {}
    for k in (1, 2, 5, 10, 20):
        if k <= len(s):
            xk = (u[:, :k] * s[:k]) @ vt[:k]
            errs[k] = float(np.linalg.norm(xc - xk) / np.linalg.norm(xc))
    return {"singular_values": s, "energy": energy, "rank_k_rel_error": errs, "vt": vt}


def demo_gradcheck() -> dict[str, float]:
    """Check d/dw of logistic loss L(w) = mean(log(1+exp(-y w.x))) analytically vs numerically."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 6))
    y = np.sign(rng.normal(size=50))
    w = rng.normal(size=6)

    def loss() -> float:
        return float(np.mean(np.logaddexp(0, -y * (x @ w))))

    analytic = -(x * (y / (1 + np.exp(y * (x @ w))))[:, None]).mean(0)
    _, num = numerical_gradient(loss, w)
    hs = np.logspace(-10, -1, 10)
    sweep = {}
    for h in hs:
        _, nh = numerical_gradient(loss, w, h=h)
        sweep[float(h)] = relative_error(analytic, nh)
    return {"relative_error_h1e-5": relative_error(analytic, num), "h_sweep": sweep}


def make_figures(x: np.ndarray, feature_names: list[str], out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    xs = x[rng.choice(len(x), min(len(x), 3000), replace=False)]
    xs = (xs - xs.mean(0)) / (xs.std(0) + 1e-8)
    summary: dict[str, Any] = {"tensors": demo_tensors(xs), "broadcasting": demo_broadcasting(xs),
                               "reshape": demo_reshape_for_cnn(xs)}

    # broadcasting figure
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    raw = x[:40, :12]
    ax[0].imshow(np.log1p(np.abs(raw)), aspect="auto", cmap="viridis"); ax[0].set_title("raw X[:40,:12] (log|x|)")
    ax[1].bar(range(12), x[:, :12].std(0) + 1e-9, log=True); ax[1].set_title("sigma (shape (F,)) broadcast over rows")
    zz = (raw - x[:, :12].mean(0)) / (x[:, :12].std(0) + 1e-8)
    ax[2].imshow(np.clip(zz, -3, 3), aspect="auto", cmap="coolwarm"); ax[2].set_title("(X - mu)/sigma  -> shape (B, F)")
    fig.tight_layout(); fig.savefig(out / "sandbox_broadcasting.png", dpi=130); plt.close(fig)

    # inner products
    g = demo_inner_products(xs[:60])
    fig, ax = plt.subplots(figsize=(5, 4.3))
    im = ax.imshow(g, cmap="magma", vmin=-1, vmax=1); fig.colorbar(im)
    ax.set_title("cosine Gram matrix of 60 flows (inner products)"); fig.tight_layout()
    fig.savefig(out / "sandbox_inner_products.png", dpi=130); plt.close(fig)

    # reshape
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].imshow(xs[:1], aspect="auto", cmap="coolwarm"); ax[0].set_title(f"flow as Conv1d input (C=1, L={xs.shape[1]})")
    side = int(np.ceil(np.sqrt(xs.shape[1])))
    ax[1].imshow(np.pad(xs[0], (0, side * side - xs.shape[1])).reshape(side, side), cmap="coolwarm")
    ax[1].set_title(f"same flow reshaped to ({side}x{side}) for a 2D view"); fig.tight_layout()
    fig.savefig(out / "sandbox_reshape.png", dpi=130); plt.close(fig)

    # SVD
    svd = demo_svd(xs)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].semilogy(svd["singular_values"], "o-"); ax[0].set_title("singular values of standardised flow matrix")
    ax[1].plot(np.arange(1, len(svd["energy"]) + 1), svd["energy"], "o-"); ax[1].axhline(0.95, ls="--", c="gray")
    ax[1].set_title("cumulative energy  sum_k s_k^2 / sum s^2"); fig.tight_layout()
    fig.savefig(out / "sandbox_svd.png", dpi=130); plt.close(fig)
    top = np.argsort(-np.abs(svd["vt"][0]))[:8]
    summary["svd"] = {"k_for_95pct_energy": int(np.searchsorted(svd["energy"], 0.95) + 1),
                      "rank_k_rel_error": svd["rank_k_rel_error"],
                      "top_loadings_v1": [feature_names[i] for i in top]}

    # gradient check
    gc = demo_gradcheck()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.loglog(list(gc["h_sweep"].keys()), list(gc["h_sweep"].values()), "o-")
    ax.set_xlabel("step h"); ax.set_ylabel("relative error"); ax.set_title("central-difference gradient check")
    fig.tight_layout(); fig.savefig(out / "sandbox_gradcheck.png", dpi=130); plt.close(fig)
    summary["gradcheck"] = {"relative_error_h1e-5": gc["relative_error_h1e-5"]}
    return summary
