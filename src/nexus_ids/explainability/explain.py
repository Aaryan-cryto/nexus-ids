"""Model interpretation.

* Integrated Gradients (Sundararajan et al. 2017) for one prediction - cheap enough for the UI:
      IG_i(x) = (x_i - x'_i) * (1/m) sum_{k=1..m} dF_c(x' + k/m (x - x')) / dx_i
  baseline x' = the median benign flow (in standardised space), so attributions answer
  "which features make this flow different from typical benign traffic, pushing it to class c?"
  Completeness: sum_i IG_i ~= F_c(x) - F_c(x') (checked in the tests).
* Permutation importance (global): drop in macro-F1 when one feature column is shuffled.
* SHAP GradientExplainer (offline, on a sample) as an independent check of IG rankings.
* VAE per-feature reconstruction error -> "which features look abnormal" for anomaly alerts.
* Sequence saliency: gradient of the window logit w.r.t. every time step (and attention weights).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score


def integrated_gradients(model: torch.nn.Module, x: np.ndarray, target: int, baseline: np.ndarray, steps: int = 64,
                         device: torch.device | str = "cpu") -> np.ndarray:
    model.eval()
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device).reshape(1, -1)
    b_t = torch.as_tensor(baseline, dtype=torch.float32, device=device).reshape(1, -1)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device).reshape(-1, 1)
    path = (b_t + alphas * (x_t - b_t)).requires_grad_(True)
    logits = model(path)
    prob = torch.log_softmax(logits, 1)[:, target]
    grads = torch.autograd.grad(prob.sum(), path)[0]
    return ((x_t - b_t) * grads.mean(0, keepdim=True)).squeeze(0).detach().cpu().numpy()


def top_attributions(attr: np.ndarray, x: np.ndarray, names: list[str], k: int = 8) -> list[dict[str, Any]]:
    idx = np.argsort(-np.abs(attr))[:k]
    return [{"feature": names[i], "attribution": float(attr[i]), "value_z": float(x[i]),
             "direction": "pushes towards class" if attr[i] > 0 else "pushes away"} for i in idx]


def permutation_importance(predict_fn, x: np.ndarray, y: np.ndarray, names: list[str], n_repeats: int = 2,
                           seed: int = 0, max_rows: int = 30000) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    if len(x) > max_rows:
        sel = rng.choice(len(x), max_rows, replace=False)
        x, y = x[sel], y[sel]
    base = f1_score(y, predict_fn(x), average="macro")
    out = []
    for j, n in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            xp = x.copy()
            xp[:, j] = xp[rng.permutation(len(xp)), j]
            drops.append(base - f1_score(y, predict_fn(xp), average="macro"))
        out.append({"feature": n, "macro_f1_drop": float(np.mean(drops)), "std": float(np.std(drops))})
    return sorted(out, key=lambda d: -d["macro_f1_drop"])


def sequence_saliency(model: torch.nn.Module, x: np.ndarray, mask: np.ndarray, target: int, device="cpu") -> np.ndarray:
    """|d logit_target / d x_t| summed over features -> one importance value per time step."""
    model.eval()
    xt = torch.as_tensor(x[None], dtype=torch.float32, device=device).requires_grad_(True)
    mt = torch.as_tensor(mask[None], device=device)
    with torch.backends.cudnn.flags(enabled=False):
        out = model(xt, mt)["window_logits"][0, target]
    g = torch.autograd.grad(out, xt)[0][0]
    return (g * xt[0]).abs().sum(-1).detach().cpu().numpy() * mask


def anomaly_feature_explanation(per_feature_error: np.ndarray, names: list[str], k: int = 6) -> list[dict[str, Any]]:
    idx = np.argsort(-per_feature_error)[:k]
    tot = per_feature_error.sum() + 1e-12
    return [{"feature": names[i], "squared_error": float(per_feature_error[i]), "share": float(per_feature_error[i] / tot)}
            for i in idx]
