"""Synthetic-data quality checks, kept separate from downstream classification results.

For one class, with R = real held-out samples and S = synthetic samples (standardised feature space):
* marginal fidelity    mean per-feature Wasserstein-1 W1(R_j, S_j), compared with the real-vs-real
                       floor W1(R_a, R_b) between two halves of the real data
* dependence fidelity  || corr(R) - corr(S) ||_F / F
* C2ST                 AUROC of a classifier separating R from S (0.5 = indistinguishable, 1.0 = trivially fake)
* coverage / density   fraction of real points whose k-NN ball contains a synthetic point (mode coverage;
                       low coverage = mode collapse) and fraction of synthetic points inside the real k-NN
                       manifold (precision; low = unrealistic samples)  (Naeem et al. 2020 style)
* memorisation         median distance synthetic -> nearest real TRAIN point vs real TEST -> nearest real TRAIN
* label validity       share of synthetic samples that a classifier trained on REAL data assigns to the
                       intended class
* physical validity    share of samples violating flow invariants after inverse transform
                       (min <= mean <= max packet length, non-negative counts / durations)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors


def marginal_w1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean([wasserstein_distance(a[:, j], b[:, j]) for j in range(a.shape[1])]))


def corr_gap(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = np.nan_to_num(np.corrcoef(a, rowvar=False)), np.nan_to_num(np.corrcoef(b, rowvar=False))
    return float(np.linalg.norm(ca - cb) / a.shape[1])


def c2st_auc(real: np.ndarray, synth: np.ndarray, seed: int = 0) -> float:
    n = min(len(real), len(synth))
    rng = np.random.default_rng(seed)
    x = np.vstack([real[rng.choice(len(real), n, replace=False)], synth[rng.choice(len(synth), n, replace=False)]])
    y = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(LogisticRegression(max_iter=500), x, y, cv=3, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def coverage_precision(real: np.ndarray, synth: np.ndarray, k: int = 5) -> dict[str, float]:
    nn = NearestNeighbors(n_neighbors=k + 1).fit(real)
    radii = nn.kneighbors(real)[0][:, -1]
    d_rs, _ = NearestNeighbors(n_neighbors=1).fit(synth).kneighbors(real)
    coverage = float((d_rs[:, 0] <= radii).mean())
    d_sr, idx = NearestNeighbors(n_neighbors=1).fit(real).kneighbors(synth)
    precision = float((d_sr[:, 0] <= radii[idx[:, 0]]).mean())
    return {"coverage": coverage, "precision": precision}


def memorisation(train: np.ndarray, test: np.ndarray, synth: np.ndarray) -> dict[str, float]:
    nn = NearestNeighbors(n_neighbors=1).fit(train)
    return {"median_nn_dist_synth_to_train": float(np.median(nn.kneighbors(synth)[0])),
            "median_nn_dist_realtest_to_train": float(np.median(nn.kneighbors(test)[0])),
            "share_synth_exact_copies": float((nn.kneighbors(synth)[0][:, 0] < 1e-4).mean())}


def physical_violations(raw: dict[str, np.ndarray]) -> float:
    """raw: inverse-transformed columns. Returns share of rows violating at least one invariant."""
    bad = np.zeros(len(next(iter(raw.values()))), dtype=bool)
    for pre in ("fwd", "bwd"):
        mn, me, mx = (raw.get(f"{pre}_packet_length_{s}") for s in ("min", "mean", "max"))
        if mn is not None and me is not None and mx is not None:
            bad |= (mn > me + 1e-3) | (me > mx + 1e-3)
    for c in ("flow_duration", "total_fwd_packet", "total_bwd_packets", "total_length_of_fwd_packet"):
        if c in raw:
            bad |= raw[c] < -1e-3
    return float(bad.mean())


def quality_report(real_tr: np.ndarray, real_te: np.ndarray, synth: np.ndarray, seed: int = 0, max_n: int = 3000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sub = lambda a: a[rng.choice(len(a), min(len(a), max_n), replace=False)]
    r_tr, r_te, s = sub(real_tr), sub(real_te), sub(synth)
    half = len(r_tr) // 2
    return {
        "n_real_train": int(len(real_tr)), "n_real_heldout": int(len(real_te)), "n_synth": int(len(synth)),
        "w1_real_vs_synth": marginal_w1(r_te, s), "w1_real_vs_real_floor": marginal_w1(r_tr[:half], r_tr[half:]) if half > 5 else float("nan"),
        "corr_gap_real_vs_synth": corr_gap(r_te, s), "corr_gap_real_vs_real": corr_gap(r_tr[:half], r_tr[half:]) if half > 5 else float("nan"),
        "c2st_auroc": c2st_auc(r_te, s, seed) if len(r_te) >= 20 else float("nan"),
        **(coverage_precision(r_te, s) if len(r_te) > 6 else {}),
        **memorisation(r_tr, r_te, s),
    }
