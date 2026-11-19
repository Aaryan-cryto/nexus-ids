"""Evaluation metrics used everywhere in the project (PBL item 10).

Multiclass: accuracy, macro / weighted precision-recall-F1, per-class P/R/F1, confusion matrix,
one-vs-rest macro AUROC and macro PR-AUC (average precision).
Binary view (attack = any non-benign class, score = 1 - P(benign)):
    detection rate  DR  = TP / (TP + FN)          (= recall on attacks, "true positive rate")
    false-positive rate FPR = FP / (FP + TN)       (benign flows wrongly alerted)
    false-negative rate FNR = FN / (FN + TP) = 1 - DR
    AUROC, PR-AUC, and DR at fixed FPR budgets (0.1 %, 1 %), which is what a SOC can actually afford.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def binary_metrics(y_true_attack: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y_true_attack).astype(int)
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    out = {
        "threshold": float(threshold),
        "detection_rate": tp / max(tp + fn, 1),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "precision": tp / max(tp + fp, 1),
        "binary_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
        fpr, tpr, _ = roc_curve(y, score)
        for budget in (0.001, 0.01):
            out[f"dr_at_fpr_{budget:g}"] = float(np.interp(budget, fpr, tpr))
    return out


def threshold_for_fpr(benign_scores: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold whose FPR on the given benign (validation) scores is <= target."""
    return float(np.quantile(benign_scores, 1 - target_fpr, method="higher"))


def multiclass_metrics(y_true: np.ndarray, proba: np.ndarray, classes: list[str], benign_index: int = 0) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    pred = proba.argmax(1)
    labels = np.arange(len(classes))
    p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=labels, zero_division=0)
    present = s > 0
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        # macro averages are over classes PRESENT in y_true (absent classes are reported, not averaged)
        "macro_precision": float(p[present].mean()),
        "macro_recall": float(r[present].mean()),
        "macro_f1": float(f1_score(y_true, pred, labels=labels[present], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, labels=labels, average="weighted", zero_division=0)),
        # companion metric: classes with >= 50 evaluation samples (a class with 1-15 samples makes macro-F1 jumpy)
        "macro_f1_support50": float(f[s >= 50].mean()) if (s >= 50).any() else float("nan"),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "classes_absent_from_eval": [c for i, c in enumerate(classes) if not present[i]],
        "confusion_matrix": confusion_matrix(y_true, pred, labels=labels).tolist(),
    }
    try:
        pres = labels[present]
        if len(pres) > 2:
            sub = proba[:, pres] / np.clip(proba[:, pres].sum(1, keepdims=True), 1e-12, None)
            remap = {c: i for i, c in enumerate(pres)}
            yt = np.array([remap[v] for v in y_true])
            out["macro_auroc_ovr"] = float(roc_auc_score(yt, sub, multi_class="ovr", average="macro"))
            onehot = np.eye(len(pres))[yt]
            out["macro_pr_auc"] = float(average_precision_score(onehot, sub, average="macro"))
    except ValueError:
        pass
    attack_true = (y_true != benign_index).astype(int)
    out["binary"] = binary_metrics(attack_true, 1.0 - proba[:, benign_index])
    return out


def summarize(m: dict[str, Any]) -> dict[str, float]:
    """Flat headline numbers for comparison tables."""
    b = m.get("binary", {})
    return {
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "macro_f1_support50": m.get("macro_f1_support50", float("nan")),
        "weighted_f1": m["weighted_f1"],
        "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
        "macro_auroc": m.get("macro_auroc_ovr", float("nan")), "macro_pr_auc": m.get("macro_pr_auc", float("nan")),
        "attack_auroc": b.get("auroc", float("nan")), "detection_rate": b.get("detection_rate", float("nan")),
        "fpr": b.get("false_positive_rate", float("nan")), "fnr": b.get("false_negative_rate", float("nan")),
        "dr_at_fpr_0.001": b.get("dr_at_fpr_0.001", float("nan")),
    }
