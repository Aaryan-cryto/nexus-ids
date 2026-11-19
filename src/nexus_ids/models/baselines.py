"""Conventional baselines: Logistic Regression and Random Forest (scikit-learn).

They answer the question every DL-IDS paper must answer: does the deep model beat a well-tuned
classical model on the same split? (Gamage & Samarabandu 2020 and the Ic3-r repository both found
tree ensembles to be very strong on CIC-IDS2017.)
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def make_baseline(name: str, seed: int = 42):
    if name == "logreg":
        return LogisticRegression(max_iter=300, class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=150, max_depth=None, min_samples_leaf=1, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=seed)
    raise ValueError(name)


def full_proba(model, x: np.ndarray, n_classes: int) -> np.ndarray:
    """predict_proba padded to all classes (a class absent from training gets probability 0)."""
    p = model.predict_proba(x)
    out = np.zeros((len(x), n_classes), dtype=np.float32)
    out[:, model.classes_] = p
    return out
