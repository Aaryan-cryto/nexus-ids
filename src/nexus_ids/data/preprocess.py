"""Leakage-safe preprocessing: every statistic is fitted on the training split only.

Pipeline (numeric features):
    1. +/-inf -> NaN, NaN -> training median                          (missing / infinite values)
    2. drop columns that are constant on the training split            (zero-information columns)
    3. signed log transform  x' = sign(x) * log(1 + |x|)               (heavy-tailed byte/time counters)
    4. standardise  z = (x' - mu_train) / sigma_train, clip to [-clip, clip]   (outliers)
Categorical features (UNSW-NB15 / TON_IoT ``proto``, ``service``, ``state``...):
    one-hot over the ``max_categories`` most frequent training values + an ``__other__`` bucket
    (bounds high-cardinality fields; unseen test categories go to ``__other__``).

The fitted state is stored as plain JSON (never pickle: unpickling untrusted files executes code).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass
class FlowPreprocessor:
    numeric: list[str]
    categorical: list[str] = field(default_factory=list)
    log_transform: bool = True
    clip: float = 10.0
    max_categories: int = 20
    # fitted state
    medians: dict[str, float] = field(default_factory=dict)
    kept_numeric: list[str] = field(default_factory=list)
    dropped_constant: list[str] = field(default_factory=list)
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)

    # ------------------------------------------------------------------ fit / transform
    def fit(self, df: pd.DataFrame) -> "FlowPreprocessor":
        num = df[self.numeric].to_numpy(dtype=np.float64, copy=True)
        num[~np.isfinite(num)] = np.nan
        med = np.nanmedian(num, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        self.medians = dict(zip(self.numeric, med.tolist()))
        num = np.where(np.isnan(num), med, num)
        const = np.nanstd(num, axis=0) == 0
        self.dropped_constant = [c for c, k in zip(self.numeric, const) if k]
        self.kept_numeric = [c for c, k in zip(self.numeric, const) if not k]
        num = num[:, ~const]
        if self.log_transform:
            num = signed_log1p(num)
        self.mean = num.mean(0).tolist()
        self.std = np.where(num.std(0) > 0, num.std(0), 1.0).tolist()
        for c in self.categorical:
            vc = df[c].astype(str).value_counts()
            self.categories[c] = vc.index[: self.max_categories].tolist()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = df[self.kept_numeric].to_numpy(dtype=np.float64, copy=True)
        num[~np.isfinite(num)] = np.nan
        med = np.array([self.medians[c] for c in self.kept_numeric])
        num = np.where(np.isnan(num), med, num)
        if self.log_transform:
            num = signed_log1p(num)
        z = np.clip((num - np.array(self.mean)) / np.array(self.std), -self.clip, self.clip)
        blocks = [z.astype(np.float32)]
        for c in self.categorical:
            cats = self.categories[c]
            v = df[c].astype(str).to_numpy()
            onehot = np.zeros((len(df), len(cats) + 1), dtype=np.float32)
            lookup = {k: i for i, k in enumerate(cats)}
            idx = np.array([lookup.get(s, len(cats)) for s in v])
            onehot[np.arange(len(df)), idx] = 1.0
            blocks.append(onehot)
        return np.hstack(blocks)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    # ------------------------------------------------------------------ schema / persistence
    @property
    def feature_names(self) -> list[str]:
        names = list(self.kept_numeric)
        for c in self.categorical:
            names += [f"{c}={k}" for k in self.categories[c]] + [f"{c}=__other__"]
        return names

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def save(self, p: str | Path) -> None:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, p: str | Path) -> "FlowPreprocessor":
        return cls(**json.loads(Path(p).read_text()))


@dataclass
class LabelEncoder:
    classes: list[str]

    def encode(self, labels: pd.Series | np.ndarray) -> np.ndarray:
        lookup = {c: i for i, c in enumerate(self.classes)}
        out = np.array([lookup.get(str(v), -1) for v in labels])
        if (out < 0).any():
            bad = sorted({str(v) for v, o in zip(labels, out) if o < 0})
            raise ValueError(f"unknown labels: {bad}")
        return out

    def decode(self, idx: np.ndarray) -> np.ndarray:
        return np.asarray(self.classes, dtype=object)[np.asarray(idx)]

    def save(self, p: str | Path) -> None:
        Path(p).write_text(json.dumps({"classes": self.classes}))

    @classmethod
    def load(cls, p: str | Path) -> "LabelEncoder":
        return cls(**json.loads(Path(p).read_text()))
