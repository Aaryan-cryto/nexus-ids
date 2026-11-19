"""Leakage-safe train / validation / test partitioning.

``temporal_block_split`` (default for datasets with timestamps)
    The capture timeline is cut into fixed blocks (default 60 s). Blocks are assigned to splits by a
    repeating cycle (default 14 train / 3 val / 3 test blocks = 20-minute cycle), so every split is a
    set of *contiguous* time ranges. Consequences:
      * flows from the same minute (e.g. one burst of a DoS tool) never straddle train and test;
      * sequence windows are later built *inside* a split, so overlapping windows cannot leak;
      * every attack that lasts >= one cycle appears in all three splits (short attacks may not -
        this is reported per class in the split report instead of being hidden).
``stratified_random_split``
    The common literature protocol (random, stratified by label). Kept only as an ablation to
    quantify how much a random split inflates scores compared with the temporal split.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nexus_ids.utils import to_epoch_seconds

SPLITS = ("train", "val", "test")


def temporal_block_split(ts: pd.Series, block_seconds: int = 60, cycle: tuple[int, int, int] = (14, 3, 3),
                         offset: int = 0) -> np.ndarray:
    """Return an array of split names aligned with ``ts`` (datetime64 or epoch seconds)."""
    secs = to_epoch_seconds(ts)
    block = (np.floor(secs / block_seconds) + offset).astype(np.int64)
    pos = block % sum(cycle)
    out = np.where(pos < cycle[0], "train", np.where(pos < cycle[0] + cycle[1], "val", "test"))
    return out.astype(object)


def stratified_random_split(labels: pd.Series, fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
                            seed: int = 42) -> np.ndarray:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(labels))
    y = np.asarray(labels)
    # classes with < 3 members cannot be stratified into 3 parts; put them in train
    vc = pd.Series(y).value_counts()
    rare = np.isin(y, vc[vc < 3].index)
    out = np.full(len(y), "train", dtype=object)
    common = idx[~rare]
    tr, rest = train_test_split(common, train_size=fractions[0], stratify=y[common], random_state=seed)
    rel = fractions[1] / (fractions[1] + fractions[2])
    rest_y = y[rest]
    vc2 = pd.Series(rest_y).value_counts()
    strat = rest_y if (vc2 >= 2).all() else None
    va, te = train_test_split(rest, train_size=rel, stratify=strat, random_state=seed)
    out[va], out[te] = "val", "test"
    return out


def split_report(labels: pd.Series, split: np.ndarray) -> dict[str, Any]:
    tab = pd.crosstab(pd.Series(np.asarray(labels), name="label"), pd.Series(split, name="split"))
    tab = tab.reindex(columns=[s for s in SPLITS if s in tab.columns], fill_value=0)
    missing = {c: [s for s in tab.columns if tab.loc[c, s] == 0] for c in tab.index}
    return {"counts": tab.to_dict(orient="index"), "classes_missing_from_split": {k: v for k, v in missing.items() if v}}
