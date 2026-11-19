"""Assemble chronological sequence tensors for CIC-IDS2017 (all flows, duplicates kept)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from nexus_ids.data.cicids2017 import CLASSES
from nexus_ids.data.preprocess import FlowPreprocessor
from nexus_ids.sequences.builder import RELATIONAL_FEATURES, SequenceConfig, assign_sessions, build_windows, relational_features, window_stats
from nexus_ids.utils import load_config, path, save_json

log = logging.getLogger(__name__)


def load_stream() -> tuple[pd.DataFrame, FlowPreprocessor]:
    cfg = load_config()
    df = pd.read_parquet(path(cfg["cicids2017"]["processed"]))
    pre = FlowPreprocessor.load(path(cfg["cicids2017"]["artifacts"]) / "preprocessor.json")
    return df, pre


def build_sequence_data(save_stats: bool = True) -> dict[str, Any]:
    cfg = load_config()
    sc = cfg["sequences"]
    scfg = SequenceConfig(window=sc["window"], train_stride=sc["train_stride"], eval_stride=sc["eval_stride"],
                          max_gap_s=sc["max_gap_s"], group_key=sc["group_key"])
    df, pre = load_stream()
    df = assign_sessions(df, scfg)
    rel = relational_features(df, scfg)
    x = pre.transform(df)
    tr = (df["split"] == "train").to_numpy()
    r = rel.to_numpy(np.float32)
    mu, sd = r[tr].mean(0), r[tr].std(0) + 1e-6  # relational features standardised with TRAIN stats
    x = np.hstack([x, (r - mu) / sd]).astype(np.float32)
    feature_names = pre.feature_names + RELATIONAL_FEATURES
    y = df["family"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    out: dict[str, Any] = {"feature_names": feature_names, "classes": CLASSES, "frame": df,
                           "relational_norm": {"mean": mu.tolist(), "std": sd.tolist()}}
    stats = {}
    for split in ("train", "val", "test"):
        m = (df["split"] == split).to_numpy()
        idx = np.flatnonzero(m)
        stride = scfg.train_stride if split == "train" else scfg.eval_stride
        # evaluation covers EVERY flow (min_len=1); training ignores sessions shorter than min_len
        wcfg = scfg if split == "train" else SequenceConfig(**{**scfg.__dict__, "min_len": 1})
        w = build_windows(x[idx], y[idx], df["session"].to_numpy()[idx], stride, wcfg, 0, row_ids=idx)
        if split == "train":  # down-sample all-benign windows (training only)
            benign_only = (w["y_step"] * w["mask"]).max(1) == 0
            keep = ~benign_only | (rng.random(len(benign_only)) < sc["benign_window_keep"])
            w = {k: v[keep] for k, v in w.items()}
        out[split] = w
        stats[split] = window_stats(w, CLASSES)
        log.info("%s windows: %s", split, stats[split])
    stats["sessions"] = int(df["session"].nunique())
    stats["config"] = scfg.__dict__
    if save_stats:
        save_json(stats, "reports/data/cicids2017_sequence_stats.json")
        save_json({"feature_names": feature_names, "relational_norm": out["relational_norm"], "config": scfg.__dict__},
                  path(cfg["cicids2017"]["artifacts"]) / "sequence_schema.json")
    out["stats"] = stats
    out["x_all"] = x
    out["y_all"] = y
    return out
