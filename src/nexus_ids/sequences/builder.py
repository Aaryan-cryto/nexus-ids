"""Construct chronologically ordered flow sequences (PBL item 2: "traffic sequences").

Flows are never mixed at random. A sequence is built as follows:

1. group flows by the acting host (``Src IP`` by default - the initiator of the connection);
2. sort each group by flow start time;
3. cut a new *session* when the group changes, when the temporal split changes (so no window
   straddles train/val/test), or when the silence between two consecutive flows exceeds
   ``max_gap_s`` (default 120 s, the CICFlowMeter active timeout);
4. chunk each session into windows of ``T`` flows (stride ``T`` for evaluation so every flow is
   scored exactly once; a smaller stride for training = overlapping-window augmentation);
5. pad the last short window and keep a boolean mask.

Per-step relational features are added (computed only from the window itself, never from labels):
    log(1 + dt)        inter-arrival time to the previous flow of the same host  (frequency changes)
    new_dst_host       1 if the destination IP differs from the previous flow     (fan-out / pivoting)
    new_dst_port       1 if the destination port differs from the previous flow   (port scanning)
    same_pair_repeat   1 if (dst IP, dst port) repeats the previous flow          (repeated attempts)
Raw IPs / ports themselves are NOT model inputs.

Window label = the most frequent non-benign class inside the window, else BENIGN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from nexus_ids.utils import to_epoch_seconds

RELATIONAL_FEATURES = ["log_dt", "new_dst_host", "new_dst_port", "same_pair_repeat"]


@dataclass
class SequenceConfig:
    window: int = 32
    train_stride: int = 16
    eval_stride: int = 32
    max_gap_s: float = 120.0
    group_key: str = "src_ip"
    min_len: int = 4


def relational_features(df: pd.DataFrame, cfg: SequenceConfig) -> pd.DataFrame:
    """Expects df sorted by (session, timestamp)."""
    sess = df["session"].to_numpy()
    first = np.r_[True, sess[1:] != sess[:-1]]
    ts = to_epoch_seconds(df["timestamp"])
    dt = np.r_[0.0, np.diff(ts)]
    dt[first] = 0.0
    dst = df["dst_ip"].astype(str).to_numpy()
    port = df["dst_port"].to_numpy()
    new_host = np.r_[0, (dst[1:] != dst[:-1]).astype(int)]
    new_port = np.r_[0, (port[1:] != port[:-1]).astype(int)]
    repeat = ((new_host == 0) & (new_port == 0)).astype(int)
    new_host[first] = 0; new_port[first] = 0; repeat[first] = 0
    return pd.DataFrame({"log_dt": np.log1p(np.clip(dt, 0, None)), "new_dst_host": new_host,
                         "new_dst_port": new_port, "same_pair_repeat": repeat}, index=df.index)


def assign_sessions(df: pd.DataFrame, cfg: SequenceConfig, split_col: str = "split") -> pd.DataFrame:
    df = df.sort_values([cfg.group_key, "timestamp"], kind="mergesort").reset_index(drop=True)
    g = df[cfg.group_key].astype(str).to_numpy()
    s = df[split_col].astype(str).to_numpy() if split_col in df else np.zeros(len(df), dtype=object)
    ts = to_epoch_seconds(df["timestamp"])
    brk = np.r_[True, (g[1:] != g[:-1]) | (s[1:] != s[:-1]) | (np.diff(ts) > cfg.max_gap_s)]
    df["session"] = np.cumsum(brk) - 1
    return df


def build_windows(feats: np.ndarray, labels: np.ndarray, sessions: np.ndarray, stride: int, cfg: SequenceConfig,
                  benign_index: int = 0, row_ids: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """feats (N, F) already preprocessed & ordered by (session, time). Returns padded windows."""
    T = cfg.window
    starts_sess = np.r_[0, np.flatnonzero(sessions[1:] != sessions[:-1]) + 1]
    ends_sess = np.r_[starts_sess[1:], len(sessions)]
    idx_list: list[np.ndarray] = []
    for a, b in zip(starts_sess, ends_sess):
        if b - a < cfg.min_len:
            continue
        for s in range(a, b, stride):
            e = min(s + T, b)
            if e - s < cfg.min_len and s != a:
                break
            idx_list.append(np.arange(s, e))
            if e == b:
                break
    n, F = len(idx_list), feats.shape[1]
    x = np.zeros((n, T, F), dtype=np.float32)
    mask = np.zeros((n, T), dtype=bool)
    y_step = np.full((n, T), benign_index, dtype=np.int64)
    rows = np.full((n, T), -1, dtype=np.int64)
    for i, ix in enumerate(idx_list):
        L = len(ix)
        x[i, :L], mask[i, :L], y_step[i, :L] = feats[ix], True, labels[ix]
        rows[i, :L] = ix if row_ids is None else row_ids[ix]
    y_win = np.full(n, benign_index, dtype=np.int64)
    for i in range(n):
        lab = y_step[i, mask[i]]
        att = lab[lab != benign_index]
        if len(att):
            y_win[i] = np.bincount(att).argmax()
    return {"x": x, "mask": mask, "y_step": y_step, "y_win": y_win, "rows": rows}


def window_stats(w: dict[str, np.ndarray], classes: list[str]) -> dict[str, Any]:
    return {"n_windows": int(len(w["y_win"])), "mean_length": float(w["mask"].sum(1).mean()) if len(w["y_win"]) else 0.0,
            "window_label_counts": {classes[c]: int(n) for c, n in zip(*np.unique(w["y_win"], return_counts=True))},
            "flows_covered": int(w["mask"].sum())}
