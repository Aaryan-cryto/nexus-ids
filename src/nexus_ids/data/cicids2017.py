"""Ingestion and cleaning of CIC-IDS2017 (improved release, Liu et al., IEEE CNS 2022).

Source  https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip
        (343,549,013 bytes, SHA-256 97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883)
        Re-extraction of the original CIC-IDS2017 PCAPs (Sharafaldin et al., ICISSP 2018) with a fixed
        CICFlowMeter and reverse-engineered, corrected labelling logic. We use it instead of the original
        MachineLearningCSV because (a) the original CSVs contain documented feature-extraction and
        labelling errors (Engelen et al. 2021; Liu et al. 2022) and (b) the official CIC download sits
        behind a personal-data registration form; the improved release is openly downloadable and keeps
        Flow ID / IPs / ports / microsecond UTC timestamps needed for sequence analysis.

Cleaning (every step is counted in the returned report):
    1. "X - Attempted" flows (attack-tool connections with no malicious payload) -> BENIGN, following
       the dataset authors ("Under no circumstance should the Attempted flows be treated as a separate
       label"). The ``attempted`` flag is kept for error analysis.
    2. keep TCP / UDP / ICMP only (protocol 0 rows are non-IP artefacts).
    3. infinite Flow Bytes/s, Flow Packets/s (zero-duration flows) -> 0, the value of a 0-length flow.
    4. fine labels -> 9 attack families (table below); fine label kept as ``label_fine``.
    5. exact duplicates (same feature vector and family) flagged in chronological order
       (``is_dup``); flow-level models train/evaluate on first occurrences only, sequence models
       see the full chronological stream (a repeated connection attempt *is* sequence evidence).
    6. temporal-block split (see :mod:`nexus_ids.data.split`) + a stratified random split column kept
       for the leakage ablation.
"""

from __future__ import annotations

import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nexus_ids.data.split import split_report, stratified_random_split, temporal_block_split

log = logging.getLogger(__name__)

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
META = {"Flow ID": "flow_id", "Src IP": "src_ip", "Src Port": "src_port", "Dst IP": "dst_ip", "Dst Port": "dst_port",
        "Protocol": "protocol", "Timestamp": "timestamp"}
DROP = {"id", "Label", "Attempted Category", *META}

FAMILY = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS Slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "Portscan": "PortScan", "Infiltration - Portscan": "PortScan",  # 2nd infiltration stage is behaviourally a scan
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack", "Web Attack - XSS": "WebAttack", "Web Attack - SQL Injection": "WebAttack",
    "Botnet": "Botnet",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}
CLASSES = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet", "Infiltration", "Heartbleed"]
RATE_COLS = ["flow_bytes_s", "flow_packets_s"]


def snake(name: str) -> str:
    s = name.strip().lower().replace("/", "_").replace("%", "pct")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def read_raw(zip_path: str | Path) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(zip_path) as z:
        for day in DAYS:
            with z.open(f"{day}.csv") as fh:
                d = pd.read_csv(fh, engine="pyarrow")
            d["day"] = day
            frames.append(d)
            log.info("read %s: %d flows", day, len(d))
    return pd.concat(frames, ignore_index=True)


def clean(raw: pd.DataFrame, attempted: str = "benign", split_cfg: dict[str, Any] | None = None,
          seed: int = 42) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    split_cfg = split_cfg or {}
    rep: dict[str, Any] = {"raw_rows": int(len(raw)), "raw_label_counts": raw["Label"].value_counts().to_dict()}
    feat_raw = [c for c in raw.columns if c not in DROP and c != "day"]
    df = raw.rename(columns={**META, **{c: snake(c) for c in feat_raw}})
    features = [snake(c) for c in feat_raw]
    lab = raw["Label"].astype(str).str.strip()
    att = lab.str.endswith(" - Attempted").to_numpy()
    rep["attempted_flows"] = int(att.sum())
    rep["attempted_by_label"] = lab[att].value_counts().to_dict()
    base = lab.str.replace(" - Attempted", "", regex=False)
    df["label_fine"] = np.where(att, "BENIGN" if attempted == "benign" else base, base)
    df["attempted"] = att
    if attempted == "drop":
        df = df.loc[~att]
    df["family"] = df["label_fine"].map(FAMILY)
    if df["family"].isna().any():
        raise ValueError(f"unmapped labels: {df.loc[df['family'].isna(), 'label_fine'].unique()}")
    keep = df["protocol"].isin([1, 6, 17])
    rep["dropped_non_ip_protocol_rows"] = int((~keep).sum())
    rep["dropped_non_ip_protocol_label_counts"] = df.loc[~keep, "family"].value_counts().to_dict()
    df = df.loc[keep].copy()
    rates = df[RATE_COLS].to_numpy(dtype=np.float64)
    rep["infinite_rate_rows_set_to_0"] = int((~np.isfinite(rates)).any(1).sum())
    df[RATE_COLS] = np.where(np.isfinite(rates), rates, 0.0)
    rep["rows_with_nan_after_cleaning"] = int(df[features].isna().any(axis=1).sum())
    rep["wrapped_negative_header_length_rows"] = int(((df["fwd_header_length"] < 0) | (df["bwd_header_length"] < 0)).sum())
    df["timestamp"] = pd.to_datetime(df["timestamp"])  # already UTC, microsecond precision
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    df["is_dup"] = df.duplicated(subset=features + ["family"], keep="first")
    rep["exact_duplicate_rows"] = int(df["is_dup"].sum())
    rep["duplicates_by_family"] = df.loc[df["is_dup"], "family"].value_counts().to_dict()
    conflicting = df.duplicated(subset=features, keep=False) & ~df.duplicated(subset=features + ["family"], keep=False)
    rep["identical_features_different_family_rows"] = int(conflicting.sum())
    df["split"] = temporal_block_split(df["timestamp"], split_cfg.get("block_seconds", 60), tuple(split_cfg.get("cycle", (14, 3, 3))))
    uniq = ~df["is_dup"]
    df["split_random"] = "none"
    df.loc[uniq, "split_random"] = stratified_random_split(df.loc[uniq, "family"], (0.7, 0.15, 0.15), seed)
    for c in features:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    rep["clean_rows"] = int(len(df))
    rep["family_counts"] = df["family"].value_counts().to_dict()
    rep["family_counts_unique"] = df.loc[uniq, "family"].value_counts().to_dict()
    rep["split_temporal_unique_rows"] = split_report(df.loc[uniq, "family"], df.loc[uniq, "split"].to_numpy())
    rep["split_temporal_all_rows"] = split_report(df["family"], df["split"].to_numpy())
    rep["n_features"] = len(features)
    return df, features, rep
