"""Loaders for the secondary datasets (flow-level experiments only; never merged with CIC-IDS2017).

UNSW-NB15 (Moustafa & Slay 2015)
    Official partition UNSW_NB15_training-set.csv (175,341) / UNSW_NB15_testing-set.csv (82,332).
    The test set is kept untouched; validation = stratified 15 % of the official training set.
    ``id`` is a row index (dropped). The partition files contain no IPs / timestamps, which is why
    UNSW-NB15 sequence analysis is not attempted on them.
TON_IoT network (Moustafa 2021)
    train_test_network.csv (211,043 rows) has no timestamp column and no official split ->
    stratified random 70/15/15 split after exact-duplicate removal. IPs, ports and free-text fields
    (DNS query, HTTP URI / user agent, SSL subject / issuer, weird_*) are excluded from model inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nexus_ids.data.split import stratified_random_split


def load_unsw(train_csv: str, test_csv: str, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    tr = pd.read_csv(train_csv)
    te = pd.read_csv(test_csv)
    tr["split"] = stratified_random_split(tr["attack_cat"], (0.85, 0.075, 0.075), seed)
    tr.loc[tr["split"] == "test", "split"] = "val"  # the official test file is the only test set
    te["split"] = "test"
    df = pd.concat([tr, te], ignore_index=True)
    df["label"] = df["attack_cat"].astype(str).str.strip().replace({"Backdoors": "Backdoor"})
    report = {"rows": len(df), "official_train": len(tr), "official_test": len(te),
              "missing_values": int(df.isna().sum().sum()),
              "duplicate_rows_in_train_features": int(tr.drop(columns=["id"]).duplicated().sum()),
              "test_rows_identical_to_a_train_row": int(
                  te.drop(columns=["id", "split"]).merge(tr.drop(columns=["id", "split"]).drop_duplicates(), how="inner").shape[0])}
    return df, report


UNSW_CATEGORICAL = ["proto", "service", "state"]
UNSW_EXCLUDE = {"id", "attack_cat", "label", "split"}


def unsw_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    num = [c for c in df.columns if c not in UNSW_EXCLUDE and c not in UNSW_CATEGORICAL and df[c].dtype != object]
    return num, UNSW_CATEGORICAL


TON_EXCLUDE = {"src_ip", "src_port", "dst_ip", "dst_port", "label", "type", "split", "dns_query", "ssl_subject",
               "ssl_issuer", "http_uri", "http_user_agent", "weird_name", "weird_addl", "http_orig_mime_types",
               "http_resp_mime_types"}
TON_CATEGORICAL = ["proto", "service", "conn_state", "dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_version",
                   "ssl_cipher", "ssl_resumed", "ssl_established", "http_method", "http_version", "weird_notice"]


def load_ton(csv: str, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(csv, low_memory=False)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    n0 = len(df)
    feat_cols = [c for c in df.columns if c not in TON_EXCLUDE]
    dup = df.duplicated(subset=feat_cols + ["type"])
    df = df.loc[~dup].reset_index(drop=True)
    df["label"] = df["type"].astype(str)
    df["split"] = stratified_random_split(df["label"], (0.7, 0.15, 0.15), seed)
    report = {"rows_raw": n0, "exact_duplicates_removed": int(dup.sum()), "rows": len(df),
              "label_counts": df["label"].value_counts().to_dict()}
    return df, report


def ton_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = [c for c in TON_CATEGORICAL if c in df]
    num = []
    for c in df.columns:
        if c in TON_EXCLUDE or c in cat:
            continue
        if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.99:
            num.append(c)
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return num, cat
