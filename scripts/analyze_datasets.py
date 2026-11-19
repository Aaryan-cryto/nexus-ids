"""Dataset investigation for the dataset card (PBL item 2): records, features, labels, imbalance, missing
values, duplicates, feature types, temporal information, leakage checks. All numbers are computed here.

    python scripts/analyze_datasets.py   -> reports/data/dataset_analysis.json, reports/figures/data/*.png
"""

from __future__ import annotations

import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nexus_ids.utils import load_config, path, save_json

FIG = path("reports/figures/data")


def basic(df: pd.DataFrame, label: str) -> dict:
    vc = df[label].value_counts()
    num = df.select_dtypes("number")
    return {"rows": int(len(df)), "columns": int(df.shape[1]), "numeric_columns": int(num.shape[1]),
            "non_numeric_columns": [c for c in df.columns if c not in num.columns],
            "label_counts": vc.to_dict(), "imbalance_ratio_majority_to_minority": float(vc.iloc[0] / vc.iloc[-1]),
            "missing_values_total": int(df.isna().sum().sum()), "columns_with_missing": df.columns[df.isna().any()].tolist(),
            "infinite_values_total": int(np.isinf(num.to_numpy(dtype=np.float64, na_value=0)).sum()),
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "constant_columns": [c for c in num.columns if num[c].nunique() <= 1]}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    out: dict = {}

    # ---------------- CIC-IDS2017 improved (raw, before our cleaning)
    frames = []
    with zipfile.ZipFile(path(cfg["cicids2017"]["raw_zip"])) as z:
        for day in ["monday", "tuesday", "wednesday", "thursday", "friday"]:
            with z.open(f"{day}.csv") as fh:
                d = pd.read_csv(fh, engine="pyarrow"); d["day"] = day; frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    feats = [c for c in raw.columns if c not in ("id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp", "Label",
                                               "Attempted Category", "day", "Protocol")]
    b = basic(raw.drop(columns=["id"]), "Label")
    b["feature_columns"] = len(feats)
    b["duplicate_feature_vectors_same_label"] = int(raw.duplicated(subset=feats + ["Label"]).sum())
    b["duplicate_feature_vectors_any_label"] = int(raw.duplicated(subset=feats).sum())
    b["flows_per_day"] = raw["day"].value_counts().to_dict()
    b["identifier_columns"] = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"]
    b["temporal"] = {"timestamp_min": str(raw["Timestamp"].min()), "timestamp_max": str(raw["Timestamp"].max()),
                     "precision": "microseconds, UTC", "unique_src_ips": int(raw["Src IP"].nunique()),
                     "unique_dst_ips": int(raw["Dst IP"].nunique())}
    # leakage probes: how well do identifiers alone predict attack vs benign? (why they are excluded)
    att = raw["Label"] != "BENIGN"
    probe = {}
    for col in ("Dst Port", "Src IP", "Dst IP"):
        g = raw.groupby(col)["Label"].agg(lambda s: (s != "BENIGN").mean())
        pred = raw[col].map(g) >= 0.5
        probe[col] = float((pred == att).mean())
    b["leakage_probe_majority_rule_accuracy_from_identifier_only"] = probe
    out["cicids2017_improved_raw"] = b
    clean = pd.read_parquet(path(cfg["cicids2017"]["processed"]), columns=["timestamp", "day", "family", "split", "is_dup", "attempted"])
    out["cicids2017_clean"] = {"rows": int(len(clean)), "family_counts": clean["family"].value_counts().to_dict(),
                               "family_counts_unique": clean.loc[~clean["is_dup"], "family"].value_counts().to_dict(),
                               "split_counts_all_rows": clean["split"].value_counts().to_dict(),
                               "split_counts_unique_rows": clean.loc[~clean["is_dup"], "split"].value_counts().to_dict(),
                               "imbalance_ratio_unique_benign_to_heartbleed": float((~clean["is_dup"] & (clean["family"] == "BENIGN")).sum() / 11)}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    clean["family"].value_counts().plot.bar(ax=ax[0], logy=True, title="CIC-IDS2017 (improved) flows per family (log)")
    pd.crosstab(clean["day"], clean["family"]).loc[["monday", "tuesday", "wednesday", "thursday", "friday"]].plot.bar(ax=ax[1], logy=True, stacked=False)
    ax[1].set_title("flows per day and family (log)"); ax[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "cicids2017_distribution.png", dpi=130); plt.close(fig)
    t = clean.set_index("timestamp").groupby([pd.Grouper(freq="5min"), "family"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(15, 3.6))
    for c in t.columns:
        if c != "BENIGN":
            ax.plot(t.index, t[c], lw=.8, label=c)
    ax.set_yscale("symlog"); ax.legend(fontsize=7, ncol=4); ax.set_title("Attack flows per 5 minutes over the capture week (UTC)")
    fig.tight_layout(); fig.savefig(FIG / "cicids2017_timeline.png", dpi=130); plt.close(fig)

    # ---------------- UNSW-NB15 official partition
    tr = pd.read_csv(path(cfg["unsw_nb15"]["train_csv"])); te = pd.read_csv(path(cfg["unsw_nb15"]["test_csv"]))
    out["unsw_nb15_train"] = basic(tr.drop(columns=["id"]), "attack_cat")
    out["unsw_nb15_test"] = basic(te.drop(columns=["id"]), "attack_cat")
    shared = tr.drop(columns=["id"]).merge(te.drop(columns=["id"]).drop_duplicates(), how="inner")
    out["unsw_nb15_cross_partition_identical_rows"] = int(len(shared))
    out["unsw_nb15_temporal"] = "partition files contain no IPs or timestamps; UNSW-NB15_1..4.csv contain srcip, sport, dstip, dsport, Stime, Ltime"
    # ---------------- TON_IoT
    ton = pd.read_csv(path(cfg["ton_iot"]["csv"]), low_memory=False)
    ton.columns = [c.strip().lstrip("﻿") for c in ton.columns]
    out["ton_iot_network_train_test"] = basic(ton, "type")
    out["ton_iot_network_train_test"]["dash_placeholder_share"] = float((ton == "-").to_numpy().mean())
    out["ton_iot_temporal"] = "train_test_network.csv has src/dst IP and port but no timestamp column"
    save_json(out, "reports/data/dataset_analysis.json")
    print({k: {kk: vv for kk, vv in v.items() if kk in ("rows", "exact_duplicate_rows", "missing_values_total", "imbalance_ratio_majority_to_minority")}
           if isinstance(v, dict) else v for k, v in out.items()})
    print(out["cicids2017_improved_raw"]["leakage_probe_majority_rule_accuracy_from_identifier_only"])


if __name__ == "__main__":
    main()
