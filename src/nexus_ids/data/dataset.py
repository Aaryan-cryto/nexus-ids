"""Single entry point that turns a cleaned dataset into model-ready, leakage-safe tensors.

``prepare(name)`` fits the preprocessor on the TRAINING split only, transforms all splits, and caches
float32 arrays in ``artifacts/cache/<name>_flow.npz`` (+ the JSON preprocessor / label encoder in
``artifacts/<name>/``). ``load_prepared(name)`` returns the cached arrays and aligned metadata frames.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from nexus_ids.data.preprocess import FlowPreprocessor, LabelEncoder
from nexus_ids.utils import load_config, load_json, path, save_json

log = logging.getLogger(__name__)
CIC_META = ["flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "timestamp", "day", "label_fine",
            "attempted", "family", "split", "split_random", "is_dup"]


def _cic_frames(cfg: dict[str, Any], split_col: str = "split") -> tuple[dict[str, pd.DataFrame], list[str], list[str], list[str]]:
    from nexus_ids.data.cicids2017 import CLASSES

    c = cfg["cicids2017"]
    df = pd.read_parquet(path(c["processed"]))
    feats = load_json(path(c["artifacts"]) / "feature_schema_raw.json")["features"]
    uniq = df.loc[~df["is_dup"]]
    frames = {s: uniq.loc[uniq[split_col] == s] for s in ("train", "val", "test")}
    cap = c.get("train_benign_cap")
    tr = frames["train"]
    if cap and (tr["family"] == "BENIGN").sum() > cap:
        ben = tr.loc[tr["family"] == "BENIGN"].sample(cap, random_state=cfg["seed"])
        tr = pd.concat([ben, tr.loc[tr["family"] != "BENIGN"]]).sort_values("timestamp", kind="mergesort")
    frames["train"] = tr
    for k in frames:
        frames[k] = frames[k].copy()
        frames[k]["label"] = frames[k]["family"]
    return frames, feats, ["protocol"], CLASSES


def _secondary_frames(name: str, cfg: dict[str, Any]):
    from nexus_ids.data import secondary

    if name == "unsw_nb15":
        c = cfg["unsw_nb15"]
        df, rep = secondary.load_unsw(path(c["train_csv"]), path(c["test_csv"]), cfg["seed"])
        num, cat = secondary.unsw_feature_lists(df)
        classes = ["Normal"] + sorted(set(df["label"]) - {"Normal"})
    else:
        c = cfg["ton_iot"]
        df, rep = secondary.load_ton(path(c["csv"]), cfg["seed"])
        num, cat = secondary.ton_feature_lists(df)
        classes = ["normal"] + sorted(set(df["label"]) - {"normal"})
    save_json(rep, f"reports/data/{name}_loading_report.json")
    frames = {s: df.loc[df["split"] == s].copy() for s in ("train", "val", "test")}
    return frames, num, cat, classes


def prepare(name: str = "cicids2017", split_col: str = "split", tag: str = "", log_transform: bool = True) -> dict[str, Any]:
    cfg = load_config()
    if name == "cicids2017":
        frames, num, cat, classes = _cic_frames(cfg, split_col)
    else:
        frames, num, cat, classes = _secondary_frames(name, cfg)
    pre = FlowPreprocessor(num, cat, log_transform=log_transform).fit(frames["train"])
    le = LabelEncoder(classes)
    art = path(cfg[name]["artifacts"])
    suffix = f"_{tag}" if tag else ""
    pre.save(art / f"preprocessor{suffix}.json")
    le.save(art / "label_encoder.json")
    arrays = {}
    for s, f in frames.items():
        arrays[f"x_{s}"] = pre.transform(f)
        arrays[f"y_{s}"] = le.encode(f["label"])
    cache = path("artifacts/cache") / f"{name}{suffix}_flow.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **arrays)
    schema = {"dataset": name, "split_column": split_col, "numeric_input_columns": num, "categorical_input_columns": cat,
              "model_feature_names": pre.feature_names, "dropped_constant_columns": pre.dropped_constant,
              "classes": classes, "rows": {s: int(len(f)) for s, f in frames.items()},
              "class_counts": {s: f["label"].value_counts().to_dict() for s, f in frames.items()},
              "log_transform": log_transform}
    save_json(schema, art / f"feature_schema{suffix}.json")
    log.info("prepared %s%s: %s", name, suffix, schema["rows"])
    return schema


def load_prepared(name: str = "cicids2017", tag: str = "", with_frames: bool = True) -> dict[str, Any]:
    cfg = load_config()
    suffix = f"_{tag}" if tag else ""
    cache = path("artifacts/cache") / f"{name}{suffix}_flow.npz"
    if not cache.exists():
        prepare(name, split_col="split_random" if tag == "random" else "split", tag=tag,
                log_transform=tag != "nolog")
    art = path(cfg[name]["artifacts"])
    d: dict[str, Any] = dict(np.load(cache))
    schema = load_json(art / f"feature_schema{suffix}.json")
    d["feature_names"] = schema["model_feature_names"]
    d["classes"] = schema["classes"]
    d["schema"] = schema
    d["preprocessor"] = FlowPreprocessor.load(art / f"preprocessor{suffix}.json")
    if with_frames:
        if name == "cicids2017":
            frames, *_ = _cic_frames(cfg, schema["split_column"])
        else:
            frames, *_ = _secondary_frames(name, cfg)
        for s, f in frames.items():
            d[f"frame_{s}"] = f.reset_index(drop=True)
    return d
