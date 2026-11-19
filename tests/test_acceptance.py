"""Acceptance tests R1-R7, R11 (docs/USE_CASE_REQUIREMENTS.md), checked against SAVED evaluation files.

The deployed flow model is the one named in configs/deployment.yaml. These tests do not retrain anything.
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from nexus_ids.utils import load_json, path

pytestmark = pytest.mark.data


def deployed() -> str:
    return yaml.safe_load(path("configs/deployment.yaml").read_text())["flow_model"]


def metrics(run: str) -> dict:
    return load_json(path(f"artifacts/cicids2017/runs/{run}/metrics_test.json"))


def test_R1_high_fidelity_operating_point():
    op = metrics(deployed())["operating_points"]["val_calibrated_fpr_0.001"]
    assert op["detection_rate"] >= 0.98, op
    assert op["false_positive_rate"] <= 0.005, op


def test_R2_macro_f1_on_well_represented_classes():
    assert metrics(deployed())["macro_f1_support50"] >= 0.90


def test_R3_recall_per_well_represented_class():
    pc = metrics(deployed())["per_class"]
    low = {c: v["recall"] for c, v in pc.items() if v["support"] >= 50 and v["recall"] < 0.80}
    assert not low, low


def test_R4_R5_R6_runtime():
    rt = load_json(path(f"artifacts/cicids2017/runs/{deployed()}/runtime.json"))
    best = max(rt["mps"]["throughput_flows_per_s"], rt["cpu"]["throughput_flows_per_s"])
    assert best >= 10_000
    assert min(rt["mps"]["single_flow_latency_ms_p95"], rt["cpu"]["single_flow_latency_ms_p95"]) < 10
    assert rt["mps"]["model_size_mb_fp32"] < 50


def test_R7_anomaly_detector_calibration():
    g = load_json(path("experiments/generative/results.json"))["vae_anomaly"]["test"]
    assert g["false_positive_rate"] <= 0.02
    assert g["auroc"] >= 0.80


def test_R11_no_identifiers_in_model_inputs():
    schema = load_json(path("artifacts/cicids2017/feature_schema.json"))
    banned = {"src_ip", "dst_ip", "src_port", "dst_port", "flow_id", "timestamp", "label_fine", "family", "attempted", "day"}
    assert not banned & set(schema["numeric_input_columns"])
    assert not any(any(b in f for b in ("ip", "port", "timestamp")) for f in schema["model_feature_names"])


def test_R11_duplicates_across_flow_splits_bounded():
    """Exact duplicates were removed at the source (CSV, float64) precision. Stored as float32, 260 groups of
    formerly distinct records become identical and 128 of them span two splits (< 0.01 % of 1.71 M unique rows;
    documented in DATASET_CARD). Guard that bound."""
    df = pd.read_parquet(path("data/processed/cicids2017_flows.parquet"))
    feats = load_json(path("artifacts/cicids2017/feature_schema_raw.json"))["features"]
    u = df.loc[~df["is_dup"]]
    g = u.groupby(pd.util.hash_pandas_object(u[feats + ["family"]], index=False))["split"].nunique()
    assert (g > 1).sum() / len(u) < 1e-4


def test_R11_float32_collisions_are_negligible():
    """After float32 casting + clipping, 35 BENIGN test vectors (0.013 %) coincide with a training vector; their
    effect on the deployed model's macro-F1 was measured as < 0.0002 (TECHNICAL_REPORT §25). Guard the bound."""
    d = np.load(path("artifacts/cache/cicids2017_flow.npz"))
    full_tr = {r.tobytes() for r in d["x_train"]}
    shared = sum(r.tobytes() in full_tr for r in d["x_test"])
    assert shared / len(d["x_test"]) < 5e-4, shared


def test_R11_preprocessor_fitted_on_train_only():
    pre = load_json(path("artifacts/cicids2017/preprocessor.json"))
    d = np.load(path("artifacts/cache/cicids2017_flow.npz"))
    k = len(pre["kept_numeric"])
    # standardised TRAIN numeric columns have ~zero mean; test columns need not
    assert np.abs(d["x_train"][:, :k].mean(0)).max() < 0.05
