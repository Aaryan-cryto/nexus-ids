"""Integration tests: saved checkpoints -> analyzer -> predictions, events, incidents, explanations, CLI, export."""

import json
import subprocess
import sys
import time

import pandas as pd
import pytest

from nexus_ids.utils import path

pytestmark = pytest.mark.data
DEMO = path("data/demo/thursday_afternoon_infiltration_then_internal_scan.parquet")


@pytest.fixture(scope="module")
def analysis():
    if not DEMO.exists():
        pytest.skip("demo samples not generated (python scripts/make_demo_samples.py)")
    from nexus_ids.inference.service import NexusAnalyzer

    an = NexusAnalyzer.load(device="cpu")  # deployed models from configs/deployment.yaml
    df = pd.read_parquet(DEMO)
    return an, df, an.analyze(df)


def test_checkpoints_load_and_predict(analysis):
    an, df, res = analysis
    assert an.status["sequence_model_loaded"] and an.status["vae_loaded"]
    assert len(res.flows) == len(df[df["protocol"].isin([1, 6, 17])])
    assert set(res.flows["pred_label"]).issubset(set(an.classes))
    assert res.flows["confidence"].between(0, 1).all()
    acc = (res.flows["pred_label"] == res.flows["true_label"]).mean()
    assert acc > 0.95  # held-out test data


def test_R9_infiltration_then_scan_recovered_as_multistage(analysis):
    _, _, res = analysis
    multi = [i for i in res.incidents if i["assessment"] == "multi-stage (inferred)"]
    assert multi, "no multi-stage incident"
    hit = [i for i in multi if "192.168.10.8" in i["hosts"] and {"Infiltration", "PortScan"} <= set(i["labels"])]
    assert hit, [(i["labels"], i["hosts"][:5]) for i in multi]
    assert all(i["rationale"] and i["evidence_note"] for i in res.incidents)


def test_R8_explanation_latency(analysis):
    an, _, res = analysis
    idx = int(res.flows.index[res.flows["pred_label"] == "PortScan"][0])
    t0 = time.perf_counter()
    ex = an.explain_flow(idx)
    assert time.perf_counter() - t0 < 2.0
    assert ex["target"] == "PortScan" and len(ex["integrated_gradients"]) == 8 and "anomaly" in ex


def test_events_have_timeline_fields(analysis):
    _, _, res = analysis
    need = {"start", "end", "src_ip", "dst_ip", "label", "mean_confidence", "max_anomaly", "severity", "incident_id",
            "attack_technique", "pattern"}
    assert need.issubset(res.events.columns)


def test_cli_analyze_and_export(tmp_path):
    if not DEMO.exists():
        pytest.skip("no demo")
    sample = tmp_path / "s.parquet"
    pd.read_parquet(DEMO).head(3000).to_parquet(sample)
    r = subprocess.run([sys.executable, "-m", "nexus_ids.cli", "analyze", str(sample), "-o", str(tmp_path / "out"), "--device", "cpu"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    p = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert len(p) > 0 and "pred_label" in p
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["flows"] == len(p)


def test_raw_cic_header_is_accepted():
    """The analyzer must accept the original improved-CIC CSV header (spaces, Title Case)."""
    if not DEMO.exists():
        pytest.skip("no demo")
    from nexus_ids.data.cicids2017 import META
    from nexus_ids.inference.service import normalise_columns

    df = pd.read_parquet(DEMO).head(50)
    inv = {v: k for k, v in META.items()}
    raw = df.rename(columns=inv).rename(columns={"flow_duration": "Flow Duration"})
    out = normalise_columns(raw)
    assert "flow_duration" in out and "src_ip" in out
