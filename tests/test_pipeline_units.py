"""Unit tests for preprocessing, splitting, sequence construction, metrics, models, correlation and ATT&CK."""

import numpy as np
import pandas as pd
import pytest
import torch

from nexus_ids.correlation.engine import CorrelationConfig, build_events, correlate
from nexus_ids.data.preprocess import FlowPreprocessor, LabelEncoder
from nexus_ids.data.split import stratified_random_split, temporal_block_split
from nexus_ids.evaluation.metrics import binary_metrics, multiclass_metrics, threshold_for_fpr
from nexus_ids.explainability.explain import integrated_gradients
from nexus_ids.models.flow_models import FLOW_MODELS, FocalLoss
from nexus_ids.models.generative import CondCritic, CondGenerator, TabularVAE, gradient_penalty
from nexus_ids.models.sequence_models import LSTMAutoencoder, RecurrentTagger, TransformerTagger
from nexus_ids.sequences.builder import SequenceConfig, assign_sessions, build_windows, relational_features
from nexus_ids.threat_intel.attack_mapping import ALL_MAPPINGS, map_label
from nexus_ids.utils import get_device


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": rng.lognormal(3, 2, n), "b": rng.normal(size=n), "c": np.ones(n),
                         "proto": rng.choice(["tcp", "udp", "icmp"], n)})


def test_preprocessor_fits_on_train_only_and_handles_inf_nan():
    tr, te = _frame(), _frame(seed=1)
    tr.loc[0, "a"] = np.inf; tr.loc[1, "b"] = np.nan
    te.loc[0, "proto"] = "never_seen"
    p = FlowPreprocessor(["a", "b", "c"], ["proto"]).fit(tr)
    assert "c" in p.dropped_constant
    xt = p.transform(tr)
    assert np.isfinite(xt).all()
    assert abs(xt[:, 0].mean()) < 1e-6  # standardised with TRAIN statistics
    xe = p.transform(te)
    assert xe[0, p.feature_names.index("proto=__other__")] == 1.0
    assert xe.shape[1] == p.n_features


def test_preprocessor_roundtrip(tmp_path):
    tr = _frame()
    p = FlowPreprocessor(["a", "b", "c"], ["proto"]).fit(tr)
    p.save(tmp_path / "p.json")
    q = FlowPreprocessor.load(tmp_path / "p.json")
    assert np.allclose(p.transform(tr), q.transform(tr))


def test_label_encoder_roundtrip_and_unknown():
    le = LabelEncoder(["BENIGN", "DoS"])
    assert le.decode(le.encode(["DoS", "BENIGN"])).tolist() == ["DoS", "BENIGN"]
    with pytest.raises(ValueError):
        le.encode(["Nope"])


def test_temporal_split_blocks_are_contiguous_and_disjoint():
    ts = pd.Series(pd.date_range("2017-07-03 09:00", periods=6000, freq="s"))
    s = temporal_block_split(ts, 60, (14, 3, 3))
    minute = ts.dt.floor("min")
    per_min = pd.Series(s).groupby(minute.values).nunique()
    assert (per_min == 1).all()  # a minute never straddles two splits
    frac = pd.Series(s).value_counts(normalize=True)
    assert abs(frac["train"] - 0.7) < 0.05 and abs(frac["test"] - 0.15) < 0.05


def test_stratified_split_contains_each_class():
    y = pd.Series(["A"] * 100 + ["B"] * 30 + ["C"] * 2)
    s = stratified_random_split(y)
    for c in ["A", "B"]:
        assert set(s[y == c]) == {"train", "val", "test"}


def test_sequence_windows_never_cross_split_or_group():
    n = 300
    df = pd.DataFrame({"src_ip": np.repeat(["h1", "h2", "h3"], 100), "dst_ip": "d", "dst_port": np.arange(n) % 7,
                       "timestamp": pd.date_range("2017-07-03", periods=n, freq="s").to_numpy()[np.r_[0:100, 0:100, 0:100]],
                       "split": np.tile(np.repeat(["train", "test"], 50), 3)})
    cfg = SequenceConfig(window=16, min_len=2)
    df = assign_sessions(df, cfg)
    rel = relational_features(df, cfg)
    assert set(rel.columns) == {"log_dt", "new_dst_host", "new_dst_port", "same_pair_repeat"}
    labels = (df["dst_port"] == 3).astype(int).to_numpy()
    w = build_windows(np.zeros((n, 2), np.float32), labels, df["session"].to_numpy(), 16, cfg)
    for rows, m in zip(w["rows"], w["mask"]):
        r = rows[m]
        assert df.loc[r, "src_ip"].nunique() == 1 and df.loc[r, "split"].nunique() == 1
        assert (np.diff(df.loc[r, "timestamp"].astype("int64").to_numpy()) >= 0).all()
    assert w["mask"].sum() == n  # every flow scored exactly once at eval stride


def test_metrics_binary_and_multiclass():
    y = np.array([0, 0, 1, 1, 2, 2])
    proba = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.9 + 0.1 / 3
    m = multiclass_metrics(y, proba, ["BENIGN", "A", "B"])
    assert m["binary"]["fp"] == 1 and m["binary"]["fn"] == 1
    assert 0 < m["macro_f1"] < 1
    b = binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.7, 0.9]))
    assert b["false_positive_rate"] == 0.5 and b["detection_rate"] == 1.0
    assert threshold_for_fpr(np.arange(1000) / 1000.0, 0.01) >= 0.989


@pytest.mark.parametrize("name", list(FLOW_MODELS))
def test_flow_models_forward_backward_shapes(name):
    m = FLOW_MODELS[name](n_features=37, n_classes=5)
    x = torch.randn(8, 37)
    out = m(x)
    assert out.shape == (8, 5)
    FocalLoss()(out, torch.randint(0, 5, (8,))).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("cls", [RecurrentTagger, TransformerTagger])
def test_sequence_models_shapes_and_masking(cls):
    m = cls(n_features=10, n_classes=4).eval()
    x = torch.randn(3, 12, 10)
    mask = torch.ones(3, 12, dtype=torch.bool); mask[0, 6:] = False
    out = m(x, mask)
    assert out["step_logits"].shape == (3, 12, 4) and out["window_logits"].shape == (3, 4)
    assert torch.allclose(out["attention"].sum(1), torch.ones(3), atol=1e-5)
    assert out["attention"][0, 6:].max() < 1e-3  # padded steps get no attention
    x2 = x.clone(); x2[0, 6:] = 99.0  # changing padding must not change window output for causal/masked models
    assert torch.allclose(m(x2, mask)["window_logits"][0], out["window_logits"][0], atol=1e-4)


def test_generative_models():
    vae = TabularVAE(12, latent=3)
    recon, mu, logvar = vae(torch.randn(5, 12))
    rec, kl = vae.loss_terms(torch.randn(5, 12), recon, mu, logvar)
    assert rec.shape == (5,) and (kl >= -1e-5).all()
    g, c = CondGenerator(12, 3), CondCritic(12, 3)
    y = torch.tensor([0, 1, 2])
    fake = g.sample(y)
    assert fake.shape == (3, 12)
    assert gradient_penalty(c, torch.randn(3, 12), fake, torch.nn.functional.one_hot(y, 3).float()) >= 0
    ae = LSTMAutoencoder(6)
    xr, z = ae(torch.randn(2, 9, 6), torch.ones(2, 9, dtype=torch.bool))
    assert xr.shape == (2, 9, 6) and z.shape == (2, 16)


def test_integrated_gradients_completeness():
    torch.manual_seed(0)
    m = FLOW_MODELS["mlp"](n_features=6, n_classes=3, batch_norm=False, dropout=0.0).eval()
    x, base = np.random.default_rng(0).normal(size=6), np.zeros(6)
    attr = integrated_gradients(m, x, 1, base, steps=256)
    with torch.no_grad():
        f = lambda v: torch.log_softmax(m(torch.tensor(v, dtype=torch.float32)[None]), 1)[0, 1].item()
    assert abs(attr.sum() - (f(x) - f(base))) < 0.02


def test_device_selection_and_mps_forward():
    dev = get_device("auto")
    m = FLOW_MODELS["cnn1d"](n_features=20, n_classes=3).to(dev).eval()
    with torch.no_grad():
        assert m(torch.randn(4, 20, device=dev)).shape == (4, 3)
    assert get_device("cpu").type == "cpu"


def test_attack_mappings_are_well_formed():
    for ds, maps in ALL_MAPPINGS.items():
        for label, rows in maps.items():
            for r in rows:
                assert r.technique_id.startswith("T") and r.tactic_id.startswith("TA")
                assert r.certainty in {"high", "medium", "low"} and r.rationale
    assert map_label("PortScan")[0]["technique_id"] == "T1046"
    assert map_label("not-a-class") == []


def test_correlation_detects_pivot():
    t0 = pd.Timestamp("2017-07-06 14:00", tz="UTC")
    rows = []
    for i in range(5):  # external host -> victim (infiltration)
        rows.append((t0 + pd.Timedelta(seconds=i), "1.1.1.1", "10.0.0.8", 443, 6, "Infiltration"))
    for i in range(40):  # victim scans others (pivot)
        rows.append((t0 + pd.Timedelta(minutes=5, seconds=i), "10.0.0.8", f"10.0.0.{i % 4 + 1}", 1000 + i, 6, "PortScan"))
    rows.append((t0 + pd.Timedelta(hours=3), "9.9.9.9", "10.0.0.50", 80, 6, "DoS"))
    f = pd.DataFrame(rows, columns=["timestamp", "src_ip", "dst_ip", "dst_port", "protocol", "pred_label"])
    f["confidence"], f["anomaly_score"], f["anomaly_flag"] = 0.95, 1.0, False
    cfg = CorrelationConfig()
    ev = build_events(f, cfg)
    ev, inc = correlate(ev, cfg)
    multi = [i for i in inc if i["assessment"] == "multi-stage (inferred)"]
    assert len(multi) == 1 and multi[0]["link_reasons"].get("PIVOT", 0) >= 1
    assert ev.loc[ev["label"] == "DoS", "incident_id"].nunique() == 1
    assert ev.loc[ev["label"] == "DoS", "incident_id"].iloc[0] != multi[0]["incident_id"]


def test_synthetic_quality_report_detects_fake_data():
    from nexus_ids.generative.quality import physical_violations, quality_report

    rng = np.random.default_rng(0)
    real_tr, real_te = rng.normal(size=(400, 6)), rng.normal(size=(200, 6))
    good = quality_report(real_tr, real_te, rng.normal(size=(300, 6)))
    bad = quality_report(real_tr, real_te, rng.normal(3, 0.1, size=(300, 6)))  # shifted, collapsed
    assert good["c2st_auroc"] < 0.65 < bad["c2st_auroc"]
    assert bad["coverage"] < good["coverage"]
    assert good["w1_real_vs_synth"] < bad["w1_real_vs_synth"]
    raw = {"fwd_packet_length_min": np.array([1.0, 5]), "fwd_packet_length_mean": np.array([2.0, 3]),
           "fwd_packet_length_max": np.array([3.0, 4]), "flow_duration": np.array([1.0, -5])}
    assert physical_violations(raw) == 0.5  # row 1 valid; row 2 violates min<=mean and duration>=0


def test_segmentation_metrics():
    from nexus_ids.evaluation.segmentation import detection_metrics, extract_instances, per_class_iou

    y = np.array([0, 1, 1, 1, 0, 2, 2, 0])
    s = np.zeros(8, int)
    assert extract_instances(y, s) == [(0, 1, 4, 1), (0, 5, 7, 2)]
    p = np.array([0, 1, 1, 0, 0, 2, 2, 2])
    d = detection_metrics(y, p, s, ["B", "A1", "A2"], 0.5)
    assert d["micro"]["tp"] == 2 and d["micro"]["fp"] == 0
    assert per_class_iou(y, p, 3)[1] == 2 / 3
