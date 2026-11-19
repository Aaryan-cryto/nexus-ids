"""Inference service: load saved checkpoints once, analyse a batch of flows end to end.

    analyzer = NexusAnalyzer.load()                 # reads artifacts/cicids2017/*
    result = analyzer.analyze(df)                   # df: CICFlowMeter CSV rows (raw or cleaned schema)
    result.flows / result.events / result.incidents / result.summary

Per flow it returns: flow-level class + confidence (deep MLP or 1D CNN), sequence-level class (LSTM
over the host's chronological window), fused class (average of both), VAE anomaly score + flag,
severity and ATT&CK candidates. Events / incidents come from :mod:`nexus_ids.correlation.engine`.
This is OFFLINE analysis of recorded flow data; there is no live packet capture in this project.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from nexus_ids.correlation.engine import CorrelationConfig, build_events, correlate, severity
from nexus_ids.data.cicids2017 import CLASSES, FAMILY, META, RATE_COLS, snake
from nexus_ids.data.preprocess import FlowPreprocessor
from nexus_ids.explainability.explain import anomaly_feature_explanation, integrated_gradients, top_attributions
from nexus_ids.models.flow_models import build_flow_model
from nexus_ids.models.generative import TabularVAE
from nexus_ids.models.sequence_models import RecurrentTagger, TransformerTagger
from nexus_ids.sequences.builder import SequenceConfig, assign_sessions, build_windows, relational_features
from nexus_ids.threat_intel.attack_mapping import map_label
from nexus_ids.training.engine import load_checkpoint, predict_proba, predict_sequences
from nexus_ids.utils import get_device, load_json, path

log = logging.getLogger(__name__)


def deployment_config() -> dict[str, Any]:
    import yaml

    p = path("configs/deployment.yaml")
    return yaml.safe_load(p.read_text()) if p.exists() else {}


@dataclass
class AnalysisResult:
    flows: pd.DataFrame
    events: pd.DataFrame
    incidents: list[dict[str, Any]]
    summary: dict[str, Any] = field(default_factory=dict)


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept either the raw improved-CIC-IDS2017 CSV header or the cleaned (snake_case) schema."""
    if "Src IP" in df.columns or "Flow Duration" in df.columns:
        rename = {**META, **{c: snake(c) for c in df.columns if c not in META and c not in ("Label", "Attempted Category")}}
        out = df.rename(columns=rename)
        if "Label" in df.columns:
            lab = df["Label"].astype(str).str.strip()
            att = lab.str.endswith(" - Attempted")
            base = lab.str.replace(" - Attempted", "", regex=False)
            out["label_fine"] = np.where(att, "BENIGN", base)
            out["family"] = out["label_fine"].map(FAMILY)
        df = out
    df = df.copy()
    for c in RATE_COLS:
        if c in df:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            df[c] = np.where(np.isfinite(v), v, 0.0)
    if "timestamp" in df:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


class NexusAnalyzer:
    def __init__(self, art: Path, flow_model: str = "mlp", device: str = "auto", seq_model: str = "lstm"):
        self.art = art
        self.dev = get_device(device)
        self.pre = FlowPreprocessor.load(art / "preprocessor.json")
        self.classes = CLASSES
        self.flow_model_name = flow_model
        self.flow_model = self._load_flow(flow_model)
        self.baseline = np.array(load_json(art / "benign_baseline.json")["median_benign_standardised"], dtype=np.float32)
        self.vae, self.vae_thr = None, None
        if (art / "vae" / "best.pt").exists():
            ck = load_checkpoint(art / "vae" / "best.pt")
            c = ck["config"]
            self.vae = TabularVAE(c["n_features"], c["latent"], tuple(c["hidden"]))
            self.vae.load_state_dict(ck["state_dict"]); self.vae.to(self.dev).eval()
            self.vae_thr = load_json(art / "vae" / "threshold.json")["threshold_recon"]
        self.seq_model, self.seq_schema = None, None
        self.seq_model_name = seq_model
        if (art / "seq_runs" / seq_model / "best.pt").exists():
            ck = load_checkpoint(art / "seq_runs" / seq_model / "best.pt")
            cls = TransformerTagger if ck["model_class"] == "TransformerTagger" else RecurrentTagger
            self.seq_model = cls(**ck["config"])
            self.seq_model.load_state_dict(ck["state_dict"]); self.seq_model.to(self.dev).eval()
            self.seq_schema = load_json(art / "sequence_schema.json")

    @classmethod
    def load(cls, flow_model: str | None = None, device: str = "auto", seq_model: str | None = None) -> "NexusAnalyzer":
        """Defaults come from configs/deployment.yaml (models chosen on VALIDATION data)."""
        dep = deployment_config()
        return cls(path("artifacts/cicids2017"), flow_model or dep.get("flow_model", "mlp"), device,
                   seq_model or dep.get("sequence_model_run", "lstm"))

    def _load_flow(self, name: str) -> torch.nn.Module:
        ck = load_checkpoint(self.art / "runs" / name / "best.pt")
        kind = {"DeepMLP": "mlp", "CNN1D": "cnn1d", "ResNet1D": "resnet1d", "Inception1D": "inception1d"}[ck["model_class"]]
        cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in ck["config"].items()}
        m = build_flow_model(kind, **cfg)
        m.load_state_dict(ck["state_dict"])
        return m.to(self.dev).eval()

    @property
    def status(self) -> dict[str, Any]:
        return {"flow_model": self.flow_model_name, "sequence_model": self.seq_model_name, "device": str(self.dev), "vae_loaded": self.vae is not None,
                "vae_threshold": self.vae_thr, "sequence_model_loaded": self.seq_model is not None,
                "n_features": self.pre.n_features, "classes": self.classes}

    # ------------------------------------------------------------------ analysis
    @torch.no_grad()
    def _vae_scores(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rec, per = [], []
        for s in range(0, len(x), 16384):
            o = self.vae.score(torch.from_numpy(x[s:s + 16384]).to(self.dev))
            rec.append(o["recon"].cpu().numpy())
        r = np.concatenate(rec)
        return r, r >= self.vae_thr

    def _sequence_proba(self, df: pd.DataFrame, x: np.ndarray) -> np.ndarray | None:
        need = {"timestamp", "src_ip", "dst_ip", "dst_port"}
        if self.seq_model is None or not need.issubset(df.columns):
            return None
        c = self.seq_schema["config"]
        scfg = SequenceConfig(**{**c, "min_len": 1})
        work = df[list(need)].copy()
        work["_row"] = np.arange(len(df))
        work = assign_sessions(work, scfg, split_col="__none__")
        rel = relational_features(work, scfg).to_numpy(np.float32)
        mu, sd = np.array(self.seq_schema["relational_norm"]["mean"]), np.array(self.seq_schema["relational_norm"]["std"])
        rows = work["_row"].to_numpy()
        xs = np.hstack([x[rows], (rel - mu) / sd]).astype(np.float32)
        w = build_windows(xs, np.zeros(len(xs), dtype=np.int64), work["session"].to_numpy(), scfg.eval_stride, scfg, 0,
                          row_ids=rows)
        p = predict_sequences(self.seq_model, w, self.dev)
        out = np.zeros((len(df), len(self.classes)), dtype=np.float32)
        out[w["rows"][w["mask"]]] = p["step_proba"][w["mask"]]
        self._last_session = pd.Series(work["session"].to_numpy(), index=rows).sort_index().to_numpy()
        return out

    def analyze(self, df: pd.DataFrame, correlate_events: bool = True) -> AnalysisResult:
        t0 = time.perf_counter()
        df = normalise_columns(df).reset_index(drop=True)
        if "protocol" in df:
            df = df.loc[df["protocol"].isin([1, 6, 17])].reset_index(drop=True)
        missing = [c for c in self.pre.kept_numeric if c not in df.columns]
        if missing:
            raise ValueError(f"input is missing {len(missing)} required feature columns, e.g. {missing[:5]}")
        x = self.pre.transform(df)
        pf = predict_proba(self.flow_model, x, self.dev)
        out = pd.DataFrame({c: df[c] for c in ("timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "protocol") if c in df})
        out["flow_pred"] = np.array(self.classes)[pf.argmax(1)]
        out["flow_conf"] = pf.max(1)
        ps = self._sequence_proba(df, x)
        if ps is not None:
            out["seq_pred"] = np.array(self.classes)[ps.argmax(1)]
            out["seq_conf"] = ps.max(1)
            fused = 0.5 * (pf + ps)
            out["session"] = self._last_session
        else:
            fused = pf
        out["pred_label"] = np.array(self.classes)[fused.argmax(1)]
        out["confidence"] = fused.max(1)
        out["attack_prob"] = 1.0 - fused[:, 0]
        if self.vae is not None:
            out["anomaly_score"], out["anomaly_flag"] = self._vae_scores(x)
        else:
            out["anomaly_score"], out["anomaly_flag"] = 0.0, False
        out["severity"] = [severity(l, c, a) for l, c, a in zip(out["pred_label"], out["confidence"], out["anomaly_flag"])]
        tech = {c: (map_label(c) or [{}])[0] for c in self.classes}
        out["attack_technique"] = out["pred_label"].map(lambda l: tech[l].get("technique_id", ""))
        out["attack_tactic"] = out["pred_label"].map(lambda l: tech[l].get("tactic", ""))
        for c in ("family", "label_fine", "total_length_of_fwd_packet", "total_length_of_bwd_packet", "flow_duration"):
            if c in df:
                out[c if c not in ("family",) else "true_label"] = df[c].to_numpy()
        out["bytes"] = df.get("total_length_of_fwd_packet", 0) + df.get("total_length_of_bwd_packet", 0)
        self._last_x = x
        events, incidents = pd.DataFrame(), []
        if correlate_events and {"timestamp", "src_ip", "dst_ip", "dst_port", "protocol"}.issubset(out.columns):
            ccfg = CorrelationConfig()
            events = build_events(out, ccfg)
            events, incidents = correlate(events, ccfg)
        dt = time.perf_counter() - t0
        summary = {"flows": int(len(out)), "predicted_malicious": int((out["pred_label"] != "BENIGN").sum()),
                   "predicted_benign": int((out["pred_label"] == "BENIGN").sum()),
                   "anomalous": int(out["anomaly_flag"].sum()), "events": int(len(events)), "incidents": len(incidents),
                   "multi_stage_incidents": sum(i["assessment"] == "multi-stage (inferred)" for i in incidents),
                   "seconds": dt, "flows_per_second": len(out) / max(dt, 1e-9),
                   "sequence_model_used": ps is not None, **self.status}
        return AnalysisResult(out, events, incidents, summary)

    # ------------------------------------------------------------------ explanations
    def explain_flow(self, i: int, x: np.ndarray | None = None, target: int | None = None, k: int = 8) -> dict[str, Any]:
        x = self._last_x if x is None else x
        xi = x[i]
        with torch.no_grad():
            p = torch.softmax(self.flow_model(torch.from_numpy(xi[None]).to(self.dev)), 1)[0].cpu().numpy()
        target = int(p.argmax()) if target is None else target
        attr = integrated_gradients(self.flow_model, xi, target, self.baseline, steps=48, device=self.dev)
        out = {"target": self.classes[target], "probabilities": dict(zip(self.classes, p.round(4).tolist())),
               "integrated_gradients": top_attributions(attr, xi, self.pre.feature_names, k),
               "baseline": "median benign training flow"}
        if self.vae is not None:
            with torch.no_grad():
                o = self.vae.score(torch.from_numpy(xi[None]).to(self.dev))
            out["anomaly"] = {"recon_error": float(o["recon"][0]), "threshold": self.vae_thr,
                              "top_features": anomaly_feature_explanation(o["per_feature_error"][0].cpu().numpy(), self.pre.feature_names)}
        return out
