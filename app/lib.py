"""Shared helpers for the Streamlit dashboard (caching, data sources, styling)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexus_ids.inference.service import AnalysisResult, NexusAnalyzer, deployment_config  # noqa: E402

ART = ROOT / "artifacts" / "cicids2017"
DEMO = ROOT / "data" / "demo"
EXP = ROOT / "experiments"

pio.templates.default = "plotly_dark"
SEV_COLORS = {"critical": "#ff4d6d", "high": "#ff9f1c", "medium": "#ffd166", "low": "#4cc9f0", "info": "#6c757d"}
CLASS_COLORS = {"BENIGN": "#3a86ff", "DoS": "#ff006e", "DDoS": "#fb5607", "PortScan": "#ffbe0b", "BruteForce": "#8338ec",
                "WebAttack": "#06d6a0", "Botnet": "#ef476f", "Infiltration": "#e63946", "Heartbleed": "#f72585"}

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
div[data-testid="stMetric"] {background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 10px 14px;}
div[data-testid="stMetricLabel"] {color: #9ca3af;}
.nx-badge {display:inline-block;padding:2px 8px;border-radius:10px;font-size:0.75rem;font-weight:600;color:#0b0f19;}
.nx-note {color:#9ca3af;font-size:0.85rem;}
</style>
"""


def page_setup(title: str, caption: str = "") -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    if caption:
        st.caption(caption)


@st.cache_resource(show_spinner="Loading checkpoints...")
def get_analyzer(flow_model: str | None = None) -> NexusAnalyzer:
    return NexusAnalyzer.load(flow_model=flow_model, device="auto")


def demo_files() -> dict[str, Path]:
    return {p.stem.replace("_", " "): p for p in sorted(DEMO.glob("*.parquet"))} if DEMO.exists() else {}


def available_flow_models() -> list[str]:
    runs = ART / "runs"
    dep = deployment_config().get("flow_model")
    order = list(dict.fromkeys([dep] if dep else []) ) + ["mlp", "cnn1d", "resnet1d", "inception1d", "mlp_focal",
                                                         "mlp_random_oversampled", "mlp_gan_augmented"]
    have = list(dict.fromkeys(r for r in order if r and (runs / r / "best.pt").exists()))
    return have or ["mlp"]


def current() -> AnalysisResult | None:
    return st.session_state.get("result")


def require_result() -> AnalysisResult:
    res = current()
    if res is None:
        st.info("No analysis loaded yet. Open **Intrusion Detection**, choose a dataset sample or upload a CICFlowMeter CSV, "
                "and press **Run analysis**.")
        st.stop()
    return res


def load_json(p: Path) -> Any:
    return json.loads(p.read_text()) if p.exists() else None


def badge(text: str, color: str) -> str:
    return f'<span class="nx-badge" style="background:{color}">{text}</span>'


def class_bar(series: pd.Series, title: str):
    vc = series.value_counts().rename_axis("class").reset_index(name="flows")
    fig = px.bar(vc, x="class", y="flows", color="class", color_discrete_map=CLASS_COLORS, log_y=True, title=title)
    fig.update_layout(showlegend=False, height=330, margin=dict(l=10, r=10, t=40, b=10))
    return fig
