"""Intrusion detection: choose a data source, run inference, inspect / filter / export predictions."""

import io

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import CLASS_COLORS, SEV_COLORS, available_flow_models, class_bar, current, demo_files, get_analyzer, page_setup

page_setup("Intrusion Detection", "Run the trained models on recorded flows (offline analysis).")

demos = demo_files()
c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    options = list(demos) + ["Upload a CICFlowMeter CSV / parquet"]
    choice = st.selectbox("Data source", options, help="Demo samples are drawn from the held-out TEST split only.")
with c2:
    model = st.selectbox("Flow-level model", available_flow_models(), help="First entry = deployed model (chosen on validation data, configs/deployment.yaml)")
with c3:
    max_rows = st.number_input("Max rows", 1000, 400000, 60000, step=10000)

df = None
if choice.startswith("Upload"):
    up = st.file_uploader("CSV or parquet in the improved CIC-IDS2017 / CICFlowMeter format", type=["csv", "parquet"])
    if up is not None:
        df = pd.read_parquet(up) if up.name.endswith(".parquet") else pd.read_csv(up, low_memory=False)
        st.session_state["source_name"] = up.name
elif demos:
    df = pd.read_parquet(demos[choice])
    st.session_state["source_name"] = choice
else:
    st.warning("No demo samples found. Run `python scripts/make_demo_samples.py` or upload a file.")

if df is not None:
    st.caption(f"{len(df):,} rows loaded · {len(df.columns)} columns")
    if st.button("Run analysis", type="primary"):
        an = get_analyzer(model)
        with st.spinner("Scoring flows, building host sequences, correlating events..."):
            res = an.analyze(df.head(int(max_rows)))
        st.session_state["result"] = res
        st.session_state["flow_model"] = model

res = current()
if res is None:
    st.stop()
s = res.summary
st.divider()
m = st.columns(6)
m[0].metric("Flows analysed", f"{s['flows']:,}")
m[1].metric("Predicted malicious", f"{s['predicted_malicious']:,}")
m[2].metric("Anomalous (VAE)", f"{s['anomalous']:,}")
m[3].metric("Events", f"{s['events']:,}")
m[4].metric("Incidents", f"{s['incidents']:,}", f"{s['multi_stage_incidents']} multi-stage")
m[5].metric("Flows / second", f"{s['flows_per_second'] / 1000:.1f}k", help="End-to-end: preprocessing, MLP, LSTM, VAE, correlation")

f = res.flows
a, b = st.columns(2)
a.plotly_chart(class_bar(f["pred_label"], "Predicted class (fused flow + sequence)"), use_container_width=True)
if "true_label" in f:
    acc = (f["true_label"] == f["pred_label"]).mean()
    b.plotly_chart(class_bar(f["true_label"], f"Ground-truth label (agreement {acc:.2%})"), use_container_width=True)
else:
    b.plotly_chart(px.histogram(f, x="confidence", nbins=50, title="Confidence distribution"), use_container_width=True)

st.subheader("Inspect records")
fc1, fc2, fc3, fc4 = st.columns(4)
classes = fc1.multiselect("Predicted class", sorted(f["pred_label"].unique()), default=[c for c in sorted(f["pred_label"].unique()) if c != "BENIGN"])
sev = fc2.multiselect("Severity", list(SEV_COLORS), default=[])
min_conf = fc3.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
only_anom = fc4.checkbox("Only VAE anomalies", False)
view = f
if classes:
    view = view[view["pred_label"].isin(classes)]
if sev:
    view = view[view["severity"].isin(sev)]
view = view[view["confidence"] >= min_conf]
if only_anom:
    view = view[view["anomaly_flag"]]
cols = [c for c in ["timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "pred_label", "confidence", "flow_pred",
                    "seq_pred", "anomaly_score", "anomaly_flag", "severity", "attack_technique", "true_label"] if c in view]
st.caption(f"{len(view):,} matching records (showing up to 5,000). Use **Explainability** to explain a row by its index.")
st.dataframe(view[cols].head(5000), use_container_width=True, height=380,
             column_config={"confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})
buf = io.StringIO(); view[cols].to_csv(buf, index=True)
st.download_button("Export filtered results (CSV)", buf.getvalue(), "nexus_ids_predictions.csv", "text/csv")
