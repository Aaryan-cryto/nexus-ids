"""Traffic analysis: volume over time, protocols, top talkers, feature distributions."""

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import CLASS_COLORS, page_setup, require_result

page_setup("Traffic Analysis", "Volume, protocols and hosts of the loaded flows.")
res = require_result()
f = res.flows.copy()
proto = {6: "TCP", 17: "UDP", 1: "ICMP"}
if "protocol" in f:
    f["proto"] = f["protocol"].map(proto).fillna(f["protocol"].astype(str))

if "timestamp" in f:
    gran = st.radio("Bin", ["10s", "1min", "5min"], index=1, horizontal=True)
    t = f.set_index("timestamp").groupby(pd.Grouper(freq=gran)).agg(flows=("pred_label", "size"), bytes=("bytes", "sum")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.line(t, x="timestamp", y="flows", title=f"Flows per {gran}"), use_container_width=True)
    b.plotly_chart(px.line(t, x="timestamp", y="bytes", title=f"Bytes per {gran}", log_y=True), use_container_width=True)

a, b = st.columns(2)
if "proto" in f:
    pc = f.groupby(["proto", "pred_label"]).size().rename("flows").reset_index()
    a.plotly_chart(px.bar(pc, x="proto", y="flows", color="pred_label", color_discrete_map=CLASS_COLORS, log_y=True,
                          title="Protocol distribution by predicted class"), use_container_width=True)
if "dst_port" in f:
    tp = f[f["pred_label"] != "BENIGN"]["dst_port"].value_counts().head(15).rename_axis("dst_port").reset_index(name="flows")
    tp["dst_port"] = tp["dst_port"].astype(str)
    b.plotly_chart(px.bar(tp, x="dst_port", y="flows", title="Top destination ports of malicious flows"), use_container_width=True)

if {"src_ip", "dst_ip"}.issubset(f.columns):
    st.subheader("Source / destination analysis")
    c1, c2 = st.columns(2)
    src = f.groupby("src_ip").agg(flows=("pred_label", "size"), malicious=("pred_label", lambda s: (s != "BENIGN").sum()),
                                  distinct_dsts=("dst_ip", "nunique")).sort_values("malicious", ascending=False).head(15)
    c1.markdown("**Top sources by malicious flows**"); c1.dataframe(src, use_container_width=True)
    dst = f.groupby("dst_ip").agg(flows=("pred_label", "size"), malicious=("pred_label", lambda s: (s != "BENIGN").sum()),
                                  distinct_srcs=("src_ip", "nunique")).sort_values("malicious", ascending=False).head(15)
    c2.markdown("**Top destinations by malicious flows**"); c2.dataframe(dst, use_container_width=True)
    st.caption("Note (CIC-IDS2017): external attackers are NAT-ed through the firewall, so many attacks appear to come from 172.16.0.1.")

st.subheader("Feature analysis")
num = [c for c in ("flow_duration", "total_length_of_fwd_packet", "total_length_of_bwd_packet", "anomaly_score", "confidence") if c in f]
feat = st.selectbox("Feature", num)
st.plotly_chart(px.box(f, x="pred_label", y=feat, color="pred_label", color_discrete_map=CLASS_COLORS, log_y=feat != "confidence",
                       title=f"{feat} by predicted class"), use_container_width=True)
