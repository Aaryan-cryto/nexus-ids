"""Anomaly detection: VAE reconstruction-error distribution, threshold, suspicious observations."""

import numpy as np
import plotly.express as px
import streamlit as st

from lib import ART, CLASS_COLORS, get_analyzer, load_json, page_setup, require_result

page_setup("Anomaly Detection", "Variational autoencoder trained on BENIGN training flows only; score = reconstruction error.")
res = require_result()
f = res.flows.copy()
an = get_analyzer(st.session_state.get("flow_model", "mlp"))
thr = an.vae_thr
st.markdown(f"**Threshold** = {thr:.4f}: the 99th percentile of benign *validation* scores (target false-positive rate 1 %). "
            "It was fixed before any test data was seen.")
f["log_score"] = np.log10(f["anomaly_score"] + 1e-6)
color = "true_label" if "true_label" in f else "pred_label"
fig = px.histogram(f, x="log_score", color=color, color_discrete_map=CLASS_COLORS, nbins=120, barmode="overlay", opacity=.6,
                   log_y=True, title=f"log10 anomaly score coloured by {color}")
fig.add_vline(x=np.log10(thr), line_dash="dash", line_color="white", annotation_text="threshold")
st.plotly_chart(fig, use_container_width=True)

c = st.columns(4)
c[0].metric("Flagged", f"{int(f['anomaly_flag'].sum()):,}")
c[1].metric("Flagged & predicted benign", f"{int((f['anomaly_flag'] & (f['pred_label'] == 'BENIGN')).sum()):,}",
            help="Leads the supervised model did not raise - candidates for unknown attacks or benign novelties")
if "true_label" in f:
    att = f["true_label"] != "BENIGN"
    c[2].metric("Detection rate on true attacks", f"{f.loc[att, 'anomaly_flag'].mean():.1%}" if att.any() else "n/a")
    c[3].metric("False-positive rate on true benign", f"{f.loc[~att, 'anomaly_flag'].mean():.2%}")

gen = load_json(ART.parents[1] / "experiments" / "generative" / "results.json")
if gen and "vae_anomaly" in gen:
    st.subheader("Held-out test evaluation (full CIC-IDS2017 test split)")
    v = gen["vae_anomaly"]
    st.write({"AUROC": round(v["test"]["auroc"], 4), "detection rate": round(v["test"]["detection_rate"], 4),
              "FPR": round(v["test"]["false_positive_rate"], 4)})
    pc = v["per_class_detection_rate"]
    st.plotly_chart(px.bar(x=list(pc), y=list(pc.values()), labels={"x": "class", "y": "share flagged"},
                           title="VAE detection rate per attack family (unsupervised)"), use_container_width=True)
    if "zero_day_leave_one_family_out" in gen:
        import pandas as pd
        zd = pd.DataFrame(gen["zero_day_leave_one_family_out"]).T
        st.markdown("**Zero-day simulation** (supervised MLP retrained without the family vs. VAE):")
        st.dataframe(zd, use_container_width=True)

st.subheader("Most anomalous observations")
cols = [c for c in ["timestamp", "src_ip", "dst_ip", "dst_port", "pred_label", "confidence", "anomaly_score", "true_label"] if c in f]
st.dataframe(f.sort_values("anomaly_score", ascending=False)[cols].head(200), use_container_width=True)
