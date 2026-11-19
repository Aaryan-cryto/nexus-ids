"""Security overview: headline numbers, attack distribution, severity mix, model status."""

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import ART, CLASS_COLORS, SEV_COLORS, current, get_analyzer, load_json, page_setup

page_setup("Security Overview", "Current analysis at a glance. All numbers come from model outputs on the loaded data.")
res = current()

st.subheader("Model status")
cols = st.columns(4)
an = get_analyzer(st.session_state.get("flow_model"))
stt = an.status
cols[0].metric("Flow model", stt["flow_model"])
cols[1].metric("Sequence model", stt["sequence_model"].upper() if stt["sequence_model_loaded"] else "✗ absent")
cols[2].metric("VAE", "✓ ready" if stt["vae_loaded"] else "✗ absent")
cols[3].metric("Device", stt["device"].upper())
mt = load_json(ART / "runs" / stt["flow_model"] / "metrics_test.json")
if mt:
    st.caption(f"Held-out test performance of **{stt['flow_model']}** (CIC-IDS2017 temporal split): macro-F1 {mt['macro_f1']:.3f} · "
               f"attack AUROC {mt['binary'].get('auroc', float('nan')):.4f} · FPR {mt['binary']['false_positive_rate']:.4%}")

if res is None:
    st.info("Load data on the **Intrusion Detection** page to populate the overview.")
    st.stop()

f, s = res.flows, res.summary
st.divider()
k = st.columns(6)
k[0].metric("Total flows", f"{s['flows']:,}")
k[1].metric("Benign", f"{s['predicted_benign']:,}")
k[2].metric("Malicious", f"{s['predicted_malicious']:,}", f"{s['predicted_malicious'] / max(s['flows'], 1):.2%}")
k[3].metric("Suspicious events", f"{s['events']:,}")
k[4].metric("Incidents", f"{s['incidents']:,}")
k[5].metric("Multi-stage (inferred)", f"{s['multi_stage_incidents']:,}")

a, b = st.columns([3, 2])
att = f[f["pred_label"] != "BENIGN"]
if len(att):
    vc = att["pred_label"].value_counts().rename_axis("class").reset_index(name="flows")
    a.plotly_chart(px.pie(vc, names="class", values="flows", hole=.55, color="class", color_discrete_map=CLASS_COLORS,
                          title="Attack distribution (predicted)"), use_container_width=True)
if len(res.events):
    sv = res.events["severity"].value_counts().rename_axis("severity").reset_index(name="events")
    b.plotly_chart(px.bar(sv, x="severity", y="events", color="severity", color_discrete_map=SEV_COLORS,
                          title="Events by severity", category_orders={"severity": list(SEV_COLORS)}), use_container_width=True)
if "timestamp" in f:
    t = f.set_index("timestamp").groupby([pd.Grouper(freq="1min"), "pred_label"]).size().rename("flows").reset_index()
    st.plotly_chart(px.area(t, x="timestamp", y="flows", color="pred_label", color_discrete_map=CLASS_COLORS,
                            title="Detections over time (flows per minute)"), use_container_width=True)
if res.incidents:
    st.subheader("Top incidents")
    top = pd.DataFrame(res.incidents)[["incident_id", "max_severity", "assessment", "n_events", "n_flows", "start", "end", "labels", "rationale"]].head(10)
    st.dataframe(top, use_container_width=True, hide_index=True)
