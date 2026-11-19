"""Attack-sequence analysis: incidents, event timelines, correlation rationale, host timelines."""

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import CLASS_COLORS, SEV_COLORS, badge, page_setup, require_result

page_setup("Attack Sequences", "Suspicious flows -> events -> correlated incidents. Host identity and time order are observed; "
           "causal links between events are inferred and labelled as such.")
res = require_result()
ev, inc = res.events, res.incidents
if ev is None or len(ev) == 0:
    st.success("No suspicious events in the loaded data.")
    st.stop()

idf = pd.DataFrame(inc)
c = st.columns(4)
c[0].metric("Events", f"{len(ev):,}")
c[1].metric("Incidents", f"{len(idf):,}")
c[2].metric("Multi-stage (inferred)", int((idf["assessment"] == "multi-stage (inferred)").sum()))
c[3].metric("Pivot links", int(sum(i["link_reasons"].get("PIVOT", 0) for i in inc)))

st.subheader("Incidents")
only_multi = st.toggle("Only multi-stage incidents", value=bool((idf["assessment"] == "multi-stage (inferred)").any()))
show = idf[idf["assessment"] == "multi-stage (inferred)"] if only_multi else idf
st.dataframe(show[["incident_id", "max_severity", "assessment", "kill_chain_progression", "n_events", "n_flows", "start", "end",
                   "labels", "distinct_tactics", "rationale"]], use_container_width=True, hide_index=True, height=260)

ids = show["incident_id"].tolist()
if not ids:
    st.stop()
sel = st.selectbox("Incident to inspect", ids)
info = next(i for i in inc if i["incident_id"] == sel)
st.markdown(f"{badge(info['max_severity'].upper(), SEV_COLORS[info['max_severity']])} &nbsp; **{info['assessment']}** · "
            f"{info['n_events']} events · {info['n_flows']:,} flows · hosts: {', '.join(info['hosts'][:8])}", unsafe_allow_html=True)
st.markdown(f"**Correlation rationale:** {info['rationale']}  \n<span class='nx-note'>{info['evidence_note']}</span>", unsafe_allow_html=True)
if info["kill_chain_progression"]:
    st.warning("Tactics appear in kill-chain order: " + " → ".join(info["distinct_tactics"]) +
               ". This is consistent with a multi-stage intrusion but does not prove one.")

e = ev[ev["incident_id"] == sel].copy()
# very short events get a minimum visible width of 30 s on the timeline (true start/end are in the table)
e["end_plot"] = e["end"].where(e["end"] - e["start"] > pd.Timedelta(seconds=30), e["start"] + pd.Timedelta(seconds=30))
e = e.sort_values(["label", "start"], key=lambda s: s.eq("ANOMALY") if s.name == "label" else s)
e["edge"] = e["src_ip"] + " → " + e["dst_ip"]
fig = px.timeline(e.head(400), x_start="start", x_end="end_plot", y="edge", color="label", color_discrete_map={**CLASS_COLORS, "ANOMALY": "#adb5bd"},
                  hover_data=["n_flows", "distinct_dst_ports", "mean_confidence", "max_anomaly", "severity", "pattern", "attack_technique"],
                  title="Attack timeline (events of this incident)")
fig.update_yaxes(autorange="reversed"); fig.update_layout(height=min(120 + 22 * e["edge"].nunique(), 700))
st.plotly_chart(fig, use_container_width=True)
cols = ["start", "end", "src_ip", "dst_ip", "label", "n_flows", "distinct_dst_ports", "protocols", "mean_confidence", "max_anomaly",
        "severity", "pattern", "attack_technique", "attack_tactic", "attack_certainty"] + (["true_labels"] if "true_labels" in e else [])
st.dataframe(e[cols].sort_values("start"), use_container_width=True, hide_index=True)

st.subheader("Host sequence view")
f = res.flows
if "session" in f:
    hosts = e["src_ip"].value_counts().index.tolist()
    h = st.selectbox("Acting host (src IP)", hosts)
    hf = f[f["src_ip"] == h].sort_values("timestamp").head(3000)
    y = "seq_pred" if "seq_pred" in hf else "pred_label"
    fig2 = px.scatter(hf, x="timestamp", y="dst_port", color=y, color_discrete_map=CLASS_COLORS, symbol="flow_pred" if "flow_pred" in hf else None,
                      hover_data=["dst_ip", "confidence", "anomaly_score"], title=f"Chronological flows of {h}: colour = LSTM sequence prediction, symbol = flow-level prediction")
    fig2.update_yaxes(type="log")
    st.plotly_chart(fig2, use_container_width=True)
    if "seq_pred" in hf:
        dis = (hf["seq_pred"] != hf["flow_pred"]).mean()
        st.caption(f"Flow-level and sequence-level predictions disagree on {dis:.1%} of this host's flows; the fused label averages both.")
