"""Threat intelligence: ATT&CK associations for the detected behaviour, with evidence and certainty."""

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import current, page_setup
from nexus_ids.threat_intel.attack_mapping import mapping_table

page_setup("Threat Intelligence", "MITRE ATT&CK (Enterprise, content v20.1) associations. A mapping is an analyst aid, "
           "not proof that a technique was used: flow records carry no payload.")
tab = pd.DataFrame(mapping_table("cicids2017"))
res = current()
if res is not None and len(res.flows):
    det = res.flows[res.flows["pred_label"] != "BENIGN"]["pred_label"].value_counts()
    tab["detected_flows"] = tab["dataset_label"].map(det).fillna(0).astype(int)
    seen = tab[tab["detected_flows"] > 0]
    st.subheader("Techniques suggested by the current analysis")
    if len(seen):
        fig = px.treemap(seen, path=["tactic", "technique_id", "dataset_label"], values="detected_flows", color="certainty",
                         color_discrete_map={"high": "#06d6a0", "medium": "#ffd166", "low": "#ef476f"})
        st.plotly_chart(fig, use_container_width=True)
        for _, r in seen.sort_values("detected_flows", ascending=False).iterrows():
            with st.expander(f"{r['technique_id']} {r['technique_name']} · {r['tactic']} · certainty: {r['certainty']} · {r['detected_flows']:,} flows"):
                st.markdown(f"**Observed behaviour:** {r['observed_behaviour']}  \n**Dataset label / model output:** {r['dataset_label']}  \n"
                            f"**Rationale:** {r['rationale']}  \n**Reference:** {r['reference']}")
                if r["certainty"] == "low":
                    st.warning("Heuristic association. Treat as a hypothesis for the analyst.")
    else:
        st.success("No malicious predictions in the loaded data.")
st.subheader("Complete mapping table (CIC-IDS2017)")
st.dataframe(tab.drop(columns=[c for c in ["detected_flows"] if c in tab]), use_container_width=True, hide_index=True)
