"""NEXUS-IDS dashboard entry point:  streamlit run app/Home.py"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="NEXUS-IDS", page_icon="🛡️", layout="wide")

pages = {
    "Operations": [
        st.Page("views/overview.py", title="Security Overview", icon="🛡️", default=True),
        st.Page("views/detection.py", title="Intrusion Detection", icon="🔎"),
        st.Page("views/traffic.py", title="Traffic Analysis", icon="📈"),
        st.Page("views/sequences.py", title="Attack Sequences", icon="🧬"),
        st.Page("views/anomaly.py", title="Anomaly Detection", icon="🌡️"),
    ],
    "Insight": [
        st.Page("views/explain.py", title="Explainability", icon="🧠"),
        st.Page("views/threat_intel.py", title="Threat Intelligence", icon="🎯"),
        st.Page("views/model_lab.py", title="Model Laboratory", icon="🧪"),
    ],
}
nav = st.navigation(pages)
with st.sidebar:
    st.markdown("### NEXUS-IDS")
    st.caption("Deep-learning network intrusion detection & attack-sequence analyzer. "
               "**Offline analysis** of recorded CICFlowMeter flows. No live packet capture.")
    res = st.session_state.get("result")
    if res is not None:
        s = res.summary
        st.success(f"Loaded: {st.session_state.get('source_name', 'analysis')}\n\n{s['flows']:,} flows · {s['events']:,} events")
nav.run()
