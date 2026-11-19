"""Explainability: global importance + per-flow Integrated Gradients and anomaly feature errors."""

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import ART, get_analyzer, load_json, page_setup, require_result

page_setup("Explainability", "Why was a flow classified as it was?")
res = require_result()
an = get_analyzer(st.session_state.get("flow_model", "mlp"))
f = res.flows

st.subheader("Global feature importance")
gi = load_json(ART.parents[1] / "experiments" / "explainability" / "results.json")
if gi:
    a, b = st.columns(2)
    pi = pd.DataFrame(gi["permutation_importance_mlp"]).head(15)
    a.plotly_chart(px.bar(pi[::-1], x="macro_f1_drop", y="feature", orientation="h", error_x="std",
                          title="Permutation importance (MLP, test sample): macro-F1 drop"), use_container_width=True)
    if "shap_mean_abs" in gi:
        sh = pd.DataFrame(gi["shap_mean_abs"]).head(15)
        b.plotly_chart(px.bar(sh[::-1], x="mean_abs_shap", y="feature", orientation="h",
                              title="SHAP (GradientExplainer) mean |value|, attack classes"), use_container_width=True)
else:
    st.caption("Run `python scripts/run_explainability.py` to compute global importances.")

st.subheader("Explain one prediction")
sus = f[f["pred_label"] != "BENIGN"]
default = int(sus.index[0]) if len(sus) else 0
idx = st.number_input("Row index (see Intrusion Detection table)", 0, len(f) - 1, default)
row = f.loc[idx]
st.write({k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in row.items()
          if k in ("timestamp", "src_ip", "dst_ip", "dst_port", "pred_label", "confidence", "flow_pred", "seq_pred", "anomaly_score", "true_label")})
ex = an.explain_flow(int(idx))
c1, c2 = st.columns(2)
ig = pd.DataFrame(ex["integrated_gradients"])
c1.plotly_chart(px.bar(ig[::-1], x="attribution", y="feature", orientation="h", color="attribution", color_continuous_scale="RdBu",
                       title=f"Integrated Gradients towards '{ex['target']}' (baseline: median benign flow)"), use_container_width=True)
c1.caption("Positive = pushes the flow-level model towards the class; values are standardised (z) feature values.")
probs = pd.Series(ex["probabilities"]).sort_values(ascending=False)
c2.plotly_chart(px.bar(x=probs.index, y=probs.values, title="Flow-model class probabilities", labels={"x": "class", "y": "p"}), use_container_width=True)
if "anomaly" in ex:
    a = ex["anomaly"]
    st.markdown(f"**Anomaly explanation** — reconstruction error {a['recon_error']:.4f} vs threshold {a['threshold']:.4f}: "
                f"{'ANOMALOUS' if a['recon_error'] >= a['threshold'] else 'within benign range'}")
    st.dataframe(pd.DataFrame(a["top_features"]), use_container_width=True, hide_index=True)
    st.caption("Features the benign-trained VAE reconstructs worst: these deviate most from learned normal behaviour.")
