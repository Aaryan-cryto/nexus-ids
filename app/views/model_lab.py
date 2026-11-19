"""Model laboratory: stored experiment results (never recomputed here), comparisons, confusion matrices."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from lib import ART, EXP, ROOT, load_json, page_setup

page_setup("Model Laboratory", "All numbers are read from saved evaluation files produced by the training scripts.")
summ = ROOT / "reports" / "results" / "flow_models_cicids2017.csv"
if summ.exists():
    df = pd.read_csv(summ)
    st.subheader("Flow-level models · CIC-IDS2017 held-out test split")
    metric = st.selectbox("Metric", ["macro_f1", "macro_f1_support50", "weighted_f1", "attack_auroc", "fpr", "detection_rate",
                                     "dr_at_fpr_0.001", "throughput_flows_per_s"])
    df.loc[df["run"].str.contains("_seed"), "group"] = "seed repeat"
    srt = df.sort_values(metric, ascending=False)
    fig = px.bar(srt, x=metric, y="run", orientation="h", color="group", height=max(450, 22 * len(srt)),
                 category_orders={"run": srt["run"].tolist()})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Single runs; three classes have <= 15 test flows, so 9-class macro-F1 varies by about ±0.02-0.08 between "
               "seeds (see the seed-repeat runs). 'macro_f1_support50' is the stable companion metric.")
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("Run `python scripts/build_reports.py` to assemble the comparison table.")

runs = sorted(p.name for p in (ART / "runs").glob("*") if (p / "metrics_test.json").exists()) if (ART / "runs").exists() else []
if runs:
    st.subheader("Inspect one run")
    r = st.selectbox("Run", runs, index=runs.index("mlp") if "mlp" in runs else 0)
    m = load_json(ART / "runs" / r / "metrics_test.json")
    cls = list(m["per_class"])
    cm = np.array(m["confusion_matrix"], dtype=float)
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    a, b = st.columns([3, 2])
    a.plotly_chart(px.imshow(norm, x=cls, y=cls, text_auto=".2f", color_continuous_scale="Blues", labels={"x": "predicted", "y": "true"},
                             title=f"{r}: row-normalised confusion matrix (test)"), use_container_width=True)
    pc = pd.DataFrame(m["per_class"]).T.reset_index(names="class")
    b.dataframe(pc, use_container_width=True, hide_index=True)
    rt = load_json(ART / "runs" / r / "runtime.json")
    h = load_json(ART / "runs" / r / "history.json")
    if h:
        hh = pd.DataFrame({k: v for k, v in h.items() if isinstance(v, list)})
        st.plotly_chart(px.line(hh, y=[c for c in ("train_loss", "val_loss", "val_macro_f1") if c in hh], title="Training history"),
                        use_container_width=True)
    if rt:
        st.json(rt, expanded=False)

seq = load_json(EXP / "sequence" / "results.json")
if seq:
    st.subheader("Sequence models (flow-level vs sequence-level, same test flows)")
    rows = []
    for k, v in seq.items():
        if isinstance(v, dict) and "step_level" in v:
            rows.append({"model": k, **{f"step_{a}": v["step_level"][a] for a in ("macro_f1", "macro_f1_support50", "attack_auroc", "fpr")},
                         "window_macro_f1": v.get("window_level", {}).get("macro_f1"), "mIoU": v.get("segmentation", {}).get("miou"),
                         "instance_F1@IoU0.5": v.get("segmentation", {}).get("detection_iou_0.5", {}).get("macro_f1")})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if "lstm_ae_anomalous_windows" in seq:
        st.write("LSTM autoencoder (anomalous windows):", {k: v for k, v in seq["lstm_ae_anomalous_windows"].items() if k != "per_class_detection_rate"})
gen = load_json(EXP / "generative" / "results.json")
if gen and "gan_quality" in gen:
    st.subheader("cWGAN-GP synthetic data quality (separate from classification results)")
    st.dataframe(pd.DataFrame(gen["gan_quality"]).T, use_container_width=True)
    st.write("Augmentation experiment (real test data only):", gen.get("augmentation_comparison_real_test"))
st.subheader("Saved model files")
files = [{"file": str(p.relative_to(ROOT)), "size_kb": round(p.stat().st_size / 1024, 1)} for p in sorted(ART.rglob("*.pt"))]
st.dataframe(pd.DataFrame(files), use_container_width=True, hide_index=True)
