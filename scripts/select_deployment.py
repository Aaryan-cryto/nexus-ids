"""Choose the deployed flow-level model on VALIDATION metrics only (the test split is never used to choose).

Candidates: deep flow models that the analyzer can load (MLP / CNN family checkpoints, incl. the
imbalance-handling variants). Ranking key: validation macro-F1 (all classes), ties broken by validation
macro-F1 over classes with >= 50 flows. Writes configs/deployment.yaml and reports/results/deployment_selection.csv.

    python scripts/select_deployment.py
"""

import pandas as pd
import yaml

from nexus_ids.utils import load_json, path

CANDIDATES = ["mlp", "mlp_focal", "mlp_random_oversampled", "mlp_gan_augmented", "mlp_no_class_weight", "cnn1d", "resnet1d",
              "inception1d", "mlp_d1_w128", "mlp_d2_w128", "mlp_d4_w512", "mlp_d6_w256", "cnn1d_k3", "cnn1d_k9"]


def main() -> None:
    rows = []
    for r in CANDIDATES:
        d = path(f"artifacts/cicids2017/runs/{r}")
        if not (d / "best.pt").exists():
            continue
        v, t = load_json(d / "metrics_val.json"), load_json(d / "metrics_test.json")
        rows.append({"run": r, "val_macro_f1": v["macro_f1"], "val_macro_f1_support50": v.get("macro_f1_support50"),
                     "val_fpr": v["binary"]["false_positive_rate"],
                     "test_macro_f1 (reported after selection)": t["macro_f1"],
                     "test_macro_f1_support50": t.get("macro_f1_support50")})
    df = pd.DataFrame(rows).sort_values(["val_macro_f1", "val_macro_f1_support50"], ascending=False)
    df.to_csv(path("reports/results/deployment_selection.csv"), index=False)
    best = df.iloc[0]["run"]
    # sequence model: causal models only (BiLSTM sees the future -> offline only); key = best validation objective
    import numpy as np
    seq_rows = []
    for r in ("lstm", "gru", "deep_rnn_tanh", "transformer"):
        h = path(f"artifacts/cicids2017/seq_runs/{r}/history.json")
        if h.exists():
            vo = load_json(h)["val_objective"]
            seq_rows.append({"run": r, "best_val_step_macro_f1_support50": -min(vo), "best_epoch": int(np.argmin(vo))})
    sdf = pd.DataFrame(seq_rows).sort_values("best_val_step_macro_f1_support50", ascending=False)
    sdf.to_csv(path("reports/results/deployment_selection_sequence.csv"), index=False)
    print(sdf.to_string(index=False))
    # LSTM is kept unless another causal model is better on validation by more than 0.001 (differences below that
    # are within run-to-run noise on this validation set); the PBL names the LSTM explicitly.
    top = sdf.iloc[0]
    lstm_v = float(sdf.loc[sdf["run"] == "lstm", "best_val_step_macro_f1_support50"].iloc[0])
    seq_choice = top["run"] if top["best_val_step_macro_f1_support50"] - lstm_v > 0.001 else "lstm"
    cfg = {"flow_model": str(best), "selected_by": "highest validation macro-F1 among loadable deep flow models",
           "sequence_model_run": str(seq_choice),
           "sequence_model_rule": "best validation step macro-F1 (classes >= 50 flows) among causal models; LSTM kept unless beaten by > 0.001", "anomaly_model": "vae (benign-only), threshold = p99 of benign validation",
           "fusion": "mean of flow-level and sequence-level class probabilities"}
    path("configs/deployment.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(df.to_string(index=False)); print("deployed:", best)


if __name__ == "__main__":
    main()
