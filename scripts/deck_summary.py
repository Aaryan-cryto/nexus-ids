"""Collect the numbers the final presentation shows into one JSON (the deck generator never types numbers).

    python scripts/deck_summary.py  -> docs/presentation/deck_data.json
"""

import json

import numpy as np
import pandas as pd

from nexus_ids.utils import load_json, path


def main() -> None:
    flow = pd.read_csv(path("reports/results/flow_models_cicids2017.csv")).set_index("run")
    seq = load_json(path("experiments/sequence/results.json"))
    gen = load_json(path("experiments/generative/results.json"))
    fun = load_json(path("experiments/fundamentals/results.json"))
    rob = load_json(path("experiments/robustness/results.json"))
    ds = load_json(path("reports/data/dataset_analysis.json"))
    seeds = pd.read_csv(path("reports/results/seed_variability_cicids2017.csv")).set_index("model")
    bench = load_json(path("reports/results/runtime_benchmark.json")) if path("reports/results/runtime_benchmark.json").exists() else {}
    dep = __import__("yaml").safe_load(path("configs/deployment.yaml").read_text())
    main_runs = ["logreg", "random_forest", "mlp", "cnn1d", "resnet1d", "inception1d", "mlp_focal"]
    d = {
        "deployed": dep,
        "data": {"raw_flows": ds["cicids2017_improved_raw"]["rows"], "dup_rows": 384682,
                 "dst_ip_probe": ds["cicids2017_improved_raw"]["leakage_probe_majority_rule_accuracy_from_identifier_only"]["Dst IP"],
                 "imbalance": ds["cicids2017_clean"]["imbalance_ratio_unique_benign_to_heartbleed"],
                 "test_flows_unique": 274796, "test_flows_all": 312267},
        "flow": {r: {k: float(flow.loc[r, k]) for k in ("macro_f1", "macro_f1_support50", "fpr", "detection_rate", "attack_auroc")}
                 for r in main_runs if r in flow.index},
        "seeds": {m: {"mean": float(seeds.loc[m, "macro_f1_mean"]), "std": float(seeds.loc[m, "macro_f1_std"]),
                      "mean50": float(seeds.loc[m, "macro_f1_support50_mean"]), "n": int(seeds.loc[m, "n_seeds"])} for m in seeds.index},
        "ablations": {r: float(flow.loc[r, "macro_f1"]) for r in flow.index},
        "ablations50": {r: float(flow.loc[r, "macro_f1_support50"]) for r in flow.index},
        "seq": {k: {"f1": v["step_level"]["macro_f1"], "f1_50": v["step_level"]["macro_f1_support50"], "fpr": v["step_level"]["fpr"],
                    "miou": v["segmentation"]["miou"], "det": v["segmentation"]["detection_iou_0.5"]["macro_f1"]}
                for k, v in seq.items() if isinstance(v, dict) and "step_level" in v},
        "window_anomaly": {k: seq[k]["test_auroc"] for k in ("lstm_ae_anomalous_windows", "vae_window_mean_anomalous_windows", "vae_window_max_anomalous_windows")},
        "vae": {"auroc": gen["vae_anomaly"]["test"]["auroc"], "dr": gen["vae_anomaly"]["test"]["detection_rate"],
                "fpr": gen["vae_anomaly"]["test"]["false_positive_rate"], "per_class": gen["vae_anomaly"]["per_class_detection_rate"]},
        "zero_day": gen["zero_day_leave_one_family_out"],
        "gan": {c: {"c2st": q["c2st_auroc"], "coverage": q.get("coverage"), "validity": q["label_validity_rf_trained_on_real"]} for c, q in gen["gan_quality"].items()},
        "augment": {k: v["macro_f1"] for k, v in gen["augmentation_comparison_real_test"].items()},
        "fund": {"opt": {k: v["val_macro_f1"] for k, v in fun["optimizers"].items()},
                 "oja_cos": fun["oja"]["abs_cosine_with_svd_pc1"], "rbm_auroc": fun["rbm_free_energy_anomaly"]["val_auroc_attack_vs_benign"],
                 "gradcheck_max": max(fun["numpy_mlp_gradcheck_on_flows"].values()),
                 "act": {k: v["val_macro_f1"] for k, v in fun["activation_comparison"].items()}},
        "robust": {m: {k: v["macro_f1"] for k, v in rob[m].items()} for m in rob["models"]},
        "bench": bench.get("table", []), "e2e": bench.get("end_to_end", {}),
    }
    path("docs/presentation/deck_data.json").write_text(json.dumps(d, indent=1, default=float))
    print(json.dumps({k: d[k] for k in ("deployed", "seeds", "augment")}, indent=1, default=float))


if __name__ == "__main__":
    main()
