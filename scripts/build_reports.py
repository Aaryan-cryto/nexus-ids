"""Assemble every saved evaluation into comparison tables and figures (no training, no new numbers).

    python scripts/build_reports.py
Outputs: reports/results/*.csv|md, reports/figures/evaluation/*.png
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from nexus_ids.evaluation.metrics import multiclass_metrics, summarize
from nexus_ids.utils import load_json, path, save_json

FIG = path("reports/figures/evaluation")
RES = path("reports/results")
GROUP = {"logreg": "baseline", "random_forest": "baseline", "mlp": "deep MLP", "cnn1d": "1D CNN", "resnet1d": "CNN family",
         "inception1d": "CNN family", "mlp_focal": "deep MLP"}


def flow_table(dataset: str) -> pd.DataFrame:
    rows = []
    rd = path(f"artifacts/{dataset}/runs")
    y_te = np.load(path(f"artifacts/cache/{dataset}_flow.npz"))["y_test"] if dataset != "cicids2017" else None
    for r in sorted(rd.glob("*")):
        if not (r / "metrics_test.json").exists():
            continue
        m = load_json(r / "metrics_test.json")
        if "macro_f1_support50" not in m and (r / "test_proba.npy").exists():  # older runs: recompute from saved probabilities
            cache = np.load(path("artifacts/cache") / f"{dataset}{'_random' if 'random_split' in r.name else ('_nolog' if 'no_log' in r.name else '')}_flow.npz")
            m2 = multiclass_metrics(cache["y_test"], np.load(r / "test_proba.npy"), load_json(path(f"artifacts/{dataset}/label_encoder.json"))["classes"])
            m["macro_f1_support50"] = m2["macro_f1_support50"]
            save_json(m, r / "metrics_test.json")
        s = summarize(m)
        rt = load_json(r / "runtime.json") if (r / "runtime.json").exists() else {}
        op = m.get("operating_points", {}).get("val_calibrated_fpr_0.001", {})
        rows.append({"run": r.name, "group": GROUP.get(r.name, "ablation"), **s,
                     "test_dr_at_val_calibrated_fpr_0.1pct": op.get("detection_rate"), "test_fpr_at_val_calibrated_0.1pct": op.get("false_positive_rate"),
                     "throughput_flows_per_s": rt.get("throughput_flows_per_s"), "throughput_cpu_flows_per_s": rt.get("throughput_cpu_flows_per_s"),
                     "n_parameters": rt.get("n_parameters"), "train_seconds": rt.get("train_seconds"),
                     "single_flow_latency_ms_p50": (rt.get("mps") or rt).get("single_flow_latency_ms_p50"),
                     "model_size_mb": (rt.get("mps") or {}).get("model_size_mb_fp32"),
                     "description": m.get("description", "")})
    return pd.DataFrame(rows)


def per_class_f1(dataset: str, runs: list[str]) -> pd.DataFrame:
    out = {}
    for r in runs:
        p = path(f"artifacts/{dataset}/runs/{r}/metrics_test.json")
        if p.exists():
            m = load_json(p)
            out[r] = {c: v["f1"] for c, v in m["per_class"].items()}
            out[r]["(support)"] = None
    df = pd.DataFrame(out)
    m = load_json(path(f"artifacts/{dataset}/runs/{runs[0]}/metrics_test.json"))
    df.loc[list(m["per_class"]), "test_support"] = [v["support"] for v in m["per_class"].values()]
    return df.drop(index="(support)", errors="ignore")


def curves(main_runs: list[str]) -> None:
    y = np.load(path("artifacts/cache/cicids2017_flow.npz"))["y_test"]
    att = (y != 0).astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for r in main_runs:
        p = path(f"artifacts/cicids2017/runs/{r}/test_proba.npy")
        if not p.exists():
            continue
        s = 1 - np.load(p)[:, 0]
        fpr, tpr, _ = roc_curve(att, s); pr, rc, _ = precision_recall_curve(att, s)
        ax[0].plot(np.clip(fpr, 1e-6, 1), tpr, label=r); ax[1].plot(rc, pr, label=r)
    ax[0].set_xscale("log"); ax[0].set(xlabel="false-positive rate (log)", ylabel="detection rate", title="ROC, attack vs benign (test)")
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall, attack vs benign (test)")
    ax[1].set_ylim(0.9, 1.001)
    for a in ax:
        a.legend(fontsize=8); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "roc_pr_curves.png", dpi=130); plt.close(fig)


def confusion_figs(runs: list[str]) -> None:
    for r in runs:
        p = path(f"artifacts/cicids2017/runs/{r}/metrics_test.json")
        if not p.exists():
            continue
        m = load_json(p)
        cls = list(m["per_class"]); cm = np.array(m["confusion_matrix"], float)
        n = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        fig, ax = plt.subplots(figsize=(7.5, 6.3))
        ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cls)):
            for j in range(len(cls)):
                if cm[i, j]:
                    ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7, color="white" if n[i, j] > .5 else "black")
        ax.set_xticks(range(len(cls)), cls, rotation=45, ha="right"); ax.set_yticks(range(len(cls)), cls)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{r}: test confusion matrix (counts, colour = row-normalised)")
        fig.tight_layout(); fig.savefig(FIG / f"confusion_{r}.png", dpi=130); plt.close(fig)


def training_curves(runs: list[str]) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in runs:
        p = path(f"artifacts/cicids2017/runs/{r}/history.json")
        if p.exists():
            h = load_json(p)
            ax[0].plot(h["train_loss"], label=f"{r} train"); ax[0].plot(h["val_loss"], "--", label=f"{r} val")
            ax[1].plot(h["val_macro_f1"], label=r)
    ax[0].set_yscale("log"); ax[0].set(title="loss", xlabel="epoch"); ax[1].set(title="validation macro-F1", xlabel="epoch")
    ax[0].legend(fontsize=6); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "training_curves.png", dpi=130); plt.close(fig)


def md(df: pd.DataFrame, cols: list[str], floatfmt: str = ".4f") -> str:
    d = df[[c for c in cols if c in df]].copy()
    return d.to_markdown(index=False, floatfmt=floatfmt)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    cic = flow_table("cicids2017")
    cic.to_csv(RES / "flow_models_cicids2017.csv", index=False)
    main_runs = [r for r in ["logreg", "random_forest", "mlp", "cnn1d", "resnet1d", "inception1d", "mlp_focal"] if r in set(cic["run"])]
    per_class_f1("cicids2017", main_runs).to_csv(RES / "per_class_f1_cicids2017.csv")
    curves(main_runs); confusion_figs(main_runs + ["mlp_gan_augmented"]); training_curves(["mlp", "cnn1d", "resnet1d", "inception1d"])
    cols = ["run", "accuracy", "macro_f1", "macro_f1_support50", "weighted_f1", "macro_auroc", "attack_auroc", "fpr", "fnr",
            "detection_rate", "test_dr_at_val_calibrated_fpr_0.1pct", "test_fpr_at_val_calibrated_0.1pct"]
    out = ["# NEXUS-IDS results (generated by scripts/build_reports.py from saved evaluation files)\n",
           "## CIC-IDS2017 (improved), temporal-block test split, deduplicated flows\n", "### Main models\n",
           md(cic[cic["run"].isin(main_runs)], cols), "\n\n### Runtime (Apple M4 Pro)\n",
           md(cic[cic["run"].isin(main_runs)], ["run", "n_parameters", "model_size_mb", "train_seconds", "throughput_flows_per_s",
                                                "throughput_cpu_flows_per_s", "single_flow_latency_ms_p50"], ".2f"),
           "\n\n### All runs incl. ablations\n", md(cic, ["run", "macro_f1", "macro_f1_support50", "attack_auroc", "fpr", "detection_rate", "description"]),
           "\n\n### Per-class F1 (test)\n", per_class_f1("cicids2017", main_runs).to_markdown(floatfmt=".3f")]
    # ---- seed variability: base run (seed 42) + seeds 1..3
    agg = []
    for base in ("random_forest", "mlp", "cnn1d", "resnet1d"):
        names = [base] + [f"{base}_seed{s}" for s in (1, 2, 3)]
        sub = cic[cic["run"].isin(names)]
        if len(sub) >= 2:
            row = {"model": base, "n_seeds": len(sub)}
            for mtr in ("macro_f1", "macro_f1_support50", "weighted_f1", "attack_auroc", "fpr", "detection_rate"):
                row[f"{mtr}_mean"] = sub[mtr].mean(); row[f"{mtr}_std"] = sub[mtr].std(ddof=1)
            agg.append(row)
    if agg:
        sa = pd.DataFrame(agg); sa.to_csv(RES / "seed_variability_cicids2017.csv", index=False)
        out += ["\n\n### Seed variability (mean ± sample std over seeds 42, 1, 2, 3)\n", sa.to_markdown(index=False, floatfmt=".4f")]
    for ds in ("unsw_nb15", "ton_iot"):
        t = flow_table(ds)
        if len(t):
            t.to_csv(RES / f"flow_models_{ds}.csv", index=False)
            out += [f"\n\n## {ds}\n", md(t, ["run", "accuracy", "macro_f1", "weighted_f1", "attack_auroc", "fpr", "detection_rate"])]
    seq = load_json(path("experiments/sequence/results.json")) if path("experiments/sequence/results.json").exists() else None
    if seq:
        rows = []
        for k, v in seq.items():
            if isinstance(v, dict) and "step_level" in v:
                sg = v.get("segmentation", {})
                rows.append({"model": k, "flow/step macro_f1": v["step_level"]["macro_f1"], "step macro_f1_support50": v["step_level"]["macro_f1_support50"],
                             "attack_auroc": v["step_level"]["attack_auroc"], "fpr": v["step_level"]["fpr"], "detection_rate": v["step_level"]["detection_rate"],
                             "window macro_f1": v.get("window_level", {}).get("macro_f1"), "mIoU": sg.get("miou"),
                             "instance F1@0.5": sg.get("detection_iou_0.5", {}).get("macro_f1"), "instance F1@0.3": sg.get("detection_iou_0.3", {}).get("macro_f1"),
                             "throughput": v.get("runtime", {}).get("throughput_flows_per_s")})
        sd = pd.DataFrame(rows); sd.to_csv(RES / "sequence_models_cicids2017.csv", index=False)
        out += ["\n\n## Sequence models (all 312,267 test flows incl. duplicates, chronological host windows)\n", sd.to_markdown(index=False, floatfmt=".4f")]
        if "lstm_ae_anomalous_windows" in seq:
            out += ["\n\nLSTM-AE anomalous-window detection: " + json.dumps({k: v for k, v in seq["lstm_ae_anomalous_windows"].items() if k != "note"}, default=float)]
    gen = load_json(path("experiments/generative/results.json")) if path("experiments/generative/results.json").exists() else None
    if gen:
        out += ["\n\n## Generative models\n", "VAE anomaly (test): " + json.dumps(gen["vae_anomaly"]["test"], default=float),
                "\n\nPer-class VAE detection: " + json.dumps(gen["vae_anomaly"]["per_class_detection_rate"]),
                "\n\nZero-day (leave-one-family-out):\n", pd.DataFrame(gen["zero_day_leave_one_family_out"]).T.to_markdown(floatfmt=".3f")]
        if "gan_quality" in gen:
            out += ["\n\ncWGAN-GP quality:\n", pd.DataFrame(gen["gan_quality"]).T.to_markdown(floatfmt=".3f"),
                    "\n\nAugmentation (real test):\n```\n" + json.dumps(gen["augmentation_comparison_real_test"], indent=1) + "\n```"]
        if "hybrid_mlp_or_vae" in gen:
            out += ["\n\nHybrid MLP OR VAE:\n", pd.DataFrame(gen["hybrid_mlp_or_vae"]).T.to_markdown(floatfmt=".4f") if isinstance(
                next(iter(gen["hybrid_mlp_or_vae"].values())), dict) else json.dumps(gen["hybrid_mlp_or_vae"])]
    rob = load_json(path("experiments/robustness/results.json")) if path("experiments/robustness/results.json").exists() else None
    if rob:
        rr = []
        for mname in rob["models"]:
            for k, v in rob[mname].items():
                rr.append({"model": mname, "condition": k, **v})
        pd.DataFrame(rr).to_csv(RES / "robustness.csv", index=False)
        out += ["\n\n## Robustness\n", pd.DataFrame(rr).to_markdown(index=False, floatfmt=".4f")]
    (RES / "RESULTS.md").write_text("\n".join(out))
    print("\n".join(out)[:6000])


if __name__ == "__main__":
    main()
