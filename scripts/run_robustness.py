"""PBL item 10: robustness tests and error analysis on the held-out test split.

Robustness (standardised feature space, test split):
  * Gaussian measurement noise  x + N(0, sigma^2)
  * missing features            a random fraction of features replaced by the benign-median value
  * white-box FGSM evasion      x_adv = x + eps * sign(grad_x loss) applied to ATTACK flows only
    (an upper bound on what a feature-space attacker could do; real attackers must also keep
    the flow physically valid, which FGSM does not enforce)
Error analysis: top confusion pairs, errors by day / fine label / 'attempted' flag, low-confidence share.

    python scripts/run_robustness.py
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from nexus_ids.data.dataset import load_prepared
from nexus_ids.models.flow_models import build_flow_model
from nexus_ids.training.engine import load_checkpoint, predict_proba
from nexus_ids.utils import get_device, load_json, path, save_json, seed_everything, setup_logging

log = logging.getLogger("robustness")
FIG = path("reports/figures/robustness")


def load(name: str):
    ck = load_checkpoint(path(f"artifacts/cicids2017/runs/{name}/best.pt"))
    kind = {"DeepMLP": "mlp", "CNN1D": "cnn1d", "ResNet1D": "resnet1d", "Inception1D": "inception1d"}[ck["model_class"]]
    m = build_flow_model(kind, **{k: tuple(v) if isinstance(v, list) else v for k, v in ck["config"].items()})
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def fgsm(model, x: np.ndarray, y: np.ndarray, eps: float, dev) -> np.ndarray:
    out = []
    for s in range(0, len(x), 8192):
        xb = torch.from_numpy(x[s:s + 8192]).to(dev).requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(model(xb), torch.from_numpy(y[s:s + 8192]).to(dev))
        g, = torch.autograd.grad(loss, xb)
        out.append((xb + eps * g.sign()).detach().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    setup_logging(); seed_everything(0); FIG.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    d = load_prepared("cicids2017")
    xte, yte, classes = d["x_test"], d["y_test"], d["classes"]
    base = np.array(load_json(path("artifacts/cicids2017/benign_baseline.json"))["median_benign_standardised"], dtype=np.float32)
    rng = np.random.default_rng(0)
    models = [m for m in ("mlp", "cnn1d", "resnet1d") if path(f"artifacts/cicids2017/runs/{m}/best.pt").exists()]
    res: dict = {"models": models}
    att = yte != 0

    def score(m, x):
        p = predict_proba(m, x, dev)
        return {"macro_f1": float(f1_score(yte, p.argmax(1), average="macro")),
                "detection_rate": float((p[att].argmax(1) != 0).mean()), "fpr": float((p[~att].argmax(1) != 0).mean())}

    for name in models:
        m = load(name).to(dev)
        r = {"clean": score(m, xte)}
        for sigma in (0.1, 0.3, 0.5, 1.0):
            r[f"noise_sigma_{sigma}"] = score(m, (xte + rng.normal(0, sigma, xte.shape)).astype(np.float32))
        for frac in (0.1, 0.3, 0.5):
            mask = rng.random(xte.shape) < frac
            r[f"missing_{frac}"] = score(m, np.where(mask, base, xte).astype(np.float32))
        for eps in (0.05, 0.1, 0.25, 0.5):
            xa = xte.copy()
            xa[att] = fgsm(m, xte[att], yte[att], eps, dev)
            r[f"fgsm_eps_{eps}"] = score(m, xa)
        res[name] = r
        log.info("%s robustness: %s", name, {k: round(v["macro_f1"], 3) for k, v in r.items()})

    # figure
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for name in models:
        r = res[name]
        axs[0].plot([0, .1, .3, .5, 1.0], [r["clean"]["macro_f1"]] + [r[f"noise_sigma_{s}"]["macro_f1"] for s in (.1, .3, .5, 1.0)], "o-", label=name)
        axs[1].plot([0, .1, .3, .5], [r["clean"]["macro_f1"]] + [r[f"missing_{f}"]["macro_f1"] for f in (.1, .3, .5)], "o-", label=name)
        axs[2].plot([0, .05, .1, .25, .5], [r["clean"]["detection_rate"]] + [r[f"fgsm_eps_{e}"]["detection_rate"] for e in (.05, .1, .25, .5)], "o-", label=name)
    axs[0].set(title="Gaussian noise", xlabel="sigma (z units)", ylabel="macro-F1")
    axs[1].set(title="missing features (-> benign median)", xlabel="fraction", ylabel="macro-F1")
    axs[2].set(title="white-box FGSM on attack flows", xlabel="epsilon (z units)", ylabel="attack detection rate")
    for a in axs:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "robustness.png", dpi=130); plt.close(fig)

    # ---------------- error analysis (deep MLP)
    m = load("mlp").to(dev)
    p = predict_proba(m, xte, dev)
    pred = p.argmax(1)
    fr = d["frame_test"].copy()
    fr["pred"] = np.array(classes)[pred]; fr["conf"] = p.max(1); fr["err"] = fr["pred"] != fr["family"]
    pairs = fr[fr["err"]].groupby(["family", "pred"]).size().sort_values(ascending=False).head(15)
    res["error_analysis_mlp"] = {
        "n_errors": int(fr["err"].sum()), "error_rate": float(fr["err"].mean()),
        "top_confusions": [{"true": a, "pred": b, "count": int(c)} for (a, b), c in pairs.items()],
        "errors_by_day": fr.groupby("day")["err"].mean().round(5).to_dict(),
        "error_rate_attempted_vs_not": {"attempted_flows_relabelled_benign": float(fr.loc[fr["attempted"], "err"].mean()) if fr["attempted"].any() else None,
                                        "other_flows": float(fr.loc[~fr["attempted"], "err"].mean())},
        "false_alarms_on_attempted_share": float(fr.loc[(fr["family"] == "BENIGN") & (fr["pred"] != "BENIGN"), "attempted"].mean()),
        "errors_by_fine_label": fr.groupby("label_fine")["err"].agg(["mean", "sum"]).round(4).to_dict(orient="index"),
        "median_confidence_correct": float(fr.loc[~fr["err"], "conf"].median()),
        "median_confidence_errors": float(fr.loc[fr["err"], "conf"].median()),
    }
    cols = ["timestamp", "src_ip", "dst_ip", "dst_port", "protocol", "label_fine", "attempted", "family", "pred", "conf"]
    fr.loc[fr["err"], cols].sort_values("conf", ascending=False).head(200).to_csv(path("reports/results/mlp_failure_cases.csv"), index=False)
    save_json(res, "experiments/robustness/results.json")
    log.info("error analysis: %s", {k: v for k, v in res["error_analysis_mlp"].items() if k in ("n_errors", "top_confusions")})


if __name__ == "__main__":
    main()
