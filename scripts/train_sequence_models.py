"""PBL item 9 (+8): sequence models over chronological host windows, LSTM-AE anomalous-window detection,
flow-vs-sequence ablation, hybrid fusion, and 1-D segmentation / instance / detection benchmark.

    python scripts/train_sequence_models.py
Outputs: artifacts/cicids2017/seq_runs/<model>/ and experiments/sequence/results.json
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from nexus_ids.evaluation.metrics import multiclass_metrics, summarize, threshold_for_fpr
from nexus_ids.evaluation.runner import free_memory
from nexus_ids.evaluation.segmentation import segmentation_report
from nexus_ids.models.flow_models import build_flow_model
from nexus_ids.models.sequence_models import LSTMAutoencoder, RecurrentTagger, TransformerTagger
from nexus_ids.sequences.pipeline import build_sequence_data
from nexus_ids.training.engine import load_checkpoint, predict_proba, predict_sequences, train_lstm_ae, train_sequence_model
from nexus_ids.utils import get_device, load_config, path, save_json, seed_everything, setup_logging

log = logging.getLogger("train_seq")


KIND = {"DeepMLP": "mlp", "CNN1D": "cnn1d", "ResNet1D": "resnet1d", "Inception1D": "inception1d"}


def flow_level_on_all_rows(model_dir, x_all_flow: np.ndarray, rows: np.ndarray, dev) -> np.ndarray:
    ck = load_checkpoint(model_dir / "best.pt")
    m = build_flow_model(KIND[ck["model_class"]], **{k: tuple(v) if isinstance(v, list) else v for k, v in ck["config"].items()})
    m.load_state_dict(ck["state_dict"]); m.to(dev)
    return predict_proba(m, x_all_flow[rows], dev)


def main() -> None:
    setup_logging()
    cfg = load_config(); sc = cfg["sequences"]
    seed_everything(cfg["seed"])
    dev = get_device(cfg["device"])
    art = path(cfg["cicids2017"]["artifacts"])
    d = build_sequence_data()
    classes, F = d["classes"], d["train"]["x"].shape[2]
    te, va, tr = d["test"], d["val"], d["train"]
    results: dict = {"window_stats": d["stats"]}
    m_te = te["mask"]
    rows_te = te["rows"][m_te]
    y_step_te = te["y_step"][m_te]
    df = d["frame"]
    sessions_te = df["session"].to_numpy()[rows_te]

    specs = {
        "lstm": lambda: RecurrentTagger(F, len(classes), **sc["lstm"]),
        "deep_rnn_tanh": lambda: RecurrentTagger(F, len(classes), **{**sc["lstm"], "cell": "rnn"}),
        "gru": lambda: RecurrentTagger(F, len(classes), **{**sc["lstm"], "cell": "gru"}),
        "bilstm_offline": lambda: RecurrentTagger(F, len(classes), **{**sc["lstm"], "bidirectional": True}),
        "transformer": lambda: TransformerTagger(F, len(classes), **sc["transformer"]),
        "lstm_no_relational": None,  # ablation handled below (relational features zeroed)
    }
    step_preds: dict[str, np.ndarray] = {}
    for name, make in specs.items():
        out_dir = art / "seq_runs" / name
        if name == "lstm_no_relational":
            k = len(d["feature_names"]) - 4
            strip = lambda w: {**w, "x": np.concatenate([w["x"][..., :k], np.zeros_like(w["x"][..., k:])], -1)}
            trn, val, tst = strip(tr), strip(va), strip(te)
            model = RecurrentTagger(F, len(classes), **sc["lstm"])
        else:
            trn, val, tst = tr, va, te
            model = make()
        t0 = time.perf_counter()
        if (out_dir / "best.pt").exists() and (out_dir / "history.json").exists() and not (out_dir / "last.pt").exists():
            model.load_state_dict(load_checkpoint(out_dir / "best.pt")["state_dict"]); model.to(dev)
        else:
            train_sequence_model(model, trn, val, out_dir, dev, epochs=sc["epochs"], batch_size=sc["batch_size"], lr=sc["lr"], patience=6,
                                 seed=cfg["seed"], meta={"feature_names": d["feature_names"], "classes": classes})
            (out_dir / "last.pt").unlink(missing_ok=True)
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter(); p = predict_sequences(model, tst, dev)
        if dev.type == "mps":
            torch.mps.synchronize()
        inf_s = time.perf_counter() - t1
        sp = p["step_proba"][m_te]
        step_preds[name] = sp
        res = {"step_level": summarize(multiclass_metrics(y_step_te, sp, classes)),
               "step_level_full": multiclass_metrics(y_step_te, sp, classes),
               "window_level": summarize(multiclass_metrics(te["y_win"], p["window_proba"], classes)),
               "window_level_full": multiclass_metrics(te["y_win"], p["window_proba"], classes),
               "segmentation": segmentation_report(y_step_te, sp.argmax(1), sessions_te, classes),
               "runtime": {"train_seconds": train_s, "test_inference_seconds": inf_s, "test_flows": int(m_te.sum()),
                           "throughput_flows_per_s": float(m_te.sum() / inf_s),
                           "n_parameters": int(sum(q.numel() for q in model.parameters()))}}
        save_json(res, out_dir / "metrics_test.json")
        if name == "lstm":
            np.savez_compressed(out_dir / "test_outputs.npz", rows=te["rows"], mask=te["mask"], step_proba=p["step_proba"],
                                window_proba=p["window_proba"], attention=p["attention"], embedding=p["embedding"], y_win=te["y_win"])
        results[name] = {k: v for k, v in res.items() if not k.endswith("_full")}
        log.info("%s: step macroF1 %.4f window macroF1 %.4f mIoU %.3f det-F1@0.5 %.3f", name, res["step_level"]["macro_f1"],
                 res["window_level"]["macro_f1"], res["segmentation"]["miou"], res["segmentation"]["detection_iou_0.5"]["macro_f1"])
        free_memory()

    # ---------------- flow-level model on exactly the same test flows (all rows, duplicates included)
    flow_x = d["x_all"][:, : len(d["feature_names"]) - 4]
    for fm in ("mlp", "cnn1d", "resnet1d"):
        fdir = art / "runs" / fm
        if not (fdir / "best.pt").exists():
            continue
        fp = flow_level_on_all_rows(fdir, flow_x, rows_te, dev)
        results[f"{fm}_flow_level_same_flows"] = {"step_level": summarize(multiclass_metrics(y_step_te, fp, classes)),
                                                  "segmentation": segmentation_report(y_step_te, fp.argmax(1), sessions_te, classes)}
        for sm in ("lstm", "gru"):
            hyb = 0.5 * fp + 0.5 * step_preds[sm]
            results[f"hybrid_{fm}_plus_{sm}_avg"] = {"step_level": summarize(multiclass_metrics(y_step_te, hyb, classes)),
                                                     "segmentation": segmentation_report(y_step_te, hyb.argmax(1), sessions_te, classes)}
        log.info("flow %s alone F1 %.4f | +LSTM %.4f", fm, results[f"{fm}_flow_level_same_flows"]["step_level"]["macro_f1"],
                 results[f"hybrid_{fm}_plus_lstm_avg"]["step_level"]["macro_f1"])
        np.save(art / "seq_runs" / f"{fm}_test_rows_proba.npy", fp.astype(np.float32))

    # ---------------- LSTM autoencoder: anomalous-window detection trained on BENIGN windows only
    ben_tr = {k: v[tr["y_win"] == 0] for k, v in tr.items()}
    ae = LSTMAutoencoder(F, **sc.get("lstm_ae_arch", {"hidden": cfg["anomaly"]["lstm_ae"]["hidden"], "latent": cfg["anomaly"]["lstm_ae"]["latent"]}))
    ae_dir = art / "seq_runs" / "lstm_ae"
    if (ae_dir / "best.pt").exists():
        ae.load_state_dict(load_checkpoint(ae_dir / "best.pt")["state_dict"]); ae.to(dev)
    else:
        train_lstm_ae(ae, ben_tr, ae_dir, dev, epochs=cfg["anomaly"]["lstm_ae"]["epochs"])

    @torch.no_grad()
    def win_scores(w):
        ae.eval(); out = []
        for s in range(0, len(w["x"]), 1024):
            xb = torch.from_numpy(w["x"][s:s + 1024]).to(dev); mb = torch.from_numpy(w["mask"][s:s + 1024]).to(dev)
            r, _ = ae(xb, mb); out.append(ae.window_error(xb, r, mb.float()).cpu().numpy())
        return np.concatenate(out)

    sv, st = win_scores(va), win_scores(te)
    thr = threshold_for_fpr(sv[va["y_win"] == 0], cfg["anomaly"]["target_fpr"])
    att = te["y_win"] != 0
    flag = st >= thr
    results["lstm_ae_anomalous_windows"] = {
        "threshold_val_benign_p99": thr, "test_auroc": float(roc_auc_score(att, st)),
        "test_detection_rate": float(flag[att].mean()), "test_fpr": float(flag[~att].mean()),
        "per_class_detection_rate": {classes[c]: float(flag[te["y_win"] == c].mean()) for c in np.unique(te["y_win"]) if c != 0},
        "note": "unsupervised: trained on benign training windows only; labels used only for evaluation"}
    # alternative window scorer: aggregate the flow-level VAE reconstruction error over the window
    vae_p = art / "vae" / "best.pt"
    if vae_p.exists():
        from nexus_ids.models.generative import TabularVAE
        ck = load_checkpoint(vae_p); c = ck["config"]
        vae = TabularVAE(c["n_features"], c["latent"], tuple(c["hidden"])); vae.load_state_dict(ck["state_dict"]); vae.to(dev).eval()
        k = len(d["feature_names"]) - 4

        @torch.no_grad()
        def vae_window(w, agg):
            out = []
            for s0 in range(0, len(w["x"]), 2048):
                xb = torch.from_numpy(w["x"][s0:s0 + 2048, :, :k]).to(dev); mb = torch.from_numpy(w["mask"][s0:s0 + 2048]).to(dev)
                e = vae.score(xb.reshape(-1, k))["recon"].reshape(mb.shape) * mb
                out.append((e.max(1).values if agg == "max" else e.sum(1) / mb.sum(1).clamp(min=1)).cpu().numpy())
            return np.concatenate(out)
        for agg in ("max", "mean"):
            sv2, st2 = vae_window(va, agg), vae_window(te, agg)
            thr2 = threshold_for_fpr(sv2[va["y_win"] == 0], cfg["anomaly"]["target_fpr"])
            fl2 = st2 >= thr2
            results[f"vae_window_{agg}_anomalous_windows"] = {
                "threshold_val_benign_p99": thr2, "test_auroc": float(roc_auc_score(att, st2)),
                "test_detection_rate": float(fl2[att].mean()), "test_fpr": float(fl2[~att].mean()),
                "per_class_detection_rate": {classes[c]: float(fl2[te["y_win"] == c].mean()) for c in np.unique(te["y_win"]) if c != 0}}
            log.info("VAE-%s window AUROC %.4f", agg, results[f"vae_window_{agg}_anomalous_windows"]["test_auroc"])
    np.save(ae_dir / "test_window_scores.npy", st)
    save_json({"threshold": thr}, ae_dir / "threshold.json")
    log.info("LSTM-AE window AUROC %.4f DR %.3f FPR %.4f", results["lstm_ae_anomalous_windows"]["test_auroc"],
             flag[att].mean(), flag[~att].mean())
    save_json(results, "experiments/sequence/results.json")


if __name__ == "__main__":
    main()
