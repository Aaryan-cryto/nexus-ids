"""PBL item 9: VAE anomaly detector (+ latent space, zero-day study, hybrid) and conditional WGAN-GP
minority-class generator (+ quality report + controlled augmentation experiment).

    python scripts/train_generative.py
Outputs: artifacts/cicids2017/{vae,vae2d,cwgan}/, experiments/generative/results.json, reports/figures/generative/
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from nexus_ids.data.dataset import load_prepared
from nexus_ids.data.preprocess import signed_log1p  # noqa: F401  (documented inverse below)
from nexus_ids.evaluation.metrics import binary_metrics, threshold_for_fpr
from nexus_ids.generative.quality import physical_violations, quality_report
from nexus_ids.models.generative import CondCritic, CondGenerator, TabularVAE
from nexus_ids.training.engine import load_checkpoint, predict_proba, train_cwgan, train_vae
from nexus_ids.training.flow_runs import FlowRun, execute
from nexus_ids.utils import get_device, load_config, load_json, path, save_json, seed_everything, setup_logging

log = logging.getLogger("generative")
FIG = path("reports/figures/generative")


@torch.no_grad()
def vae_scores(vae: TabularVAE, x: np.ndarray, dev, batch: int = 16384) -> dict[str, np.ndarray]:
    rec, kl, mu = [], [], []
    for s in range(0, len(x), batch):
        o = vae.score(torch.from_numpy(x[s:s + batch]).to(dev))
        rec.append(o["recon"].cpu().numpy()); kl.append(o["kl"].cpu().numpy()); mu.append(o["mu"].cpu().numpy())
    return {"recon": np.concatenate(rec), "kl": np.concatenate(kl), "mu": np.concatenate(mu)}


def inverse_transform(z: np.ndarray, pre, cols: list[str]) -> dict[str, np.ndarray]:
    """standardised -> signed-log -> original CICFlowMeter units, for the physical-validity check."""
    mean, std = np.array(pre.mean), np.array(pre.std)
    k = len(pre.kept_numeric)
    v = z[:, :k] * std + mean
    raw = np.sign(v) * np.expm1(np.abs(v))
    return {c: raw[:, pre.kept_numeric.index(c)] for c in cols if c in pre.kept_numeric}


def main() -> None:
    setup_logging(); FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_config(); seed_everything(cfg["seed"])
    dev = get_device(cfg["device"])
    art = path(cfg["cicids2017"]["artifacts"])
    d = load_prepared("cicids2017", with_frames=False)
    classes, names, pre = d["classes"], d["feature_names"], d["preprocessor"]
    xtr, ytr, xva, yva, xte, yte = (d[k] for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"))
    res: dict = {}
    rng = np.random.default_rng(cfg["seed"])
    vc = cfg["anomaly"]["vae"]

    # ================================================================ VAE anomaly detector (benign only)
    ben = xtr[ytr == 0]
    ben = ben[rng.choice(len(ben), min(len(ben), vc["max_train"]), replace=False)]
    ben_val = xva[yva == 0]
    vae = TabularVAE(xtr.shape[1], latent=vc["latent"], hidden=tuple(vc["hidden"]))
    if (art / "vae" / "best.pt").exists():
        vae.load_state_dict(load_checkpoint(art / "vae" / "best.pt")["state_dict"]); vae.to(dev)
    else:
        train_vae(vae, ben, ben_val[:50000], art / "vae", dev, epochs=vc["epochs"], beta=vc["beta"])
    sv, st = vae_scores(vae, xva, dev), vae_scores(vae, xte, dev)
    thr = threshold_for_fpr(sv["recon"][yva == 0], cfg["anomaly"]["target_fpr"])
    att = (yte != 0).astype(int)
    flag = st["recon"] >= thr
    save_json({"threshold_recon": thr, "target_fpr": cfg["anomaly"]["target_fpr"], "calibrated_on": "benign validation flows"},
              art / "vae" / "threshold.json")
    np.save(art / "vae" / "test_recon.npy", st["recon"])
    res["vae_anomaly"] = {
        "train_benign_flows": int(len(ben)), "threshold": thr,
        "test": binary_metrics(att, st["recon"], thr),
        "test_auroc_recon_plus_kl": float(roc_auc_score(att, st["recon"] + 0.01 * st["kl"])),
        "per_class_detection_rate": {classes[c]: float(flag[yte == c].mean()) for c in range(1, len(classes)) if (yte == c).any()},
    }
    log.info("VAE test AUROC %.4f DR %.3f FPR %.4f", res["vae_anomaly"]["test"]["auroc"], res["vae_anomaly"]["test"]["detection_rate"],
             res["vae_anomaly"]["test"]["false_positive_rate"])

    # score distribution figure
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for c in range(len(classes)):
        m = yte == c
        if m.sum() > 5:
            ax.hist(np.log10(st["recon"][m] + 1e-6), bins=80, histtype="step", density=True, label=classes[c])
    ax.axvline(np.log10(thr), c="k", ls="--", label="threshold (1% val FPR)")
    ax.set_xlabel("log10 reconstruction error"); ax.legend(fontsize=7); ax.set_title("VAE anomaly score by class (test)")
    fig.tight_layout(); fig.savefig(FIG / "vae_score_distribution.png", dpi=130); plt.close(fig)

    # latent space: 8-D latent via PCA, plus a dedicated 2-D VAE
    sel = np.concatenate([rng.choice(np.flatnonzero(yte == c), min(1500, (yte == c).sum()), replace=False)
                          for c in range(len(classes)) if (yte == c).any()])
    z2 = PCA(2, random_state=0).fit_transform(st["mu"][sel])
    vae2 = TabularVAE(xtr.shape[1], latent=2, hidden=tuple(vc["hidden"]))
    if (art / "vae2d" / "best.pt").exists():
        vae2.load_state_dict(load_checkpoint(art / "vae2d" / "best.pt")["state_dict"]); vae2.to(dev)
    else:
        train_vae(vae2, ben, ben_val[:50000], art / "vae2d", dev, epochs=15, beta=vc["beta"])
    mu2 = vae_scores(vae2, xte[sel], dev)["mu"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for c in np.unique(yte[sel]):
        m = yte[sel] == c
        ax[0].scatter(z2[m, 0], z2[m, 1], s=3, alpha=.5, label=classes[c]); ax[1].scatter(mu2[m, 0], mu2[m, 1], s=3, alpha=.5, label=classes[c])
    ax[0].set_title("8-D VAE latent means (PCA projection), test flows"); ax[1].set_title("2-D VAE latent space, test flows")
    ax[1].legend(markerscale=4, fontsize=7); fig.tight_layout(); fig.savefig(FIG / "vae_latent_space.png", dpi=130); plt.close(fig)
    np.savez_compressed(art / "vae" / "latent_sample.npz", pca2=z2, mu2d=mu2, y=yte[sel])

    # VAE as a *generator* of benign traffic: decode prior samples and compare with real benign flows
    with torch.no_grad():
        vae.eval(); gen_ben = vae.dec(torch.randn(3000, vc["latent"], device=dev)).cpu().numpy()
    res["vae_generator_quality_benign"] = quality_report(ben, xte[yte == 0], gen_ben)

    # ================================================================ hybrid: supervised MLP OR VAE
    mlp_dir = art / "runs" / "mlp"
    if (mlp_dir / "test_proba.npy").exists():
        pt = np.load(mlp_dir / "test_proba.npy"); pv = np.load(mlp_dir / "val_proba.npy")
        sup = pt.argmax(1) != 0
        hyb = sup | flag
        res["hybrid_mlp_or_vae"] = {"mlp_only": binary_metrics(att, sup.astype(float), 0.5),
                                    "vae_only": binary_metrics(att, flag.astype(float), 0.5),
                                    "mlp_or_vae": binary_metrics(att, hyb.astype(float), 0.5),
                                    "vae_catches_mlp_misses": int((flag & ~sup & (att == 1)).sum()),
                                    "mlp_misses": int((~sup & (att == 1)).sum())}

    # ================================================================ zero-day: leave-one-family-out
    zd = {}
    for fam in ["PortScan", "BruteForce", "Botnet", "WebAttack", "DDoS"]:
        k = classes.index(fam)
        run_name = f"mlp_without_{fam}"
        rd = art / "runs" / run_name
        keep = ytr != k
        if not (rd / "test_proba.npy").exists():
            # train on all other families; the held-out family is relabelled nowhere - simply absent
            from nexus_ids.models.flow_models import build_flow_model
            from nexus_ids.training.engine import train_flow_classifier
            fc = cfg["flow_models"]
            m = build_flow_model("mlp", n_features=xtr.shape[1], n_classes=len(classes), hidden=tuple(fc["mlp"]["hidden"]),
                                 dropout=fc["mlp"]["dropout"], batch_norm=fc["mlp"]["batch_norm"])
            train_flow_classifier(m, xtr[keep], ytr[keep], xva[yva != k], yva[yva != k], rd, dev, epochs=fc["epochs"],
                                  batch_size=fc["batch_size"], lr=fc["lr"], patience=fc["patience"], seed=cfg["seed"])
            np.save(rd / "test_proba.npy", predict_proba(m, xte, dev))
        p = np.load(rd / "test_proba.npy")
        tgt = yte == k
        zd[fam] = {"test_flows": int(tgt.sum()),
                   "supervised_detects_as_attack": float((p[tgt].argmax(1) != 0).mean()),
                   "vae_detects": float(flag[tgt].mean()),
                   "either": float(((p[tgt].argmax(1) != 0) | flag[tgt]).mean())}
        log.info("zero-day %s: %s", fam, zd[fam])
    res["zero_day_leave_one_family_out"] = zd

    # ================================================================ conditional WGAN-GP
    gc = cfg["gan"]
    gen = CondGenerator(xtr.shape[1], len(classes), z_dim=gc["z_dim"])
    gdir = art / "cwgan"
    # training data: every non-benign class + a benign sample (class-balanced sampling inside the trainer)
    bsel = np.flatnonzero(ytr == 0); bsel = rng.choice(bsel, 20000, replace=False)
    gsel = np.concatenate([bsel, np.flatnonzero(ytr != 0)])
    if (gdir / "generator.pt").exists():
        gen.load_state_dict(load_checkpoint(gdir / "generator.pt")["state_dict"]); gen.to(dev)
    else:
        train_cwgan(gen, CondCritic(xtr.shape[1], len(classes)), xtr[gsel], ytr[gsel], gdir, dev, steps=gc["steps"],
                    progress=lambda s, h: log.info("cWGAN step %d %s", s, {k: round(v, 3) for k, v in h.items()}) if s % 500 == 0 else None)
    counts = np.bincount(ytr, minlength=len(classes))
    target = [c for c in range(1, len(classes)) if 50 <= counts[c] < gc["min_class_train"]]
    res["gan_target_classes"] = {classes[c]: int(counts[c]) for c in target}
    res["gan_excluded_classes"] = {classes[c]: f"{counts[c]} real training flows (< 50): too few to learn a distribution"
                                   for c in range(1, len(classes)) if counts[c] < 50}
    rf = RandomForestClassifier(150, n_jobs=-1, random_state=0, class_weight="balanced_subsample").fit(xtr, ytr)
    synth_x, synth_y, quality = [], [], {}
    check_cols = [f"{p}_packet_length_{s}" for p in ("fwd", "bwd") for s in ("min", "mean", "max")] + \
                 ["flow_duration", "total_fwd_packet", "total_bwd_packets", "total_length_of_fwd_packet"]
    for c in target:
        s = gen.sample(torch.full((gc["synth_per_class"],), c, dtype=torch.long, device=dev)).cpu().numpy()
        s = np.clip(s, -pre.clip, pre.clip).astype(np.float32)
        q = quality_report(xtr[ytr == c], np.vstack([xva[yva == c], xte[yte == c]]) if (yva == c).sum() + (yte == c).sum() > 5 else xtr[ytr == c], s)
        q["label_validity_rf_trained_on_real"] = float((rf.predict(s) == c).mean())
        q["physical_violation_rate_synth"] = physical_violations(inverse_transform(s, pre, check_cols))
        q["physical_violation_rate_real"] = physical_violations(inverse_transform(xtr[ytr == c], pre, check_cols))
        quality[classes[c]] = q
        synth_x.append(s); synth_y.append(np.full(len(s), c))
        log.info("GAN quality %s: %s", classes[c], {k: round(v, 3) if isinstance(v, float) else v for k, v in q.items()})
    res["gan_quality"] = quality
    sx, sy = np.vstack(synth_x), np.concatenate(synth_y)
    np.savez_compressed(gdir / "synthetic_train_only.npz", x=sx, y=sy)
    # PCA of real vs synthetic for each target class
    fig, axs = plt.subplots(1, len(target), figsize=(4 * len(target), 3.6))
    for ax, c in zip(np.atleast_1d(axs), target):
        real = xtr[ytr == c]; syn = sx[sy == c]
        p = PCA(2, random_state=0).fit(real)
        r2, s2 = p.transform(real[:2000]), p.transform(syn[:2000])
        ax.scatter(r2[:, 0], r2[:, 1], s=3, alpha=.5, label="real"); ax.scatter(s2[:, 0], s2[:, 1], s=3, alpha=.4, label="cWGAN-GP")
        ax.set_title(classes[c]); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "gan_real_vs_synthetic_pca.png", dpi=130); plt.close(fig)

    # ---------------- controlled augmentation experiment: TRAIN gets synthetic rows; val/test 100 % real
    execute(FlowRun("mlp_gan_augmented", "mlp", synthetic=(sx, sy), description="MLP + cWGAN-GP minority samples (train only)"))
    over_idx = np.concatenate([rng.choice(np.flatnonzero(ytr == c), gc["synth_per_class"], replace=True) for c in target])
    execute(FlowRun("mlp_random_oversampled", "mlp", synthetic=(xtr[over_idx], ytr[over_idx]),
                    description="MLP + random oversampling of the same classes (control for GAN augmentation)"))
    comp = {}
    for r in ("mlp", "mlp_random_oversampled", "mlp_gan_augmented"):
        m = load_json(art / "runs" / r / "metrics_test.json")
        comp[r] = {"macro_f1": m["macro_f1"], "per_class_f1": {classes[c]: m["per_class"][classes[c]]["f1"] for c in target}}
    res["augmentation_comparison_real_test"] = comp
    save_json(res, "experiments/generative/results.json")
    log.info("generative experiments done")


if __name__ == "__main__":
    main()
