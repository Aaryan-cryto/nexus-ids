"""Training loops with checkpointing, resume, early stopping and history logging.

* ``train_flow_classifier``  - MLP / CNN family on (B, F) tensors
* ``train_sequence_model``   - LSTM / Transformer on (B, T, F) windows with masks
* ``train_vae`` / ``train_lstm_ae`` - unsupervised, benign-only
* ``train_cwgan``            - conditional WGAN-GP

Checkpoints are ``torch.save`` dicts of tensors + JSON-able metadata, written atomically each epoch
(``last.pt``) and when validation improves (``best.pt``). If ``last.pt`` exists, training resumes
from it, so an interrupted run never starts from scratch.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nexus_ids.utils import save_json

log = logging.getLogger(__name__)


def _atomic_save(obj: dict[str, Any], p: Path) -> None:
    tmp = p.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


def load_checkpoint(p: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    return torch.load(p, map_location=map_location, weights_only=False)


def class_weights(y: np.ndarray, n_classes: int, mode: str = "sqrt_inv") -> torch.Tensor | None:
    if mode in (None, "none"):
        return None
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1
    w = 1.0 / np.sqrt(counts) if mode == "sqrt_inv" else 1.0 / counts
    w = w / (w * counts).sum() * counts.sum()  # keep the expected loss scale
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray, device: torch.device, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s : s + batch]).to(device)
        out.append(torch.softmax(model(xb), 1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def train_flow_classifier(
    model: nn.Module, x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, out_dir: Path,
    device: torch.device, epochs: int = 20, batch_size: int = 1024, lr: float = 1e-3, weight_decay: float = 1e-5,
    optimizer: str = "adamw", momentum: float = 0.9, loss: str = "ce", class_weight: str = "sqrt_inv",
    patience: int = 4, seed: int = 42, meta: dict[str, Any] | None = None, extra_train: tuple | None = None,
) -> dict[str, Any]:
    from nexus_ids.models.flow_models import FocalLoss

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    n_classes = model.config["n_classes"]
    if extra_train is not None:  # e.g. GAN-synthesised minority samples (training split only)
        x_tr = np.concatenate([x_tr, extra_train[0]]).astype(np.float32)
        y_tr = np.concatenate([y_tr, extra_train[1]])
    w = class_weights(y_tr, n_classes, class_weight)
    crit = FocalLoss(2.0, w) if loss == "focal" else nn.CrossEntropyLoss(weight=w)
    crit = crit.to(device)
    model.to(device)
    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:  # sgd / momentum / nesterov  (PBL item 5 comparisons at full scale)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0 if optimizer == "sgd" else momentum,
                              nesterov=optimizer == "nesterov", weight_decay=weight_decay)
    # Model selection / LR schedule use the VALIDATION OBJECTIVE (same class-weighted loss as training).
    # Validation macro-F1 is logged but not used for selection: with 2 Heartbleed and 8 Infiltration validation
    # flows it jumps by ~0.1 per single prediction and picked under-trained epochs.
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr).long()), batch_size=batch_size,
                        shuffle=True, generator=g, drop_last=False)
    hist: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "lr": [], "epoch_seconds": [],
                                    "val_objective": []}
    best, start_epoch, bad = float("inf"), 0, 0
    last_p, best_p = out_dir / "last.pt", out_dir / "best.pt"
    if last_p.exists():
        ck = load_checkpoint(last_p)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optimizer"])
        hist, best, start_epoch, bad = ck["history"], ck["best"], ck["epoch"] + 1, ck["bad"]
        log.info("resuming %s from epoch %d", out_dir.name, start_epoch)
    yv = torch.from_numpy(y_va).long()
    for epoch in range(start_epoch, epochs):
        if bad >= patience:
            break
        model.train()
        t0, tot, n = time.perf_counter(), 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            l = crit(model(xb), yb)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += l.item() * len(xb); n += len(xb)
        pv = predict_proba(model, x_va, device)
        vloss = float(nn.functional.nll_loss(torch.log(torch.from_numpy(pv) + 1e-9), yv))
        vf1 = float(f1_score(y_va, pv.argmax(1), average="macro"))
        with torch.no_grad():
            lp = torch.log(torch.from_numpy(pv).clamp_min(1e-9)).to(device)
            # NLL on log-probs == CE on logits; FocalLoss takes logits, log-probs are valid logits for softmax
            vobj = float(crit(lp, yv.to(device)).item()) if loss == "focal" else float(
                nn.functional.nll_loss(lp, yv.to(device), weight=crit.weight).item())
        sched.step(vobj)
        for k, v in zip(hist, [tot / n, vloss, vf1, opt.param_groups[0]["lr"], time.perf_counter() - t0, vobj]):
            hist[k].append(v)
        improved = vobj < best - 1e-6
        best, bad = (vobj, 0) if improved else (best, bad + 1)
        ck = {"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "history": hist, "best": best,
              "epoch": epoch, "bad": bad, "config": model.config, "model_class": type(model).__name__, "meta": meta or {}}
        if improved:
            _atomic_save({k: v for k, v in ck.items() if k != "optimizer"}, best_p)
        _atomic_save(ck, last_p)
        log.info("%s ep%02d loss %.4f val_obj %.5f val_macroF1 %.4f (%.1fs)", out_dir.name, epoch, tot / n, vobj, vf1,
                 hist["epoch_seconds"][-1])
    ck = load_checkpoint(best_p)
    model.load_state_dict(ck["state_dict"])
    save_json(hist, out_dir / "history.json")
    return {"history": hist, "best_val_objective": best, "best_epoch": int(ck["epoch"]),
            "best_val_macro_f1": hist["val_macro_f1"][int(ck["epoch"])]}


# --------------------------------------------------------------------------- sequence models
def train_sequence_model(
    model: nn.Module, train: dict[str, np.ndarray], val: dict[str, np.ndarray], out_dir: Path, device: torch.device,
    epochs: int = 15, batch_size: int = 128, lr: float = 1e-3, class_weight: str = "sqrt_inv", patience: int = 4,
    seed: int = 42, step_loss_weight: float = 1.0, meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Joint loss = CE(window) + step_loss_weight * masked mean CE(per step)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    n_classes = model.config["n_classes"]
    w = class_weights(train["y_step"][train["mask"]], n_classes, class_weight)
    ce_win = nn.CrossEntropyLoss(weight=w.to(device) if w is not None else None)
    ce_step = nn.CrossEntropyLoss(weight=w.to(device) if w is not None else None, reduction="none")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    ds = TensorDataset(*(torch.from_numpy(train[k]) for k in ("x", "mask", "y_step", "y_win")))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    hist: dict[str, list[float]] = {"train_loss": [], "val_step_macro_f1": [], "val_window_macro_f1": [], "epoch_seconds": [],
                                    "val_objective": []}
    best, bad, start = float("inf"), 0, 0
    last_p, best_p = out_dir / "last.pt", out_dir / "best.pt"
    if last_p.exists():
        ck = load_checkpoint(last_p)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optimizer"])
        hist, best, start, bad = ck["history"], ck["best"], ck["epoch"] + 1, ck["bad"]
    for epoch in range(start, epochs):
        if bad >= patience:
            break
        model.train(); t0, tot, n = time.perf_counter(), 0.0, 0
        for xb, mb, ysb, ywb in loader:
            xb, mb, ysb, ywb = xb.to(device), mb.to(device), ysb.long().to(device), ywb.long().to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb, mb)
            ls = ce_step(out["step_logits"].reshape(-1, n_classes), ysb.reshape(-1)).reshape(ysb.shape)
            ls = (ls * mb).sum() / mb.sum()
            l = ce_win(out["window_logits"], ywb) + step_loss_weight * ls
            l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += l.item() * len(xb); n += len(xb)
        pred = predict_sequences(model, val, device)
        sf1 = float(f1_score(val["y_step"][val["mask"]], pred["step_pred"][val["mask"]], average="macro"))
        wf1 = float(f1_score(val["y_win"], pred["window_pred"], average="macro"))
        # Model selection: step-level macro-F1 over classes with >= 50 validation flows, negated so lower = better.
        # (The class-weighted validation log-loss was tried first and rejected: a few confidently wrong
        # Heartbleed / Infiltration windows dominate it and it selected epoch 0.)
        yv_s = val["y_step"][val["mask"]]
        _, _, f_c, sup = precision_recall_fscore_support(yv_s, pred["step_pred"][val["mask"]], labels=np.arange(n_classes),
                                                         zero_division=0)
        vobj = -float(f_c[sup >= 50].mean())
        for k, v in zip(hist, [tot / n, sf1, wf1, time.perf_counter() - t0, vobj]):
            hist[k].append(v)
        improved = vobj < best - 1e-6
        best, bad = (vobj, 0) if improved else (best, bad + 1)
        ck = {"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "history": hist, "best": best,
              "epoch": epoch, "bad": bad, "config": model.config, "model_class": type(model).__name__, "meta": meta or {}}
        if improved:
            _atomic_save({k: v for k, v in ck.items() if k != "optimizer"}, best_p)
        _atomic_save(ck, last_p)
        log.info("%s ep%02d loss %.4f val_obj %.5f val step-F1 %.4f window-F1 %.4f (%.1fs)", out_dir.name, epoch, tot / n,
                 vobj, sf1, wf1, hist["epoch_seconds"][-1])
    model.load_state_dict(load_checkpoint(best_p)["state_dict"])
    save_json(hist, out_dir / "history.json")
    return {"history": hist, "best_val_objective": best}


@torch.no_grad()
def predict_sequences(model: nn.Module, data: dict[str, np.ndarray], device: torch.device, batch: int = 512) -> dict[str, np.ndarray]:
    model.eval()
    sp, wp, att, emb = [], [], [], []
    for s in range(0, len(data["x"]), batch):
        xb = torch.from_numpy(data["x"][s : s + batch]).to(device)
        mb = torch.from_numpy(data["mask"][s : s + batch]).to(device)
        out = model(xb, mb)
        sp.append(torch.softmax(out["step_logits"], -1).float().cpu().numpy())
        wp.append(torch.softmax(out["window_logits"], -1).float().cpu().numpy())
        att.append(out["attention"].float().cpu().numpy()); emb.append(out["embedding"].float().cpu().numpy())
    step_proba, win_proba = np.concatenate(sp), np.concatenate(wp)
    return {"step_proba": step_proba, "step_pred": step_proba.argmax(-1), "window_proba": win_proba,
            "window_pred": win_proba.argmax(-1), "attention": np.concatenate(att), "embedding": np.concatenate(emb)}


# --------------------------------------------------------------------------- unsupervised
def train_vae(model: nn.Module, x_tr: np.ndarray, x_va: np.ndarray, out_dir: Path, device: torch.device,
              epochs: int = 30, batch_size: int = 1024, lr: float = 1e-3, beta: float = 0.5, seed: int = 42,
              patience: int = 5) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    xv = torch.from_numpy(x_va).to(device)
    hist: dict[str, list[float]] = {"train_recon": [], "train_kl": [], "val_recon": []}
    best, bad = float("inf"), 0
    for epoch in range(epochs):
        model.train(); tr, tk, n = 0.0, 0.0, 0
        for (xb,) in loader:
            xb = xb.to(device)
            recon, mu, logvar = model(xb)
            rec, kl = model.loss_terms(xb, recon, mu, logvar)
            loss = rec.mean() + beta * kl.mean() / xb.shape[1]
            opt.zero_grad(); loss.backward(); opt.step()
            tr += rec.sum().item(); tk += kl.sum().item(); n += len(xb)
        model.eval()
        with torch.no_grad():
            vr = float(np.mean([model.score(xv[s : s + 8192])["recon"].mean().item() for s in range(0, len(xv), 8192)]))
        hist["train_recon"].append(tr / n); hist["train_kl"].append(tk / n); hist["val_recon"].append(vr)
        log.info("VAE ep%02d recon %.4f kl %.3f val_recon %.4f", epoch, tr / n, tk / n, vr)
        if vr < best - 1e-5:
            best, bad = vr, 0
            torch.save({"state_dict": model.state_dict(), "config": model.config, "model_class": "TabularVAE",
                        "history": hist}, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(load_checkpoint(out_dir / "best.pt")["state_dict"])
    save_json(hist, out_dir / "history.json")
    return {"history": hist}


def train_lstm_ae(model: nn.Module, train: dict[str, np.ndarray], out_dir: Path, device: torch.device, epochs: int = 15,
                  batch_size: int = 256, lr: float = 1e-3, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds = TensorDataset(torch.from_numpy(train["x"]), torch.from_numpy(train["mask"]))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    hist: dict[str, list[float]] = {"train_loss": []}
    for epoch in range(epochs):
        model.train(); tot, n = 0.0, 0
        for xb, mb in loader:
            xb, mb = xb.to(device), mb.to(device)
            recon, _ = model(xb, mb)
            l = model.window_error(xb, recon, mb.float()).mean()
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(xb); n += len(xb)
        hist["train_loss"].append(tot / n)
        log.info("LSTM-AE ep%02d loss %.4f", epoch, tot / n)
    torch.save({"state_dict": model.state_dict(), "config": model.config, "model_class": "LSTMAutoencoder",
                "history": hist}, out_dir / "best.pt")
    save_json(hist, out_dir / "history.json")
    return {"history": hist}


def train_cwgan(gen: nn.Module, critic: nn.Module, x: np.ndarray, y: np.ndarray, out_dir: Path, device: torch.device,
                steps: int = 4000, batch_size: int = 256, n_critic: int = 5, gp_lambda: float = 10.0, lr: float = 1e-4,
                seed: int = 42, progress: Callable[[int, dict[str, float]], None] | None = None) -> dict[str, Any]:
    from nexus_ids.models.generative import gradient_penalty

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen.to(device); critic.to(device)
    og = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.9))
    oc = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.5, 0.9))
    n_classes = gen.n_classes
    # class-balanced sampling so minority classes are learned
    by_class = {c: np.where(y == c)[0] for c in np.unique(y)}
    classes = np.array(sorted(by_class))
    xt = torch.from_numpy(x).to(device)
    hist: dict[str, list[float]] = {"critic_loss": [], "gen_loss": [], "wasserstein_estimate": []}

    def batch() -> tuple[torch.Tensor, torch.Tensor]:
        cs = rng.choice(classes, batch_size)
        idx = np.array([rng.choice(by_class[c]) for c in cs])
        return xt[idx], torch.from_numpy(cs).long().to(device)

    for step in range(steps):
        for _ in range(n_critic):
            real, yb = batch()
            y1h = nn.functional.one_hot(yb, n_classes).float()
            fake = gen(torch.randn(batch_size, gen.z_dim, device=device), y1h).detach()
            w_est = critic(real, y1h).mean() - critic(fake, y1h).mean()
            lc = -w_est + gp_lambda * gradient_penalty(critic, real, fake, y1h)
            oc.zero_grad(); lc.backward(); oc.step()
        _, yb = batch()
        y1h = nn.functional.one_hot(yb, n_classes).float()
        lg = -critic(gen(torch.randn(batch_size, gen.z_dim, device=device), y1h), y1h).mean()
        og.zero_grad(); lg.backward(); og.step()
        if step % 50 == 0:
            hist["critic_loss"].append(lc.item()); hist["gen_loss"].append(lg.item()); hist["wasserstein_estimate"].append(w_est.item())
            if progress:
                progress(step, {k: v[-1] for k, v in hist.items()})
    torch.save({"state_dict": gen.state_dict(), "config": gen.config, "model_class": "CondGenerator", "history": hist},
               out_dir / "generator.pt")
    save_json(hist, out_dir / "history.json")
    return {"history": hist}
