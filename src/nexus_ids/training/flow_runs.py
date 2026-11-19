"""Flow-level experiment definitions and execution (MLP / CNN family / baselines + ablations)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from nexus_ids.data.dataset import load_prepared
from nexus_ids.evaluation.runner import evaluate_and_save, free_memory, measure_inference, run_exists
from nexus_ids.models.baselines import full_proba, make_baseline
from nexus_ids.models.flow_models import build_flow_model
from nexus_ids.training.engine import predict_proba, train_flow_classifier
from nexus_ids.utils import get_device, load_config, path, save_json, seed_everything

log = logging.getLogger(__name__)


@dataclass
class FlowRun:
    name: str
    model: str                                   # mlp | cnn1d | resnet1d | inception1d | logreg | random_forest
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    train_kwargs: dict[str, Any] = field(default_factory=dict)
    data_tag: str = ""                           # "" temporal split | "random" | "nolog"
    feature_subset: list[str] | None = None      # feature-selection ablation
    permute_features_seed: int | None = None     # CNN column-order ablation
    dataset: str = "cicids2017"
    synthetic: tuple[np.ndarray, np.ndarray] | None = None  # GAN augmentation (train only)
    description: str = ""


_DATA_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def get_data(dataset: str, tag: str) -> dict[str, Any]:
    key = (dataset, tag)
    if key not in _DATA_CACHE:
        _DATA_CACHE.clear()
        _DATA_CACHE[key] = load_prepared(dataset, tag, with_frames=False)
    return _DATA_CACHE[key]


def execute(run: FlowRun, force: bool = False) -> dict[str, Any] | None:
    cfg = load_config()
    run_dir = path(cfg[run.dataset]["artifacts"]) / "runs" / run.name
    if run_exists(run_dir) and not force:
        log.info("skip %s (results exist)", run.name)
        return None
    seed_everything(run.train_kwargs.get("seed", cfg["seed"]))  # model init + data order follow the run seed
    d = get_data(run.dataset, run.data_tag)
    names, classes = d["feature_names"], d["classes"]
    cols = np.arange(len(names))
    if run.feature_subset is not None:
        cols = np.array([names.index(f) for f in run.feature_subset])
    if run.permute_features_seed is not None:
        cols = np.random.default_rng(run.permute_features_seed).permutation(cols)
    xtr, xva, xte = (d[f"x_{s}"][:, cols] for s in ("train", "val", "test"))
    ytr, yva, yte = d["y_train"], d["y_val"], d["y_test"]
    run_dir.mkdir(parents=True, exist_ok=True)
    fc = cfg["flow_models"]
    t0 = time.perf_counter()
    meta = {"run": run.name, "dataset": run.dataset, "data_tag": run.data_tag, "feature_names": [names[i] for i in cols],
            "classes": classes, "description": run.description}
    if run.model in ("logreg", "random_forest"):
        m = make_baseline(run.model, run.train_kwargs.get("seed", cfg["seed"]))
        m.fit(xtr, ytr)
        train_s = time.perf_counter() - t0
        pv, pt = full_proba(m, xva, len(classes)), full_proba(m, xte, len(classes))
        rt = measure_inference(None, lambda a: m.predict_proba(a), xte)
        save_json({**meta, "model": run.model, "params": m.get_params()}, run_dir / "model.json")
        if run.model == "random_forest":
            imp = sorted(zip(meta["feature_names"], m.feature_importances_.tolist()), key=lambda t: -t[1])
            save_json(imp, run_dir / "feature_importance_gini.json")
    else:
        dev = get_device(cfg["device"])
        kw = {**fc.get(run.model, {}), **run.model_kwargs}
        if "hidden" in kw:
            kw["hidden"] = tuple(kw["hidden"])
        for k in ("channels", "kernel_sizes"):
            if k in kw and isinstance(kw[k], list):
                kw[k] = tuple(kw[k])
        model = build_flow_model(run.model, n_features=len(cols), n_classes=len(classes), **kw)
        tk = dict(epochs=fc["epochs"], batch_size=fc["batch_size"], lr=fc["lr"], weight_decay=fc["weight_decay"],
                  patience=fc["patience"], class_weight=fc["class_weight"], seed=cfg["seed"])
        tk.update(run.train_kwargs)
        res = train_flow_classifier(model, xtr, ytr, xva, yva, run_dir, dev, meta=meta, extra_train=run.synthetic, **tk)
        train_s = time.perf_counter() - t0
        pv, pt = predict_proba(model, xva, dev), predict_proba(model, xte, dev)
        rt = {"mps": measure_inference(model, lambda a: predict_proba(model, a, dev), xte, dev)}
        cpu = torch.device("cpu"); model_cpu = model.to(cpu)
        rt["cpu"] = measure_inference(model_cpu, lambda a: predict_proba(model_cpu, a, cpu), xte, cpu)
        rt.update({"epochs_run": len(res["history"]["train_loss"]), "best_epoch": res["best_epoch"],
                   "best_val_objective": res["best_val_objective"], "best_val_macro_f1": res["best_val_macro_f1"]})
        rt = {**rt, "throughput_flows_per_s": rt["mps"]["throughput_flows_per_s"],
              "throughput_cpu_flows_per_s": rt["cpu"]["throughput_flows_per_s"],
              "n_parameters": rt["mps"]["n_parameters"]}
    rt["train_seconds"] = train_s
    save_json(rt, run_dir / "runtime.json")
    mt = evaluate_and_save(run_dir, classes, pv, yva, pt, yte, {"run": run.name, "description": run.description})
    free_memory()
    return mt
