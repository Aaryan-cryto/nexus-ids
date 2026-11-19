"""Experiment runner: train-or-load, evaluate on validation and test, measure runtime / memory.

Every run lives in ``artifacts/<dataset>/runs/<run_name>/`` with
    best.pt / last.pt         checkpoints (DL models)        model.json  (baselines: config only)
    metrics_val.json          metrics on the validation split
    metrics_test.json         metrics on the test split (+ operating points calibrated on validation)
    test_proba.npy            class probabilities on the test split (for hybrids / ensembles / plots)
    runtime.json              training time, inference latency, throughput, memory
A run whose ``metrics_test.json`` exists is skipped (no accidental retraining); delete the folder to redo.
"""

from __future__ import annotations

import gc
import logging
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from nexus_ids.evaluation.metrics import binary_metrics, multiclass_metrics, summarize, threshold_for_fpr
from nexus_ids.utils import load_json, rss_mb, save_json

log = logging.getLogger(__name__)


def operating_points(val_proba: np.ndarray, y_val: np.ndarray, test_proba: np.ndarray, y_test: np.ndarray,
                     benign: int = 0) -> dict[str, Any]:
    """Thresholds on attack score s = 1 - P(benign) calibrated on VALIDATION benign flows, applied to TEST."""
    out = {}
    s_val = 1 - val_proba[:, benign]
    s_te = 1 - test_proba[:, benign]
    for fpr in (0.001, 0.01):
        thr = threshold_for_fpr(s_val[y_val == benign], fpr)
        out[f"val_calibrated_fpr_{fpr:g}"] = binary_metrics((y_test != benign).astype(int), s_te, thr)
    return out


def measure_inference(model: torch.nn.Module | None, predict: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                      device: torch.device | None = None, n: int = 20000) -> dict[str, Any]:
    xs = x[:n]
    predict(xs[:256])  # warm-up (MPS kernel compilation)
    if device is not None and device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter(); predict(xs)
    if device is not None and device.type == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    one = []
    for i in range(50):
        t1 = time.perf_counter(); predict(xs[i : i + 1]); one.append(time.perf_counter() - t1)
    tracemalloc.start(); rss0 = rss_mb(); predict(xs[:4096]); _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    out = {"throughput_flows_per_s": len(xs) / dt, "batch_latency_ms_per_flow": 1000 * dt / len(xs),
           "single_flow_latency_ms_p50": 1000 * float(np.median(one)), "single_flow_latency_ms_p95": 1000 * float(np.quantile(one, 0.95)),
           "python_heap_peak_mb_4096_batch": peak / 2**20, "process_rss_mb": rss_mb(), "rss_delta_mb": rss_mb() - rss0}
    if model is not None:
        n_par = sum(p.numel() for p in model.parameters())
        out["n_parameters"] = int(n_par)
        out["model_size_mb_fp32"] = n_par * 4 / 2**20
    return out


def run_exists(run_dir: Path) -> bool:
    return (run_dir / "metrics_test.json").exists()


def evaluate_and_save(run_dir: Path, classes: list[str], val_proba: np.ndarray, y_val: np.ndarray,
                      test_proba: np.ndarray, y_test: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    mv = multiclass_metrics(y_val, val_proba, classes)
    mt = multiclass_metrics(y_test, test_proba, classes)
    mt["operating_points"] = operating_points(val_proba, y_val, test_proba, y_test)
    mt.update(extra or {})
    save_json(mv, run_dir / "metrics_val.json")
    save_json(mt, run_dir / "metrics_test.json")
    np.save(run_dir / "test_proba.npy", test_proba.astype(np.float32))
    np.save(run_dir / "val_proba.npy", val_proba.astype(np.float32))
    log.info("%s TEST macroF1 %.4f acc %.4f attackAUROC %.4f FPR %.4f", run_dir.name, mt["macro_f1"], mt["accuracy"],
             mt["binary"].get("auroc", float("nan")), mt["binary"]["false_positive_rate"])
    return mt


def load_summary(run_dir: Path) -> dict[str, Any]:
    m = load_json(run_dir / "metrics_test.json")
    s = summarize(m)
    rt = run_dir / "runtime.json"
    if rt.exists():
        s.update({k: v for k, v in load_json(rt).items() if isinstance(v, (int, float))})
    return s


def free_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
