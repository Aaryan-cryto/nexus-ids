"""Runtime benchmark on an otherwise idle machine (PBL item 10: throughput and memory).

Measures, for each main flow model on CPU and MPS: batch throughput (flows/s, 50k test flows), single-flow
latency (p50/p95 over 200 calls), parameter count and size; and for the full analyzer (flow model + LSTM + VAE +
correlation) the end-to-end throughput and peak process RSS on the demo samples.

    python scripts/benchmark_runtime.py   -> reports/results/runtime_benchmark.json / .csv
"""

from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import psutil
import torch

from nexus_ids.data.dataset import load_prepared
from nexus_ids.inference.service import NexusAnalyzer
from nexus_ids.models.flow_models import build_flow_model
from nexus_ids.training.engine import load_checkpoint, predict_proba
from nexus_ids.utils import environment_info, path, save_json

KIND = {"DeepMLP": "mlp", "CNN1D": "cnn1d", "ResNet1D": "resnet1d", "Inception1D": "inception1d"}


def load(run: str):
    ck = load_checkpoint(path(f"artifacts/cicids2017/runs/{run}/best.pt"))
    m = build_flow_model(KIND[ck["model_class"]], **{k: tuple(v) if isinstance(v, list) else v for k, v in ck["config"].items()})
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def bench(model, x, dev) -> dict:
    model.to(dev)
    predict_proba(model, x[:2048], dev); sync(dev)
    t = []
    for _ in range(3):
        t0 = time.perf_counter(); predict_proba(model, x, dev); sync(dev); t.append(time.perf_counter() - t0)
    lat = []
    for i in range(200):
        t0 = time.perf_counter(); predict_proba(model, x[i:i + 1], dev); sync(dev); lat.append(time.perf_counter() - t0)
    return {"throughput_flows_per_s": len(x) / min(t), "latency_ms_p50": 1e3 * float(np.median(lat)),
            "latency_ms_p95": 1e3 * float(np.quantile(lat, .95))}


def main() -> None:
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) or 4))
    d = load_prepared("cicids2017", with_frames=False)
    x = d["x_test"][:50000]
    out: dict = {"environment": environment_info(), "cpu_threads": torch.get_num_threads(), "models": {}}
    rows = []
    for run in ("mlp", "cnn1d", "resnet1d", "inception1d"):
        m = load(run)
        npar = sum(p.numel() for p in m.parameters())
        r = {"n_parameters": npar, "size_mb_fp32": npar * 4 / 2**20}
        for dv in ("cpu", "mps"):
            if dv == "mps" and not torch.backends.mps.is_available():
                continue
            r[dv] = bench(m, x, torch.device(dv))
            rows.append({"model": run, "device": dv, **r[dv], "n_parameters": npar})
        out["models"][run] = r
        print(run, r)
    from sklearn.ensemble import RandomForestClassifier  # baseline throughput, refit quickly on the same train set
    rf = RandomForestClassifier(150, n_jobs=-1, random_state=42, class_weight="balanced_subsample").fit(d["x_train"], d["y_train"])
    t0 = time.perf_counter(); rf.predict_proba(x); dt = time.perf_counter() - t0
    lat = []
    for i in range(50):
        t1 = time.perf_counter(); rf.predict_proba(x[i:i + 1]); lat.append(time.perf_counter() - t1)
    rows.append({"model": "random_forest", "device": "cpu", "throughput_flows_per_s": len(x) / dt,
                 "latency_ms_p50": 1e3 * float(np.median(lat)), "latency_ms_p95": 1e3 * float(np.quantile(lat, .95))})
    del rf; gc.collect()

    # end-to-end analyzer (deployed models) on every demo sample
    e2e = {}
    proc = psutil.Process()
    for dv in ("cpu", "auto"):
        an = NexusAnalyzer.load(device=dv)
        for p in sorted(path("data/demo").glob("*.parquet")):
            df = pd.read_parquet(p)
            an.analyze(df.head(2000))  # warm-up
            rss0 = proc.memory_info().rss
            t0 = time.perf_counter(); res = an.analyze(df); dt = time.perf_counter() - t0
            e2e[f"{p.stem}|{an.status['device']}"] = {"flows": len(res.flows), "seconds": dt, "flows_per_s": len(res.flows) / dt,
                                                      "rss_mb": proc.memory_info().rss / 2**20, "rss_growth_mb": (proc.memory_info().rss - rss0) / 2**20,
                                                      "events": len(res.events), "incidents": len(res.incidents)}
        del an; gc.collect()
    out["end_to_end"] = e2e
    out["table"] = rows
    save_json(out, "reports/results/runtime_benchmark.json")
    pd.DataFrame(rows).to_csv(path("reports/results/runtime_benchmark.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(e2e).T.round(2).to_string())


if __name__ == "__main__":
    main()
