"""Command-line interface.

    nexus-ids prepare                      clean CIC-IDS2017 + build cached tensors (all datasets)
    nexus-ids train [--group main|...]     train flow models (see scripts/train_flow_models.py)
    nexus-ids analyze INPUT.csv [-o DIR]   offline analysis of a CICFlowMeter CSV -> predictions, events, incidents
    nexus-ids explain INPUT.csv --row N    Integrated-Gradients + anomaly explanation of one flow
    nexus-ids status                       which checkpoints are available
    nexus-ids app                          launch the Streamlit dashboard
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from nexus_ids.utils import ROOT, save_json, setup_logging


def cmd_prepare(_: argparse.Namespace) -> None:
    from nexus_ids.data.cicids2017 import clean, read_raw
    from nexus_ids.data.dataset import prepare
    from nexus_ids.utils import load_config, path

    cfg = load_config()
    c = cfg["cicids2017"]
    df, feats, rep = clean(read_raw(path(c["raw_zip"])), c["attempted"], c["split"], cfg["seed"])
    path(c["processed"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path(c["processed"]))
    save_json({"features": feats}, path(c["artifacts"]) / "feature_schema_raw.json")
    save_json(rep, "reports/data/cicids2017_cleaning_report.json")
    for name in ("cicids2017", "unsw_nb15", "ton_iot"):
        try:
            print(name, prepare(name)["rows"])
        except FileNotFoundError as e:
            print(f"{name}: skipped ({e})")


def cmd_train(a: argparse.Namespace) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_flow_models.py"), "--group", a.group], check=True)


def _read_any(p: str) -> pd.DataFrame:
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, low_memory=False)


def cmd_analyze(a: argparse.Namespace) -> None:
    from nexus_ids.inference.service import NexusAnalyzer

    an = NexusAnalyzer.load(flow_model=a.model, device=a.device)
    res = an.analyze(_read_any(a.input))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res.flows.to_csv(out / "predictions.csv", index=False)
    if len(res.events):
        res.events.to_csv(out / "events.csv", index=False)
    save_json(res.incidents, out / "incidents.json")
    save_json(res.summary, out / "summary.json")
    print(json.dumps({k: v for k, v in res.summary.items() if k != "classes"}, indent=1, default=str))
    print(f"wrote {out}/predictions.csv, events.csv, incidents.json, summary.json")


def cmd_explain(a: argparse.Namespace) -> None:
    from nexus_ids.inference.service import NexusAnalyzer

    an = NexusAnalyzer.load(flow_model=a.model, device="cpu")
    an.analyze(_read_any(a.input), correlate_events=False)
    print(json.dumps(an.explain_flow(a.row), indent=1, default=str))


def cmd_status(_: argparse.Namespace) -> None:
    from nexus_ids.utils import path

    runs = path("artifacts/cicids2017/runs")
    print("flow runs:", sorted(p.name for p in runs.glob("*") if (p / "metrics_test.json").exists()) if runs.exists() else [])
    seq = path("artifacts/cicids2017/seq_runs")
    print("sequence runs:", sorted(p.name for p in seq.glob("*") if (p / "best.pt").exists()) if seq.exists() else [])
    print("vae:", path("artifacts/cicids2017/vae/best.pt").exists(), " cwgan:", path("artifacts/cicids2017/cwgan/generator.pt").exists())


def cmd_app(_: argparse.Namespace) -> None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "Home.py")], check=True)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(prog="nexus-ids", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)
    t = sub.add_parser("train"); t.add_argument("--group", default="main"); t.set_defaults(fn=cmd_train)
    an = sub.add_parser("analyze"); an.add_argument("input"); an.add_argument("-o", "--out", default="outputs/analysis")
    an.add_argument("--model", default=None, help="flow model run name (default: configs/deployment.yaml)"); an.add_argument("--device", default="auto"); an.set_defaults(fn=cmd_analyze)
    ex = sub.add_parser("explain"); ex.add_argument("input"); ex.add_argument("--row", type=int, required=True)
    ex.add_argument("--model", default=None); ex.set_defaults(fn=cmd_explain)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("app").set_defaults(fn=cmd_app)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
