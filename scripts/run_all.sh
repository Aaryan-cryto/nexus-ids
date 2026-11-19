#!/usr/bin/env bash
# Full reproduction of every NEXUS-IDS experiment, in dependency order (≈1.5-2 h on an M4 Pro).
# Requires the datasets in data/raw (see data/README.md). Finished runs are skipped automatically.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
$PY -m nexus_ids.cli prepare                         # clean + split + cached tensors
$PY scripts/analyze_datasets.py                      # dataset card statistics
$PY scripts/make_demo_samples.py                     # dashboard demo samples (test split only)
$PY scripts/run_fundamentals.py                      # PBL items 3-6
$PY scripts/train_flow_models.py --group main        # baselines + MLP + CNN family + focal
$PY scripts/train_flow_models.py --group seeds       # seed variability
$PY scripts/train_flow_models.py --group ablations
$PY scripts/train_flow_models.py --group mlp_arch
$PY scripts/train_flow_models.py --group secondary   # UNSW-NB15, TON_IoT
$PY scripts/train_generative.py                      # VAE, zero-day, cWGAN-GP, augmentation (needs runs/mlp)
$PY scripts/train_sequence_models.py                 # sequence models, LSTM-AE, VAE windows (needs runs/mlp, vae)
$PY scripts/run_explainability.py                    # needs runs/mlp, runs/cnn1d, seq_runs/lstm
$PY scripts/run_robustness.py
$PY scripts/build_reports.py
$PY -m pytest
