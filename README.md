# NEXUS-IDS

**Network Intelligence, Threat Understanding and eXplainable Unified Security Intrusion Detection System.**
A deep-learning network intrusion detector and attack-sequence analyzer (Deep Learning PBL, Project 15).

NEXUS-IDS classifies network flows into attack families, flags traffic that looks unlike anything benign it has seen, links isolated alerts into host-centred incidents (including multi-stage ones), maps them to MITRE ATT&CK with stated certainty, and explains every decision. It runs **offline on a laptop** (Apple M4 Pro, PyTorch MPS) through a CLI and an eight-view Streamlit dashboard.

> All numbers below come from saved evaluation files (`reports/results/RESULTS.md`). Negative results are reported too.

## Headline results (CIC-IDS2017 improved release, temporal-block test split)
| | Result |
|---|---|
| Deployed fusion: 1D CNN + causal LSTM, all 312,267 test flows | **macro-F1 0.969**, FPR 0.05 %, segmentation mIoU 0.947 |
| 1D CNN alone (274,796 unique flows) | macro-F1 0.853 (0.860 ± 0.020 over 4 seeds); 0.991 on the 6 classes with ≥ 50 test flows; DR 99.91 % at the validation-calibrated 0.1 % FPR budget |
| Random-forest baseline | macro-F1 0.964 (0.946 ± 0.021): the strongest *flow-only* model |
| Benign-only VAE (unsupervised) | AUROC 0.985; calibrated test FPR 0.96 %; detects 76 % of an **unseen** PortScan family vs 1.4 % for the supervised MLP |
| cWGAN-GP augmentation | +0.114 macro-F1, but random oversampling gives +0.112: the synthetic data is unrealistic (negative result) |
| LSTM autoencoder for anomalous windows | failed (AUROC 0.37); mean flow-VAE score per window works (AUROC 0.989) |
| Throughput (idle M4 Pro) | CNN 799k flows/s on MPS; full analyzer 87k–173k flows/s on MPS, ≈ 15k on CPU |
| Tests | 58/58 pass (gradient checks, leakage, sequences, metrics, end to end, acceptance R1–R11) |

## Quick start
```bash
git clone https://github.com/Aaryan-cryto/nexus-ids.git && cd nexus-ids
uv venv --python 3.13 .venv && source .venv/bin/activate   # or python3 -m venv .venv
uv pip install -e ".[dev]"
nexus-ids status                         # trained checkpoints ship with the repo
nexus-ids app                            # dashboard at http://localhost:8501
```
To analyse data or reproduce experiments, download the datasets ([data/README.md](data/README.md)), then:
```bash
nexus-ids prepare && python scripts/make_demo_samples.py
nexus-ids analyze data/demo/thursday_afternoon_infiltration_then_internal_scan.parquet -o outputs/thu
bash scripts/run_all.sh                  # every experiment, in dependency order (finished runs are skipped)
pytest                                   # or: mvn test
```
Maven lifecycle (the PBL asks for a Maven/Gradle/CMake build): `mvn validate`, `mvn test`, `mvn exec:exec@train-flow`, `mvn exec:exec@reports`, `mvn exec:exec@app` (see [pom.xml](pom.xml)).

## What is inside
| Area | Where |
|---|---|
| Leakage-safe data pipeline (Attempted relabel, dedup, temporal-block split, train-only preprocessing) | `src/nexus_ids/data/` |
| From-scratch fundamentals: neurons, NumPy MLP with hand-written backprop, optimizers, gradient check, Hebb/Oja/competitive/perceptron, RBM/Hopfield, tensor sandbox | `src/nexus_ids/fundamentals/`, `scripts/run_fundamentals.py` |
| Flow models: deep MLP, 1D CNN, ResNet1D, Inception1D, focal loss, LR/RF baselines | `src/nexus_ids/models/flow_models.py`, `scripts/train_flow_models.py` |
| Sequence models over chronological host windows: LSTM, GRU, deep RNN, BiLSTM, causal Transformer, LSTM-AE | `src/nexus_ids/models/sequence_models.py`, `src/nexus_ids/sequences/` |
| Generative: VAE anomaly detector + latent space, conditional WGAN-GP + quality metrics | `src/nexus_ids/models/generative.py`, `src/nexus_ids/generative/` |
| Correlation (events → incidents, multi-stage inference) and ATT&CK mapping | `src/nexus_ids/correlation/`, `src/nexus_ids/threat_intel/` |
| Explainability: Integrated Gradients, SHAP, permutation importance, sequence saliency | `src/nexus_ids/explainability/` |
| Evaluation: metrics, operating points, 1-D segmentation/detection, runtime | `src/nexus_ids/evaluation/` |
| End-to-end analyzer, CLI, dashboard | `src/nexus_ids/inference/`, `src/nexus_ids/cli.py`, `app/` |
| Checkpoints, preprocessors, metrics | `artifacts/` |
| Results tables and figures | `reports/results/`, `reports/figures/`, `experiments/` |

## Documentation
[Run in Antigravity / VS Code](docs/RUN_IN_ANTIGRAVITY.md) · [Technical report](docs/TECHNICAL_REPORT.md) · [Requirement traceability](docs/REQUIREMENTS_TRACEABILITY.md) · [Use case and acceptance tests](docs/USE_CASE_REQUIREMENTS.md) · [Dataset card](docs/DATASET_CARD.md) · [Model card](docs/MODEL_CARD.md) · [Architecture](docs/ARCHITECTURE.md) · [Mathematics ↔ code](docs/MATH.md) · [User guide](docs/USER_GUIDE.md) · [Viva guide](docs/VIVA_GUIDE.md) · [Demo video script](docs/DEMO_VIDEO_SCRIPT.md) · [Final presentation (.pptx)](docs/presentation/NEXUS-IDS_final_presentation.pptx)

## Data and attribution
Datasets are not redistributed. Please cite: Sharafaldin et al. (ICISSP 2018) and Liu et al. (IEEE CNS 2022) for CIC-IDS2017 (improved); Moustafa & Slay (MilCIS 2015) for UNSW-NB15; Moustafa (2021) and the other papers listed on the TON_IoT page. No code was copied from the reference repositories. Ideas adopted, with credit: from the MIT-licensed [hugo-kte/flowguard-nids](https://github.com/hugo-kte/flowguard-nids) project, the improved CIC-IDS2017 release, Attempted relabelling, deduplication, FPR-budget operating points and leave-one-family-out evaluation; from [Ic3-r/31261-ml-intrusion-detection](https://github.com/Ic3-r/31261-ml-intrusion-detection), the signed-log feature transform idea.

## Scope and limitations
Offline analysis only (no live capture). The models were trained on a single 2017 lab network, so retrain before deploying elsewhere. Three classes have ≤ 15 test flows. Robustness to feature-space evasion is poor. Full list: [model card](docs/MODEL_CARD.md) and report §25.

MIT licence for the code (see `pyproject.toml`).
