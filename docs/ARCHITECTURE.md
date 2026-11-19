# NEXUS-IDS architecture

## 1. System overview

```mermaid
flowchart LR
  subgraph Data["Data layer (src/nexus_ids/data)"]
    Z[CICIDS2017_improved.zip<br/>UNSW-NB15 / TON_IoT CSV] --> C[clean + relabel Attempted<br/>dedup flag, families]
    C --> S[temporal-block split<br/>60 s blocks, 14/3/3 cycle]
    S --> P[FlowPreprocessor<br/>fit on TRAIN only<br/>median-impute, signed log, z-score, one-hot]
  end
  subgraph Models["Model layer (src/nexus_ids/models)"]
    P --> MLP[Deep MLP]
    P --> CNN[1D CNN / ResNet1D / Inception1D]
    P --> VAE[VAE<br/>benign-only]
    P --> SEQ[sequence builder<br/>host windows T=32]
    SEQ --> LSTM[LSTM / GRU / RNN /<br/>BiLSTM / Transformer]
    SEQ --> LAE[LSTM-AE]
    P --> GAN[cond. WGAN-GP<br/>minority synthesis]
    P --> BL[LogReg / Random Forest]
  end
  subgraph Analysis["Analysis layer"]
    MLP & LSTM --> F[fusion<br/>mean of probabilities]
    VAE --> A[anomaly flag<br/>val-calibrated threshold]
    F & A --> E[events<br/>src,dst,class,gap ≤60 s]
    E --> I[incidents<br/>union-find over host links<br/>PIVOT / SAME_SOURCE / SAME_TARGET]
    I --> T[ATT&CK mapping<br/>+ kill-chain order]
    F --> X[Integrated Gradients<br/>SHAP, permutation]
  end
  subgraph UI["Presentation"]
    CLI[nexus-ids CLI]
    ST[Streamlit dashboard<br/>8 views]
  end
  T & X & A --> ST
  T --> CLI
```

## 2. Data-processing pipeline

```mermaid
flowchart TD
  R[5 daily CSVs, 2,099,976 flows] --> L[Attempted → BENIGN 11,979]
  L --> PR[drop protocol 0: 1,510]
  PR --> INF[inf rates → 0: 5 rows]
  INF --> FAM[fine label → 9 families]
  FAM --> SORT[sort by timestamp]
  SORT --> DUP[is_dup flag: 384,682]
  DUP --> SPL[split column + split_random column]
  SPL --> PQ[(cicids2017_flows.parquet)]
  PQ -->|unique rows| FLOW[flow tensors X: N×84]
  PQ -->|all rows, chronological| SEQW[windows: N×32×88 + mask]
```

## 3. Model architectures

| Model | Layers | Params | Input |
|---|---|---:|---|
| Deep MLP | 84 → [Linear 256 · BN · ReLU · Drop 0.2] → [128 …] → [64 …] → 9 | ~66 k | (B, 84) |
| 1D CNN | Conv1d(1→32, k5)·BN·ReLU → MaxPool2 → Conv1d(32→64, k3)·BN·ReLU → [max ‖ mean] → Drop → Linear 128→64 → 9 | ~16 k | (B, 1, 84) |
| ResNet1D | stem Conv(1→32,k5) → 3 × residual blocks (Conv-BN-ReLU-Conv-BN + identity) → [max ‖ mean] → 9 | ~31 k | (B, 1, 84) |
| Inception1D | 2 × inception modules (1, 3, 5, pool branches, 16 ch each) → [max ‖ mean] → 9 | ~6 k | (B, 1, 84) |
| LSTM tagger | Linear 88→128 · ReLU → 2-layer LSTM(128) → per-step head (9) + attention-pooled window head (9) | ~0.3 M | (B, 32, 88) + mask |
| Transformer | Linear 88→128 + sinusoidal PE → 2 × pre-norm encoder layer (4 heads, FF 512, causal mask) → heads | ~0.4 M | (B, 32, 88) |
| VAE | 84 → 128 → 64 → (μ, log σ²) ∈ ℝ⁸ → 64 → 128 → 84 | ~32 k | (B, 84) |
| cWGAN-GP | G: [z 32 ‖ onehot 9] → 256 → 256 → 84; D: [x ‖ onehot] → 256 → 256 → 1 | ~0.1 M each | |
| LSTM-AE | LSTM enc(88→128) → z 32 → repeat → LSTM dec(128) → Linear 88 | ~0.2 M | (B, 32, 88) |
Exact parameter counts are recorded in each run's `runtime.json`.

## 4. Training workflow

```mermaid
sequenceDiagram
  participant S as script (scripts/train_*.py)
  participant R as runner (training/flow_runs.py)
  participant E as engine (training/engine.py)
  participant FS as artifacts/<ds>/runs/<run>
  S->>R: FlowRun(name, model, kwargs)
  R->>FS: metrics_test.json exists? → skip
  R->>E: train_flow_classifier(...)
  loop epochs
    E->>E: mini-batch AdamW / SGD (MPS)
    E->>E: validate (macro-F1), LR on plateau
    E->>FS: last.pt (always), best.pt (if improved)
  end
  E-->>R: best weights
  R->>FS: metrics_val/test.json, *_proba.npy, runtime.json (CPU+MPS throughput, latency, memory)
```
Interrupted runs resume from `last.pt`. Seeds: 42 for data and model, 0 for fundamentals and robustness. Device: MPS with CPU fallback (`PYTORCH_ENABLE_MPS_FALLBACK=1`).

## 5. Inference workflow (`inference/service.py`)

```mermaid
flowchart LR
  IN[CSV / parquet<br/>raw CIC header or cleaned] --> N[normalise columns<br/>keep TCP/UDP/ICMP]
  N --> X[preprocessor.transform<br/>saved JSON]
  X --> FM[flow model<br/>P_flow]
  X --> V[VAE recon error → flag]
  N --> SS[sessions per Src IP<br/>gap 120 s] --> W[windows T=32<br/>+ relational feats] --> LS[LSTM → P_seq per flow]
  FM & LS --> FU["P = (P_flow + P_seq)/2"]
  FU & V --> SEV[severity + ATT&CK]
  SEV --> EV[events] --> INC[incidents]
  INC --> OUT[predictions.csv · events.csv · incidents.json · summary.json]
```

## 6. Attack-sequence analysis and event correlation

```mermaid
flowchart TD
  F[scored flows] -->|pred ≠ BENIGN or anomaly| SUS[suspicious flows]
  SUS -->|same src,dst,class; gap ≤ 60 s| EV[events:<br/>n_flows, distinct ports, rate,<br/>bytes, mean conf, max anomaly,<br/>pattern, severity, ATT&CK]
  EV -->|within 30 min AND| L1{shared host?}
  L1 -->|dst_i == src_j| PIV[PIVOT]
  L1 -->|src_i == src_j| SS[SAME_SOURCE]
  L1 -->|dst_i == dst_j| ST[SAME_TARGET]
  PIV & SS & ST --> UF[union-find → incidents]
  UF --> AS{≥2 tactics AND<br/>PIVOT or SAME_SOURCE?}
  AS -->|yes| MS[multi-stage — inferred]
  AS -->|no| SG[single-stage]
```
Observed facts (IP equality, time order) are separated from inferences (causality between events). Every incident carries `rationale` and `evidence_note`.

## 7. Dashboard architecture

```mermaid
flowchart LR
  H[app/Home.py<br/>st.navigation] --> D[Intrusion Detection<br/>source · model · run]
  D -->|st.session_state.result| O[Overview] & TR[Traffic] & SQ[Attack Sequences] & AN[Anomaly] & EX[Explainability] & TI[Threat Intel]
  ML[Model Lab] -->|reads| RES[(reports/results, experiments/*.json, artifacts/*/runs)]
  D -->|st.cache_resource| AZ[NexusAnalyzer<br/>checkpoints loaded once]
```
The dashboard never shows hard-coded detections. Every number comes either from `NexusAnalyzer.analyze()` on the loaded data or from saved evaluation files.

## 8. Module map

| Package | Responsibility |
|---|---|
| `nexus_ids.data` | ingestion (`cicids2017.py`, `secondary.py`), preprocessing (`preprocess.py`), splits (`split.py`), cached tensors (`dataset.py`) |
| `nexus_ids.fundamentals` | NumPy neurons, MLP, optimizers, gradient check, learning rules, energy models, tensor sandbox |
| `nexus_ids.models` | PyTorch flow models, sequence models, generative models, baselines |
| `nexus_ids.training` | training loops (`engine.py`), experiment definitions (`flow_runs.py`) |
| `nexus_ids.sequences` | session/window construction, relational features, sequence data assembly |
| `nexus_ids.generative` | synthetic-data quality metrics |
| `nexus_ids.evaluation` | metrics, operating points, runtime/memory probes, segmentation / instance / detection metrics |
| `nexus_ids.correlation` | events, incidents, multi-stage assessment |
| `nexus_ids.threat_intel` | ATT&CK mapping table with certainty and rationale |
| `nexus_ids.explainability` | Integrated Gradients, permutation importance, sequence saliency, anomaly explanations |
| `nexus_ids.inference` | `NexusAnalyzer` end-to-end service |
| `nexus_ids.cli` | command-line entry point |
| `app/` | Streamlit dashboard |
