# NEXUS-IDS: Network Intelligence, Threat Understanding and eXplainable Unified Security Intrusion Detection System

*Deep-learning network intrusion detection and attack-sequence analysis. PBL Project 15 technical report.*

> Every number in this report was produced by the code in this repository and is stored in a result file named next to it (mostly `reports/results/RESULTS.md`, `experiments/*/results.json`, `artifacts/*/runs/*/metrics_*.json`). Where an experiment failed or was negative, it is reported as such.

---

## 1. Abstract
NEXUS-IDS detects and explains network intrusions from flow records, and links isolated alerts into host-centred, time-ordered incidents. It uses the improved CIC-IDS2017 release (2.1 M flows). After removing 384,682 exact duplicates and all identifier fields, the data is split by contiguous time blocks so that no minute of traffic and no sequence window straddles train and test. Deep MLP and 1-D CNN classifiers (with ResNet- and Inception-style variants) are compared against logistic regression and random forest baselines, with ablations covering class balancing, preprocessing, optimisers, architecture, feature order and feature selection. Seed variance is reported because three of the nine classes have fewer than 20 test flows. Causal LSTM, GRU, deep tanh-RNN, BiLSTM and Transformer models read 32-flow chronological host windows and label every flow, which gives classification, 1-D segmentation (mIoU) and episode detection (temporal-IoU F1). A benign-only VAE provides unsupervised detection with a validation-calibrated 1 % false-positive budget, and a leave-one-family-out study measures what it adds on unseen attack families. A conditional WGAN-GP is evaluated as a minority-class generator, with quality metrics kept separate from its downstream effect and random oversampling as a control. A correlation engine groups detections into events and incidents, flags multi-stage incidents as *inferred*, and attaches MITRE ATT&CK techniques with certainty levels. Integrated Gradients, SHAP and permutation importance explain decisions. The whole system runs offline on an Apple M4 Pro through a CLI and an eight-view Streamlit dashboard. Headline results are in §23.

## 2. Introduction
Intrusion detection systems (IDSs) watch network traffic for malicious activity. Signature IDSs (Snort, Suricata) match known patterns: they are precise but blind to variants and new tools. Learning-based IDSs generalise from labelled or normal traffic, but the literature often reports near-perfect accuracy that does not survive realistic evaluation: duplicated flows leaking across splits, identifiers that memorise a lab topology, labelling errors in the benchmark itself, and accuracy figures that hide minority classes (Engelen et al. 2021; Liu et al. 2022; Gamage & Samarabandu 2020). Separately, an attack is rarely one flow: a reconnaissance scan, an exploit and a command-and-control channel are separate steps, and SOC analysts need these steps connected (Navarro et al. 2018; Kotenko et al. 2022).

## 3. Problem definition
Given a stream of bidirectional flow records (CICFlowMeter features plus identifiers and timestamps):
1. **Flow classification:** assign each flow to BENIGN or one of eight attack families.
2. **Sequence analysis:** for each host's chronological flow sequence, label every flow using its temporal context, and decide whether a window contains an attack.
3. **Anomaly detection:** score how unlike benign training traffic a flow (or window) is, without attack labels.
4. **Correlation:** aggregate suspicious flows into events and events into incidents, and decide whether an incident is plausibly multi-stage.
5. **Explanation:** give per-alert reasons and ATT&CK context.
Constraints: offline batch analysis, a laptop with Apple silicon, no payload, no identifiers as model inputs, honest reporting under extreme class imbalance.

## 4. Motivation
A SOC can store flow telemetry where it cannot store payload. A detector that names the attack family, flags novel behaviour, groups thousands of flows into a handful of incidents, and explains each one shortens triage. The academic motivation is to show where deep learning actually adds value over strong classical baselines (sequence context, unsupervised density modelling, differentiable explanations) instead of assuming it always does.

## 5. Objectives
O1 Leakage-safe data pipeline with documented provenance (PBL item 2) · O2 From-scratch fundamentals module (items 3–6) · O3 Deep MLP and 1-D CNN flow classifiers, benchmarked and ablated (items 5, 7, 8) · O4 Recurrent and Transformer sequence models over real host windows (item 9) · O5 VAE and GAN with defined, measured purposes (item 9) · O6 Correlation, ATT&CK mapping and explanations (items 7, 10) · O7 Integrated, reproducible, tested product with CLI and GUI (item 10, Expected Product) · O8 Complete documentation (Expected Product).

## 6. PBL statement and requirement traceability
The full matrix (requirement → implementation → experiment → test → status) is in [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md). Two items need interpretation and are justified here:
* **Item 8 (R-CNN / YOLO / RetinaNet / ResNet / GoogLeNet):** these are computer-vision architectures. ResNet and GoogLeNet transfer directly as 1-D residual and inception networks over the feature axis. RetinaNet's transferable contribution is the focal loss for extreme foreground/background imbalance, which maps to attack/benign. Region-proposal detectors (R-CNN family, YOLO) need spatial objects in images and have no meaningful network-flow counterpart. Instead we transferred the *tasks*: semantic segmentation means labelling every flow of a host timeline, instance analysis means grouping consecutive same-class flows into episodes, and detection means matching episodes at temporal IoU ≥ 0.5 (§14).
* **"Vision pipeline based on deep MLP and 1D CNN":** interpreted as the main flow-classification pipeline (preprocessing → MLP/CNN → inference → visualisation). The 2-D and 3-D convolution visualisations use real host windows (time × feature) and stacks of windows.

## 7. Literature review
*Depth: abstracts and publisher metadata (full texts were not machine-accessible; see [RESOURCE_INVENTORY.md](RESOURCE_INVENTORY.md)).*
* **Gamage & Samarabandu (2020), JNCA 169:102767.** A taxonomy of deep-learning NIDS and a controlled comparison of feed-forward networks, autoencoders, DBNs and LSTMs on KDD99, NSL-KDD, CIC-IDS2017 and CIC-IDS2018. Deep feed-forward networks gave the best accuracy/F1/time balance, and semi-supervised AE/DBN did not beat supervised FFNN. *Implication:* the deep MLP is our primary flow model, and the VAE is positioned as a complement for unseen attacks, not a replacement.
* **Sun et al. (2020), DL-IDS, SCN 2020:8890306.** CNN + LSTM extract "spatial and temporal" features on CIC-IDS2017, with category-weight optimisation against imbalance; 98.67 % accuracy. *Implication:* class weighting (we use √-inverse, ablated against none, 1/n and focal), and reporting macro-F1 because accuracy hides minority classes.
* **Halbouni et al. (2022), IEEE Access 10:99837.** A CNN-LSTM with batch norm and dropout, evaluated on CIC-IDS2017, UNSW-NB15 and WSN-DS, reporting DR and false-alarm rate. *Implication:* BN/dropout (ablated) and multi-dataset evaluation (CIC + UNSW-NB15 + TON_IoT).
* **Hnamte et al. (2023), IEEE Access 11:37131.** A two-stage LSTM + autoencoder on CIC-IDS2017 and CSE-CIC-IDS2018. *Implication:* an LSTM autoencoder for anomalous-window detection (§16, §23).
* **Zhou et al. (2021), C&S 105:102203.** A seq2seq LSTM encoder-decoder maps alert sequences to attack-stage sequences, beating HMMs on long stage dependencies. *Implication:* our per-step (sequence-to-sequence-style) tagging head, and stage reasoning over ATT&CK tactics.
* **Navarro, Deruyver & Parrend (2018), C&S 76:214.** A survey of 119 multi-step attack detection methods; methods should reveal attack *structure and links between steps*, not just symptoms. *Implication:* explicit event links (PIVOT / SAME_SOURCE / SAME_TARGET) and the distinction between observed and inferred.
* **Kotenko, Gaifulina & Zelichenok (2022), IEEE Access 10:43387.** A systematic review of security-event correlation (127 papers): aggregation to reduce volume, similarity- and scenario-based correlation, evaluation datasets. *Implication:* the flows → events → incidents design.
* **Engelen et al. (2021); Liu et al. (2022).** CIC-IDS2017 contains flow-meter and labelling errors. The improved release fixes them, publishes the labelling logic, and introduces "Attempted" labels. *Implication:* the data source and cleaning rules.

## 8. Related-work comparison (systems we inspected)
| System | Data / split | Models | Sequence modelling | Correlation / ATT&CK | Honest-evaluation features |
|---|---|---|---|---|---|
| FlowGuard (hugo-kte) | improved CIC-IDS2017, random stratified, dedup | GB, RF, AE, IF | – | ATT&CK tags per alert | dedup, Attempted relabel, FPR-budget thresholds, LOFO zero-day |
| CyberNeural-IDS | NSL-KDD | "CNN+LSTM", AE (Keras) | sequence length 1 (no real context) | severity only | – |
| Ic3-r 31261 | NSL-KDD, UNSW-NB15, CIC-IDS2017, random split | DT, RF, CNN, LSTM | windows of 10 consecutive records (no host grouping) | – | macro-F1, honest that trees win |
| utsavgangadiya NIDS | CIC-IDS2017 sample, random split | LR, DT, RF, XGBoost | – | – | encoder/schema checks |
| ThreatNet (dev-rehaann) | CIC-IDS2017 | RF, XGB, LSTM | not host-grouped | alerts DB | – |
| **NEXUS-IDS** | improved CIC-IDS2017 (temporal-block split, dedup), UNSW-NB15, TON_IoT | LR, RF, deep MLP, 1D CNN, ResNet1D, Inception1D, focal | **host-grouped chronological windows**, causal LSTM / GRU / RNN / Transformer, BiLSTM (offline) | **events → incidents with link rationale, multi-stage (inferred), ATT&CK with certainty** | dedup, identifier exclusion, temporal split, val-calibrated operating points, seed variance, LOFO zero-day, GAN-vs-oversampling control |

## 9. Dataset analysis
Summarised from [DATASET_CARD.md](DATASET_CARD.md):
* CIC-IDS2017 (improved): 2,099,976 flows, 81 numeric features, 0 missing values, 10 infinite values. After cleaning there are 2,098,466 rows in 9 families, and the unique-row imbalance between BENIGN and Heartbleed is 130,134 : 1. 97 % of PortScan rows are exact duplicates. Identifier probe: Dst IP alone separates attack from benign with 99.27 % accuracy.
* UNSW-NB15: official 175,341 / 82,332 partition, 10 classes, 67,601 duplicate rows in train, 8,421 test rows identical to a training row, no timestamps in the partition files.
* TON_IoT network: 211,043 rows; 93,670 remain after deduplicating over model-input columns (ransomware falls from 20,000 to 260), with no timestamps.
Figures: `reports/figures/data/cicids2017_distribution.png`, `cicids2017_timeline.png`.

## 10. System architecture
See [ARCHITECTURE.md](ARCHITECTURE.md) for the system, data, model, training, inference, correlation and dashboard diagrams, and the module map. The code is organised as `src/nexus_ids/{data, fundamentals, models, training, sequences, generative, evaluation, correlation, threat_intel, explainability, inference}` plus `app/`, `scripts/`, `tests/`, `configs/`.

## 11. Data preprocessing methodology
1. **Label hygiene:** 11,979 "Attempted" flows → BENIGN (authors' guidance), flagged; fine labels → 9 families; "Infiltration – Portscan" → PortScan (it is behaviourally a scan; the multi-step link is recovered by correlation, not by a label).
2. **Cleaning:** drop protocol 0 (1,510 rows); infinite rates of zero-duration flows → 0; keep 16-bit-wrapped negative header lengths (the signed log handles sign).
3. **Deduplication:** chronological first occurrence kept for flow-level models; the full stream is kept for sequences, where repeated attempts *are* evidence.
4. **Split:** 60-s blocks, cycle 14/3/3 → train/val/test; every family present in every split.
5. **Train-only fitting:** median imputation, constant-column removal (1 column), signed log $\mathrm{sign}(x)\log(1+|x|)$, z-score, clip ±10, protocol one-hot → 84 inputs. The fitted state is stored as JSON.
6. **Training-set capping:** BENIGN capped at 400k in training only; validation and test keep the natural mix.
7. **Sequences:** group by Src IP, sort by time, break sessions on host / split change or a > 120 s gap; windows of 32 (train stride 16 with 35 % of all-benign windows kept; eval stride 32, every flow scored once); four relational features standardised on train.
8. **Secondary datasets:** separate preprocessors; UNSW official test untouched; TON stratified random split after deduplication.

## 12. Mathematical foundations
Covered with code pointers in [MATH.md](MATH.md): tensors and broadcasting, SVD, gradient checking, neurons and activations, forward and backward passes including batch norm, optimisers, initialisation, weighted and focal losses, convolution (1/2/3-D), RNN/LSTM/GRU equations with masking, attention, VAE ELBO and re-parameterisation, WGAN-GP, Hebb/Oja/competitive/perceptron/LMS, RBM/Hopfield energies, metrics, and Integrated Gradients.

## 13. Deep MLP methodology
Architecture: input 84 → [Linear → BatchNorm → ReLU → Dropout 0.2] × 3 (256, 128, 64) → Linear 9. Loss: √-inverse class-weighted cross-entropy. Optimiser: AdamW (lr 2e-3, weight decay 1e-5, batch 2048), gradient-norm clipping 5, ReduceLROnPlateau. Model selection: **minimum validation objective** (the class-weighted loss). Validation macro-F1 was tried first and rejected because with 2 Heartbleed and 8 Infiltration validation flows it jumps by about 0.1 per prediction and selected under-trained epochs. Early stopping with patience 6, at most 30 epochs. The architecture is justified experimentally by the `mlp_arch` group (depth 1/2/3/4/6, widths, BN on/off, dropout on/off, ReLU/tanh/sigmoid) and the ablation group (class weighting, focal loss, optimiser, log transform, feature selection), all under identical training rules (§24).

## 14. 1D CNN methodology and the vision-model candidates
Input $(B,1,84)$. Conv1d(1→32, k=5)·BN·ReLU → MaxPool(2) → Conv1d(32→64, k=3)·BN·ReLU → concatenated global max- and mean-pool (128) → Dropout → Linear 64 → Linear 9. **Caveat:** the convolution runs over the *feature index*, which is not time. Local filters can only exploit structure if neighbouring columns are related. CICFlowMeter's column order groups related statistics (forward packet-length min/max/mean/std; IAT statistics; flag counts), and we test this assumption directly with a randomly permuted column order (`cnn1d_permuted_features`) and with kernel-size variants (3/3, 5/3, 9/5). ResNet1D (3 residual blocks) and Inception1D (2 modules with 1/3/5 kernels and a pooling branch) are the adapted ResNet and GoogLeNet candidates. RetinaNet's focal loss is evaluated on the MLP (`mlp_focal`). For segmentation and detection (item 8), every sequence model's per-step output is scored by (a) per-class IoU and mIoU over all test flows, and (b) instance F1: maximal runs of identical non-benign labels inside a session are *episodes*, and a predicted episode is a true positive if its temporal IoU with an unmatched ground-truth episode of the same class is ≥ 0.5 (also reported at 0.3).

## 15. LSTM methodology
Model: Linear 88→128 · ReLU → 2-layer unidirectional LSTM(128, dropout 0.2) → (a) per-step linear head (9 classes), (b) additive-attention pooling → window head. Loss: class-weighted window CE + masked mean per-step CE. Padding is handled by `pack_padded_sequence`, attention masking and loss masking. Comparisons: stacked tanh-RNN ("deep RNN"), GRU, BiLSTM (offline only, sees the future), causal Transformer (2 pre-norm layers, 4 heads, sinusoidal positions), and an LSTM without the four relational features. Selection: validation step-level macro-F1 over classes with ≥ 50 validation flows. The class-weighted validation log-loss was tried first and rejected because a handful of confidently wrong rare-class windows dominated it and it selected epoch 0. **Label limitation:** window labels are derived from flow labels, and no campaign-level ground truth exists apart from the documented Thursday infiltration → internal scan.

## 16. VAE / GAN methodology
* **VAE (anomaly detector, and generator of benign traffic):** encoder 84→128→64→(μ, log σ²) ∈ ℝ⁸, mirrored decoder, β = 0.5, trained on 300k benign training flows. Score: reconstruction MSE. Threshold: 99th percentile of benign *validation* scores (target FPR 1 %), fixed before test. Studies: per-class detection; **leave-one-family-out zero-day** (MLP retrained without PortScan, BruteForce, Botnet, WebAttack or DDoS, then tested on that family); hybrid alerting (MLP OR VAE); a 2-D VAE for direct latent visualisation; generator quality of decoded prior samples. Windows: LSTM autoencoder (benign windows) and window aggregation of flow VAE scores (max, mean).
* **Conditional WGAN-GP (minority generator):** G: [z ∈ ℝ³² ‖ one-hot] → 256 → 256 → 84; critic likewise to 1; gradient penalty λ = 10, n_critic = 5, Adam(1e-4, β = (0.5, 0.9)), 3,000 generator steps, class-balanced sampling. Synthesis is limited to classes with 50 ≤ n_train < 20,000 (PortScan, BruteForce, WebAttack, Botnet). Infiltration (21) and Heartbleed (8) are excluded because a distribution cannot be learned from that few points. **Quality** (separate from classification): marginal W1 vs a real-vs-real floor, correlation gap, C2ST AUROC, k-NN coverage and precision, memorisation distance, label validity (RF trained on real data), physical validity after inverse transform. **Downstream:** MLP trained on real + 5,000 synthetic flows per class, compared with real + 5,000 *randomly oversampled* real flows per class, both evaluated on the 100 % real test split.

## 17. Intrusion detection methodology (integrated product)
`NexusAnalyzer` loads the preprocessor, the selected flow model (chosen on validation, `configs/deployment.yaml`), the LSTM, and the VAE with its threshold. For each input it computes flow probabilities, sequence probabilities (if identifiers and timestamps exist), fused probabilities (their mean), an anomaly score and flag, a severity (class base severity, downgraded when confidence < 0.6), and ATT&CK candidates.

## 18. Sequence analysis methodology
§11.7 and §15. At inference, sessions are rebuilt per source host and windows are scored with the causal LSTM, so every flow receives a context-aware prediction that the dashboard compares with the flow-only prediction.

## 19. Event correlation methodology
Suspicious flows (predicted attack, or VAE-flagged) are merged into **events** keyed by (src, dst, label) with gaps ≤ 60 s. Each event carries its counts, distinct ports, rate, bytes, mean confidence, maximum anomaly score, severity, behavioural pattern ("port fan-out", "repeated connections", "high rate") and ATT&CK technique. **Incidents** are built from classified events by union-find over links within 30 minutes: PIVOT (an earlier event's target is a later event's source), SAME_SOURCE or SAME_TARGET. **Anomaly-only events are leads:** they attach to the first classified event that shares a host but never merge two incidents. Without this rule, benign-looking anomalies chained unrelated internal hosts into one 104-event incident in the first version. An incident is "multi-stage (inferred)" when it contains at least two distinct ATT&CK tactics *and* a PIVOT or SAME_SOURCE link, and `kill_chain_progression` records whether the tactics appear in kill-chain order. Every incident states its link counts and the note "host identity and ordering are observed; causal links between events are inferred". CIC-IDS2017 caveat: all external attackers appear as the NAT address 172.16.0.1.

## 20. Explainability methodology
Per alert: Integrated Gradients against the median benign training flow (48 steps; completeness unit-tested), class probabilities, and the VAE's per-feature reconstruction error. Global: permutation importance (macro-F1 drop on a class-stratified test sample), SHAP GradientExplainer (300 benign background flows, 400 attack flows) as an independent check, and per-class top IG features. Sequences: attention weights and gradient × input saliency per time step. CNN: learned kernels and feature maps.

## 21. Experimental setup
* **Hardware and software:** Apple M4 Pro (12 CPU cores, 24 GB unified memory), macOS 26; Python 3.13.7, PyTorch 2.15.0 (MPS backend with CPU fallback), scikit-learn 1.9.1, pandas 3.1.1, SHAP 0.54.1, Streamlit 1.67.0.
* **Seeds:** 42 (data and models); 0 (fundamentals, robustness); seeds 1, 2, 3 for the variance study.
* **Splits:** CIC-IDS2017 temporal blocks (see §11). UNSW-NB15: official partition (val = 15 % of the official train). TON_IoT: stratified 70/15/15 after deduplication.
* **Flow training:** AdamW, lr 2e-3, batch 2048, ≤ 30 epochs, patience 6 on the validation objective, ReduceLROnPlateau(0.5, 2), clip 5. Baselines: LogisticRegression(class_weight=balanced), RandomForest(150 trees, balanced_subsample).
* **Sequence training:** AdamW, lr 1e-3, batch 128, ≤ 20 epochs, patience 6.
* **Generative:** VAE ≤ 30 epochs (patience 5); cWGAN-GP 3,000 generator steps.
* **Configs:** `configs/default.yaml`; deployed choices in `configs/deployment.yaml`. Full reproduction: `scripts/run_all.sh`.
* **Training parallelism:** three training chains shared the GPU, so the training times in `runtime.json` are inflated. Throughput and latency figures come from a separate benchmark on an idle machine (§23.6).

## 22. Evaluation metrics
Accuracy; macro-, weighted- and per-class precision/recall/F1; **macro-F1 over classes with ≥ 50 test flows** (stable companion metric); confusion matrices; one-vs-rest macro AUROC and PR-AUC; attack-vs-benign AUROC and PR-AUC; FPR, FNR and detection rate at the arg-max decision and at **thresholds calibrated on validation** for 0.1 % and 1 % FPR budgets; segmentation per-class IoU and mIoU; episode precision/recall/F1 at temporal IoU 0.5 and 0.3; synthetic-data quality (§16); throughput (flows/s), single-flow latency p50/p95, parameters, model size, process RSS. Definitions are in [MATH.md §10](MATH.md).

## 23. Results and discussion
All tables: `reports/results/RESULTS.md` (generated). Figures: `reports/figures/**`.

### 23.1 Flow-level classification (CIC-IDS2017, 274,796 unique test flows, seed 42)
| Model | macro-F1 | macro-F1 (≥ 50) | weighted-F1 | attack AUROC | FPR | DR | DR / FPR @ val-calibrated 0.1 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.610 | 0.816 | 0.993 | 0.9995 | 1.13 % | 0.998 | 0.948 / 0.10 % |
| **Random forest** | **0.964** | **0.998** | 0.999 | 1.0000 | 0.003 % | 0.996 | 0.9999 / 0.10 % |
| Deep MLP | 0.766 | 0.980 | 0.999 | 1.0000 | 0.08 % | 0.9997 | 0.9997 / 0.10 % |
| **1D CNN (deployed)** | 0.853 | 0.991 | 0.999 | 1.0000 | 0.04 % | 0.997 | 0.9991 / 0.09 % |
| ResNet1D | 0.921 | 0.972 | 0.999 | 1.0000 | 0.11 % | 0.997 | 0.996 / 0.09 % |
| Inception1D | 0.772 | 0.986 | 0.998 | 0.9995 | 0.06 % | 0.993 | 0.994 / 0.11 % |
| MLP + focal loss | 0.804 | 0.973 | 0.999 | 1.0000 | 0.11 % | 0.9997 | 0.9997 / 0.10 % |

**Seed variance** (seeds 42, 1, 2, 3; mean ± sample std of 9-class macro-F1): RF 0.946 ± 0.021; 1D CNN 0.860 ± 0.020; ResNet1D 0.854 ± 0.080; MLP 0.760 ± 0.020. Over the six well-represented classes all four reach 0.976–0.998 with std ≤ 0.005.
**Discussion.** (1) Binary detection is essentially solved on this dataset by every non-linear model (AUROC ≥ 0.9995, test DR ≥ 99.4 % at the validation-calibrated 0.1 % FPR budget), which is consistent with Liu et al.'s observation that several attacks are separable by a handful of byte counts. (2) The challenge is the rare families. The 9-class macro-F1 is dominated by WebAttack (15 test flows), Infiltration (7) and Heartbleed (1), and varies by ±0.02–0.08 between seeds. (3) **The random forest is the best flow-only model**, in line with Gamage & Samarabandu's and the Ic3-r team's findings that tree ensembles are very strong on CICFlowMeter features. Among deep flow models, the CNNs beat the MLP on macro-F1. (4) Class weighting raises minority recall but costs rare-class precision: 63 DoS flows are predicted WebAttack by the MLP. The deployed model was therefore chosen on validation macro-F1 over 14 candidates, not on the test set.

### 23.2 Architecture justification and ablations (deep MLP unless noted; test macro-F1 / macro-F1 ≥ 50)
| Factor | Variants → result |
|---|---|
| Depth / width | 1×128: 0.825 / 0.981 · 2 (128-64): 0.755 / 0.982 · **3 (256-128-64): 0.766 / 0.980** · 4 (512-…-64): 0.790 / 0.984 · 6 (256-…-64): 0.704 / 0.983. Depth beyond 3 does not help; the differences are within seed noise. |
| Batch norm / dropout | no BN 0.726 / 0.980 · no dropout 0.840 / 0.993 |
| Activation | ReLU 0.766 · tanh 0.780 · sigmoid 0.813 (all ≥ 0.980 on ≥ 50-flow classes) |
| Class balancing | √-inverse 0.766 · none 0.764 (FPR 0.02 %) · 1/n 0.512 (FPR 3.0 %) · focal 0.804 · random oversampling 0.878 · GAN synthesis 0.880 |
| Preprocessing | without signed-log 0.748 / 0.970 (DR 0.994 vs 0.9997) |
| Split protocol | random split 0.739 (MLP), RF 0.954 vs temporal 0.964. After deduplication, random splitting no longer inflates scores |
| Optimiser (PyTorch, full scale) | AdamW 0.766 · SGD 0.740 · momentum 0.789 · Nesterov 0.796 |
| Feature selection | top-20 RF features 0.665 / 0.929. All features are needed for rare classes |
| CNN feature order / kernel | CICFlowMeter order 0.853 vs **permuted 0.752**; kernels 3/3 0.832, 5/3 0.853, 9/5 0.837 |
**Discussion.** The PBL asks for a justified architecture. On the stable metric (≥ 50 flows) every reasonable MLP lies in 0.980–0.993, so the 3-layer design is kept for capacity and speed, with no claim that it is optimal. The ablation that matters most is **rebalancing rare classes** (oversampling +0.11 macro-F1). The permutation result confirms that the 1D CNN exploits the semantic grouping of adjacent CICFlowMeter columns.

### 23.3 Sequence models, segmentation and detection (all 312,267 test flows)
| Model | step macro-F1 | ≥ 50 | FPR | mIoU | episode F1 @0.5 |
|---|---:|---:|---:|---:|---:|
| Deep MLP (flow only) | 0.773 | 0.990 | 0.33 % | 0.727 | 0.532 |
| 1D CNN (flow only) | 0.855 | 0.994 | 0.22 % | 0.802 | 0.691 |
| ResNet1D (flow only) | 0.934 | 0.992 | 0.29 % | 0.896 | 0.778 |
| LSTM (causal) | 0.772 | 0.993 | 0.08 % | 0.731 | 0.570 |
| GRU (causal) | 0.830 | 0.997 | 0.03 % | 0.799 | 0.724 |
| Deep RNN, tanh (causal) | 0.806 | 0.993 | 0.17 % | 0.768 | 0.529 |
| Transformer (causal) | 0.819 | 0.993 | 0.19 % | 0.798 | 0.667 |
| BiLSTM (offline) | 0.837 | 0.997 | 0.02 % | 0.813 | 0.722 |
| LSTM without relational features | 0.807 | 0.997 | 0.03 % | 0.771 | 0.704 |
| MLP + LSTM (mean of probabilities) | 0.951 | 0.997 | 0.16 % | 0.927 | 0.859 |
| **1D CNN + LSTM (deployed)** | **0.969** | 0.997 | **0.05 %** | **0.947** | 0.830 |
| ResNet1D + LSTM | 0.970 | 0.999 | 0.04 % | 0.950 | 0.907 |
| 1D CNN + GRU | 0.976 | 0.998 | 0.03 % | 0.958 | 0.892 |
**Discussion.** Sequence models alone are *not* better than flow models on macro-F1, but most of them cut false positives by a factor of about 2–10 (context tells a benign burst from a scan). Flow and sequence models make different errors, so **averaging their probabilities beats every single model on macro-F1, mIoU and episode F1** (the GRU alone keeps a slightly lower FPR): CNN + LSTM moves 9-class macro-F1 from 0.855 to 0.969 and segmentation mIoU from 0.80 to 0.95. This is the clearest evidence in the project that deep sequence modelling adds value beyond per-flow classification, and why the product fuses them. Removing the four relational features did not hurt the LSTM (0.807 vs 0.772, within run-to-run noise), so the recurrent state recovers most of that information from the flow features themselves. The causal Transformer was not better than the recurrent models at T = 32.

### 23.4 Anomaly detection and zero-day
* **VAE (flow):** test AUROC 0.985. At the validation-calibrated 1 % threshold, test **FPR 0.96 %** (the calibration held) and DR 46.7 %. Per family: DDoS 100 %, Heartbleed 1/1, Infiltration 86 %, PortScan 76 %, WebAttack 73 %, DoS 23 %, Botnet 4.8 %, BruteForce 3.6 %.
* **Zero-day (leave one family out):** supervised MLP → VAE → either: PortScan 1.4 % → 76 % → 77 %; DDoS 40 % → 100 % → 100 %; WebAttack 0 % → 73 % → 73 %; BruteForce 50 % → 3.6 % → 52 %; Botnet 0 % → 4.8 % → 4.8 %. The VAE is the only component that detects unseen scans and floods; neither component catches unseen botnet beaconing.
* **Hybrid alerting (MLP OR VAE):** DR 0.9996 → 0.9997, FPR 0.08 % → 1.0 %. On *known* families the VAE adds almost nothing (3 of 17 MLP misses), so it should feed a separate leads queue, not the main alert stream.
* **Anomalous windows:** the LSTM autoencoder **failed** (window AUROC 0.37; first version 0.48). Attack windows produced by tools are repetitive and reconstruct *better* than diverse benign windows, so reconstruction error ranks them as more normal. Averaging flow-VAE errors over the window works: **AUROC 0.989** (max-aggregation 0.933).
* **Latent space:** `reports/figures/generative/vae_latent_space.png` shows DDoS, DoS, BruteForce and PortScan occupying compact regions away from the benign mass in both the 8-D (PCA) and 2-D VAEs.
* **RBM (energy-based, fundamentals):** free-energy AUROC 0.810 on binarised flows, a conceptual ancestor of the VAE.

### 23.5 Generative modelling: cWGAN-GP
| Class | real train | C2ST AUROC | coverage | label validity | phys. violations |
|---|---:|---:|---:|---:|---:|
| PortScan | 5,660 | 0.973 | 0.001 | 65 % | 61 % |
| BruteForce | 4,857 | 0.983 | 0.002 | 10.5 % | 0.2 % |
| WebAttack | 75 | 0.592 | 0.138 | 0.2 % | 15 % |
| Botnet | 551 | 0.727 | 0.027 | 0 % | 0 % |
Real data shows 0 % physical violations. **Negative result:** the generator does not produce realistic flows. A logistic regression separates synthetic from real PortScan and BruteForce almost perfectly; coverage of the real modes is near zero; and most synthetic samples are not recognised as their class. The low C2ST for WebAttack and Botnet reflects how few real samples there are to compare against, not quality. Downstream, GAN augmentation raises MLP macro-F1 from 0.766 to 0.880, but **random oversampling of the same classes gives 0.878**. The benefit is rebalancing, not synthesis. A tabular GAN needs mixed discrete/continuous handling (e.g. mode-specific normalisation as in CTGAN) and longer training; this is left as future work. Synthetic data was never used in validation or test.

### 23.6 Runtime and memory (idle machine, `reports/results/runtime_benchmark.csv`)
| Component | Device | Throughput (flows/s) | Latency p95 (ms) | Params |
|---|---|---:|---:|---:|
| Deep MLP | CPU / MPS | 5.37 M / 2.95 M | 0.06 / 0.63 | 64,393 |
| **1D CNN (deployed)** | CPU / MPS | 17.6 k / **799 k** | 0.33 / 0.55 | 15,433 (60 kB) |
| ResNet1D | CPU / MPS | 4.1 k / 290 k | 0.79 / 0.89 | 19,849 |
| Inception1D | CPU / MPS | 3.6 k / 290 k | 0.47 / 0.73 | 9,865 |
| Random forest | CPU | 1.56 M | 16.2 | – |
| **Full analyzer** (CNN + LSTM + VAE + correlation) | MPS | 87 k–173 k | – | – |
| Full analyzer | CPU | ≈ 15.2 k–15.7 k | – | – |
Process RSS during analysis of 68k flows is about 2.5 GB (includes PyTorch, pandas and all models). On CPU the CNN is the bottleneck (unbatched convolution kernels), so on CPU-only hosts the MLP or random forest is preferable.

### 23.7 Secondary datasets (flow-level, test macro-F1)
| Model | UNSW-NB15 (official test) | TON_IoT (dedup, random split) |
|---|---:|---:|
| Logistic regression | 0.358 | 0.759 |
| Random forest | 0.498 | 0.929 |
| Deep MLP | 0.457 | 0.922 |
| 1D CNN | 0.439 | 0.883 |
UNSW-NB15 results are in the range reported in the literature for its official split (the Ic3-r team report 0.44–0.48). Several categories overlap heavily in flow space, and the official test set has different class priors (benign FPR 25–42 %). TON_IoT is easier once duplicates are removed, but its random split and balanced design make it optimistic.

### 23.8 Robustness and error analysis
* **Gaussian noise (z-units) / missing features (→ benign median) / white-box FGSM on attack flows**, 9-class macro-F1 (deployed CNN): clean 0.853 · σ 0.1: 0.851 · σ 0.3: 0.721 · σ 1.0: 0.118 · 10 % missing: 0.624 · 30 %: 0.215 · ε 0.05: 0.793 · ε 0.1: 0.722 · ε 0.25: 0.225. Every model degrades sharply, the CNN fastest under heavy noise, the MLP slightly more gracefully (0.350 at σ 1.0).
* **Error analysis (deep MLP, 264 errors = 0.096 % of test):** top confusions are BENIGN→PortScan (105), DoS→WebAttack (63), BENIGN→DoS (37), BENIGN→WebAttack (16), BENIGN→Heartbleed (10), PortScan→BENIGN (10). **"Attempted" flows relabelled BENIGN have a 6.8 % error rate versus 0.08 % for other flows, and they account for 30 % of false alarms.** These are attack-tool connections with no payload: behaviourally ambiguous, as Liu et al. warned. Median confidence is 0.99997 on correct predictions versus 0.837 on errors, so confidence is a usable triage signal. Errors by day are 0.06–0.14 %. The 200 most confident errors are in `reports/results/mlp_failure_cases.csv`.

### 23.9 Explainability
Permutation importance and SHAP share 5 of their top-15 features. Both rank SYN-flag count, Down/Up ratio and minimum forward segment size highly. Per-class IG profiles are plausible: SYN and RST flags for PortScan, PSH flags and header lengths for WebAttack and Infiltration, inter-arrival statistics and initial window for Botnet. The figures show global importance, feature distributions, LSTM attention and gradient saliency over a PortScan window, CNN kernels and feature maps, and 2-D/3-D convolutions over real host windows.

### 23.10 Correlation (end to end on held-out data)
On the held-out Thursday-afternoon sample (29,991 flows), the deployed analyzer (1D CNN + LSTM + VAE) agrees with ground truth on 99.86 % of flows and produces 125 events and 13 incidents. One incident is **multi-stage (inferred)**: it contains the Infiltration call-back of 192.168.10.8 to the attacker and the internal port scan that host launches afterwards (Execution → Discovery), linked by SAME_SOURCE and PIVOT edges. `tests/test_end_to_end.py::test_R9_*` asserts this. Anomaly-only events appear as separate "leads" incidents of low severity.

### 23.11 Acceptance tests (docs/USE_CASE_REQUIREMENTS.md)
| Req. | Result | Status |
|---|---|---|
| R1 DR ≥ 0.98 at test FPR ≤ 0.5 % (val-calibrated 0.1 %) | DR 0.9991, FPR 0.086 % | pass |
| R2 macro-F1 (≥ 50) ≥ 0.90 | 0.991 | pass |
| R3 recall ≥ 0.80 on every class with ≥ 50 flows | min 0.982 (PortScan) | pass |
| R4 ≥ 10k flows/s | 799k (MPS), 17.6k (CPU); analyzer ≥ 15k end to end | pass |
| R5 single-flow p95 < 10 ms | 0.33 ms (CPU) | pass |
| R6 model < 50 MB; analyzer < 4 GB RSS | 60 kB; ≈ 2.5 GB | pass |
| R7 VAE test FPR ≤ 2 %, AUROC ≥ 0.80 | 0.96 %, 0.985 | pass |
| R8 explanation < 2 s | tested | pass |
| R9 incidents with rationale; Thursday multi-stage recovered | tested | pass |
| R10 reproducible, loads without retraining, tests pass | 58/58 tests pass | pass |
| R11 leakage controls | identifiers excluded; train-only fit; float32 duplicate bound | pass (with the documented 0.013 % float32 caveat) |
Note: R2 and R3 use the stable ≥ 50-flow metric by design. Nine-class macro-F1 does not meet 0.90 for the deployed flow model alone (0.853); the deployed fusion reaches 0.969.

## 24. Ablation studies (summary)
See §23.2 (flow), §23.3 (flow vs sequence, relational features, causal vs bidirectional, LSTM vs GRU vs RNN vs Transformer, fusion), §23.4 (anomaly-detection contribution, hybrid, zero-day), §23.5 (generative augmentation vs oversampling), §23.2 (feature selection, class balancing) and the fundamentals ablations in `experiments/fundamentals/results.json`: on 13k real flows, zero initialisation stays at macro-F1 0.036 versus 0.979–0.985 for small/Xavier/He initialisation; raw unscaled features give 0.036 versus 0.979 standardised and 0.985 with batch norm; full-batch GD reaches 0.740 versus 0.979 / 0.979 / 0.981 for SGD / momentum / Nesterov in 30 epochs; the step activation reaches 0.819 (only the output layer can learn) versus 0.866 sigmoid, 0.985 tanh and 0.979 ReLU; and the generalisation gap shrinks from 7.2 points with 100 training flows to 0.5 points with 13k.

## 25. Limitations
1. **Single, dated, synthetic environment:** CIC-IDS2017 is a 2017 testbed with scripted users and tool-driven attacks. No cross-network validation of the CIC-trained models was possible, because the three datasets have incompatible feature extractors.
2. **Rare classes:** three classes have ≤ 15 test flows; their metrics are anecdotal.
3. **Model selection noise:** two different selection rules were needed (flow: validation objective; sequence: validation macro-F1 over ≥ 50-flow classes) after the first choices visibly failed. Both failures and changes are documented in EXECUTION_LOG.
4. **Label granularity:** flow labels only; window and incident ground truth is derived. Multi-stage evaluation rests on one documented scenario.
5. **Duplicates at float32 precision:** 35 benign test vectors (0.013 %) coincide with training vectors; effect < 0.0002 macro-F1. Future runs should deduplicate after casting.
6. **Failed components:** the LSTM-AE (window anomaly) and the cWGAN-GP (realistic synthesis) did not work; they are reported, not hidden.
7. **Adversarial robustness** is poor, and no adversarial training was attempted.
8. **No live capture;** throughput was measured offline only.
9. **Literature review** is at abstract level (paywalled full texts).
10. **Demo video** must be recorded by the student (a script is provided).

## 26. Ethical and security considerations
NEXUS-IDS processes metadata about people's network use. Models never see payload or identifiers, but correlation output contains IP addresses and should be handled as sensitive operational data. Detections must be reviewed by a human (automation bias). ATT&CK mappings are probabilistic aids with stated certainty. The adversarial results reveal evasion potential; they are published as aggregate robustness measurements without attack tooling. Dataset licences require citation and research use only. See the model card's responsible-use section.

## 27. Future scope
CTGAN/TVAE-style tabular generators with discrete-feature handling; adversarial training and constraint-aware attacks; contrastive or self-supervised pre-training on unlabeled flows; live ingestion via a CICFlowMeter port (FlowGuard shows this is feasible); cross-dataset transfer with a common feature schema (e.g. the NetFlow-v9 versions of these datasets); campaign-level labels for multi-stage evaluation; calibrated probabilities (temperature scaling) for severity; a graph neural network over the host-communication graph for correlation.

## 28. Conclusion
NEXUS-IDS meets the ten PBL items with a working, tested and documented system. The experiments show where deep learning helps on flow-based intrusion detection and where it does not. A random forest is the strongest per-flow classifier, and the deep flow models are close on well-represented classes. Chronological sequence models fused with flow models give the best overall system (macro-F1 0.969, segmentation mIoU 0.947 on 312k held-out flows). A benign-only VAE is the only component that catches unseen scans and floods (76–100 %) at a calibrated 1 % false-positive budget. The GAN and the LSTM autoencoder failed in instructive ways, and the report says so. Correlation turns thousands of flows into a handful of explained, ATT&CK-annotated incidents, including the dataset's documented multi-stage infiltration.

## 29. References
1. I. Sharafaldin, A. Habibi Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *Proc. ICISSP*, 2018.
2. L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen, "Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018," *IEEE CNS*, pp. 254–262, 2022.
3. G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," *IEEE S&P Workshops (WTMC)*, 2021.
4. S. Gamage, J. Samarabandu, "Deep learning methods in network intrusion detection: A survey and an objective comparison," *J. Network and Computer Applications*, 169:102767, 2020. doi:10.1016/j.jnca.2020.102767
5. P. Sun, P. Liu, Q. Li, C. Liu, X. Lu, R. Hao, J. Chen, "DL-IDS: Extracting Features Using CNN-LSTM Hybrid Network for Intrusion Detection System," *Security and Communication Networks*, 2020:8890306. doi:10.1155/2020/8890306
6. A. Halbouni, T. S. Gunawan, M. H. Habaebi, M. Halbouni, M. Kartiwi, R. Ahmad, "CNN-LSTM: Hybrid Deep Neural Network for Network Intrusion Detection System," *IEEE Access*, 10:99837–99849, 2022. doi:10.1109/ACCESS.2022.3206425
7. P. Zhou, G. Zhou, D. Wu, M. Fei, "Detecting multi-stage attacks using sequence-to-sequence model," *Computers & Security*, 105:102203, 2021. doi:10.1016/j.cose.2021.102203
8. I. Kotenko, D. Gaifulina, I. Zelichenok, "Systematic Literature Review of Security Event Correlation Methods," *IEEE Access*, 10:43387–43420, 2022. doi:10.1109/ACCESS.2022.3168976
9. V. Hnamte, H. Nhung-Nguyen, J. Hussain, Y. Hwa-Kim, "A Novel Two-Stage Deep Learning Model for Network Intrusion Detection: LSTM-AE," *IEEE Access*, 11:37131–37148, 2023. doi:10.1109/ACCESS.2023.3266979
10. J. Navarro, A. Deruyver, P. Parrend, "A systematic survey on multi-step attack detection," *Computers & Security*, 76:214–249, 2018. doi:10.1016/j.cose.2018.03.001
11. N. Moustafa, J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," *MilCIS*, 2015.
12. N. Moustafa, "A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets," *Sustainable Cities and Society*, 2021.
13. MITRE ATT&CK®, Enterprise matrix, content v20.1, https://attack.mitre.org (accessed 20 Nov 2026).
14. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
15. C. Szegedy et al., "Going Deeper with Convolutions," *CVPR*, 2015.
16. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, "Focal Loss for Dense Object Detection," *ICCV*, 2017.
17. S. Hochreiter, J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, 9(8), 1997.
18. A. Vaswani et al., "Attention Is All You Need," *NeurIPS*, 2017.
19. D. P. Kingma, M. Welling, "Auto-Encoding Variational Bayes," *ICLR*, 2014.
20. I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin, A. Courville, "Improved Training of Wasserstein GANs," *NeurIPS*, 2017.
21. M. Sundararajan, A. Taly, Q. Yan, "Axiomatic Attribution for Deep Networks," *ICML*, 2017.
22. S. M. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," *NeurIPS*, 2017.
23. S. Ioffe, C. Szegedy, "Batch Normalization," *ICML*, 2015.
24. E. Oja, "Simplified neuron model as a principal component analyzer," *J. Math. Biology*, 15, 1982.
25. W. S. McCulloch, W. Pitts, "A logical calculus of the ideas immanent in nervous activity," *Bull. Math. Biophysics*, 5, 1943.
