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
