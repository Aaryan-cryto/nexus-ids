# Model card: NEXUS-IDS deployed configuration

| Field | Value |
|---|---|
| Version | 1.0.0 (Nov 2026) |
| Components | flow classifier **1D CNN** (`artifacts/cicids2017/runs/cnn1d/best.pt`, 15,433 parameters) · sequence tagger **causal 2-layer LSTM** (`seq_runs/lstm/best.pt`) · anomaly detector **VAE** (`vae/best.pt`, threshold in `vae/threshold.json`) · fusion = mean of flow and sequence class probabilities |
| Selection | all choices made on **validation** data (`scripts/select_deployment.py`, `configs/deployment.yaml`). The flow model has the highest validation macro-F1 (0.933) among 14 deep candidates. The LSTM was kept over the GRU, whose validation score was higher by only 0.00008 (`reports/results/deployment_selection*.csv`) |
| Framework | PyTorch 2.15, trained on Apple M4 Pro (MPS), seed 42 |
| Input | 81 CICFlowMeter features of the improved CIC-IDS2017 flow meter + protocol (→ 84 standardised inputs). Src/Dst IP, Dst port and timestamp are used *only* to build host sequences and incidents |
| Output | per flow: class ∈ {BENIGN, DoS, DDoS, PortScan, BruteForce, WebAttack, Botnet, Infiltration, Heartbleed}, confidence, flow-only and sequence-only predictions, anomaly score and flag, severity, ATT&CK candidates; plus events and incidents |

## Intended use
Offline triage support for SOC analysts on recorded flow data from a network **similar to the training environment**, and teaching and research on deep-learning NIDS. Every alert is meant to be reviewed by a person.

## Out-of-scope use
Automatic blocking or any decision without human review; live packet capture (not implemented); networks whose traffic differs from the 2017 CIC testbed, until the models have been re-validated (ideally retrained); attribution of attacks to actors; payload-level conclusions (e.g. SQLi vs XSS).

## Training data
CIC-IDS2017, improved release (Liu et al. 2022): deduplicated flows from the training minutes of a 60-s temporal-block split (BENIGN capped at 400k → 593,240 training flows), validation 255,566, test 274,796 (unique flows); sequences use all 1,420,695 / 365,504 / 312,267 flows. See [DATASET_CARD.md](DATASET_CARD.md).

## Evaluation (held-out temporal test split; all numbers from `reports/results/`)
**Flow classifier (1D CNN), 274,796 unique test flows**
| Metric | Value |
|---|---|
| macro-F1 (9 classes) | 0.853 |
| macro-F1, classes with ≥ 50 test flows (6) | 0.991 |
| weighted-F1 / accuracy | 0.999 / 0.999 |
| attack-vs-benign AUROC / PR-AUC | 0.99999 / 0.99995 |
| argmax operating point: DR / FPR | 0.9965 / 0.045 % |
| **validation-calibrated 0.1 % FPR budget → test DR / FPR** | **0.9991 / 0.086 %** |

Per class (precision / recall / support): BENIGN 0.999/1.000/226,857 · DoS 0.998/0.995/31,650 · DDoS 1.000/1.000/14,515 · PortScan 0.944/0.982/570 · BruteForce 0.997/0.991/1,076 · Botnet 0.981/1.000/105 · WebAttack 0.667/0.933/15 · Infiltration 0.556/0.714/7 · Heartbleed 0.200/1.000/1.

**Deployed fusion (CNN + LSTM), all 312,267 test flows including repeats**
step macro-F1 **0.969** (CNN alone 0.855, LSTM alone 0.772) · macro-F1 (≥ 50 flows) 0.997 · FPR 0.050 % · DR 0.9996 · segmentation mIoU 0.947 · attack-episode F1 @ IoU 0.5: 0.830.

**VAE anomaly detector (unsupervised)**: test AUROC 0.985; at the validation-calibrated 1 % threshold, test FPR 0.96 % and DR 46.7 %. Per family it detects 100 % of DDoS, 76 % of PortScan, 73 % of WebAttack, but only 3.6 % of BruteForce and 4.8 % of Botnet. Window-level (mean flow score per 32-flow window): AUROC 0.989.

**Zero-day (leave one family out)**: an MLP retrained without the family detects as attack 1.4 % of PortScan, 50 % of BruteForce, 0 % of Botnet, 0 % of WebAttack and 40 % of DDoS flows. MLP OR VAE recovers 77 %, 52 %, 5 %, 73 % and 100 % respectively.

Runtime, memory and robustness: §Runtime below and `reports/results/RESULTS.md`.

## Runtime (Apple M4 Pro, idle machine, `scripts/benchmark_runtime.py`)
From `reports/results/runtime_benchmark.csv`: 1D CNN 799k flows/s on MPS (p95 single-flow latency 0.55 ms) and 17.6k flows/s on CPU (0.33 ms); 15,433 parameters (60 kB). Full analyzer (CNN + LSTM + VAE + correlation): 87k–173k flows/s on MPS and about 15k flows/s on CPU across the six demo samples, with ≈ 2.5 GB process RSS. On CPU-only hosts the convolution is the bottleneck; the MLP (5.4 M flows/s on CPU) is the faster alternative.

## Limitations and known failure modes
* **Rare classes:** Heartbleed (1 test flow), Infiltration (7) and WebAttack (15) have unstable per-class metrics. The CNN's WebAttack and Heartbleed *precision* is low (some DoS and benign flows are pushed to them by class weighting). Macro-F1 over all nine classes therefore varies by about ±0.05 between seeds (`seed_variability_cicids2017.csv`).
* **Unseen families:** the supervised model does not generalise to families it never saw (zero-day study). The VAE helps for scans and floods, not for low-and-slow brute force or botnet beaconing.
* **Dataset specificity:** one 2017 lab network with tool-generated attacks. DoS Hulk, for example, is separable by a handful of byte counts. Expect a large performance drop on other networks.
* **Adversarial robustness:** small white-box feature-space perturbations (FGSM ε = 0.1 in z-units) cut the deployed CNN's macro-F1 from 0.85 to 0.72. Gaussian noise of σ = 0.3 cuts it to 0.72, and 10 % of features missing cuts it to 0.62 (`experiments/robustness/results.json`).
* **Correlation:** external attackers share the NAT address 172.16.0.1; multi-stage links are inferred, not observed.
* **Float32 duplicates:** 35 benign test vectors (0.013 %) coincide with training vectors after float32 casting; the measured effect is < 0.0002 macro-F1.

## Ethical and responsible-use considerations
* **Privacy:** the models use no payload and no identifiers. Explanations show feature values, not content. IP addresses appear only in correlation output, which is sensitive operational data and should be handled as such.
* **False positives cost people time; false negatives cost security.** Operate at a calibrated FPR budget and review the per-class failure cases (`reports/results/mlp_failure_cases.csv`).
* **Automation bias:** ATT&CK mappings carry certainty levels and rationales and must not be read as proof.
* **Dual use:** the adversarial results show how a feature-space attacker could evade detection. They are published as a robustness warning, with no tooling for evasion.
* **Data licence:** CIC-IDS2017 is published for research use; cite Sharafaldin et al. 2018 and Liu et al. 2022.

## Deployment recommendation
For an organisation evaluating NEXUS-IDS:
1. Retrain on the organisation's own labelled flows (or at least re-calibrate thresholds on its benign traffic) before trusting any number here.
2. Run the CNN + LSTM fusion at a validation-calibrated 0.1 % FPR budget for high-fidelity alerts. Run the VAE at 1 % as a separate *leads* queue.
3. Feed incidents, not raw flows, to analysts.
4. Keep a tree-ensemble baseline in shadow mode: on this dataset a Random Forest matches or beats every flow-only deep model on macro-F1 (0.964), and disagreement between the two is a useful review signal.
5. Re-validate monthly for drift.
