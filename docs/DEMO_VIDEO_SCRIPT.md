# Demonstration video script (≈8 minutes)

The video has to be recorded by the student (macOS: ⇧⌘5 → "Record Entire Screen"). Everything shown below runs locally from the saved checkpoints.

**Before recording**
```bash
source .venv/bin/activate
python scripts/make_demo_samples.py     # once
nexus-ids app                           # http://localhost:8501
```

| # | Time | Screen | Narration (suggested) |
|---|---|---|---|
| 1 | 0:00–0:40 | README on GitHub | "NEXUS-IDS is a deep-learning intrusion detection and attack-sequence analyser. It classifies flows, flags anomalies, links alerts into incidents, and explains every decision. It runs offline, on a laptop." |
| 2 | 0:40–1:30 | `reports/figures/data/cicids2017_timeline.png`, DATASET_CARD leakage section | "The data is the improved CIC-IDS2017 release. A destination IP alone predicts attack vs benign 99 % of the time, so identifiers are never model inputs. 97 % of port-scan rows are duplicates, so we deduplicate, and we split by contiguous time blocks." |
| 3 | 1:30–2:30 | Intrusion Detection page → *thursday afternoon infiltration then internal scan* → Run analysis | "This sample comes from the held-out test split. Thirty thousand flows are scored by the deep MLP and the LSTM, and anomaly-scored by the VAE, in about a second on the M4 Pro's GPU." Show the filters and the CSV export. |
| 4 | 2:30–3:30 | Attack Sequences → multi-stage incident | "The correlation engine links the infiltration call-back from 192.168.10.8 to the port scan the same host launches afterwards: two ATT&CK tactics in kill-chain order. Host identity and timing are observed. The causal link is labelled as *inferred*." Open the timeline and the host sequence view. |
| 5 | 3:30–4:30 | Explainability → a PortScan row | "Integrated Gradients against a typical benign flow shows which features pushed this flow toward PortScan. The VAE panel shows which features look least like normal traffic." |
| 6 | 4:30–5:15 | Threat Intelligence | "Each detected family maps to an ATT&CK technique with a certainty level and a written rationale. For example, PortScan is T1046 with high certainty, while Infiltration is T1204.002 with low certainty, because flow data cannot show that a file was executed." |
| 7 | 5:15–6:30 | Model Laboratory | Comparison table and confusion matrices. "The Random Forest is a very strong flow-level baseline. Deep learning adds sequence context, which reduced benign false alarms in this sample, plus unsupervised detection and explanations. Macro-F1 is reported with seed variance, because three classes have fewer than 20 test flows." |
| 8 | 6:30–7:20 | Terminal: `nexus-ids analyze data/demo/friday_botnet_portscan_ddos.parquet -o outputs/friday` then `pytest -q` | "The same pipeline runs from the command line, and the test suite checks gradients, leakage, the end-to-end pipeline and the acceptance criteria." |
| 9 | 7:20–8:00 | MODEL_CARD limitations | "Limitations: 2017 lab traffic, NAT-ed attackers, very rare classes, and no live capture. Retrain before deploying on another network." |
