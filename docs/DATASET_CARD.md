# Dataset card

All numbers below were computed by `scripts/analyze_datasets.py`, `nexus_ids.data.cicids2017.clean` and the loaders
(`reports/data/dataset_analysis.json`, `reports/data/cicids2017_cleaning_report.json`, `reports/data/*_loading_report.json`).

---

## 1. CIC-IDS2017, improved release (primary dataset)

### Provenance
* **Original capture:** Canadian Institute for Cybersecurity, University of New Brunswick. Five days of traffic (Mon 3 – Fri 7 July 2017) from a testbed with 25 simulated users (B-Profile background traffic: HTTP, HTTPS, FTP, SSH, e-mail). Attacks were executed from an external attacker network. Sharafaldin, Habibi Lashkari, Ghorbani, *ICISSP 2018*.
* **Version used:** the *improved* re-extraction by Engelen, Rimmer & Joosen (WTMC 2021) and Liu, Engelen, Lynar, Essam & Joosen (*IEEE CNS 2022*, pp. 254–262). They re-processed the original PCAPs with a fixed CICFlowMeter (correct TCP termination, RST handling, UTC microsecond timestamps, ICMP features, TCP-segmentation-offload fix) and **published their labelling logic**. Flows that came from an attack tool but carry no malicious behaviour are labelled `X - Attempted`.
* **Why not the original CSVs:** (1) the original `MachineLearningCSV` files contain documented labelling and feature-extraction errors (Engelen et al. 2021; Liu et al. 2022); (2) the official download requires submitting a personal-data registration form, which we did not do on the user's behalf. The improved release is openly downloadable and keeps the identifiers (Flow ID, IPs, ports, timestamps) needed for sequence analysis.
* **Download:** `CICIDS2017_improved.zip`, 343,549,013 bytes, SHA-256 `97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883` (verified locally).
* **Licence / terms:** published for research. Cite Sharafaldin et al. 2018 **and** Liu et al. 2022. The data is not redistributed in this repository; `data/` is git-ignored.

### Contents
| Item | Value |
|---|---|
| Files | monday.csv, tuesday.csv, wednesday.csv, thursday.csv, friday.csv |
| Flows | 2,099,976 (Mon 371,624 · Tue 322,078 · Wed 496,641 · Thu 362,076 · Fri 547,557) |
| Columns | 91 = row id + 6 identifiers (Flow ID, Src/Dst IP, Src/Dst Port, Timestamp) + Protocol + 81 flow features + Label + Attempted Category |
| Feature types | 81 numeric (counts, byte totals, packet-length / inter-arrival statistics, TCP flag counts, bulk / active / idle statistics, ICMP code/type, total TCP flow time); Protocol (6, 17, 1, 0) treated as categorical |
| Time span | 2017-07-03 11:55:58 → 2017-07-07 20:02:40 UTC, microsecond precision |
| Hosts | 174 distinct source IPs, 19,044 distinct destination IPs |
| Missing values | 0 |
| Infinite values | 10 (Flow Bytes/s and Flow Packets/s of 5 zero-duration flows) |
| Exact duplicate feature vectors | 384,633 with the same label; 384,763 ignoring the label (so 130 rows share a feature vector with a different label; 13 remain after family grouping) |

### Labels and attack taxonomy
Raw labels include 11,979 `- Attempted` flows (Botnet 4,067; DoS Slowhttptest 3,368; DoS Slowloris 1,847; Web BF 1,292; XSS 655; Hulk 581; GoldenEye 80; Infiltration 45; SSH 27; FTP 12; SQLi 5).
Following the dataset authors ("Under no circumstance should the Attempted flows be treated as a separate label"), they are relabelled **BENIGN** and kept with an `attempted` flag for error analysis.

Fine labels → 9 families (`nexus_ids.data.cicids2017.FAMILY`):

| Family | Fine labels | Flows (all) | Flows (unique) |
|---|---|---:|---:|
| BENIGN | BENIGN (+ relabelled Attempted) | 1,593,037 | 1,431,479 |
| DoS | Hulk, GoldenEye, Slowloris, Slowhttptest | 171,634 | 171,634 |
| PortScan | Portscan, Infiltration - Portscan (2nd stage of the infiltration) | 230,831 | **7,707** |
| DDoS | DDoS (LOIC) | 95,144 | 95,144 |
| BruteForce | FTP-Patator, SSH-Patator | 6,933 | 6,933 |
| Botnet | Botnet (ARES) | 736 | 736 |
| WebAttack | Brute Force, XSS, SQL Injection | 104 | 104 |
| Infiltration | Infiltration | 36 | 36 |
| Heartbleed | Heartbleed | 11 | 11 |

* **Class imbalance:** unique BENIGN : Heartbleed = 130,134 : 1. Macro-F1 is therefore reported next to weighted-F1, and a companion "macro-F1 over classes with ≥ 50 test flows" is given because three classes have < 20 test flows.
* **Duplicates:** 97 % of PortScan flows (223,124 of 230,831) are exact duplicates of an earlier flow (nmap probes are identical). Left in, they would inflate scores and leak across splits.
* **Infiltration - Portscan** is the documented *second step* of the Thursday infiltration (the compromised Vista host 192.168.10.8 scans the internal network). It is a port scan behaviourally, so its flows belong to PortScan; the multi-stage link is recovered by the correlation engine, not by a label.

### Cleaning (counted in `reports/data/cicids2017_cleaning_report.json`)
| Step | Rows affected |
|---|---:|
| Attempted → BENIGN | 11,979 |
| non-TCP/UDP/ICMP rows (protocol 0) dropped | 1,510 (1,508 benign, 2 PortScan) |
| infinite rates of zero-duration flows → 0 | 5 rows |
| 16-bit wrapped negative header lengths kept (signed log handles negatives) | 593 |
| exact duplicates flagged (`is_dup`, chronological, keep first) | 384,682 |
| Rows after cleaning | 2,098,466 |
These counts match those published by the FlowGuard project on the same release, an independent check.

### Leakage investigation
* **Identifiers:** a majority-vote lookup on a single identifier predicts attack vs benign with accuracy **99.27 % (Dst IP)**, 96.38 % (Src IP), 91.65 % (Dst Port), against a 75.8 % majority-class baseline. The testbed has fixed attacker/victim addresses, so a model with access to them would learn the lab's topology, not attack behaviour. **IPs, ports, Flow ID and timestamps are excluded from all model inputs.** They are used only for sequence construction and correlation.
* **Duplicates:** flow-level train/val/test contain first occurrences only. Deduplication was done at the CSV's float64 precision; after storage as float32, 260 groups of near-identical records (differences below float32 precision) become identical and 128 of these span two splits (< 0.01 % of 1.71 M unique rows). In the preprocessed test tensor, 35 BENIGN vectors (0.013 %) coincide with a training vector; excluding them changes the deployed CNN's test macro-F1 from 0.85333 to 0.85351 and its FPR from 0.000445 to 0.000436. Future runs should deduplicate after the float32 cast (noted as a limitation).
* **Temporal leakage:** see the split below. Preprocessing statistics (medians, means, standard deviations, category lists, relational-feature normalisation) are fitted on the training split only.

### Split (`nexus_ids.data.split.temporal_block_split`)
The capture timeline is cut into 60-second blocks assigned cyclically: 14 train, 3 validation, 3 test (a 20-minute cycle). Every split is a set of contiguous minutes. A burst of attack traffic never straddles train and test, and sequence windows are built inside one split. A stratified *random* split is kept only as a leakage ablation.

| Split | All flows (sequence models) | Unique flows (flow models) | BENIGN used for flow-model training |
|---|---:|---:|---:|
| train | 1,420,695 | 1,183,422 | capped at 400,000 (random, seed 42) → 593,240 rows |
| val | 365,504 | 255,566 | all |
| test | 312,267 | 274,796 | all |

Every family is present in every split (unique test flows: BENIGN 226,857 · DoS 31,650 · DDoS 14,515 · BruteForce 1,076 · PortScan 570 · Botnet 105 · WebAttack 15 · Infiltration 7 · Heartbleed 1).

### Temporal / relational information and sequences
Timestamps (µs) plus Src/Dst IP and ports allow genuine chronological grouping. Sequences group flows by acting host (Src IP), order them by start time, and cut a new session when the host changes, the split changes, or there are more than 120 s of silence. 5,767 sessions → windows of 32 flows (train stride 16; val/test stride 32, covering every flow exactly once). Windows: train 43,821 (after keeping 35 % of all-benign windows), val 12,334, test 10,640 (all 312,267 test flows).
**Limitation:** the improved release labels *flows*, not sessions or campaigns. Window labels are derived from flow labels, and multi-stage structure is documented for a single scenario (Thursday infiltration → internal scan).

### Known limitations
* Lab traffic from 2017, 25 synthetic users, one network; attacks are tool-driven and repetitive (DoS Hulk is almost fully separable by four byte-count values per Liu et al.).
* External attackers are NAT-ed to 172.16.0.1, so different external actors share one source IP in correlation.
* Very rare classes (Heartbleed 11, Infiltration 36, WebAttack 104 flows) give per-class metrics with high variance.
* Flow features only. There is no payload, so SQLi vs XSS vs web brute force cannot be told apart reliably.

### Suitability per model
| Model | Suitable? | Note |
|---|---|---|
| Deep MLP | yes | tabular flow vectors |
| 1D CNN | with caveat | convolves over the *feature axis*, which has no temporal meaning; CICFlowMeter column order groups related statistics; tested with a column-permutation ablation |
| LSTM / Transformer | yes | real chronological host windows |
| VAE / GAN | yes | VAE on benign flows; GAN restricted to classes with ≥ 50 real training flows |

---

## 2. UNSW-NB15 (secondary, flow-level only)
* **Provenance:** UNSW Canberra Cyber Range; IXIA PerfectStorm traffic; tcpdump, Argus and Bro-IDS; 49 features (Moustafa & Slay, MilCIS 2015). Licence: free academic use; commercial use needs the authors' agreement; cite the five papers listed on the dataset page.
* **Files used:** official partition `UNSW_NB15_training-set.csv` (175,341 × 45) / `UNSW_NB15_testing-set.csv` (82,332 × 45). The full `UNSW-NB15_1..4.csv` files (2,540,044 records with srcip/sport/dstip/dsport/Stime/Ltime) were downloaded and inspected but are not used in experiments (see limitations).
* **Labels:** Normal + 9 categories (Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms). Imbalance 431:1 (train), 841:1 (test).
* **Quality:** 0 missing; **67,601 exact duplicate rows in train, 26,387 in test; 8,421 test rows identical to a training row** (a known property of the official partition). Categorical: proto, service, state.
* **Split:** official test file untouched; validation = 15 % stratified from the official training file.
* **Limitations:** the partition files have no timestamps or IPs, so no sequences. The training and testing partitions have different class priors, and the literature reports that some categories (e.g. Exploits / Fuzzers / DoS / Analysis / Backdoor) overlap heavily.

## 3. TON_IoT network (tertiary, flow-level only)
* **Provenance:** UNSW Canberra Cyber Range & IoT Labs; Zeek (Bro) network logs; IoT/IIoT, Windows and Linux telemetry (Moustafa 2021 and seven further papers that the page requires citing). Free academic use.
* **File used:** `Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv`, 211,043 rows × 44 columns, 10 classes (normal 50,000; backdoor, ddos, dos, injection, password, ransomware, scanning, xss 20,000 each; mitm 1,043).
* **Quality:** 0 missing values, but '-' placeholders are frequent. After removing exact duplicates over the **model-input columns** (IPs, ports and free-text fields excluded), 211,043 → **93,670 rows**. Ransomware drops 20,000 → 260, i.e. most ransomware rows differ only in IP/port. A model given IPs would memorise them.
* **Split:** no timestamp, no official split → stratified random 70/15/15 after deduplication.
* **Limitations:** no timestamps (no sequences); random split; heavy duplication; a balanced-by-design class prior that does not reflect operational traffic.

## Cross-dataset policy
The three datasets have different feature extractors (CICFlowMeter, Argus/Bro, Zeek), label taxonomies and capture environments. They are **never merged**. Each has its own preprocessor and label encoder, and results are reported per dataset.
