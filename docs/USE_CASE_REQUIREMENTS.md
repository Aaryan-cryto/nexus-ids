# Industry use case, measurable requirements, acceptance tests and deployment constraints (PBL item 1)

## Use case
**A Security Operations Centre (SOC) of a mid-size organisation** collects NetFlow/CICFlowMeter-style flow records at its perimeter and core switches (payload is not retained, for privacy and storage reasons). Tier-1 analysts face thousands of flows per second and a signature IDS that misses novel and low-and-slow attacks. They need a tool that:

1. classifies flows into known attack families, so they know *what* is happening;
2. flags statistically unusual traffic the classifier was not trained on, so they know *something new* may be happening;
3. links individual alerts into host-centred incidents and timelines, so they see a scan → exploitation → C2 *story* instead of 10,000 isolated alerts;
4. explains every alert, so a human can verify it before acting;
5. runs on an analyst workstation (Apple-silicon laptop) on recorded data, with no cloud dependency.

## Stakeholders and needs → requirements
| Stakeholder | Need | Requirement ID |
|---|---|---|
| Tier-1 analyst | few false alarms, clear priority | R1, R3, R9 |
| Incident responder | know the attack type and the affected hosts | R2, R9 |
| Threat hunter | leads for unknown behaviour | R7 |
| SOC manager | sustainable alert volume, deployable on existing hardware | R1, R4, R5, R6 |
| Auditor / professor | reproducible, leakage-free evidence | R10, R11 |
| Privacy officer | no payload inspection, no personal data in models | R11, constraints |

## Measurable requirements and acceptance tests
Each test is executed by `tests/test_acceptance.py` against the saved evaluation files (marked `data`; skipped when artefacts are absent). Thresholds were fixed before the final runs. The outcome of each test is reported in the technical report, including failures.

| ID | Requirement (CIC-IDS2017 held-out temporal test split) | Acceptance test |
|---|---|---|
| R1 | High-fidelity alerting: attack detection rate ≥ 0.98 while test FPR ≤ 0.5 %, at the threshold calibrated on **validation** for a 0.1 % FPR budget | deployed flow model `metrics_test.json → operating_points.val_calibrated_fpr_0.001` |
| R2 | Attack-type identification: macro-F1 ≥ 0.90 over classes with ≥ 50 test flows | `macro_f1_support50 ≥ 0.90` |
| R3 | No well-represented class is neglected: recall ≥ 0.80 for every class with ≥ 50 test flows | per-class recall |
| R4 | Throughput ≥ 10,000 flows/s for batch scoring of the flow model on the M4 Pro | `runtime.json` |
| R5 | Single-flow latency p95 < 10 ms (flow model) | `runtime.json` |
| R6 | Footprint: flow model < 50 MB; full analyzer handles 60k flows in < 4 GB RSS | `runtime.json`, dashboard/CLI measurement |
| R7 | Anomaly detector calibrated at 1 % validation FPR keeps test FPR ≤ 2 % and AUROC ≥ 0.80 | `experiments/generative/results.json` |
| R8 | Per-alert explanation available in < 2 s | `test_end_to_end.py` timing |
| R9 | Correlation produces incidents with rationale, and recovers the documented Thursday infiltration → internal scan as a multi-stage (inferred) incident on held-out data | `test_end_to_end.py` |
| R10 | Reproducibility: fixed seeds, saved configs/checkpoints; the analyzer loads checkpoints without retraining; the full test suite passes | `pytest` |
| R11 | Leakage control: no identifier columns among model inputs; preprocessing fitted on train only; no duplicate vector shared between flow-level splits | unit tests + `test_acceptance.py` |

## Deployment constraints
* **Offline analysis** of recorded CICFlowMeter-format flows (CSV/parquet). Live capture is out of scope and is not claimed.
* **Hardware:** Apple M4 Pro laptop (24 GB unified memory); PyTorch MPS with CPU fallback; no CUDA; no cloud services.
* **Input contract:** the 81 CICFlowMeter features of the improved CIC-IDS2017 release (Liu et al. 2022 flow meter) plus Protocol. Identifiers (IPs, ports, timestamps) are needed only for the sequence and correlation stages.
* **Human in the loop:** NEXUS-IDS raises and explains alerts; it never blocks traffic automatically.
* **Domain shift:** models trained on the 2017 testbed must be re-validated (ideally retrained) before use on another network. See the model card.
