# Execution record

A chronological account of what was done, including problems found and how they were resolved. Dates: 20 Nov 2026, on an Apple M4 Pro (24 GB, macOS 26), Python 3.13.7, PyTorch 2.15.0 (MPS).

## 1. Workspace inspection
The workspace contained only `scratch/cic.html`, a saved copy of the public CIC-IDS2017 web page. No prior implementation existed. That folder was removed while scaffolding the repository. The same public page was re-downloaded to `references/datasets/cicids2017_unb_page.html` (identical size, 75,847 bytes), so nothing was lost. Tooling found: Python 3.11/3.13, uv, conda, gh (authenticated), git, Maven, Java, Node. CMake was not installed.

## 2. Resources
* Five reference repositories were shallow-cloned to a scratch directory (outside the repository) for reading only. Licences and findings: [RESOURCE_INVENTORY.md](RESOURCE_INVENTORY.md).
* Seven papers: publisher pages could not be fetched automatically (Elsevier redirect stubs, IEEE HTTP 202, Hindawi 403). Metadata and abstracts came from Crossref, OpenAlex and Semantic Scholar → `references/papers/openalex_metadata_abstracts.txt`.
* MITRE ATT&CK: all 22 technique IDs used were verified against attack.mitre.org (content v20.1).
* Datasets: see the table below. The original CIC-IDS2017 download sits behind a personal-data registration form, so it was not submitted on the user's behalf; the openly published improved re-extraction was used instead.

| Download | Source | Size | Check |
|---|---|---:|---|
| CICIDS2017_improved.zip | intrusion-detection.distrinet-research.be | 343,549,013 B | = Content-Length; SHA-256 `97fdb91d…48883`; all CSVs parsed |
| UNSW-NB15 CSV files (10 files) | official UNSW SharePoint (anonymous link from the dataset page) | ≈ 690 MB | sizes = SharePoint listing |
| TON_IoT train_test_network.csv + ReadMe | official UNSW SharePoint | 29,902,775 B | = listing |

## 3. Environment
```bash
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"     # torch 2.15.0, sklearn 1.9.1, pandas 3.1.1, streamlit 1.67.0, shap 0.54.1, ...
```

## 4. Issues found during development and their fixes
| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Gradient check failed only for the bias before batch norm (rel. err 5.6e-5) | the true gradient is exactly 0 (BN removes the mean), so relative error compares noise with noise | absolute-error floor (1e-6) in `relative_error`; documented in MATH.md |
| 2 | Temporal split put everything in "train" | pandas 3 stores datetimes in **microseconds**; `astype(int64)/1e9` was wrong | resolution-independent `utils.to_epoch_seconds`, used everywhere |
| 3 | `ValueError: assignment destination is read-only` in the preprocessor | pandas 3 `to_numpy` returns a read-only view | `copy=True` |
| 4 | About 1 % of test flows unscored by sequence models | sessions shorter than `min_len` were skipped | evaluation windows use `min_len=1`; 312,267 / 312,267 test flows covered |
| 5 | MLP early-stopped at epoch 2 (test macro-F1 0.805) | validation macro-F1 is dominated by 2 Heartbleed / 8 Infiltration flows | flow models select on the validation objective (class-weighted loss); **all deep flow runs were retrained** under the same rule |
| 6 | Sequence models selected epoch 0 under the weighted validation log-loss | a few confidently wrong rare-class windows dominate it | sequence selection = validation step macro-F1 over classes with ≥ 50 flows; all sequence models retrained |
| 7 | LSTM-AE window AUROC 0.48, then 0.37 after adding sequence packing and more capacity | attack windows (tool-generated, repetitive) reconstruct *better* than diverse benign windows | reported as a negative result; window scoring by mean flow-VAE error added (AUROC 0.989) |
| 8 | One 104-event "incident" chained unrelated hosts | VAE-only anomaly events bridged incidents via SAME_SOURCE | anomaly-only events became *leads*: they attach to an incident but never merge two |
| 9 | `train_generative.py` crashed | syntax error (`**a if c else {}`) | parenthesised; a unit test was added for the quality report |
| 10 | Streamlit preview via the launch config did not bind its port | working-directory issue in the preview launcher | dashboard started with `python -m streamlit run app/Home.py` from the repository root |

## 5. Commands executed (final pipeline)
`scripts/run_all.sh` lists them in dependency order. Training ran as parallel chains: (A) main + seeds, (B) ablations + MLP architecture + secondary datasets, (C) generative, then (D) sequence models. Logs were kept in `logs/` (git-ignored).

## 6. Version control
Private GitHub repository `Aaryan-cryto/nexus-ids`. Datasets, caches, probability dumps and logs are git-ignored. Checkpoints, preprocessors, metrics, figures and documentation are committed.
