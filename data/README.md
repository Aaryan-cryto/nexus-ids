# data/

Datasets are **not** committed: they are large, and their licences require users to obtain them from the source and cite the authors.

```
data/
  raw/
    cicids2017_improved/CICIDS2017_improved.zip   # https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/
    unsw_nb15/UNSW_NB15_training-set.csv          # https://research.unsw.edu.au/projects/unsw-nb15-dataset (SharePoint: CSV Files/Training and Testing Sets)
    unsw_nb15/UNSW_NB15_testing-set.csv
    unsw_nb15/UNSW-NB15_1..4.csv, NUSW-NB15_features.csv, NUSW-NB15_GT.csv, UNSW-NB15_LIST_EVENTS.csv (optional)
    ton_iot/train_test_network.csv                # https://research.unsw.edu.au/projects/toniot-datasets (Train_Test_datasets/Train_Test_Network_dataset)
  processed/cicids2017_flows.parquet              # created by `nexus-ids prepare`
  demo/*.parquet                                  # created by `python scripts/make_demo_samples.py` (held-out TEST split only)
```

On the author's machine the raw files live outside the repository in `../research/datasets/raw`, and `data/raw` is a symlink to it (ignored by Git).

Integrity reference: `CICIDS2017_improved.zip`, 343,549,013 bytes, SHA-256 `97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883`.

Required citations: see [docs/DATASET_CARD.md](../docs/DATASET_CARD.md).
