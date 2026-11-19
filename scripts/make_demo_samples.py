"""Cut dashboard demo samples from the held-out TEST split only (never seen in training / model selection).

    python scripts/make_demo_samples.py      ->  data/demo/*.parquet   (git-ignored; regenerate locally)
Times are UTC (the improved CIC-IDS2017 release stores UTC; the CIC web page lists local time = UTC-3).
"""

import pandas as pd

from nexus_ids.utils import load_config, path

WINDOWS = {
    "tuesday_bruteforce_FTP_SSH": ("tuesday", "12:00", "18:10"),
    "wednesday_DoS_and_heartbleed": ("wednesday", "12:40", "18:40"),
    "thursday_morning_web_attacks": ("thursday", "12:00", "13:50"),
    "thursday_afternoon_infiltration_then_internal_scan": ("thursday", "17:00", "19:00"),
    "friday_botnet_portscan_ddos": ("friday", "12:50", "19:30"),
    "monday_benign_only": ("monday", "13:00", "16:00"),
}
DATES = {"monday": "2017-07-03", "tuesday": "2017-07-04", "wednesday": "2017-07-05", "thursday": "2017-07-06", "friday": "2017-07-07"}


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(path(cfg["cicids2017"]["processed"]))
    te = df[df["split"] == "test"].drop(columns=["split", "split_random", "is_dup"])
    out = path("data/demo"); out.mkdir(parents=True, exist_ok=True)
    for name, (day, a, b) in WINDOWS.items():
        lo, hi = pd.Timestamp(f"{DATES[day]} {a}"), pd.Timestamp(f"{DATES[day]} {b}")
        s = te[(te["timestamp"] >= lo) & (te["timestamp"] <= hi)]
        s.to_parquet(out / f"{name}.parquet")
        print(f"{name}: {len(s):,} flows  {s['family'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
