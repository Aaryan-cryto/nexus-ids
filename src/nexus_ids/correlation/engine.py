"""Attack-event correlation: flows -> events -> incidents -> (possible) multi-stage campaigns.

Stage 1  suspicious flows    pred != BENIGN, or anomaly score above its calibrated threshold.
Stage 2  events              consecutive suspicious flows with the same (src, dst, predicted class)
                             and gaps <= ``event_gap_s`` are merged into one event with counts,
                             distinct ports, rate, byte volume, mean confidence, max anomaly.
Stage 3  incidents           events are linked when they share a host and occur within
                             ``incident_horizon_s`` of each other (union-find). Each link stores its
                             rationale: SAME_SOURCE, SAME_TARGET, or PIVOT (the target of an earlier
                             event is the source of a later one - the signature of lateral movement).
Stage 4  stage analysis      events are mapped to ATT&CK tactics; an incident is called
                             "multi-stage (inferred)" only if it contains >= 2 distinct tactics in
                             kill-chain order AND a PIVOT or SAME_SOURCE link connects them.

Evidence vs inference. Host identity (IP equality) and time order are *verified* from the data.
Causality between events is never observed in flow records; every multi-stage conclusion is marked
``inferred`` and carries its rationale. Caveat specific to CIC-IDS2017: external attackers are
NAT-ed to the firewall address 172.16.0.1, so different external actors share one source IP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from nexus_ids.threat_intel.attack_mapping import TACTIC_ORDER, map_label
from nexus_ids.utils import to_epoch_seconds

BASE_SEVERITY = {"BENIGN": 0, "PortScan": 2, "BruteForce": 3, "WebAttack": 3, "DoS": 3, "DDoS": 4, "Botnet": 4,
                 "Infiltration": 4, "Heartbleed": 4, "ANOMALY": 1}
SEVERITY_NAMES = {0: "info", 1: "low", 2: "medium", 3: "high", 4: "critical"}


@dataclass
class CorrelationConfig:
    event_gap_s: float = 60.0
    incident_horizon_s: float = 1800.0
    benign_label: str = "BENIGN"
    dataset: str = "cicids2017"


def severity(label: str, confidence: float, anomaly_flag: bool) -> str:
    base = BASE_SEVERITY.get(label, 2)
    if label == "BENIGN" and anomaly_flag:
        base = 1
    if confidence < 0.6 and base > 1:
        base -= 1  # uncertain predictions are downgraded one level
    return SEVERITY_NAMES[base]


def build_events(flows: pd.DataFrame, cfg: CorrelationConfig) -> pd.DataFrame:
    """flows: timestamp, src_ip, dst_ip, dst_port, protocol, pred_label, confidence, anomaly_score,
    anomaly_flag, [bytes], [true_label]."""
    sus = flows[(flows["pred_label"] != cfg.benign_label) | flows["anomaly_flag"]].copy()
    if sus.empty:
        return pd.DataFrame()
    sus["event_label"] = np.where(sus["pred_label"] == cfg.benign_label, "ANOMALY", sus["pred_label"])
    sus = sus.sort_values(["src_ip", "dst_ip", "event_label", "timestamp"], kind="mergesort")
    ts = to_epoch_seconds(sus["timestamp"])
    key = (sus["src_ip"].astype(str) + "|" + sus["dst_ip"].astype(str) + "|" + sus["event_label"]).to_numpy()
    brk = np.r_[True, (key[1:] != key[:-1]) | (np.diff(ts) > cfg.event_gap_s)]
    sus["event_id"] = np.cumsum(brk) - 1
    agg: dict[str, Any] = dict(start=("timestamp", "min"), end=("timestamp", "max"), src_ip=("src_ip", "first"),
                               dst_ip=("dst_ip", "first"), label=("event_label", "first"), n_flows=("timestamp", "size"),
                               distinct_dst_ports=("dst_port", "nunique"), protocols=("protocol", lambda s: sorted(set(map(int, s)))),
                               mean_confidence=("confidence", "mean"), max_anomaly=("anomaly_score", "max"))
    if "bytes" in sus:
        agg["total_bytes"] = ("bytes", "sum")
    if "true_label" in sus:
        agg["true_labels"] = ("true_label", lambda s: dict(s.value_counts().head(3)))
    ev = sus.groupby("event_id").agg(**agg).reset_index()
    dur = (ev["end"] - ev["start"]).dt.total_seconds()
    ev["duration_s"] = dur
    ev["rate_flows_per_s"] = ev["n_flows"] / dur.clip(lower=1.0)
    ev["severity"] = [severity(l, c, l == "ANOMALY") for l, c in zip(ev["label"], ev["mean_confidence"])]
    ev["pattern"] = [_pattern(r) for r in ev.itertuples()]
    att = [map_label(l, cfg.dataset) for l in ev["label"]]
    ev["attack_technique"] = [a[0]["technique_id"] if a else "" for a in att]
    ev["attack_tactic_id"] = [a[0]["tactic_id"] if a else "" for a in att]
    ev["attack_tactic"] = [a[0]["tactic"] if a else "" for a in att]
    ev["attack_certainty"] = [a[0]["certainty"] if a else "" for a in att]
    return ev.sort_values("start").reset_index(drop=True)


def _pattern(r) -> str:
    parts = []
    if r.n_flows >= 20 and r.distinct_dst_ports >= 20:
        parts.append(f"port fan-out ({r.distinct_dst_ports} ports)")
    elif r.n_flows >= 20:
        parts.append(f"repeated connections ({r.n_flows} flows)")
    if r.rate_flows_per_s >= 10:
        parts.append(f"high rate ({r.rate_flows_per_s:.0f} flows/s)")
    if r.label == "ANOMALY":
        parts.append("statistically unusual for benign traffic")
    return "; ".join(parts) or "isolated suspicious flow(s)"


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def correlate(events: pd.DataFrame, cfg: CorrelationConfig) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Return (events with incident_id, list of incident summaries with link rationale)."""
    if events.empty:
        return events, []
    n = len(events)
    uf = _UF(n)
    links: list[tuple[int, int, str]] = []
    st = to_epoch_seconds(events["start"])
    en = to_epoch_seconds(events["end"])
    src, dst = events["src_ip"].astype(str).to_numpy(), events["dst_ip"].astype(str).to_numpy()
    order = np.argsort(st)
    # sweep: compare each event with events that start within the horizon after it ends
    for a_pos, i in enumerate(order):
        for j in order[a_pos + 1:]:
            if st[j] - en[i] > cfg.incident_horizon_s:
                break
            reason = None
            if dst[i] == src[j] and src[i] != src[j]:
                reason = "PIVOT"
            elif src[i] == src[j]:
                reason = "SAME_SOURCE"
            elif dst[i] == dst[j]:
                reason = "SAME_TARGET"
            if reason:
                uf.union(i, j)
                if len(links) < 200000:
                    links.append((int(i), int(j), reason))
    roots = np.array([uf.find(i) for i in range(n)])
    _, inc = np.unique(roots, return_inverse=True)
    events = events.copy()
    events["incident_id"] = inc
    incidents = []
    link_df = pd.DataFrame(links, columns=["a", "b", "reason"]) if links else pd.DataFrame(columns=["a", "b", "reason"])
    link_df["incident"] = inc[link_df["a"].to_numpy(dtype=int)] if len(link_df) else []
    for k, g in events.groupby("incident_id"):
        g = g.sort_values("start")
        tactics = [t for t in g["attack_tactic_id"] if t]
        uniq_tactics = list(dict.fromkeys(tactics))
        reasons = link_df.loc[link_df["incident"] == k, "reason"].value_counts().to_dict() if len(link_df) else {}
        ordered = [TACTIC_ORDER.index(t) for t in uniq_tactics if t in TACTIC_ORDER]
        progression = len(set(ordered)) >= 2 and ordered == sorted(ordered)
        multi = len(set(uniq_tactics)) >= 2 and (reasons.get("PIVOT", 0) > 0 or reasons.get("SAME_SOURCE", 0) > 0)
        rationale = []
        if reasons.get("PIVOT"):
            rationale.append(f"{reasons['PIVOT']} pivot link(s): a target host later acts as a source")
        if reasons.get("SAME_SOURCE"):
            rationale.append(f"{reasons['SAME_SOURCE']} link(s) share the acting source host")
        if reasons.get("SAME_TARGET"):
            rationale.append(f"{reasons['SAME_TARGET']} link(s) share the targeted host")
        sev_rank = {v: k2 for k2, v in SEVERITY_NAMES.items()}
        incidents.append({
            "incident_id": int(k), "start": g["start"].min(), "end": g["end"].max(), "n_events": int(len(g)),
            "n_flows": int(g["n_flows"].sum()), "hosts": sorted(set(g["src_ip"]) | set(g["dst_ip"]))[:20],
            "labels": g["label"].value_counts().to_dict(), "tactics_in_order": [t for t in g["attack_tactic"] if t][:50],
            "distinct_tactics": uniq_tactics, "kill_chain_progression": bool(progression),
            "assessment": "multi-stage (inferred)" if multi else ("single-stage" if len(g) else ""),
            "max_severity": SEVERITY_NAMES[max(sev_rank[s] for s in g["severity"])],
            "link_reasons": reasons, "rationale": "; ".join(rationale) or "single event",
            "evidence_note": "host identity and ordering are observed; causal links between events are inferred",
        })
    incidents.sort(key=lambda d: (-["info", "low", "medium", "high", "critical"].index(d["max_severity"]), d["start"]))
    return events, incidents
