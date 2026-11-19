"""1D analogues of semantic segmentation, instance-level analysis and detection (PBL item 8).

Network traffic is not an image, so R-CNN-family region proposals over pixels do not apply. The
transferable *tasks* do, once each host's flow timeline is treated as a 1-D signal:

* semantic segmentation   label every flow of a host timeline   -> per-class IoU (Jaccard) and mIoU
* instance-level analysis group consecutive flows of one class   -> "attack instances" (episodes)
* detection               predicted instances vs ground-truth instances, matched greedily at
                          temporal IoU >= tau (on flow-index intervals within a session), giving
                          precision / recall / F1 per class - the 1-D counterpart of box-level AP@IoU.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def per_class_iou(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[int, float]:
    out = {}
    for c in range(n_classes):
        t, p = y_true == c, y_pred == c
        union = (t | p).sum()
        if t.sum() > 0:
            out[c] = float((t & p).sum() / union) if union else 0.0
    return out


def extract_instances(labels: np.ndarray, sessions: np.ndarray, benign: int = 0) -> list[tuple[int, int, int, int]]:
    """Maximal runs of identical non-benign labels inside one session: (session, start, end_excl, class)."""
    out = []
    n = len(labels)
    i = 0
    while i < n:
        c = labels[i]
        j = i + 1
        while j < n and labels[j] == c and sessions[j] == sessions[i]:
            j += 1
        if c != benign:
            out.append((int(sessions[i]), i, j, int(c)))
        i = j
    return out


def detection_metrics(y_true: np.ndarray, y_pred: np.ndarray, sessions: np.ndarray, classes: list[str],
                      iou_thr: float = 0.5, benign: int = 0) -> dict[str, Any]:
    gt = extract_instances(y_true, sessions, benign)
    pr = extract_instances(y_pred, sessions, benign)
    res: dict[str, Any] = {"iou_threshold": iou_thr, "per_class": {}}
    tps = fps = fns = 0
    for c in range(len(classes)):
        if c == benign:
            continue
        g = [x for x in gt if x[3] == c]
        p = [x for x in pr if x[3] == c]
        if not g and not p:
            continue
        by_sess: dict[int, list[int]] = {}
        for k, x in enumerate(g):
            by_sess.setdefault(x[0], []).append(k)
        matched = set()
        tp = 0
        for x in sorted(p, key=lambda t: -(t[2] - t[1])):
            best, bk = 0.0, -1
            for k in by_sess.get(x[0], []):
                if k in matched:
                    continue
                y = g[k]
                inter = max(0, min(x[2], y[2]) - max(x[1], y[1]))
                iou = inter / (max(x[2], y[2]) - min(x[1], y[1]))
                if iou > best:
                    best, bk = iou, k
            if best >= iou_thr:
                matched.add(bk); tp += 1
        fp, fn = len(p) - tp, len(g) - tp
        tps += tp; fps += fp; fns += fn
        res["per_class"][classes[c]] = {"gt_instances": len(g), "pred_instances": len(p), "tp": tp,
                                        "precision": tp / max(len(p), 1), "recall": tp / max(len(g), 1),
                                        "f1": 2 * tp / max(len(p) + len(g), 1)}
    res["micro"] = {"tp": tps, "fp": fps, "fn": fns, "precision": tps / max(tps + fps, 1),
                    "recall": tps / max(tps + fns, 1), "f1": 2 * tps / max(2 * tps + fps + fns, 1)}
    present = [v["f1"] for v in res["per_class"].values() if v["gt_instances"] > 0]
    res["macro_f1"] = float(np.mean(present)) if present else float("nan")
    return res


def segmentation_report(y_true: np.ndarray, y_pred: np.ndarray, sessions: np.ndarray, classes: list[str]) -> dict[str, Any]:
    iou = per_class_iou(y_true, y_pred, len(classes))
    return {"per_class_iou": {classes[c]: v for c, v in iou.items()}, "miou": float(np.mean(list(iou.values()))),
            "detection_iou_0.5": detection_metrics(y_true, y_pred, sessions, classes, 0.5),
            "detection_iou_0.3": detection_metrics(y_true, y_pred, sessions, classes, 0.3)}
