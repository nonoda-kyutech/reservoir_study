"""Evaluation metrics for classification and anomaly detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_report(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def _valid(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    mask = np.isfinite(s)
    return y[mask], s[mask]


def best_f1_threshold(y_true, scores) -> tuple[float, float]:
    """Return ``(best_f1, threshold)`` over all thresholds of the PR curve."""
    y, s = _valid(y_true, scores)
    if y.sum() == 0:
        return 0.0, float(np.max(s))
    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return float(f1[i]), float(thresholds[i]) if len(thresholds) else float(np.max(s))


def anomaly_report(y_true, scores, threshold: float | None = None) -> dict:
    """ROC-AUC, PR-AUC, best achievable F1 and (optionally) metrics at ``threshold``."""
    y, s = _valid(y_true, scores)
    out: dict = {"n": int(len(y)), "anomaly_ratio": float(y.mean()) if len(y) else 0.0}
    if 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["pr_auc"] = float(average_precision_score(y, s))
        out["best_f1"], out["best_f1_threshold"] = best_f1_threshold(y, s)
    if threshold is not None:
        pred = (s >= threshold).astype(int)
        out["threshold"] = float(threshold)
        out["precision"] = float(precision_score(y, pred, zero_division=0))
        out["recall"] = float(recall_score(y, pred, zero_division=0))
        out["f1"] = float(f1_score(y, pred, zero_division=0))
    return out
