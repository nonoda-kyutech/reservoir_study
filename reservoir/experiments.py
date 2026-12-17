"""End-to-end experiment helpers shared by the CLI and the hyper-parameter optimiser."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .data import (
    AnomalyDataset,
    AnomalyStream,
    load_nab,
    load_ucr,
    load_ucr_anomaly,
    make_anomaly,
    make_anomaly_stream,
    make_classification,
)
from .factory import build_classifier, build_detector
from .metrics import anomaly_report, best_f1_threshold


@dataclass
class ClassificationData:
    X_train: list
    y_train: np.ndarray
    X_test: list
    y_test: np.ndarray
    name: str = ""


def load_classification_data(source: str = "ucr", name: str = "JapaneseVowels", seed=0):
    if source == "ucr":
        X_tr, y_tr = load_ucr(name, "train")
        X_te, y_te = load_ucr(name, "test")
    elif source == "synthetic":
        X, y = make_classification(n_samples=400, seed=seed)
        X_tr, y_tr, X_te, y_te = X[:200], y[:200], X[200:], y[200:]
        name = "synthetic"
    else:
        raise ValueError(f"Unknown classification source {source!r}")
    return ClassificationData(X_tr, y_tr, X_te, y_te, name)


def load_anomaly_data(
    source: str = "ucr", name: str | None = "ECG5000", normal_class=None, seed=0
) -> AnomalyDataset | AnomalyStream:
    if source == "ucr":
        return load_ucr_anomaly(name or "ECG5000", normal_class=normal_class, seed=seed)
    if source == "nab":
        return load_nab(name) if name else load_nab()
    if source == "synthetic":
        return make_anomaly(seed=seed)
    if source == "synthetic_stream":
        return make_anomaly_stream(seed=seed)
    raise ValueError(f"Unknown anomaly source {source!r}")


def run_classification(config: dict, data: ClassificationData) -> dict:
    t0 = time.perf_counter()
    clf = build_classifier(config).fit(data.X_train, data.y_train)
    t_fit = time.perf_counter() - t0
    res = {"train": clf.evaluate(data.X_train, data.y_train), "test": clf.evaluate(data.X_test, data.y_test)}
    res["fit_seconds"] = t_fit
    return res


def run_anomaly(config: dict, data: AnomalyDataset | AnomalyStream) -> dict:
    """Fit on normal data, pick the threshold on the labelled validation split,
    and report metrics on the validation and test splits."""
    t0 = time.perf_counter()
    det = build_detector(config)
    if isinstance(data, AnomalyStream):
        det.fit(data.normal_train_segments())
        scores = det.score_stream(data.values)
        val, test = data.segment("val"), data.segment("test")
        _, thr = best_f1_threshold(data.labels[val], scores[val])
        res = {
            "quantile_threshold": det.threshold_,
            "val": anomaly_report(data.labels[val], scores[val], thr),
            "test": anomaly_report(data.labels[test], scores[test], thr),
        }
    else:
        det.fit(data.X_train)
        val_scores = det.score_samples(data.X_val)
        thr = det.fit_threshold_from_labels(val_scores, data.y_val)
        res = {
            "val": anomaly_report(data.y_val, val_scores, thr),
            "test": anomaly_report(data.y_test, det.score_samples(data.X_test), thr),
        }
    res["seconds"] = time.perf_counter() - t0
    return res
