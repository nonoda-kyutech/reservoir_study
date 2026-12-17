"""End-to-end experiment helpers shared by the CLI and the hyper-parameter optimiser."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .data import (
    AnomalyDataset,
    AnomalyStream,
    StreamSuite,
    load_nab,
    load_nab_suite,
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


#: default tuning categories for ``nab_suite`` (31 series, 19 with validation anomalies)
DEFAULT_NAB_SUITE = "realKnownCause,realAWSCloudwatch,realTraffic"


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
    source: str = "ucr", name: str | None = "ECG5000", normal_class=None, seed=0, holdout=None
) -> AnomalyDataset | AnomalyStream | StreamSuite:
    if source == "ucr":
        return load_ucr_anomaly(name or "ECG5000", normal_class=normal_class, seed=seed)
    if source == "nab":
        return load_nab(name) if name else load_nab()
    if source == "synthetic":
        return make_anomaly(seed=seed)
    if source == "nab_suite":
        return load_nab_suite(name or DEFAULT_NAB_SUITE, holdout=holdout)
    if source == "synthetic_stream":
        return make_anomaly_stream(seed=seed)
    if source == "synthetic_suite":
        return StreamSuite(
            streams=[make_anomaly_stream(length=3000, seed=seed + i) for i in range(3)],
            holdout=[make_anomaly_stream(length=3000, seed=seed + 100)] if holdout else [],
            name="synthetic_suite",
        )
    raise ValueError(f"Unknown anomaly source {source!r}")


def run_classification(config: dict, data: ClassificationData) -> dict:
    t0 = time.perf_counter()
    clf = build_classifier(config).fit(data.X_train, data.y_train)
    t_fit = time.perf_counter() - t0
    res = {"train": clf.evaluate(data.X_train, data.y_train), "test": clf.evaluate(data.X_test, data.y_test)}
    res["fit_seconds"] = t_fit
    return res


def fit_score_stream(config: dict, stream: AnomalyStream):
    """Fit a detector on the normal training segments of ``stream`` and score
    the whole (continuous) stream. Returns ``(detector, scores)``."""
    det = build_detector(config)
    det.fit(stream.normal_train_segments())
    return det, det.score_stream(stream.values)


def _stream_report(det, stream: AnomalyStream, scores: np.ndarray) -> dict:
    """Validation/test report; the threshold is chosen on the validation labels
    (or the training-score quantile if the validation segment has no anomaly)."""
    val, test = stream.segment("val"), stream.segment("test")
    thr = det.threshold_
    if stream.labels[val].any():
        _, thr = best_f1_threshold(stream.labels[val], scores[val])
    return {
        "quantile_threshold": det.threshold_,
        "val": anomaly_report(stream.labels[val], scores[val], thr),
        "test": anomaly_report(stream.labels[test], scores[test], thr),
    }


REPORT_KEYS = ("roc_auc", "pr_auc", "best_f1", "precision", "recall", "f1")


def macro_average(reports: list[dict]) -> dict:
    """Mean of each metric over the reports where it is defined."""
    out: dict = {}
    for key in REPORT_KEYS:
        vals = [r[key] for r in reports if key in r and np.isfinite(r[key])]
        if vals:
            out[key] = float(np.mean(vals))
    out["n_series"] = sum("roc_auc" in r for r in reports)  # series with both classes
    return out


def run_anomaly_suite(config: dict, suite: StreamSuite) -> dict:
    """Evaluate one configuration on every series of a suite.

    * tuning series: per-series validation/test reports (threshold from the
      validation labels) and their macro averages;
    * held-out series: scored after their training segment with the
      training-quantile threshold; labels of the evaluated part are never
      used (training-segment labels only remove anomaly windows from the
      training data, as for every NAB series).
    """
    t0 = time.perf_counter()

    def key(table: dict, name: str) -> str:  # keep every series even if names repeat
        k, i = name or "series", 1
        while k in table:
            i += 1
            k = f"{name}#{i}"
        return k

    per_series: dict = {}
    for stream in suite.streams:
        det, scores = fit_score_stream(config, stream)
        per_series[key(per_series, stream.name)] = _stream_report(det, stream, scores)
    holdout: dict = {}
    for stream in suite.holdout:
        det, scores = fit_score_stream(config, stream)
        seg = slice(stream.train_end, len(stream.values))
        holdout[key(holdout, stream.name)] = anomaly_report(stream.labels[seg], scores[seg], det.threshold_)
    res = {
        "val": macro_average([r["val"] for r in per_series.values()]),
        "test": macro_average([r["test"] for r in per_series.values()]),
    }
    if holdout:
        res["holdout"] = macro_average(list(holdout.values()))
    res["per_series"] = per_series
    if holdout:
        res["holdout_per_series"] = holdout
    res["seconds"] = time.perf_counter() - t0
    return res


def run_anomaly(config: dict, data: AnomalyDataset | AnomalyStream | StreamSuite) -> dict:
    """Fit on normal data, pick the threshold on the labelled validation split,
    and report metrics on the validation and test splits."""
    if isinstance(data, StreamSuite):
        return run_anomaly_suite(config, data)
    t0 = time.perf_counter()
    if isinstance(data, AnomalyStream):
        det, scores = fit_score_stream(config, data)
        res = _stream_report(det, data, scores)
    else:
        det = build_detector(config)
        det.fit(data.X_train)
        val_scores = det.score_samples(data.X_val)
        thr = det.fit_threshold_from_labels(val_scores, data.y_val)
        res = {
            "val": anomaly_report(data.y_val, val_scores, thr),
            "test": anomaly_report(data.y_test, det.score_samples(data.X_test), thr),
        }
    res["seconds"] = time.perf_counter() - t0
    return res
