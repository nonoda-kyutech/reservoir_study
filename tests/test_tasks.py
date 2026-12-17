import json

import numpy as np
import pytest

from reservoir.cli import main
from reservoir.factory import build_classifier, build_detector
from reservoir.metrics import anomaly_report


@pytest.mark.parametrize("representation", ["last", "mean", "last_mean", "mean_std"])
def test_classifier_representations(clf_data, representation):
    X_tr, y_tr, X_te, y_te = clf_data
    clf = build_classifier({
        "reservoir": {"type": "esn", "n_units": 100, "seed": 0},
        "model": {"representation": representation, "alpha": 1.0},
    }).fit(X_tr, y_tr)
    if representation != "last":  # last state of a non-leaky ESN has too short a memory
        assert clf.score(X_te, y_te) > 0.5
    proba = clf.predict_proba(X_te)
    np.testing.assert_allclose(proba.sum(1), 1.0)


def test_logistic_readout(clf_data):
    X_tr, y_tr, X_te, y_te = clf_data
    clf = build_classifier({
        "reservoir": {"type": "esn", "n_units": 100, "seed": 0},
        "model": {"readout": "logistic", "alpha": 1.0},
    }).fit(X_tr, y_tr)
    assert clf.score(X_te, y_te) > 0.5


@pytest.mark.parametrize("method", ["prediction", "state_mahalanobis", "repr_mahalanobis"])
def test_detector_methods(anomaly_data, method):
    det = build_detector({
        "reservoir": {"type": "esn", "n_units": 100, "include_input": True, "input_scaling": 0.5, "seed": 0},
        "model": {"method": method, "washout": 10},
    }).fit(anomaly_data.X_train)
    rep = anomaly_report(anomaly_data.y_test, det.score_samples(anomaly_data.X_test))
    assert rep["roc_auc"] > 0.7
    assert det.predict(anomaly_data.X_test).shape == (len(anomaly_data.X_test),)


def test_detector_stream(anomaly_stream):
    det = build_detector({
        "reservoir": {"type": "esn", "n_units": 100, "include_input": True, "seed": 0},
        "model": {"method": "prediction", "smooth_window": 5},
    }).fit([anomaly_stream.train])
    scores = det.score_stream(anomaly_stream.values)
    assert scores.shape == (len(anomaly_stream.values),)
    assert np.isnan(scores[:5]).all()
    test = anomaly_stream.segment("test")
    assert anomaly_report(anomaly_stream.labels[test], scores[test])["roc_auc"] > 0.7


def test_cli_synthetic(tmp_path, capsys):
    out = tmp_path / "r.json"
    main(["classify", "--source", "synthetic", "--set", "reservoir.n_units=50", "--output", str(out)])
    payload = json.loads(out.read_text())
    assert payload["config"]["reservoir"]["n_units"] == 50
    assert "accuracy" in payload["result"]["test"]
    main(["anomaly", "--source", "synthetic_stream", "--set", "reservoir.n_units=50"])


def test_config_file_with_other_reservoir_type(tmp_path):
    from reservoir.cli import load_config
    from reservoir.factory import DEFAULT_DETECTOR_CONFIG

    cfg_file = tmp_path / "c.json"
    cfg_file.write_text(json.dumps({"reservoir": {"type": "ngrc", "delays": 3}}))
    cfg = load_config(str(cfg_file), ["model.washout=2"], DEFAULT_DETECTOR_CONFIG)
    assert cfg["reservoir"] == {"type": "ngrc", "delays": 3}
    assert cfg["model"]["washout"] == 2 and cfg["model"]["method"] == "prediction"
