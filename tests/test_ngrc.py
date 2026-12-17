import numpy as np
import pytest

from reservoir.factory import build_classifier, build_detector, build_reservoir
from reservoir.metrics import anomaly_report
from reservoir.reservoirs import NGRC


def test_ngrc_features_match_definition():
    u = np.arange(1.0, 6.0)[:, None] * np.array([[1.0, 10.0]])  # (5, 2)
    ng = NGRC(delays=2, stride=2, order=2)
    out = ng.fit_transform([u])[0]
    n_lin = 4
    assert out.shape == (5, n_lin + n_lin * (n_lin + 1) // 2)
    t = 4
    lin = np.concatenate([u[t], u[t - 2]])
    np.testing.assert_allclose(out[t, :n_lin], lin)
    quad = [lin[i] * lin[j] for i in range(n_lin) for j in range(i, n_lin)]
    np.testing.assert_allclose(out[t, n_lin:], quad)
    np.testing.assert_allclose(out[0, 2:4], 0.0)  # zero-padded delay
    assert ng.warmup == 2


def test_ngrc_order_three_and_constant(rng):
    ng = NGRC(delays=1, order=3, include_constant=True)
    out = ng.fit_transform([rng.normal(size=(4, 2))])[0]
    assert out.shape[1] == 2 + 3 + 4 + 1 == ng.n_features_out
    np.testing.assert_allclose(out[:, -1], 1.0)


def test_ngrc_feature_limit():
    with pytest.raises(ValueError):
        NGRC(delays=10, order=3, max_features=100).fit([np.zeros((3, 5))])


def test_ngrc_predicts_linear_ar_exactly(rng):
    """A linear AR(2) process is exactly representable by NG-RC linear features."""
    x = np.zeros(400)
    x[:2] = rng.normal(size=2)
    for t in range(2, 400):
        x[t] = 1.5 * x[t - 1] - 0.8 * x[t - 2] + 0.01 * rng.normal()
    det = build_detector({
        "reservoir": {"type": "ngrc", "delays": 2, "order": 1},
        "model": {"method": "prediction", "washout": 2, "alpha": 1e-8},
    }).fit([x])
    np.testing.assert_allclose(det.readout_.coef_[:, 0], [1.5, -0.8], atol=0.05)


def test_ngrc_tasks(clf_data, anomaly_data):
    X_tr, y_tr, X_te, y_te = clf_data
    clf = build_classifier({
        "reservoir": {"type": "ngrc", "delays": 3, "stride": 2},
        "model": {"representation": "mean_std", "alpha": 1.0},
    }).fit(X_tr, y_tr)
    assert clf.score(X_te, y_te) > 0.5
    det = build_detector({
        "reservoir": {"type": "ngrc", "delays": 4, "stride": 1},
        "model": {"method": "prediction", "washout": 4},
    }).fit(anomaly_data.X_train)
    assert anomaly_report(anomaly_data.y_test, det.score_samples(anomaly_data.X_test))["roc_auc"] > 0.7
