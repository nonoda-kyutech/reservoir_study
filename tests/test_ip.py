import numpy as np
import pytest

from reservoir.factory import build_detector
from reservoir.metrics import anomaly_report
from reservoir.reservoirs import DTSESN, ESN


def _kl_to_target(states, mu, sigma):
    """KL(N(m, s^2) || N(mu, sigma^2)) averaged over neurons."""
    m, s = states.mean(0), states.std(0) + 1e-12
    return np.mean(np.log(sigma / s) + (s**2 + (m - mu) ** 2) / (2 * sigma**2) - 0.5)


def test_ip_moves_distribution_towards_target(rng):
    u = [rng.normal(size=(400, 2)) for _ in range(4)]
    kwargs = dict(n_units=80, input_scaling=3.0, spectral_radius=0.9, seed=0)
    plain = ESN(**kwargs).fit(u)
    ip = ESN(**kwargs, intrinsic_plasticity=True, ip_std=0.2, ip_lr=1e-3, ip_epochs=10).fit(u)
    test = [rng.normal(size=(400, 2))]
    s_plain = plain.transform(test)[0][50:]
    s_ip = ip.transform(test)[0][50:]
    assert _kl_to_target(s_ip, 0.0, 0.2) < 0.2 * _kl_to_target(s_plain, 0.0, 0.2)
    assert s_ip.std(0).mean() == pytest.approx(0.2, abs=0.05)
    assert not np.allclose(ip.gain_, 1.0)


def test_ip_disabled_keeps_identity_gain(rng):
    esn = ESN(n_units=20, seed=0).fit([rng.normal(size=(30, 1))])
    np.testing.assert_array_equal(esn.gain_, 1.0)
    np.testing.assert_array_equal(esn.ip_bias_, 0.0)


def test_ip_requires_tanh():
    with pytest.raises(ValueError):
        ESN(n_units=5, activation="identity", intrinsic_plasticity=True).fit([np.zeros((3, 1))])


def test_ip_with_dts_esn_and_detector(anomaly_data):
    res = DTSESN(n_units=60, leak_min=0.05, intrinsic_plasticity=True, seed=0)
    res.fit(anomaly_data.X_train)
    assert not np.allclose(res.gain_, 1.0)
    det = build_detector({
        "reservoir": {"type": "dts_esn", "n_units": 80, "include_input": True,
                      "intrinsic_plasticity": True, "seed": 0},
        "model": {"method": "prediction"},
    }).fit(anomaly_data.X_train)
    assert anomaly_report(anomaly_data.y_test, det.score_samples(anomaly_data.X_test))["roc_auc"] > 0.7
