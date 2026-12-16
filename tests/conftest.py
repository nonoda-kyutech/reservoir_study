import numpy as np
import pytest

from reservoir.data import make_anomaly, make_anomaly_stream, make_classification


@pytest.fixture(scope="session")
def clf_data():
    X, y = make_classification(n_samples=240, seed=0)
    return X[:160], y[:160], X[160:], y[160:]


@pytest.fixture(scope="session")
def anomaly_data():
    return make_anomaly(n_train=80, n_val=40, n_test=60, seed=1)


@pytest.fixture(scope="session")
def anomaly_stream():
    return make_anomaly_stream(length=3000, n_anomalies=8, seed=2)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
