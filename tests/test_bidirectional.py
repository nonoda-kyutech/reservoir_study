import numpy as np
import pytest

from reservoir.factory import build_classifier, build_detector, build_reservoir
from reservoir.metrics import anomaly_report
from reservoir.representations import ModelSpace
from reservoir.reservoirs import ESN, Bidirectional


def test_bidirectional_alignment(rng):
    esn = ESN(n_units=20, leak_rate=0.5, seed=0)
    bi = Bidirectional(esn)
    seqs = [rng.normal(size=(9, 2)), rng.normal(size=(5, 2))]
    out = bi.fit_transform(seqs)
    assert [o.shape for o in out] == [(9, 40), (5, 40)]
    for s, o in zip(seqs, out):
        np.testing.assert_allclose(o[:, :20], esn.transform([s])[0])
        np.testing.assert_allclose(o[:, 20:], esn.transform([s[::-1]])[0][::-1])
    assert bi.causal is False


def test_bidirectional_independent_weights(rng):
    bi = build_reservoir({"type": "bidirectional", "share_weights": False,
                          "reservoir": {"type": "esn", "n_units": 10, "seed": 1}})
    bi.fit([rng.normal(size=(4, 1))])
    assert not np.allclose(bi.forward_.W_, bi.backward_.W_)


def test_noncausal_reservoir_rejected_for_timestep_scores():
    bi = {"type": "bidirectional", "reservoir": {"type": "esn", "n_units": 10}}
    with pytest.raises(ValueError):
        build_detector({"reservoir": bi, "model": {"method": "prediction"}})
    build_detector({"reservoir": bi, "model": {"method": "repr_mahalanobis"}})


def test_model_space_recovers_linear_dynamics(rng):
    """States from z(t+1) = A z(t) must give W ≈ A in the PCA basis."""
    A = np.array([[0.9, -0.2], [0.2, 0.9]])
    seqs = []
    for _ in range(5):
        z = np.zeros((200, 2))
        z[0] = rng.normal(size=2)
        for t in range(199):
            z[t + 1] = z[t] @ A + 0.05 * rng.normal(size=2)
        seqs.append(z)
    ms = ModelSpace(n_components=2, ridge=1e-6).fit(seqs)
    F = ms.transform(seqs)
    assert F.shape == (5, 6)
    P = ms.pca_.components_  # z_pca = (z - mu) P^T  =>  W = P A P^T
    W = F[0, :4].reshape(2, 2)
    np.testing.assert_allclose(W, P @ A @ P.T, atol=0.08)


def test_model_space_classifier(clf_data):
    X_tr, y_tr, X_te, y_te = clf_data
    clf = build_classifier({
        "reservoir": {"type": "bidirectional", "reservoir": {"type": "esn", "n_units": 80, "leak_rate": 0.5, "seed": 0}},
        "model": {"representation": "model_space", "representation_kwargs": {"n_components": 10}},
    }).fit(X_tr, y_tr)
    assert clf.score(X_te, y_te) > 0.5


def test_model_space_anomaly(anomaly_data):
    det = build_detector({
        "reservoir": {"type": "bidirectional", "reservoir": {"type": "esn", "n_units": 60, "leak_rate": 0.5, "seed": 0}},
        "model": {"method": "repr_mahalanobis", "representation": "model_space"},
    }).fit(anomaly_data.X_train)
    assert anomaly_report(anomaly_data.y_test, det.score_samples(anomaly_data.X_test))["roc_auc"] > 0.6
