import numpy as np
import pytest

from reservoir.factory import build_classifier, build_reservoir
from reservoir.reservoirs import ESN, DeepESN


def test_deep_esn_shapes(rng):
    deep = DeepESN(n_layers=3, n_units=[20, 30, 40], include_input=True, seed=0)
    out = deep.fit_transform([rng.normal(size=(15, 2)), rng.normal(size=(9, 2))])
    assert [o.shape for o in out] == [(15, 92), (9, 92)]
    assert deep.n_features_out == 92
    last = DeepESN(n_layers=3, n_units=20, output_layers="last", seed=0)
    assert last.fit_transform([rng.normal(size=(5, 2))])[0].shape == (5, 20)


def test_single_layer_equals_esn(rng):
    x = [rng.normal(size=(12, 3))]
    a = DeepESN(n_layers=1, n_units=25, leak_rate=0.4, seed=7).fit_transform(x)[0]
    b = ESN(n_units=25, leak_rate=0.4, seed=7).fit_transform(x)[0]
    np.testing.assert_allclose(a, b)


def test_layers_are_stacked(rng):
    deep = DeepESN(n_layers=2, n_units=10, inter_scaling=0.5, seed=0)
    u = rng.normal(size=(8, 1))
    out = deep.fit_transform([u])[0]
    l1, l2 = deep.layers_
    np.testing.assert_allclose(out[:, :10], l1.transform([u])[0])
    np.testing.assert_allclose(out[:, 10:], l2.transform([out[:, :10]])[0])
    assert l2.W_in_.shape == (10, 10)


def test_per_layer_values_and_validation():
    deep = build_reservoir({"type": "deep_esn", "n_layers": 2, "leak_rate": [1.0, 0.1], "seed": 0})
    deep.fit([np.zeros((3, 1))])
    assert deep.layers_[1].leak_.mean() == pytest.approx(0.1)
    with pytest.raises(ValueError):
        build_reservoir({"type": "deep_esn", "n_layers": 2, "n_units": [10]}).fit([np.zeros((3, 1))])


def test_deep_dts_layers_with_ip(rng):
    deep = DeepESN(n_layers=2, n_units=15, layer_type="dts_esn", leak_min=[0.5, 0.05],
                   intrinsic_plasticity=True, seed=0)
    deep.fit([rng.normal(size=(50, 1)) for _ in range(3)])
    assert all(not np.allclose(layer.gain_, 1.0) for layer in deep.layers_)
    assert deep.layers_[1].leak_.min() >= 0.05


def test_deep_esn_classifier(clf_data):
    X_tr, y_tr, X_te, y_te = clf_data
    clf = build_classifier({
        "reservoir": {"type": "deep_esn", "n_layers": 3, "n_units": 50, "leak_rate": 0.3, "seed": 0},
        "model": {"representation": "last_mean"},
    }).fit(X_tr, y_tr)
    assert clf.score(X_te, y_te) > 0.5
