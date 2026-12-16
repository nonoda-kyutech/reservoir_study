import numpy as np
import pytest

from reservoir.factory import build_classifier, build_reservoir
from reservoir.reservoirs.topology import (
    TOPOLOGIES,
    make_input_matrix,
    make_reservoir_matrix,
    pi_digits,
    spectral_radius,
)


def test_pi_digits():
    assert "".join(map(str, pi_digits(20))) == "14159265358979323846"
    assert len(pi_digits(5000)) == 5000


@pytest.mark.parametrize("name", ["dlr", "dlrb", "scr", "crj"])
def test_structured_topologies(name, rng):
    W = make_reservoir_matrix(30, rng, name, 0.8)
    if name != "dlr":  # DLR is nilpotent (spectral radius 0)
        assert spectral_radius(W) == pytest.approx(0.8, rel=1e-6)
    np.testing.assert_allclose(W[np.arange(1, 30), np.arange(29)], W[1, 0])  # ring/line weights equal


def test_scr_and_crj_structure(rng):
    scr = TOPOLOGIES["scr"](6)
    assert scr.sum() == 6 and scr[0, 5] == 1
    crj = TOPOLOGIES["crj"](12, jump_size=3, jump_ratio=0.5)
    assert crj[0, 3] == crj[3, 0] == 0.5 and crj[9, 0] == 0.5
    assert np.allclose(crj, TOPOLOGIES["crj"](12, jump_size=3, jump_ratio=0.5))  # deterministic


def test_input_weight_kinds(rng):
    W = make_input_matrix(10, 3, rng, scaling=0.3, kind="pi_sign")
    np.testing.assert_allclose(np.abs(W), 0.3)
    # pi = 3.141592...: digits 1,4,1 -> negative; 5,9 -> positive; 2 -> negative
    np.testing.assert_array_equal(np.sign(W[:2]), [[-1, -1, -1], [1, 1, -1]])
    assert np.allclose(W, make_input_matrix(10, 3, rng, scaling=0.3, kind="pi_sign"))
    with pytest.raises(ValueError):
        make_input_matrix(3, 1, rng, kind="bogus")


def test_fully_deterministic_reservoir(rng):
    cfg = {"type": "esn", "n_units": 40, "topology": "crj", "topology_kwargs": {"jump_size": 4},
           "input_weights": "pi_sign", "seed": None}
    x = [rng.normal(size=(10, 2))]
    np.testing.assert_allclose(build_reservoir(cfg).fit_transform(x)[0],
                               build_reservoir(cfg).fit_transform(x)[0])


def test_structured_classifier(clf_data):
    X_tr, y_tr, X_te, y_te = clf_data
    clf = build_classifier({
        "reservoir": {"type": "esn", "n_units": 100, "topology": "scr", "input_weights": "pi_sign",
                      "input_scaling": 0.5, "leak_rate": 0.3},
        "model": {"representation": "last_mean"},
    }).fit(X_tr, y_tr)
    assert clf.score(X_te, y_te) > 0.5
