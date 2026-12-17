import numpy as np
import pytest

from reservoir.factory import build_reservoir
from reservoir.reservoirs import ESN
from reservoir.reservoirs.topology import spectral_radius


def test_esn_shapes_and_spectral_radius(rng):
    esn = ESN(n_units=50, spectral_radius=0.8, include_input=True, seed=0)
    out = esn.fit_transform([rng.normal(size=(20, 3)), rng.normal(size=(7, 3))])
    assert [o.shape for o in out] == [(20, 53), (7, 53)]
    assert spectral_radius(esn.W_) == pytest.approx(0.8, rel=1e-6)


def test_batching_does_not_change_states(rng):
    """Padding inside a batch must not leak into shorter sequences."""
    esn = ESN(n_units=40, seed=1)
    seqs = [rng.normal(size=(n, 2)) for n in (5, 17, 11)]
    together = esn.fit_transform(seqs)
    for s, t in zip(seqs, together):
        np.testing.assert_allclose(esn.transform([s])[0], t, atol=1e-12)


def test_seed_reproducible(rng):
    x = [rng.normal(size=(10, 1))]
    a = build_reservoir({"type": "esn", "n_units": 30, "seed": 3}).fit_transform(x)[0]
    b = build_reservoir({"type": "esn", "n_units": 30, "seed": 3}).fit_transform(x)[0]
    np.testing.assert_array_equal(a, b)


def test_echo_state_property(rng):
    """With rho < 1, different initial transients converge (fading memory)."""
    esn = ESN(n_units=60, spectral_radius=0.5, seed=0)
    u = rng.normal(size=(200, 1))
    prefix = rng.normal(size=(30, 1)) * 3
    a = esn.fit_transform([u])[0]
    b = esn.transform([np.vstack([prefix, u])])[0][30:]
    assert np.abs(a[-1] - b[-1]).max() < 1e-6


def test_leak_rate_one_equals_standard_esn(rng):
    x = [rng.normal(size=(15, 2))]
    a = ESN(n_units=30, seed=0).fit_transform(x)[0]
    b = ESN(n_units=30, leak_rate=1.0, seed=0).fit_transform(x)[0]
    np.testing.assert_allclose(a, b)


def test_leaky_integration_matches_formula(rng):
    esn = ESN(n_units=20, leak_rate=0.3, seed=0)
    u = rng.normal(size=(5, 1))
    out = esn.fit_transform([u])[0]
    h = np.zeros(20)
    for t in range(5):
        h = 0.7 * h + 0.3 * np.tanh(esn.W_in_ @ u[t] + esn.W_ @ h + esn.b_)
    np.testing.assert_allclose(out[-1], h, atol=1e-12)


def test_small_leak_rate_slows_dynamics(rng):
    u = [rng.normal(size=(300, 1))]
    fast = ESN(n_units=50, leak_rate=1.0, seed=0).fit_transform(u)[0]
    slow = ESN(n_units=50, leak_rate=0.05, seed=0).fit_transform(u)[0]
    assert np.abs(np.diff(slow, axis=0)).mean() < np.abs(np.diff(fast, axis=0)).mean() / 5


def test_invalid_leak_rate():
    with pytest.raises(ValueError):
        ESN(n_units=10, leak_rate=0.0).fit([np.zeros((3, 1))])


def test_dts_esn_leak_distribution():
    from reservoir.reservoirs import DTSESN

    esn = DTSESN(n_units=2000, leak_min=0.001, leak_max=1.0, seed=0).fit([np.zeros((2, 1))])
    assert esn.leak_.min() >= 0.001 and esn.leak_.max() <= 1.0
    # log-uniform: each decade holds about a third of the neurons
    counts = np.histogram(np.log10(esn.leak_), bins=[-3, -2, -1, 0])[0]
    assert np.all(np.abs(counts / 2000 - 1 / 3) < 0.05)
    assert esn.timescales.max() > 100


def test_dts_esn_via_factory(rng):
    res = build_reservoir({"type": "dts_esn", "n_units": 40, "leak_min": 0.05, "seed": 0})
    out = res.fit_transform([rng.normal(size=(12, 2))])[0]
    assert out.shape == (12, 40)
    with pytest.raises(ValueError):
        build_reservoir({"type": "dts_esn", "leak_min": 0.5, "leak_max": 0.1})
