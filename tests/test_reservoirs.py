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
