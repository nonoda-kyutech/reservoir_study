import numpy as np

from reservoir.readout import GaussianScorer, RidgeReadout


def test_ridge_recovers_linear_map(rng):
    X = rng.normal(size=(500, 5))
    W = rng.normal(size=(5, 2))
    Y = X @ W + 3.0
    r = RidgeReadout(alpha=1e-8).fit(X, Y)
    np.testing.assert_allclose(r.coef_, W, atol=1e-6)
    np.testing.assert_allclose(r.intercept_, 3.0, atol=1e-6)


def test_incremental_equals_batch(rng):
    X, Y = rng.normal(size=(300, 4)), rng.normal(size=(300, 1))
    full = RidgeReadout(alpha=0.1).fit(X, Y)
    inc = RidgeReadout(alpha=0.1)
    for i in range(0, 300, 70):
        inc.partial_fit(X[i : i + 70], Y[i : i + 70])
    inc.finalize()
    np.testing.assert_allclose(full.coef_, inc.coef_, atol=1e-10)


def test_gaussian_scorer_orders_outliers(rng):
    g = GaussianScorer(shrinkage=1e-3).fit(rng.normal(size=(1000, 3)))
    s = g.score(np.array([[0.0, 0, 0], [5, 5, 5]]))
    assert s[1] > s[0] * 10
