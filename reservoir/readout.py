"""Linear readouts trained in closed form."""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, solve


class RidgeReadout:
    """Ridge regression ``Y ≈ X W + b`` with an unpenalised intercept.

    Supports incremental accumulation of sufficient statistics via
    :meth:`partial_fit` so that very long state sequences never need to be
    materialised at once. Call :meth:`finalize` after the last ``partial_fit``.
    """

    def __init__(self, alpha: float = 1e-6, fit_intercept: bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self._reset()

    def _reset(self):
        self._xtx = None
        self._xty = None
        self._sx = None
        self._sy = None
        self._n = 0

    def partial_fit(self, X: np.ndarray, Y: np.ndarray):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        if self._xtx is None:
            self._xtx = np.zeros((X.shape[1], X.shape[1]))
            self._xty = np.zeros((X.shape[1], Y.shape[1]))
            self._sx = np.zeros(X.shape[1])
            self._sy = np.zeros(Y.shape[1])
        self._xtx += X.T @ X
        self._xty += X.T @ Y
        self._sx += X.sum(axis=0)
        self._sy += Y.sum(axis=0)
        self._n += len(X)
        return self

    def finalize(self):
        if self._n == 0:
            raise RuntimeError("partial_fit was never called with data")
        xtx, xty = self._xtx, self._xty
        if self.fit_intercept:
            mx, my = self._sx / self._n, self._sy / self._n
            xtx = xtx - self._n * np.outer(mx, mx)
            xty = xty - self._n * np.outer(mx, my)
        reg = xtx + self.alpha * np.eye(xtx.shape[0])
        try:
            self.coef_ = solve(reg, xty, assume_a="pos")
        except (LinAlgError, ValueError):
            self.coef_ = np.linalg.lstsq(reg, xty, rcond=None)[0]
        self.intercept_ = (my - mx @ self.coef_) if self.fit_intercept else np.zeros(xty.shape[1])
        self._reset()
        return self

    def fit(self, X, Y):
        self._reset()
        return self.partial_fit(X, Y).finalize()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class GaussianScorer:
    """Squared Mahalanobis distance to a Gaussian fitted incrementally.

    The covariance is regularised with ``shrinkage * mean_variance * I``.
    """

    def __init__(self, shrinkage: float = 1e-2):
        self.shrinkage = shrinkage
        self._s = None
        self._ss = None
        self._n = 0

    def partial_fit(self, Z: np.ndarray):
        Z = np.asarray(Z, dtype=float)
        if self._s is None:
            self._s = np.zeros(Z.shape[1])
            self._ss = np.zeros((Z.shape[1], Z.shape[1]))
        self._s += Z.sum(axis=0)
        self._ss += Z.T @ Z
        self._n += len(Z)
        return self

    def finalize(self):
        self.mean_ = self._s / self._n
        cov = self._ss / self._n - np.outer(self.mean_, self.mean_)
        cov = (cov + cov.T) / 2
        avg_var = max(float(np.trace(cov)) / cov.shape[0], 1e-12)
        cov += self.shrinkage * avg_var * np.eye(cov.shape[0])
        self.precision_ = np.linalg.pinv(cov, hermitian=True)
        self._s = self._ss = None
        self._n = 0
        return self

    def fit(self, Z):
        return self.partial_fit(Z).finalize()

    def score(self, Z: np.ndarray) -> np.ndarray:
        D = np.asarray(Z, dtype=float) - self.mean_
        return np.einsum("ij,jk,ik->i", D, self.precision_, D)
