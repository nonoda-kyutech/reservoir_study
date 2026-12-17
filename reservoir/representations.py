"""Fixed-size representations of variable-length state sequences.

Each representation maps a list of state sequences ``(T_i, F)`` to a matrix
``(N, F')`` that is fed to a static classifier / anomaly scorer.
"""

from __future__ import annotations

import numpy as np


class Representation:
    #: whether :meth:`fit` must be called with training states before use
    requires_fit = False

    def __init__(self, washout: int = 0):
        self.washout = int(washout)

    def _trim(self, s: np.ndarray) -> np.ndarray:
        return s[self.washout :] if len(s) > self.washout else s

    def fit(self, states: list[np.ndarray]):
        return self

    def transform(self, states: list[np.ndarray]) -> np.ndarray:
        return np.stack([self._one(s) for s in states])

    def _one(self, s: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class LastState(Representation):
    """Final reservoir state h(T)."""

    def _one(self, s):
        return s[-1]


class MeanState(Representation):
    """Time-averaged state after the washout."""

    def _one(self, s):
        return self._trim(s).mean(axis=0)


class LastMeanState(Representation):
    """Concatenation of the final and the time-averaged state."""

    def _one(self, s):
        return np.concatenate([s[-1], self._trim(s).mean(axis=0)])


class MeanStdState(Representation):
    """Concatenation of the mean and standard deviation of the states."""

    def _one(self, s):
        t = self._trim(s)
        return np.concatenate([t.mean(axis=0), t.std(axis=0)])


class ModelSpace(Representation):
    """Reservoir model-space representation (Bianchi et al., 2021).

    1. The states are projected onto ``n_components`` principal components
       (fitted on training states) to keep the representation compact.
    2. For every sequence a ridge regression predicts the next reduced state
       from the current one, ``z(t+1) ≈ z(t) W + b``.
    3. The flattened parameters ``[W; b]`` are the sequence representation,
       i.e. each sequence is described by the dynamical model that generated
       its reservoir trajectory.

    Parameters
    ----------
    n_components : PCA dimension ``D_r``; the representation has
        ``D_r * (D_r + 1)`` values.
    ridge : regularisation of the per-sequence regressions.
    max_fit_steps : at most this many (random) time steps are used to fit PCA.
    """

    requires_fit = True

    def __init__(self, washout: int = 0, n_components: int = 30, ridge: float = 1.0,
                 max_fit_steps: int = 50000, seed=0):
        super().__init__(washout)
        self.n_components = int(n_components)
        self.ridge = ridge
        self.max_fit_steps = max_fit_steps
        self.seed = seed

    def fit(self, states):
        from sklearn.decomposition import PCA

        Z = np.concatenate([self._trim(s) for s in states], axis=0)
        if len(Z) > self.max_fit_steps:
            Z = Z[np.random.default_rng(self.seed).choice(len(Z), self.max_fit_steps, replace=False)]
        k = min(self.n_components, Z.shape[0], Z.shape[1])
        self.pca_ = PCA(n_components=k, random_state=self.seed).fit(Z)
        return self

    def _one(self, s):
        z = self.pca_.transform(self._trim(s))
        k = z.shape[1]
        if len(z) < 2:
            return np.zeros(k * (k + 1))
        x, y = z[:-1], z[1:]
        mx, my = x.mean(axis=0), y.mean(axis=0)
        xc, yc = x - mx, y - my
        W = np.linalg.solve(xc.T @ xc + self.ridge * np.eye(k), xc.T @ yc)
        b = my - mx @ W
        return np.concatenate([W.ravel(), b])


REPRESENTATIONS: dict[str, type[Representation]] = {
    "last": LastState,
    "mean": MeanState,
    "last_mean": LastMeanState,
    "mean_std": MeanStdState,
    "model_space": ModelSpace,
}


def build_representation(name: str, **kwargs) -> Representation:
    if name not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation {name!r}; choose from {sorted(REPRESENTATIONS)}")
    return REPRESENTATIONS[name](**kwargs)
