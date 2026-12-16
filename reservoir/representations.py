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


REPRESENTATIONS: dict[str, type[Representation]] = {
    "last": LastState,
    "mean": MeanState,
    "last_mean": LastMeanState,
    "mean_std": MeanStdState,
}


def build_representation(name: str, **kwargs) -> Representation:
    if name not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation {name!r}; choose from {sorted(REPRESENTATIONS)}")
    return REPRESENTATIONS[name](**kwargs)
