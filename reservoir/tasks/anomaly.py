"""Reservoir-based anomaly detection trained on normal data only.

Three scoring methods are available:

``prediction``
    A ridge readout is trained to forecast the input ``horizon`` steps ahead.
    The anomaly score of each time step is the squared Mahalanobis distance of
    the forecast error under the error distribution observed on normal data.
``state_mahalanobis``
    A Gaussian is fitted to the reservoir states of normal data; the score of a
    time step is the Mahalanobis distance of its state.
``repr_mahalanobis``
    A Gaussian is fitted to a fixed-size representation of each normal
    sequence (sequence-level scores only).

Sequence-level scores aggregate time-step scores (``mean`` or ``max``).
Labels of anomalies are never used by :meth:`fit`; they may be used afterwards
for threshold selection (:meth:`fit_threshold_from_labels`) or hyper-parameter
optimisation.
"""

from __future__ import annotations

import numpy as np

from ..data.preprocessing import SequenceScaler
from ..metrics import anomaly_report, best_f1_threshold
from ..readout import GaussianScorer, RidgeReadout
from ..representations import build_representation
from ..reservoirs.base import BaseReservoir
from ..utils import as_sequences

METHODS = ("prediction", "state_mahalanobis", "repr_mahalanobis")


def _causal_moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    out = np.full_like(x, np.nan)
    valid = np.isfinite(x)
    if not valid.any():
        return out
    first = int(np.argmax(valid))
    v = x[first:]
    c = np.cumsum(np.insert(v, 0, 0.0))
    idx = np.arange(1, len(v) + 1)
    lo = np.maximum(idx - window, 0)
    out[first:] = (c[idx] - c[lo]) / (idx - lo)
    return out


class ReservoirAnomalyDetector:
    def __init__(
        self,
        reservoir: BaseReservoir,
        method: str = "prediction",
        alpha: float = 1e-4,
        washout: int = 10,
        horizon: int = 1,
        aggregate: str = "mean",
        smooth_window: int = 1,
        shrinkage: float = 1e-2,
        representation: str = "mean",
        representation_kwargs: dict | None = None,
        scale_inputs: bool = True,
        threshold_quantile: float = 0.99,
    ):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method != "repr_mahalanobis" and not getattr(reservoir, "causal", True):
            raise ValueError(
                f"method {method!r} scores individual time steps and needs a causal reservoir; "
                "use method='repr_mahalanobis' with non-causal (e.g. bidirectional) reservoirs"
            )
        self.reservoir = reservoir
        self.method = method
        self.alpha = alpha
        self.washout = int(washout)
        self.horizon = int(horizon)
        self.aggregate = aggregate
        self.smooth_window = int(smooth_window)
        self.shrinkage = shrinkage
        self.representation = representation
        self.representation_kwargs = representation_kwargs or {}
        self.scale_inputs = scale_inputs
        self.threshold_quantile = threshold_quantile

    # ---------------------------------------------------------------- utils
    def _prepare(self, X, fit=False):
        seqs = as_sequences(X)
        if self.scale_inputs:
            if fit:
                self.input_scaler_ = SequenceScaler().fit(seqs)
            seqs = self.input_scaler_.transform(seqs)
        return seqs

    def _pairs(self, state: np.ndarray, seq: np.ndarray):
        """Aligned (features, targets) for forecasting ``horizon`` steps ahead."""
        T = len(seq)
        start, stop = self.washout, T - self.horizon
        if stop <= start:
            return None, None
        return state[start:stop], seq[start + self.horizon :]

    # ------------------------------------------------------------------ fit
    def fit(self, X_normal):
        """Fit on normal sequences only (a long stream can be passed as one sequence)."""
        seqs = self._prepare(X_normal, fit=True)
        self.reservoir.fit(seqs)
        if self.method == "prediction":
            self.readout_ = RidgeReadout(alpha=self.alpha)
            for idx, states in self.reservoir.iter_transform(seqs):
                for i, st in zip(idx, states):
                    F, Y = self._pairs(st, seqs[i])
                    if F is not None:
                        self.readout_.partial_fit(F, Y)
            self.readout_.finalize()
            self.scorer_ = GaussianScorer(self.shrinkage)
            for idx, states in self.reservoir.iter_transform(seqs):
                for i, st in zip(idx, states):
                    F, Y = self._pairs(st, seqs[i])
                    if F is not None:
                        self.scorer_.partial_fit(Y - self.readout_.predict(F))
            self.scorer_.finalize()
        elif self.method == "state_mahalanobis":
            self.scorer_ = GaussianScorer(self.shrinkage)
            for _, states in self.reservoir.iter_transform(seqs):
                for st in states:
                    if len(st) > self.washout:
                        self.scorer_.partial_fit(st[self.washout :])
            self.scorer_.finalize()
        else:
            self.rep_ = build_representation(
                self.representation, washout=self.washout, **self.representation_kwargs
            )
            if self.rep_.requires_fit:
                self.rep_.fit(self.reservoir.transform(seqs))
            self.scorer_ = GaussianScorer(self.shrinkage).fit(self._repr(seqs))
        train_scores = self._sequence_scores_prepared(seqs)
        self.threshold_ = float(np.nanquantile(train_scores, self.threshold_quantile))
        return self

    def _repr(self, seqs) -> np.ndarray:
        feats = None
        for idx, states in self.reservoir.iter_transform(seqs):
            F = self.rep_.transform(states)
            if feats is None:
                feats = np.zeros((len(seqs), F.shape[1]))
            feats[idx] = F
        return feats

    # -------------------------------------------------------------- scoring
    def _timestep_scores_prepared(self, seqs) -> list[np.ndarray]:
        out: list = [None] * len(seqs)
        for idx, states in self.reservoir.iter_transform(seqs):
            for i, st in zip(idx, states):
                s = np.full(len(st), np.nan)
                if self.method == "prediction":
                    F, Y = self._pairs(st, seqs[i])
                    if F is not None:
                        s[self.washout + self.horizon :] = self.scorer_.score(
                            Y - self.readout_.predict(F)
                        )
                else:
                    s[self.washout :] = self.scorer_.score(st[self.washout :])
                out[i] = _causal_moving_average(s, self.smooth_window)
        return out

    def score_timesteps(self, X) -> list[np.ndarray]:
        """Per-time-step anomaly scores (NaN during washout)."""
        if self.method == "repr_mahalanobis":
            raise ValueError("repr_mahalanobis only provides sequence-level scores")
        return self._timestep_scores_prepared(self._prepare(X))

    def _sequence_scores_prepared(self, seqs) -> np.ndarray:
        if self.method == "repr_mahalanobis":
            return self.scorer_.score(self._repr(seqs))
        agg = {"mean": np.nanmean, "max": np.nanmax}[self.aggregate]
        scores = []
        for s in self._timestep_scores_prepared(seqs):
            scores.append(agg(s) if np.isfinite(s).any() else np.nan)
        return np.asarray(scores)

    def score_samples(self, X) -> np.ndarray:
        """Sequence-level anomaly scores (higher = more anomalous)."""
        return self._sequence_scores_prepared(self._prepare(X))

    def score_stream(self, values: np.ndarray) -> np.ndarray:
        """Per-time-step scores for a single long stream ``(T, D)``."""
        return self.score_timesteps([values])[0]

    # ------------------------------------------------------------ threshold
    def fit_threshold_from_labels(self, scores: np.ndarray, labels: np.ndarray) -> float:
        """Choose the F1-optimal threshold on labelled validation scores."""
        _, self.threshold_ = best_f1_threshold(labels, scores)
        return self.threshold_

    def predict(self, X) -> np.ndarray:
        return (self.score_samples(X) >= self.threshold_).astype(int)

    def evaluate(self, X, y) -> dict:
        return anomaly_report(y, self.score_samples(X), self.threshold_)
