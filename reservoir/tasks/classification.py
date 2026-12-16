"""Time-series classification with a reservoir + static readout."""

from __future__ import annotations

import inspect

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..data.preprocessing import LabelEncoder, SequenceScaler
from ..metrics import classification_report
from ..readout import RidgeReadout
from ..representations import build_representation
from ..reservoirs.base import BaseReservoir
from ..utils import as_sequences, check_rng


def _logistic_regression(alpha: float) -> LogisticRegression:
    # scikit-learn >= 1.10 replaced ``C`` by ``alpha = 1 / C``.
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=alpha, max_iter=5000)
    return LogisticRegression(C=1.0 / max(alpha, 1e-12), max_iter=5000)


class ReservoirClassifier:
    """reservoir → fixed-size representation → linear readout.

    Parameters
    ----------
    reservoir : any :class:`BaseReservoir`.
    representation : name of the representation (``last``, ``mean``, ``last_mean`` ...).
    representation_kwargs : extra arguments for the representation.
    readout : ``"ridge"`` (one-hot ridge regression) or ``"logistic"``.
    alpha : regularisation strength of the readout.
    washout : number of initial steps ignored by time-averaging representations.
    scale_inputs : standardise each input dimension using training statistics.
    fit_samples : max number of sequences used to fit representations that need
        fitting (e.g. PCA in the model-space representation).
    """

    def __init__(
        self,
        reservoir: BaseReservoir,
        representation: str = "last_mean",
        representation_kwargs: dict | None = None,
        readout: str = "ridge",
        alpha: float = 1.0,
        washout: int = 0,
        scale_inputs: bool = True,
        fit_samples: int = 1000,
        seed=None,
    ):
        self.reservoir = reservoir
        self.representation = representation
        self.representation_kwargs = representation_kwargs or {}
        self.readout = readout
        self.alpha = alpha
        self.washout = washout
        self.scale_inputs = scale_inputs
        self.fit_samples = fit_samples
        self.seed = seed

    # ----------------------------------------------------------------- fit
    def _prepare(self, X, fit: bool = False):
        seqs = as_sequences(X)
        if self.scale_inputs:
            if fit:
                self.input_scaler_ = SequenceScaler().fit(seqs)
            seqs = self.input_scaler_.transform(seqs)
        return seqs

    def features(self, seqs) -> np.ndarray:
        """Fixed-size feature matrix for already prepared sequences."""
        feats = None
        for idx, states in self.reservoir.iter_transform(seqs):
            F = self.rep_.transform(states)
            if feats is None:
                feats = np.zeros((len(seqs), F.shape[1]))
            feats[idx] = F
        return feats

    def fit(self, X, y):
        seqs = self._prepare(X, fit=True)
        self.label_encoder_ = LabelEncoder().fit(y)
        y_idx = self.label_encoder_.transform(y)
        self.reservoir.fit(seqs)
        self.rep_ = build_representation(
            self.representation, washout=self.washout, **self.representation_kwargs
        )
        if self.rep_.requires_fit:
            rng = check_rng(self.seed)
            sub = rng.permutation(len(seqs))[: self.fit_samples]
            self.rep_.fit(self.reservoir.transform([seqs[i] for i in sub]))
        F = self.features(seqs)
        self.feature_scaler_ = StandardScaler().fit(F)
        F = self.feature_scaler_.transform(F)
        n_classes = len(self.label_encoder_.classes_)
        if self.readout == "ridge":
            Y = np.eye(n_classes)[y_idx]
            self.readout_ = RidgeReadout(alpha=self.alpha).fit(F, Y)
        elif self.readout == "logistic":
            self.readout_ = _logistic_regression(self.alpha)
            self.readout_.fit(F, y_idx)
        else:
            raise ValueError(f"Unknown readout {self.readout!r}")
        return self

    # ------------------------------------------------------------- predict
    def decision_function(self, X) -> np.ndarray:
        F = self.feature_scaler_.transform(self.features(self._prepare(X)))
        if self.readout == "ridge":
            return self.readout_.predict(F)
        return self.readout_.decision_function(F)

    def predict_proba(self, X) -> np.ndarray:
        if self.readout == "logistic":
            F = self.feature_scaler_.transform(self.features(self._prepare(X)))
            return self.readout_.predict_proba(F)
        z = self.decision_function(X)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        scores = self.decision_function(X)
        if scores.ndim == 1:  # binary logistic regression
            idx = (scores > 0).astype(int)
        else:
            idx = np.argmax(scores, axis=1)
        return self.label_encoder_.inverse_transform(idx)

    def evaluate(self, X, y) -> dict:
        return classification_report(np.asarray(y), self.predict(X))

    def score(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))
