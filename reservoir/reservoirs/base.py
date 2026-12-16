"""Base class for all reservoirs.

A reservoir maps a list of input sequences ``(T_i, D)`` to a list of feature
sequences ``(T_i, F)``. Sequences are processed in padded mini-batches so that
the recurrent update is vectorised across samples; padded steps never affect
the states of the real time steps.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from ..utils import as_sequences, iter_chunks, pad_batch, unpad


class BaseReservoir:
    #: Number of sequences processed per vectorised batch.
    batch_size: int = 256
    #: False if the state at time t depends on future inputs (e.g. bidirectional).
    causal: bool = True

    def __init__(self, seed=None):
        self.seed = seed
        self.n_inputs_: int | None = None

    # ------------------------------------------------------------------ API
    @property
    def n_features_out(self) -> int:
        raise NotImplementedError

    def fit(self, X):
        """Initialise weights and run any unsupervised adaptation (e.g. IP)."""
        seqs = as_sequences(X)
        self._ensure_initialized(seqs[0].shape[1])
        self._adapt(seqs)
        return self

    def iter_transform(self, X, batch_size: int | None = None) -> Iterator[tuple[np.ndarray, list]]:
        """Yield ``(indices, states)`` chunks; sequences are grouped by length."""
        seqs = as_sequences(X)
        self._ensure_initialized(seqs[0].shape[1])
        order = np.argsort([len(s) for s in seqs], kind="stable")
        for chunk in iter_chunks(len(seqs), batch_size or self.batch_size):
            idx = order[chunk]
            Xp, lengths = pad_batch([seqs[i] for i in idx])
            yield idx, unpad(self._transform_batch(Xp, lengths), lengths)

    def transform(self, X) -> list[np.ndarray]:
        seqs = as_sequences(X)
        out: list = [None] * len(seqs)
        for idx, states in self.iter_transform(seqs):
            for i, s in zip(idx, states):
                out[i] = s
        return out

    def fit_transform(self, X) -> list[np.ndarray]:
        return self.fit(X).transform(X)

    # --------------------------------------------------------- to override
    def _initialize(self, n_inputs: int) -> None:
        raise NotImplementedError

    def _adapt(self, seqs: list[np.ndarray]) -> None:
        """Unsupervised adaptation hook; no-op by default."""

    def _transform_batch(self, Xp: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """Map a padded batch ``(N, T, D)`` to features ``(N, T, F)``."""
        raise NotImplementedError

    # ------------------------------------------------------------- helpers
    def _ensure_initialized(self, n_inputs: int) -> None:
        if self.n_inputs_ != n_inputs:
            self._initialize(n_inputs)
            self.n_inputs_ = n_inputs

    def get_params(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.endswith("_") and not k.startswith("_")}
