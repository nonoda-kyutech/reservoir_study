"""Shared helpers: sequence handling, batching and random number generation."""

from __future__ import annotations

from typing import Iterable, Iterator, Sequence

import numpy as np

SequenceList = list  # list[np.ndarray] with shape (T_i, D) each


def as_sequences(X) -> list[np.ndarray]:
    """Normalise input to a list of 2D float arrays of shape ``(T_i, D)``.

    Accepted inputs:
      * a 3D array ``(N, T, D)``                -> N sequences
      * a 2D array ``(T, D)``                   -> one sequence
      * a 1D array ``(T,)``                     -> one univariate sequence
      * a list/tuple of 1D or 2D arrays         -> variable-length sequences
    """
    if isinstance(X, np.ndarray):
        if X.ndim == 3:
            return [np.asarray(x, dtype=float) for x in X]
        if X.ndim == 2:
            return [np.asarray(X, dtype=float)]
        if X.ndim == 1:
            return [np.asarray(X, dtype=float)[:, None]]
        raise ValueError(f"Unsupported array shape {X.shape}")
    seqs = []
    for x in X:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2:
            raise ValueError(f"Each sequence must be 1D or 2D, got shape {x.shape}")
        seqs.append(x)
    if not seqs:
        raise ValueError("Empty sequence list")
    dims = {s.shape[1] for s in seqs}
    if len(dims) != 1:
        raise ValueError(f"All sequences must share the feature dimension, got {dims}")
    return seqs


def pad_batch(seqs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad sequences to ``(N, T_max, D)`` and return lengths."""
    lengths = np.array([len(s) for s in seqs], dtype=int)
    n, t_max, d = len(seqs), int(lengths.max()), seqs[0].shape[1]
    out = np.zeros((n, t_max, d), dtype=float)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return out, lengths


def unpad(batch: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    return [batch[i, : int(length)] for i, length in enumerate(lengths)]


def reverse_sequences(seqs: Iterable[np.ndarray]) -> list[np.ndarray]:
    return [s[::-1] for s in seqs]


def iter_chunks(n: int, batch_size: int) -> Iterator[slice]:
    for start in range(0, n, batch_size):
        yield slice(start, min(start + batch_size, n))


def check_rng(seed) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)
