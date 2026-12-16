"""Generators for recurrent and input weight matrices."""

from __future__ import annotations

import numpy as np
from scipy.sparse import random as sparse_random
from scipy.sparse.linalg import ArpackNoConvergence, eigs


def spectral_radius(W: np.ndarray) -> float:
    n = W.shape[0]
    if n <= 1500:
        return float(np.max(np.abs(np.linalg.eigvals(W))))
    try:
        vals = eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=n * 20)
        return float(np.abs(vals[0]))
    except ArpackNoConvergence:  # pragma: no cover - fallback for pathological matrices
        return float(np.max(np.abs(np.linalg.eigvals(W))))


def scale_to_spectral_radius(W: np.ndarray, rho: float) -> np.ndarray:
    current = spectral_radius(W)
    if current < 1e-12:
        return W
    return W * (rho / current)


def random_reservoir(n: int, rng: np.random.Generator, density: float = 0.1) -> np.ndarray:
    """Sparse Erdős–Rényi reservoir with uniform(-1, 1) weights."""
    density = float(np.clip(density, 1.0 / n, 1.0))
    W = sparse_random(
        n, n, density=density, random_state=rng, data_rvs=lambda k: rng.uniform(-1, 1, k)
    ).toarray()
    return W


TOPOLOGIES = {"random": random_reservoir}


def make_reservoir_matrix(
    n: int,
    rng: np.random.Generator,
    topology: str = "random",
    spectral_radius_: float = 0.9,
    **kwargs,
) -> np.ndarray:
    if topology not in TOPOLOGIES:
        raise ValueError(f"Unknown topology {topology!r}; choose from {sorted(TOPOLOGIES)}")
    W = TOPOLOGIES[topology](n, rng, **kwargs)
    return scale_to_spectral_radius(W, spectral_radius_)


def make_input_matrix(
    n: int, d: int, rng: np.random.Generator, scaling: float = 1.0, density: float = 1.0
) -> np.ndarray:
    """Dense or sparse uniform(-scaling, scaling) input weights of shape ``(n, d)``."""
    W_in = rng.uniform(-1, 1, size=(n, d))
    if density < 1.0:
        mask = rng.random((n, d)) < density
        # make sure every input dimension reaches at least one neuron
        for j in range(d):
            if not mask[:, j].any():
                mask[rng.integers(n), j] = True
        W_in *= mask
    return scaling * W_in
