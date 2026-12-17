"""Generators for recurrent and input weight matrices.

Besides the classic sparse random reservoir, the deterministic "minimum
complexity" topologies of Rodan & Tiňo are provided:

* ``dlr``  – delay line reservoir: ``W[i+1, i] = 1``
* ``dlrb`` – delay line with feedback: DLR plus ``W[i, i+1] = feedback_ratio``
* ``scr``  – simple cycle reservoir: DLR closed into a ring
* ``crj``  – cycle reservoir with regular bidirectional jumps of size
  ``jump_size`` and relative weight ``jump_ratio``

All matrices are finally rescaled to the requested spectral radius, so the
ring weight ``r`` of the papers corresponds to ``spectral_radius`` (exactly for
SCR) and the jump weight to ``jump_ratio * r`` before rescaling.

References
----------
A. Rodan, P. Tiňo, "Minimum complexity echo state network", IEEE Trans.
Neural Networks 22(1), 131-144 (2011).
A. Rodan, P. Tiňo, "Simple deterministically constructed cycle reservoirs
with regular jumps", Neural Computation 24(7), 1822-1852 (2012).
"""

from __future__ import annotations

import sys
from functools import lru_cache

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


def delay_line(n: int, rng=None) -> np.ndarray:
    W = np.zeros((n, n))
    idx = np.arange(n - 1)
    W[idx + 1, idx] = 1.0
    return W


def delay_line_feedback(n: int, rng=None, feedback_ratio: float = 0.5) -> np.ndarray:
    W = delay_line(n)
    idx = np.arange(n - 1)
    W[idx, idx + 1] = feedback_ratio
    return W


def simple_cycle(n: int, rng=None) -> np.ndarray:
    W = delay_line(n)
    W[0, n - 1] = 1.0
    return W


def cycle_with_jumps(n: int, rng=None, jump_size: int | None = None, jump_ratio: float = 0.5) -> np.ndarray:
    """Ring plus bidirectional jumps between every ``jump_size``-th unit."""
    W = simple_cycle(n)
    l = int(jump_size) if jump_size else max(2, int(round(np.sqrt(n))))
    if not 1 < l < n:
        raise ValueError("jump_size must satisfy 1 < jump_size < n_units")
    for i in range(0, n - n % l if n % l else n, l):
        j = (i + l) % n
        W[i, j] = W[j, i] = jump_ratio
    return W


TOPOLOGIES = {
    "random": random_reservoir,
    "dlr": delay_line,
    "dlrb": delay_line_feedback,
    "scr": simple_cycle,
    "crj": cycle_with_jumps,
}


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


@lru_cache(maxsize=8)
def _pi_digits_cached(count: int) -> bytes:
    return bytes(_pi_digits(count))


def pi_digits(count: int) -> np.ndarray:
    """First ``count`` decimal digits of pi after the decimal point."""
    return np.frombuffer(_pi_digits_cached(int(count)), dtype=np.uint8).copy()


def _pi_digits(count: int) -> np.ndarray:
    """First ``count`` decimal digits of pi after the decimal point (Machin's formula)."""
    guard = 10
    scale = 10 ** (count + guard)

    def arctan_inv(x: int) -> int:
        total, term, k, sign = 0, scale // x, 1, 1
        x2 = x * x
        while term:
            total += sign * (term // k)
            term //= x2
            k += 2
            sign = -sign
        return total

    pi = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if limit and limit < count + 1:
        sys.set_int_max_str_digits(count + 1)
    try:
        digits = str(pi // 10**guard)[1:]  # drop the leading "3"
    finally:
        if limit:
            sys.set_int_max_str_digits(limit)
    return np.frombuffer(digits[:count].encode(), dtype=np.uint8) - ord("0")


def make_input_matrix(
    n: int,
    d: int,
    rng: np.random.Generator,
    scaling: float = 1.0,
    density: float = 1.0,
    kind: str = "uniform",
) -> np.ndarray:
    """Input weights of shape ``(n, d)``.

    ``kind``:
      * ``uniform``     – uniform(-scaling, scaling), optionally sparse
      * ``pi_sign``     – all magnitudes equal to ``scaling``; signs from the
        decimal digits of pi (digit < 5 -> negative), Rodan & Tiňo (2011)
      * ``random_sign`` – equal magnitudes with random signs
    """
    if kind == "pi_sign":
        return scaling * np.where(pi_digits(n * d).reshape(n, d) < 5, -1.0, 1.0)
    if kind == "random_sign":
        return scaling * rng.choice([-1.0, 1.0], size=(n, d))
    if kind != "uniform":
        raise ValueError("input weight kind must be 'uniform', 'pi_sign' or 'random_sign'")
    W_in = rng.uniform(-1, 1, size=(n, d))
    if density < 1.0:
        mask = rng.random((n, d)) < density
        # make sure every input dimension reaches at least one neuron
        for j in range(d):
            if not mask[:, j].any():
                mask[rng.integers(n), j] = True
        W_in *= mask
    return scaling * W_in
