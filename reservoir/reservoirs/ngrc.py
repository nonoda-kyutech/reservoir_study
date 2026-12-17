"""Next-generation reservoir computing (NG-RC).

NG-RC replaces the random recurrent network by an explicit nonlinear vector
autoregression. The feature vector at time ``t`` is::

    O_lin(t)    = [u(t), u(t - s), ..., u(t - (k-1) s)]           (k*D values)
    O_nonlin(t) = unique monomials of O_lin(t) of degree 2..order
    O(t)        = [O_lin(t), O_nonlin(t)]   (+ constant, which the readout's
                                            intercept already provides)

There is no random matrix to tune, no warm-up of a recurrent state (only the
first ``(k-1) s`` steps use zero-padded delays) and very few hyper-parameters.

Reference
---------
D. J. Gauthier, E. Bollt, A. Griffith, W. A. S. Barbosa, "Next generation
reservoir computing", Nature Communications 12, 5564 (2021).
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from .base import BaseReservoir


class NGRC(BaseReservoir):
    """Nonlinear vector-autoregression features.

    Parameters
    ----------
    delays : number ``k`` of time-delay taps (including the current step).
    stride : spacing ``s`` between taps.
    order : highest polynomial degree of the nonlinear part (1 = linear only).
    include_constant : append a constant 1 feature.
    max_features : safety limit on the feature dimension.
    """

    def __init__(
        self,
        delays: int = 2,
        stride: int = 1,
        order: int = 2,
        include_constant: bool = False,
        max_features: int = 20000,
        seed=None,
    ):
        super().__init__(seed)
        if delays < 1 or stride < 1 or order < 1:
            raise ValueError("delays, stride and order must be >= 1")
        self.delays = int(delays)
        self.stride = int(stride)
        self.order = int(order)
        self.include_constant = include_constant
        self.max_features = int(max_features)

    def _initialize(self, n_inputs: int) -> None:
        n_lin = self.delays * n_inputs
        self.monomials_ = [
            np.array(list(combinations_with_replacement(range(n_lin), p)), dtype=int)
            for p in range(2, self.order + 1)
        ]
        self.n_linear_ = n_lin
        n_out = self._count(n_lin)
        if n_out > self.max_features:
            raise ValueError(
                f"NG-RC would produce {n_out} features (> max_features={self.max_features}); "
                "reduce delays/order or raise max_features"
            )

    def _count(self, n_lin: int) -> int:
        return n_lin + sum(len(m) for m in self.monomials_) + int(self.include_constant)

    @property
    def n_features_out(self) -> int:
        return self._count(self.n_linear_)

    @property
    def warmup(self) -> int:
        """Number of initial steps whose delayed taps are zero-padded."""
        return (self.delays - 1) * self.stride

    def _transform_batch(self, Xp: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        N, T, D = Xp.shape
        lin = np.zeros((N, T, self.n_linear_))
        for j in range(self.delays):
            lag = j * self.stride
            if lag < T:
                lin[:, lag:, j * D : (j + 1) * D] = Xp[:, : T - lag]
        parts = [lin]
        for idx in self.monomials_:
            parts.append(np.prod(lin[..., idx], axis=-1))
        if self.include_constant:
            parts.append(np.ones((N, T, 1)))
        return np.concatenate(parts, axis=2)
