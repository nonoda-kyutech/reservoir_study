"""Echo state network with diverse timescales (DTS-ESN).

Each leaky-integrator neuron ``i`` has its own leak rate ``a_i``. Following the
original paper, ``log10 a_i`` is drawn uniformly from
``[log10 a_min, log10 a_max]`` (reciprocal / log-uniform distribution), so the
reservoir contains a broad spectrum of timescales ``tau_i ~ 1 / a_i`` that can
capture multiscale dynamics. A ``uniform`` distribution is also available for
comparison.

Reference
---------
G. Tanaka, T. Matsumori, H. Yoshida, K. Aihara, "Reservoir computing with
diverse timescales for prediction of multiscale dynamics",
Phys. Rev. Research 4, L032014 (2022). arXiv:2108.09446
"""

from __future__ import annotations

import numpy as np

from .esn import ESN

DISTRIBUTIONS = ("loguniform", "uniform")


class DTSESN(ESN):
    """ESN whose per-neuron leak rates follow a distribution on ``[leak_min, leak_max]``.

    All other parameters are those of :class:`ESN` (``leak_rate`` is ignored).
    """

    def __init__(
        self,
        n_units: int = 300,
        leak_min: float = 0.01,
        leak_max: float = 1.0,
        leak_distribution: str = "loguniform",
        **kwargs,
    ):
        kwargs.pop("leak_rate", None)
        super().__init__(n_units=n_units, **kwargs)
        if not 0 < leak_min <= leak_max <= 1:
            raise ValueError("require 0 < leak_min <= leak_max <= 1")
        if leak_distribution not in DISTRIBUTIONS:
            raise ValueError(f"leak_distribution must be one of {DISTRIBUTIONS}")
        self.leak_min = leak_min
        self.leak_max = leak_max
        self.leak_distribution = leak_distribution

    def _leak_rates(self, rng: np.random.Generator) -> np.ndarray:
        if self.leak_distribution == "loguniform":
            lo, hi = np.log10(self.leak_min), np.log10(self.leak_max)
            return 10.0 ** rng.uniform(lo, hi, self.n_units)
        return rng.uniform(self.leak_min, self.leak_max, self.n_units)

    @property
    def timescales(self) -> np.ndarray:
        """Characteristic time constants ``1 / a_i`` (in time steps)."""
        return 1.0 / self.leak_
