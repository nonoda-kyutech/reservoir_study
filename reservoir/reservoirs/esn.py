"""Echo State Network (Jaeger, 2001).

Leaky-integrator state update::

    h(t) = (1 - a) h(t-1) + a f(W_in u(t) + W h(t-1) + b)

``a`` is the leak rate (``a = 1`` gives the standard ESN). Small leak rates
slow the reservoir dynamics down, which lengthens its memory and matches the
reservoir timescale to that of the input.

References
----------
H. Jaeger, "The 'echo state' approach to analysing and training recurrent neural
networks", GMD Report 148 (2001).
H. Jaeger, M. Lukoševičius, D. Popovici, U. Siewert, "Optimization and
applications of echo state networks with leaky-integrator neurons", Neural
Networks 20(3), 335-352 (2007).
M. Lukoševičius, "A practical guide to applying echo state networks", Neural
Networks: Tricks of the Trade (2012).
"""

from __future__ import annotations

import numpy as np

from ..utils import check_rng
from .base import BaseReservoir
from .topology import make_input_matrix, make_reservoir_matrix

ACTIVATIONS = {
    "tanh": np.tanh,
    "identity": lambda x: x,
}


class ESN(BaseReservoir):
    """(Leaky-integrator) echo state network reservoir.

    Parameters
    ----------
    n_units : number of reservoir neurons.
    spectral_radius : spectral radius of the recurrent matrix ``W``.
    leak_rate : leak rate ``a`` in (0, 1]; scalar or per-neuron array.
    input_scaling : scale of the input weights ``W_in``.
    bias_scaling : scale of the neuron biases ``b``.
    density : connection density of ``W`` (for the random topology).
    input_density : fraction of non-zero input weights.
    topology : name of the recurrent topology (see :mod:`topology`).
    activation : ``"tanh"`` or ``"identity"``.
    include_input : concatenate the raw input ``u(t)`` to the output features.
    """

    def __init__(
        self,
        n_units: int = 300,
        spectral_radius: float = 0.9,
        leak_rate: float = 1.0,
        input_scaling: float = 1.0,
        bias_scaling: float = 0.0,
        density: float = 0.1,
        input_density: float = 1.0,
        topology: str = "random",
        activation: str = "tanh",
        include_input: bool = False,
        seed=None,
    ):
        super().__init__(seed)
        self.n_units = int(n_units)
        self.spectral_radius = spectral_radius
        self.leak_rate = leak_rate
        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling
        self.density = density
        self.input_density = input_density
        self.topology = topology
        self.activation = activation
        self.include_input = include_input

    @property
    def n_features_out(self) -> int:
        return self.n_units + (self.n_inputs_ or 0) * int(self.include_input)

    # ----------------------------------------------------------- weights
    def _topology_kwargs(self) -> dict:
        return {"density": self.density} if self.topology == "random" else {}

    def _initialize(self, n_inputs: int) -> None:
        rng = check_rng(self.seed)
        self.W_ = make_reservoir_matrix(
            self.n_units, rng, self.topology, self.spectral_radius, **self._topology_kwargs()
        )
        self.W_in_ = make_input_matrix(
            self.n_units, n_inputs, rng, self.input_scaling, self.input_density
        )
        self.b_ = self.bias_scaling * rng.uniform(-1, 1, self.n_units)
        self._act = ACTIVATIONS[self.activation]
        self.leak_ = self._leak_rates(rng)

    def _leak_rates(self, rng: np.random.Generator) -> np.ndarray:
        """Per-neuron leak rates (broadcast from a scalar by default)."""
        leak = np.broadcast_to(np.asarray(self.leak_rate, dtype=float), (self.n_units,)).copy()
        if np.any(leak <= 0) or np.any(leak > 1):
            raise ValueError("leak rates must lie in (0, 1]")
        return leak

    # ---------------------------------------------------------- dynamics
    def _activate(self, pre: np.ndarray) -> np.ndarray:
        return self._act(pre)

    def _update(self, h: np.ndarray, pre: np.ndarray) -> np.ndarray:
        """Return the next state given the previous state and pre-activation."""
        return (1.0 - self.leak_) * h + self.leak_ * self._activate(pre)

    def _run(self, Xp: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        N, T, _ = Xp.shape
        drive = Xp @ self.W_in_.T + self.b_  # (N, T, n)
        WT = self.W_.T
        h = np.zeros((N, self.n_units))
        states = np.zeros((N, T, self.n_units))
        for t in range(T):
            h_new = self._update(h, drive[:, t] + h @ WT)
            active = (t < lengths)[:, None]
            h = np.where(active, h_new, h)
            states[:, t] = h
        return states

    def _transform_batch(self, Xp: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        states = self._run(Xp, lengths)
        if self.include_input:
            states = np.concatenate([states, Xp], axis=2)
        return states
