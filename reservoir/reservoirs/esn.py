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
B. Schrauwen, M. Wardermann, D. Verstraeten, J. J. Steil, D. Stroobandt,
"Improving reservoirs using intrinsic plasticity", Neurocomputing 71,
1159-1171 (2008).  (intrinsic plasticity for tanh neurons)
"""

from __future__ import annotations

import numpy as np

from ..utils import check_rng, pad_batch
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
    topology : recurrent topology: ``random`` or the deterministic ``dlr``,
        ``dlrb``, ``scr``, ``crj`` (see :mod:`topology`).
    topology_kwargs : extra topology arguments (``jump_size``, ``jump_ratio``
        for ``crj``; ``feedback_ratio`` for ``dlrb``).
    input_weights : ``uniform``, ``pi_sign`` or ``random_sign``.
    activation : ``"tanh"`` or ``"identity"``.
    include_input : concatenate the raw input ``u(t)`` to the output features.
    intrinsic_plasticity : adapt a per-neuron gain ``g`` and bias ``c`` of the
        activation ``f(g * x + c)`` during :meth:`fit` so that the output
        distribution of every neuron approaches ``N(ip_mean, ip_std**2)``
        (Schrauwen et al., 2008; requires ``activation="tanh"``).
    ip_mean, ip_std : target Gaussian of the IP rule.
    ip_lr : IP learning rate ``eta``.
    ip_epochs : passes over the training sequences.
    ip_max_sequences : use at most this many (random) training sequences for IP.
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
        topology_kwargs: dict | None = None,
        input_weights: str = "uniform",
        activation: str = "tanh",
        include_input: bool = False,
        intrinsic_plasticity: bool = False,
        ip_mean: float = 0.0,
        ip_std: float = 0.2,
        ip_lr: float = 1e-3,
        ip_epochs: int = 1,
        ip_max_sequences: int | None = 500,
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
        self.topology_kwargs = topology_kwargs or {}
        self.input_weights = input_weights
        self.activation = activation
        self.include_input = include_input
        self.intrinsic_plasticity = intrinsic_plasticity
        self.ip_mean = ip_mean
        self.ip_std = ip_std
        self.ip_lr = ip_lr
        self.ip_epochs = int(ip_epochs)
        self.ip_max_sequences = ip_max_sequences

    @property
    def n_features_out(self) -> int:
        return self.n_units + (self.n_inputs_ or 0) * int(self.include_input)

    # ----------------------------------------------------------- weights
    def _topology_kwargs(self) -> dict:
        kwargs = {"density": self.density} if self.topology == "random" else {}
        return {**kwargs, **self.topology_kwargs}

    def _initialize(self, n_inputs: int) -> None:
        rng = check_rng(self.seed)
        self.W_ = make_reservoir_matrix(
            self.n_units, rng, self.topology, self.spectral_radius, **self._topology_kwargs()
        )
        self.W_in_ = make_input_matrix(
            self.n_units, n_inputs, rng, self.input_scaling, self.input_density, self.input_weights
        )
        self.b_ = self.bias_scaling * rng.uniform(-1, 1, self.n_units)
        self._act = ACTIVATIONS[self.activation]
        self.leak_ = self._leak_rates(rng)
        self.gain_ = np.ones(self.n_units)
        self.ip_bias_ = np.zeros(self.n_units)
        if self.intrinsic_plasticity and self.activation != "tanh":
            raise ValueError("intrinsic plasticity is implemented for tanh neurons only")

    def _leak_rates(self, rng: np.random.Generator) -> np.ndarray:
        """Per-neuron leak rates (broadcast from a scalar by default)."""
        leak = np.broadcast_to(np.asarray(self.leak_rate, dtype=float), (self.n_units,)).copy()
        if np.any(leak <= 0) or np.any(leak > 1):
            raise ValueError("leak rates must lie in (0, 1]")
        return leak

    # ---------------------------------------------------------- dynamics
    def _activate(self, pre: np.ndarray) -> np.ndarray:
        return self._act(self.gain_ * pre + self.ip_bias_)

    def _update(self, h: np.ndarray, pre: np.ndarray) -> np.ndarray:
        """Return the next state given the previous state and pre-activation."""
        return (1.0 - self.leak_) * h + self.leak_ * self._activate(pre)

    def _run(self, Xp: np.ndarray, lengths: np.ndarray, adapt: bool = False) -> np.ndarray:
        N, T, _ = Xp.shape
        drive = Xp @ self.W_in_.T + self.b_  # (N, T, n)
        WT = self.W_.T
        h = np.zeros((N, self.n_units))
        states = np.zeros((N, T, self.n_units))
        for t in range(T):
            pre = drive[:, t] + h @ WT
            if adapt:
                self._ip_step(pre[t < lengths])
            h_new = self._update(h, pre)
            active = (t < lengths)[:, None]
            h = np.where(active, h_new, h)
            states[:, t] = h
        return states

    # ------------------------------------------------ intrinsic plasticity
    def _ip_step(self, x: np.ndarray) -> None:
        """One IP update from net inputs ``x`` of shape ``(batch, n_units)``.

        For ``y = tanh(g x + c)`` and target ``N(mu, sigma^2)`` (Schrauwen et al. 2008)::

            dc = -eta * (-mu/s2 + y/s2 * (2 s2 + 1 - y^2 + mu y))
            dg = eta / g + dc * x

        Gradients are averaged over the sequences of the mini-batch.
        """
        if len(x) == 0:
            return
        mu, s2, eta = self.ip_mean, self.ip_std**2, self.ip_lr
        y = np.tanh(self.gain_ * x + self.ip_bias_)
        dc = -eta * (-mu / s2 + (y / s2) * (2 * s2 + 1 - y**2 + mu * y))
        dg = eta / self.gain_ + (dc * x).mean(axis=0)
        self.ip_bias_ += dc.mean(axis=0)
        self.gain_ = np.maximum(self.gain_ + dg, 1e-3)

    def _adapt(self, seqs: list[np.ndarray]) -> None:
        if not self.intrinsic_plasticity:
            return
        rng = check_rng(None if self.seed is None else self.seed + 1)
        idx = np.arange(len(seqs))
        if self.ip_max_sequences is not None and len(idx) > self.ip_max_sequences:
            idx = rng.choice(idx, self.ip_max_sequences, replace=False)
        for _ in range(self.ip_epochs):
            rng.shuffle(idx)
            # small batches keep the update close to the original online rule
            for start in range(0, len(idx), 16):
                batch = [seqs[i] for i in idx[start : start + 16]]
                Xp, lengths = pad_batch(batch)
                self._run(Xp, lengths, adapt=True)

    def _transform_batch(self, Xp: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        states = self._run(Xp, lengths)
        if self.include_input:
            states = np.concatenate([states, Xp], axis=2)
        return states
