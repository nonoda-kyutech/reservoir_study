"""Bidirectional reservoir wrapper.

The wrapped reservoir is run on the sequence and on its time reversal; the
backward states are re-aligned in time and concatenated with the forward
states, so ``h(t) = [h_fwd(t), h_bwd(t)]`` summarises both the past and the
future of step ``t``. This is non-causal: use it for classification or
sequence-level anomaly scores, not for on-line (per time step) detection.

Reference
---------
F. M. Bianchi, S. Scardapane, S. Løkse, R. Jenssen, "Reservoir computing
approaches for representation and classification of multivariate time
series", IEEE Trans. Neural Netw. Learn. Syst. 32(5), 2169-2179 (2021).
arXiv:1803.07870
"""

from __future__ import annotations

import copy

import numpy as np

from .base import BaseReservoir


def _reverse_padded(batch: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    out = np.zeros_like(batch)
    for i, length in enumerate(lengths):
        out[i, :length] = batch[i, :length][::-1]
    return out


class Bidirectional(BaseReservoir):
    """Concatenate forward and time-reversed runs of ``reservoir``.

    Parameters
    ----------
    reservoir : the wrapped reservoir instance.
    share_weights : use the same reservoir for both directions (as in Bianchi
        et al.); otherwise an independent copy with a different seed is used
        for the backward pass.
    """

    causal = False

    def __init__(self, reservoir: BaseReservoir, share_weights: bool = True, seed=None):
        super().__init__(seed)
        self.reservoir = reservoir
        self.share_weights = share_weights

    def _initialize(self, n_inputs: int) -> None:
        self.forward_ = self.reservoir
        self.forward_._ensure_initialized(n_inputs)
        if self.share_weights:
            self.backward_ = self.forward_
        else:
            self.backward_ = copy.deepcopy(self.reservoir)
            if getattr(self.backward_, "seed", None) is not None:
                self.backward_.seed = self.backward_.seed + 1
            self.backward_.n_inputs_ = None
            self.backward_._ensure_initialized(n_inputs)

    @property
    def n_features_out(self) -> int:
        return self.forward_.n_features_out + self.backward_.n_features_out

    def _adapt(self, seqs):
        self.forward_._adapt(seqs)
        if not self.share_weights:
            self.backward_._adapt([s[::-1] for s in seqs])

    def _transform_batch(self, Xp: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        fwd = self.forward_._transform_batch(Xp, lengths)
        bwd = self.backward_._transform_batch(_reverse_padded(Xp, lengths), lengths)
        return np.concatenate([fwd, _reverse_padded(bwd, lengths)], axis=2)
