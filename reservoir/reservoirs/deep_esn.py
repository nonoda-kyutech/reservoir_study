"""Deep echo state network (DeepESN).

A stack of reservoir layers: layer 1 is driven by the input, layer ``l`` by the
states of layer ``l-1``. The readout sees the concatenation of all layers'
states. Deeper layers develop progressively slower / more abstract dynamics,
giving a multiple-timescale representation of the input.

Reference
---------
C. Gallicchio, A. Micheli, L. Pedrelli, "Deep reservoir computing: A critical
experimental analysis", Neurocomputing 268, 87-99 (2017).
C. Gallicchio, A. Micheli, "Echo state property of deep reservoir computing
networks", Cognitive Computation 9, 337-350 (2017).
"""

from __future__ import annotations

import numpy as np

from .base import BaseReservoir
from .dts_esn import DTSESN
from .esn import ESN

LAYER_TYPES = {"esn": ESN, "dts_esn": DTSESN}
PER_LAYER = ("n_units", "spectral_radius", "leak_rate", "leak_min", "leak_max")


class DeepESN(BaseReservoir):
    """Stacked ESN layers.

    Parameters
    ----------
    n_layers : number of reservoir layers.
    n_units, spectral_radius, leak_rate, leak_min, leak_max : a scalar shared by
        all layers or a list with one value per layer.
    input_scaling : input weight scale of the first layer.
    inter_scaling : scale of the weights from layer ``l-1`` to layer ``l``.
    layer_type : ``"esn"`` or ``"dts_esn"``.
    output_layers : ``"all"`` (concatenate every layer) or ``"last"``.
    include_input : append the raw input to the output features.
    **layer_kwargs : any other :class:`ESN` argument (``density``, ``topology``,
        ``intrinsic_plasticity`` ...), shared by all layers.
    """

    def __init__(
        self,
        n_layers: int = 3,
        n_units=100,
        spectral_radius=0.9,
        leak_rate=1.0,
        input_scaling: float = 1.0,
        inter_scaling: float = 1.0,
        layer_type: str = "esn",
        output_layers: str = "all",
        include_input: bool = False,
        seed=None,
        **layer_kwargs,
    ):
        super().__init__(seed)
        if layer_type not in LAYER_TYPES:
            raise ValueError(f"layer_type must be one of {sorted(LAYER_TYPES)}")
        if output_layers not in ("all", "last"):
            raise ValueError("output_layers must be 'all' or 'last'")
        self.n_layers = int(n_layers)
        self.n_units = n_units
        self.spectral_radius = spectral_radius
        self.leak_rate = leak_rate
        self.input_scaling = input_scaling
        self.inter_scaling = inter_scaling
        self.layer_type = layer_type
        self.output_layers = output_layers
        self.include_input = include_input
        self.layer_kwargs = layer_kwargs

    def _layer_value(self, name, value, layer: int):
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) != self.n_layers:
                raise ValueError(f"{name} needs {self.n_layers} values, got {len(value)}")
            return value[layer]
        return value

    def _build_layers(self) -> list[ESN]:
        layers = []
        for l in range(self.n_layers):
            kw = dict(self.layer_kwargs)
            kw["n_units"] = self._layer_value("n_units", self.n_units, l)
            kw["spectral_radius"] = self._layer_value("spectral_radius", self.spectral_radius, l)
            if self.layer_type == "esn":
                kw["leak_rate"] = self._layer_value("leak_rate", self.leak_rate, l)
            for key in ("leak_min", "leak_max"):
                if key in kw:
                    kw[key] = self._layer_value(key, kw[key], l)
            kw["input_scaling"] = self.input_scaling if l == 0 else self.inter_scaling
            kw["include_input"] = False
            kw["seed"] = None if self.seed is None else self.seed + 1000 * l
            layers.append(LAYER_TYPES[self.layer_type](**kw))
        return layers

    def _initialize(self, n_inputs: int) -> None:
        self.layers_ = self._build_layers()
        d = n_inputs
        for layer in self.layers_:
            layer._ensure_initialized(d)
            d = layer.n_units

    @property
    def n_features_out(self) -> int:
        units = [layer.n_units for layer in self.layers_]
        n = sum(units) if self.output_layers == "all" else units[-1]
        return n + (self.n_inputs_ or 0) * int(self.include_input)

    def _adapt(self, seqs):
        """Unsupervised adaptation (e.g. IP) layer by layer, bottom-up."""
        current = seqs
        for i, layer in enumerate(self.layers_):
            layer._adapt(current)
            if i < len(self.layers_) - 1 and any(
                getattr(lay, "intrinsic_plasticity", False) for lay in self.layers_[i + 1 :]
            ):
                current = layer.transform(current)

    def _transform_batch(self, Xp: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        outputs, current = [], Xp
        for layer in self.layers_:
            current = layer._run(current, lengths)
            outputs.append(current)
        feats = outputs if self.output_layers == "all" else outputs[-1:]
        if self.include_input:
            feats = feats + [Xp]
        return np.concatenate(feats, axis=2)
