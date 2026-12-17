"""Reservoir implementations and a name -> class registry used by the factory."""

from .base import BaseReservoir
from .bidirectional import Bidirectional
from .deep_esn import DeepESN
from .dts_esn import DTSESN
from .esn import ESN
from .ngrc import NGRC

RESERVOIRS: dict[str, type[BaseReservoir]] = {
    "esn": ESN,
    "dts_esn": DTSESN,
    "ngrc": NGRC,
    "deep_esn": DeepESN,
    "bidirectional": Bidirectional,
}

__all__ = ["BaseReservoir", "Bidirectional", "DeepESN", "DTSESN", "ESN", "NGRC", "RESERVOIRS"]
