"""Reservoir implementations and a name -> class registry used by the factory."""

from .base import BaseReservoir
from .dts_esn import DTSESN
from .esn import ESN
from .ngrc import NGRC

RESERVOIRS: dict[str, type[BaseReservoir]] = {
    "esn": ESN,
    "dts_esn": DTSESN,
    "ngrc": NGRC,
}

__all__ = ["BaseReservoir", "DTSESN", "ESN", "NGRC", "RESERVOIRS"]
