"""Reservoir implementations and a name -> class registry used by the factory."""

from .base import BaseReservoir
from .esn import ESN

RESERVOIRS: dict[str, type[BaseReservoir]] = {
    "esn": ESN,
}

__all__ = ["BaseReservoir", "ESN", "RESERVOIRS"]
