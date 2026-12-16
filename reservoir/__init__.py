"""Reservoir computing toolkit for time-series classification and anomaly detection."""

from .factory import build_classifier, build_detector, build_reservoir
from .reservoirs import RESERVOIRS, ESN
from .tasks import ReservoirAnomalyDetector, ReservoirClassifier

__version__ = "0.1.0"

__all__ = [
    "ESN",
    "RESERVOIRS",
    "ReservoirAnomalyDetector",
    "ReservoirClassifier",
    "build_classifier",
    "build_detector",
    "build_reservoir",
]
