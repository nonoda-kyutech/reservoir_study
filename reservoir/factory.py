"""Build models from plain ``dict`` configurations (used by the CLI and the optimiser).

Configuration layout::

    {
      "reservoir": {"type": "esn", "n_units": 300, ...},   # reservoir kwargs
      "model": {"alpha": 1.0, "representation": "last_mean", ...}  # task kwargs
    }
"""

from __future__ import annotations

import copy

from .reservoirs import RESERVOIRS
from .tasks import ReservoirAnomalyDetector, ReservoirClassifier

DEFAULT_CLASSIFIER_CONFIG = {
    "reservoir": {"type": "esn", "n_units": 300, "spectral_radius": 0.9, "input_scaling": 1.0, "seed": 0},
    "model": {"representation": "last_mean", "readout": "ridge", "alpha": 1.0},
}

DEFAULT_DETECTOR_CONFIG = {
    "reservoir": {
        "type": "esn",
        "n_units": 300,
        "spectral_radius": 0.9,
        "input_scaling": 0.5,
        "include_input": True,
        "seed": 0,
    },
    "model": {"method": "prediction", "alpha": 1e-4, "washout": 10},
}


def build_reservoir(cfg: dict):
    """Build a reservoir; wrappers (``bidirectional``) take a nested ``reservoir`` config."""
    cfg = dict(cfg)
    kind = cfg.pop("type", "esn")
    if isinstance(cfg.get("reservoir"), dict):
        cfg["reservoir"] = build_reservoir(cfg["reservoir"])
    if kind not in RESERVOIRS:
        raise ValueError(f"Unknown reservoir type {kind!r}; choose from {sorted(RESERVOIRS)}")
    return RESERVOIRS[kind](**cfg)


def build_classifier(config: dict) -> ReservoirClassifier:
    return ReservoirClassifier(build_reservoir(config["reservoir"]), **config.get("model", {}))


def build_detector(config: dict) -> ReservoirAnomalyDetector:
    return ReservoirAnomalyDetector(build_reservoir(config["reservoir"]), **config.get("model", {}))


def merge_config(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(config: dict, key: str, value) -> dict:
    """Set ``config["a"]["b"] = value`` for ``key == "a.b"`` (in place)."""
    parts = key.split(".")
    node = config
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
    return config
